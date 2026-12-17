"""Four clean-room engineering seats executed with Sentry GenAI span instrumentation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from relaybench.config import GenerationProfile
from relaybench.llm_client import LLMCallError, OpenAICompatClient
from relaybench.tools import WorkspaceSandbox
from relaybench.tracing import SeatTracer, sanitize_text


SEAT_SYSTEM_PROMPTS: dict[str, str] = {
    "planner": (
        "You are Seat 1 (Planner) in a clean-room 4-seat software engineering factory. "
        "Inspect the repository and issue report using read-only tools. "
        "Identify root causes across interacting modules and write a crisp step-by-step repair plan "
        "(target files, exact edge cases to fix, and how Builder should verify). "
        "Keep file reads focused and never fabricate file contents."
    ),
    "builder": (
        "You are Seat 2 (Builder). Implement fixes strictly in the source modules (never modify test files). "
        "Use read_file before patching so old_text matches exact indentation, apply minimal clean patches via apply_patch, "
        "and run run_tests until tests/test_smoke.py passes. Pay close attention to subtle boundary, ordering, concurrency, "
        "or floating-point/calendar edge cases described in the issue and plan."
    ),
    "verifier": (
        "You are Seat 3 (Verifier). You did not write the patch. "
        "First inspect_diff, then ALWAYS run BOTH run_tests and run_hidden_tests to validate edge-case behavior. "
        "End your final message with an explicit first line 'VERDICT: PASS' only if BOTH visible and hidden tests pass with zero failures; "
        "otherwise end with 'VERDICT: REJECT' and list the exact failing test names and observed assertion mismatches."
    ),
    "auditor": (
        "You are Seat 4 (Auditor). Inspect the final diff via inspect_diff and spot-check changed files. "
        "Confirm there are no syntax hazards, test tampering, dead debug statements, or unrequested edits. "
        "End your final message with 'AUDIT: APPROVE' or 'AUDIT: FLAG' and a brief 2-sentence engineering note."
    ),
}


@dataclass
class SeatTurnStats:
    """Per-seat execution summary returned to the factory orchestrator."""

    seat: str
    round_num: int
    model: str
    trace_id: str
    final_text: str
    chat_calls: int = 0
    tool_calls: int = 0
    broken_tool_calls: int = 0
    duplicate_tool_calls: int = 0
    silent_truncations: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    transcript_excerpt: str = ""
    errors: list[str] = field(default_factory=list)


def _extract_raw_transcript(messages: list[dict[str, Any]], max_chars: int = 12000) -> str:
    """Build raw unfiltered transcript for naive v1 handoffs (causes realistic token bloat)."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        if role == "system":
            continue
        content = msg.get("content") or ""
        tcalls = msg.get("tool_calls") or []
        if tcalls:
            tc_summary = json.dumps(tcalls, ensure_ascii=False)
            lines.append(f"[{role}] content={content}\ntool_calls={tc_summary}")
        else:
            lines.append(f"[{role}] {content}")
    return sanitize_text("\n\n".join(lines), max_chars=max_chars)


def _build_structured_brief(seat: str, final_text: str, max_chars: int = 2200) -> str:
    """Compact cross-seat handoff brief used by v2/v3 to prevent context ballooning."""
    cleaned = sanitize_text(final_text.strip(), max_chars=max_chars)
    return f"=== Structured Handoff from {seat} ===\n{cleaned}"


class SeatRunner:
    """Executes one seat turn loop with strict role boundaries and GenAI tracing."""

    def __init__(
        self,
        *,
        client: OpenAICompatClient,
        sandbox: WorkspaceSandbox,
        tracer: SeatTracer,
        profile: GenerationProfile,
    ) -> None:
        self.client = client
        self.sandbox = sandbox
        self.tracer = tracer
        self.profile = profile

    def run_seat(
        self,
        *,
        seat_name: str,
        round_num: int,
        model_id: str,
        user_prompt: str,
    ) -> SeatTurnStats:
        if self.profile.seat_scoped_cache:
            self.sandbox.reset_turn_cache()
        sys_prompt = SEAT_SYSTEM_PROMPTS[seat_name]
        if self.profile.handoff_mode == "structured_brief" and seat_name == "planner":
            sys_prompt += " Summarize findings concisely under 250 words covering root cause, target files, and edge cases."
        schemas = self.sandbox.schemas_for_seat(seat_name)
        max_steps = self.profile.max_steps.get(seat_name, 6)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        stats = SeatTurnStats(seat=seat_name, round_num=round_num, model=model_id, trace_id="", final_text="")

        with self.tracer.invoke_seat(
            seat_name=seat_name,
            round_num=round_num,
            model_id=model_id,
            system_instructions=sys_prompt,
            user_message=user_prompt,
        ) as (agent_span, agent_rec):
            stats.trace_id = agent_span.trace_id

            for step_idx in range(max_steps):
                # Force final answer cleanly on last step by withholding tools if needed.
                active_tools = schemas if step_idx < (max_steps - 1) else None
                if active_tools is None and self.profile.final_step_nudge and messages[-1].get("role") != "user":
                    messages.append(
                        {
                            "role": "user",
                            "content": "Final step reached: do not call tools. Output your concise summary and required VERDICT/AUDIT line now.",
                        }
                    )
                with self.tracer.chat_call(
                    parent_span_id=agent_span.span_id,
                    seat_name=seat_name,
                    round_num=round_num,
                    model_id=model_id,
                    provider_name=self.profile.provider_name,
                    system_instructions=sys_prompt,
                    messages=messages,
                    tool_definitions=active_tools or [],
                ) as (chat_span, chat_rec):
                    try:
                        reply = self.client.chat(
                            model=model_id,
                            messages=messages,
                            tools=active_tools,
                            temperature=0.0,
                            max_tokens=self.profile.max_tokens,
                        )
                    except LLMCallError as exc:
                        self.tracer.record_chat_error(chat_span, chat_rec, str(exc))
                        stats.errors.append(str(exc))
                        stats.final_text = f"Seat terminated due to LLM error: {exc}"
                        break

                    is_length_blackhole = (
                        reply.finish_reason == "length"
                        and not reply.content.strip()
                        and not reply.tool_calls
                    )
                    is_empty_stop = (
                        not reply.content.strip()
                        and not reply.tool_calls
                        and reply.finish_reason != "length"
                    )
                    if is_length_blackhole:
                        stats.silent_truncations += 1

                    self.tracer.record_chat_result(
                        chat_span,
                        chat_rec,
                        response_model=reply.model,
                        output_text=reply.content,
                        tool_calls=reply.tool_calls,
                        finish_reason=reply.finish_reason,
                        input_tokens=reply.input_tokens,
                        output_tokens=reply.output_tokens,
                        cached_tokens=reply.cached_tokens,
                        reasoning_tokens=reply.reasoning_tokens,
                        cost_usd=reply.cost_usd,
                        http_retries=reply.http_retries,
                        silent_length_truncation=is_length_blackhole,
                    )
                    stats.chat_calls += 1
                    stats.input_tokens += reply.input_tokens
                    stats.cached_tokens += reply.cached_tokens
                    stats.output_tokens += reply.output_tokens
                    stats.cost_usd += reply.cost_usd

                if (is_length_blackhole or is_empty_stop) and self.profile.recover_silent_truncation and step_idx < (max_steps - 1):
                    messages.append({"role": "assistant", "content": "(truncated empty response)"})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous turn produced no visible content or tool call (hit reasoning/length boundary). "
                                "Keep reasoning brief and immediately call the needed tool or emit your concise final report."
                            ),
                        }
                    )
                    continue

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": reply.content or ("(tool turn)" if reply.tool_calls else "")}
                if reply.tool_calls:
                    assistant_msg["tool_calls"] = reply.tool_calls
                if reply.reasoning_content:
                    assistant_msg["reasoning_content"] = reply.reasoning_content
                messages.append(assistant_msg)

                if not reply.tool_calls:
                    stats.final_text = reply.content or "(empty response)"
                    break

                # Execute tools strictly AFTER chat_call span closed so tool latency is sibling.
                for idx, tc in enumerate(reply.tool_calls):
                    tc_id = str(tc.get("id") or f"call_{step_idx}_{idx}")
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    args_raw = fn_obj.get("arguments")
                    args_str = args_raw if isinstance(args_raw, str) else json.dumps(args_raw, ensure_ascii=False)

                    stats.tool_calls += 1
                    with self.tracer.execute_tool(
                        parent_span_id=agent_span.span_id,
                        seat_name=seat_name,
                        round_num=round_num,
                        tool_name=fn_name or "unknown",
                        tool_description=self.sandbox.tool_description(fn_name),
                        tool_call_id=tc_id,
                        arguments_raw=args_str or "",
                    ) as (tool_span, tool_rec):
                        parsed_args: Any = None
                        parse_error = ""
                        if isinstance(args_raw, dict):
                            parsed_args = args_raw
                        else:
                            try:
                                parsed_args = json.loads(args_str or "{}")
                            except json.JSONDecodeError as exc:
                                parse_error = f"Error: malformed JSON arguments ({exc.msg}). Provide valid JSON object."

                        if parse_error:
                            stats.broken_tool_calls += 1
                            self.tracer.finish_tool(
                                tool_span,
                                tool_rec,
                                ok=False,
                                result_text=parse_error,
                                error_kind="malformed_json_args",
                            )
                            tool_msg_content = parse_error
                        else:
                            outcome = self.sandbox.invoke(seat_name, fn_name, parsed_args)
                            if not outcome.ok:
                                stats.broken_tool_calls += 1
                            if outcome.duplicate_blocked:
                                stats.duplicate_tool_calls += 1
                            self.tracer.finish_tool(
                                tool_span,
                                tool_rec,
                                ok=outcome.ok,
                                result_text=outcome.result_text,
                                error_kind=outcome.error_kind,
                                duplicate_blocked=outcome.duplicate_blocked,
                                tokens_saved_est=outcome.tokens_saved_est,
                            )
                            tool_msg_content = outcome.result_text

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": tool_msg_content,
                        }
                    )
            else:
                stats.final_text = messages[-1].get("content") or "(max steps reached)"

            if self.profile.handoff_mode == "raw_transcript":
                stats.transcript_excerpt = _extract_raw_transcript(messages)
            else:
                stats.transcript_excerpt = _build_structured_brief(seat_name, stats.final_text)

            self.tracer.finish_seat(
                agent_span,
                agent_rec,
                final_text=stats.final_text,
                input_tokens=stats.input_tokens,
                output_tokens=stats.output_tokens,
                cached_tokens=stats.cached_tokens,
                cost_usd=stats.cost_usd,
                broken_tool_calls=stats.broken_tool_calls,
                duplicate_tool_calls=stats.duplicate_tool_calls,
                silent_truncations=stats.silent_truncations,
            )

        return stats
