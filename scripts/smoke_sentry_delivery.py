"""Live connectivity, open-weight tool-calling compatibility, and Sentry Cloud smoke check (cap $0.10)."""

from __future__ import annotations

import json
import sys
import tempfile
import uuid

import sentry_sdk

from relaybench.config import (
    DEFAULT_BASE_URL,
    GENERATION_PROFILES,
    BudgetGuard,
    resolve_llm_config,
    resolve_sentry_dsn,
)
from relaybench.llm_client import LLMCallError, OpenAICompatClient
from relaybench.tasks import get_tasks, materialize_task
from relaybench.tools import TOOL_SCHEMAS, WorkspaceSandbox
from relaybench.tracing import (
    RunTraceRecorder,
    SeatTracer,
    check_sentry_ingest_reachable,
    init_sentry_for_generation,
)

MODELS_TO_PROBE = [
    "deepseek-v4.1-flash-1017",
    "gemma-4-26b-a4b-it",
    "glm-5.3-flash",
    "qwen3.5-397b",
]


def main() -> int:
    dsn = resolve_sentry_dsn()
    reach = check_sentry_ingest_reachable(dsn)
    print("SENTRY_REACHABLE:", json.dumps(reach))
    if not reach.get("reachable"):
        print("ABORT: Sentry ingest not reachable.", file=sys.stderr)
        return 1

    base_url, api_key = resolve_llm_config(base_url=DEFAULT_BASE_URL)
    if not api_key:
        print("ABORT: Adaption API key missing.", file=sys.stderr)
        return 1

    guard = BudgetGuard(run_cap_usd=0.10, global_cap_usd=5.00, prior_global_spend_usd=0.0)
    init_sentry_for_generation("smoke", dsn=dsn, environment="relaybench-smoke")
    client = OpenAICompatClient(base_url=base_url, api_key=api_key, provider_name="adaption", budget_guard=guard)

    probe_tool = [TOOL_SCHEMAS["read_file"]]
    probe_msgs = [
        {"role": "system", "content": "You have one tool read_file. Call it on path='issue.md' immediately."},
        {"role": "user", "content": "Read issue.md right now using the tool."},
    ]

    model_results: list[dict] = []
    working_model = ""
    try:
        for model_id in MODELS_TO_PROBE:
            try:
                res = client.chat(model=model_id, messages=probe_msgs, tools=probe_tool, temperature=0.0, max_tokens=200)
                tc_ok = bool(res.tool_calls) and res.tool_calls[0].get("function", {}).get("name") == "read_file"
                info = {
                    "model": model_id,
                    "status": 200,
                    "latency_ms": round(res.latency_ms, 1),
                    "tool_call_ok": tc_ok,
                    "finish_reason": res.finish_reason,
                    "prompt_tokens": res.input_tokens,
                    "completion_tokens": res.output_tokens,
                    "cached_tokens": res.cached_tokens,
                    "reasoning_tokens": res.reasoning_tokens,
                    "cost_usd": res.cost_usd,
                }
                if tc_ok and not working_model:
                    working_model = model_id
            except LLMCallError as exc:
                info = {"model": model_id, "status": "error", "error": str(exc)[:220], "tool_call_ok": False}
            model_results.append(info)
            print("MODEL_PROBE:", json.dumps(info))

        if not working_model:
            print("ABORT: No probed open-weight model returned valid native tool_calls.", file=sys.stderr)
            return 2

        # Send one authentic 2-turn traced conversation (Planner -> Builder) to Sentry Cloud.
        conv_id = f"rb_smoke_{uuid.uuid4().hex[:8]}"
        spec = get_tasks("dev")[0]
        with tempfile.TemporaryDirectory(prefix="rb_smoke_") as tmp:
            ws = materialize_task(spec, pathlib_from_tmp(tmp))
            sandbox = WorkspaceSandbox(ws, GENERATION_PROFILES["v2"])
            recorder = RunTraceRecorder(conversation_id=conv_id)
            tracer = SeatTracer(
                generation="smoke",
                task_id=spec.task_id,
                split=spec.split,
                conversation_id=conv_id,
                recorder=recorder,
            )

            with tracer.invoke_seat(
                seat_name="planner",
                round_num=1,
                model_id=working_model,
                system_instructions="Inspect issue.md using list_files.",
                user_message="List workspace files.",
            ) as (p_span, p_rec):
                with tracer.chat_call(
                    parent_span_id=p_span.span_id,
                    seat_name="planner",
                    round_num=1,
                    model_id=working_model,
                    provider_name="adaption",
                    system_instructions="Inspect issue.md using list_files.",
                    messages=[{"role": "user", "content": "Call list_files now."}],
                    tool_definitions=[TOOL_SCHEMAS["list_files"]],
                ) as (c_span, c_rec):
                    reply = client.chat(
                        model=working_model,
                        messages=[{"role": "user", "content": "Call list_files now."}],
                        tools=[TOOL_SCHEMAS["list_files"]],
                        temperature=0.0,
                        max_tokens=150,
                    )
                    tracer.record_chat_result(
                        c_span,
                        c_rec,
                        response_model=reply.model,
                        output_text=reply.content,
                        tool_calls=reply.tool_calls,
                        finish_reason=reply.finish_reason,
                        input_tokens=reply.input_tokens,
                        output_tokens=reply.output_tokens,
                        cached_tokens=reply.cached_tokens,
                        reasoning_tokens=reply.reasoning_tokens,
                        cost_usd=reply.cost_usd,
                    )
                with tracer.execute_tool(
                    parent_span_id=p_span.span_id,
                    seat_name="planner",
                    round_num=1,
                    tool_name="list_files",
                    tool_description=sandbox.tool_description("list_files"),
                    tool_call_id="smoke_list_01",
                    arguments_raw="{}",
                ) as (t_span, t_rec):
                    out = sandbox.invoke("planner", "list_files", {})
                    tracer.finish_tool(t_span, t_rec, ok=out.ok, result_text=out.result_text)

                tracer.finish_seat(
                    p_span,
                    p_rec,
                    final_text="Planner verified repo layout; handing off to Builder.",
                    input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens,
                    cached_tokens=reply.cached_tokens,
                    cost_usd=reply.cost_usd,
                    broken_tool_calls=0,
                    duplicate_tool_calls=0,
                )
                tracer.record_handoff(
                    parent_span_id=p_span.span_id,
                    round_num=1,
                    from_seat="planner",
                    to_seat="builder",
                    payload="Target: rate_limiter/limiter.py",
                    reason="smoke_handoff",
                )

            with tracer.invoke_seat(
                seat_name="builder",
                round_num=1,
                model_id=working_model,
                system_instructions="Read rate_limiter/clock.py.",
                user_message="Confirm handoff target in one short sentence.",
            ) as (b_span, b_rec):
                with tracer.chat_call(
                    parent_span_id=b_span.span_id,
                    seat_name="builder",
                    round_num=1,
                    model_id=working_model,
                    provider_name="adaption",
                    system_instructions="Respond concisely.",
                    messages=[{"role": "user", "content": "Acknowledge rate_limiter/limiter.py target in <=12 words."}],
                    tool_definitions=[],
                ) as (bc_span, bc_rec):
                    b_reply = client.chat(
                        model=working_model,
                        messages=[{"role": "user", "content": "Acknowledge rate_limiter/limiter.py target in <=12 words."}],
                        tools=None,
                        temperature=0.0,
                        max_tokens=80,
                    )
                    tracer.record_chat_result(
                        bc_span,
                        bc_rec,
                        response_model=b_reply.model,
                        output_text=b_reply.content,
                        tool_calls=b_reply.tool_calls,
                        finish_reason=b_reply.finish_reason,
                        input_tokens=b_reply.input_tokens,
                        output_tokens=b_reply.output_tokens,
                        cached_tokens=b_reply.cached_tokens,
                        reasoning_tokens=b_reply.reasoning_tokens,
                        cost_usd=b_reply.cost_usd,
                    )
                tracer.finish_seat(
                    b_span,
                    b_rec,
                    final_text=b_reply.content,
                    input_tokens=b_reply.input_tokens,
                    output_tokens=b_reply.output_tokens,
                    cached_tokens=b_reply.cached_tokens,
                    cost_usd=b_reply.cost_usd,
                    broken_tool_calls=0,
                    duplicate_tool_calls=0,
                )

        sentry_sdk.flush(timeout=15.0)
        print(
            "SMOKE_COMPLETE:",
            json.dumps(
                {
                    "conversation_id": conv_id,
                    "trace_ids": recorder.trace_ids,
                    "total_smoke_cost_usd": round(guard.run_spent_usd, 6),
                    "working_model_default": working_model,
                }
            ),
        )
    finally:
        client.close()
        sentry_sdk.flush(timeout=10.0)
    return 0


def pathlib_from_tmp(tmp: str):
    import pathlib

    return pathlib.Path(tmp)


if __name__ == "__main__":
    raise SystemExit(main())
