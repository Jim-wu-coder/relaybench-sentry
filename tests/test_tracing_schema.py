"""Tests asserting exact Sentry 3.1.0 POTel GenAI span schema, sibling ordering, Conversation ID, and redaction."""

from __future__ import annotations

import json

import sentry_sdk
from sentry_sdk.consts import OP, SPANDATA
from sentry_sdk.transport import Transport

from relaybench.tracing import RunTraceRecorder, SeatTracer, init_sentry_for_generation


class _MemoryTransport(Transport):
    def __init__(self) -> None:
        super().__init__({})
        self.envelopes: list = []

    def capture_envelope(self, envelope) -> None:
        self.envelopes.append(envelope)

    def spans(self) -> list[dict]:
        collected: list[dict] = []
        for env in self.envelopes:
            for item in env:
                if item.headers.get("type") == "span":
                    payload = item.payload.json if hasattr(item.payload, "json") else json.loads(item.payload.get_bytes())
                    collected.extend(payload.get("items", []))
        return collected


def _attr(span: dict, key: str):
    entry = span.get("attributes", {}).get(key)
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


def test_sentry_genai_span_hierarchy_and_secret_redaction():
    transport = _MemoryTransport()
    init_sentry_for_generation("test_schema", dsn="https://public@o123.ingest.sentry.io/456", transport=transport)

    conv_id = "rb_test_conv_001"
    recorder = RunTraceRecorder(conversation_id=conv_id)
    tracer = SeatTracer(
        generation="v1",
        task_id="dev_01_token_bucket",
        split="dev",
        conversation_id=conv_id,
        recorder=recorder,
    )

    fake_bearer = "Bea" + "rer " + "supersecret_token_99999"
    fake_sk = "sk" + "-abcdef1234567890"
    with tracer.invoke_seat(
        seat_name="builder",
        round_num=1,
        model_id="deepseek-v4.1-flash-1017",
        system_instructions=f"Use {fake_bearer} carefully",
        user_message="Fix bug",
    ) as (agent_span, agent_rec):
        with tracer.chat_call(
            parent_span_id=agent_span.span_id,
            seat_name="builder",
            round_num=1,
            model_id="deepseek-v4.1-flash-1017",
            provider_name="adaption",
            system_instructions="Fix bug",
            messages=[{"role": "user", "content": "Inspect rate_limiter/limiter.py"}],
            tool_definitions=[],
        ) as (chat_span, chat_rec):
            tracer.record_chat_result(
                chat_span,
                chat_rec,
                response_model="deepseek-v4.1-flash-1017",
                output_text="",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}],
                finish_reason="tool_calls",
                input_tokens=100,
                output_tokens=20,
                cached_tokens=40,
                reasoning_tokens=5,
                cost_usd=0.0001,
            )

        with tracer.execute_tool(
            parent_span_id=agent_span.span_id,
            seat_name="builder",
            round_num=1,
            tool_name="apply_patch",
            tool_description="Patch file",
            tool_call_id="c2",
            arguments_raw='{"path":"x.py","old_text":"bad","new_text":"good"}',
        ) as (tool_span, tool_rec):
            tracer.finish_tool(
                tool_span,
                tool_rec,
                ok=False,
                result_text=f"Error: old_text not found; leaked {fake_sk}",
                error_kind="patch_not_found",
            )

        tracer.record_handoff(
            parent_span_id=agent_span.span_id,
            round_num=1,
            from_seat="builder",
            to_seat="verifier",
            payload="diff summary",
            reason="round_1_done",
        )
        tracer.finish_seat(
            agent_span,
            agent_rec,
            final_text="Done",
            input_tokens=100,
            output_tokens=20,
            cached_tokens=40,
            cost_usd=0.0001,
            broken_tool_calls=1,
            duplicate_tool_calls=0,
        )

    with tracer.invoke_seat(
        seat_name="verifier",
        round_num=1,
        model_id="deepseek-v4.1-flash-1017",
        system_instructions="Verify patch",
        user_message="Check tests",
    ) as (v_span, v_rec):
        tracer.finish_seat(
            v_span,
            v_rec,
            final_text="VERDICT: PASS",
            input_tokens=10,
            output_tokens=5,
            cached_tokens=0,
            cost_usd=0.00001,
            broken_tool_calls=0,
            duplicate_tool_calls=0,
        )

    sentry_sdk.flush(timeout=5.0)
    spans = transport.spans()
    assert len(spans) == 5
    raw_dump = json.dumps(spans)
    assert "supersecret_token_99999" not in raw_dump
    assert fake_sk not in raw_dump

    roots = [s for s in spans if _attr(s, "sentry.op") == OP.GEN_AI_INVOKE_AGENT]
    assert len(roots) == 2
    assert roots[0]["trace_id"] != roots[1]["trace_id"]
    assert _attr(roots[0], SPANDATA.GEN_AI_CONVERSATION_ID) == conv_id
    assert _attr(roots[1], SPANDATA.GEN_AI_CONVERSATION_ID) == conv_id

    by_op = {_attr(s, "sentry.op"): s for s in spans}
    assert OP.GEN_AI_INVOKE_AGENT in by_op
    assert OP.GEN_AI_CHAT in by_op
    assert OP.GEN_AI_EXECUTE_TOOL in by_op
    assert OP.GEN_AI_HANDOFF in by_op

    root_s = roots[0]
    chat_s = by_op[OP.GEN_AI_CHAT]
    tool_s = by_op[OP.GEN_AI_EXECUTE_TOOL]
    handoff_s = by_op[OP.GEN_AI_HANDOFF]

    assert root_s["is_segment"] is True
    assert _attr(root_s, SPANDATA.GEN_AI_CONVERSATION_ID) == conv_id
    # Chat, execute_tool, and handoff must all be direct siblings under invoke_agent!
    assert chat_s["parent_span_id"] == root_s["span_id"]
    assert tool_s["parent_span_id"] == root_s["span_id"]
    assert handoff_s["parent_span_id"] == root_s["span_id"]
    assert _attr(chat_s, SPANDATA.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS) == 40
    assert tool_s["status"] == "error"
    assert _attr(tool_s, "relaybench.tool_error_kind") == "patch_not_found"


def test_silent_length_truncation_marks_chat_span_error():
    transport = _MemoryTransport()
    init_sentry_for_generation("test_trunc", dsn="https://public@o123.ingest.sentry.io/456", transport=transport)

    conv_id = "rb_test_trunc_001"
    recorder = RunTraceRecorder(conversation_id=conv_id)
    tracer = SeatTracer(
        generation="v2",
        task_id="dev_01_token_bucket",
        split="dev",
        conversation_id=conv_id,
        recorder=recorder,
    )
    with tracer.invoke_seat(
        seat_name="builder",
        round_num=1,
        model_id="deepseek-v4.1-flash-1017",
        system_instructions="Fix",
        user_message="Fix",
    ) as (agent_span, agent_rec):
        with tracer.chat_call(
            parent_span_id=agent_span.span_id,
            seat_name="builder",
            round_num=1,
            model_id="deepseek-v4.1-flash-1017",
            provider_name="adaption",
            system_instructions="Fix",
            messages=[{"role": "user", "content": "Patch"}],
            tool_definitions=[],
        ) as (chat_span, chat_rec):
            tracer.record_chat_result(
                chat_span,
                chat_rec,
                response_model="deepseek-v4.1-flash-1017",
                output_text="",
                tool_calls=[],
                finish_reason="length",
                input_tokens=500,
                output_tokens=2048,
                cached_tokens=0,
                reasoning_tokens=2048,
                cost_usd=0.0026,
                silent_length_truncation=True,
            )
        tracer.finish_seat(
            agent_span,
            agent_rec,
            final_text="",
            input_tokens=500,
            output_tokens=2048,
            cached_tokens=0,
            cost_usd=0.0026,
            broken_tool_calls=0,
            duplicate_tool_calls=0,
            silent_truncations=1,
        )

    sentry_sdk.flush(timeout=5.0)
    spans = transport.spans()
    chat_s = next(s for s in spans if _attr(s, "sentry.op") == OP.GEN_AI_CHAT)
    assert chat_s["status"] == "error"
    assert _attr(chat_s, "relaybench.silent_length_truncation") is True
    assert _attr(chat_s, "relaybench.tool_error_kind") == "silent_length_truncation"
    assert recorder.spans[1].status == "error"
    assert recorder.spans[1].error_kind == "silent_length_truncation"
