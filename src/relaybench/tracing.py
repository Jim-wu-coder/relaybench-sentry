"""Sentry Agent Tracing (GenAI + Conversations) instrumentation and local telemetry mirror."""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import time
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import sentry_sdk
from sentry_sdk.ai import set_conversation_id
from sentry_sdk.ai.utils import normalize_message_roles, set_data_normalized
from sentry_sdk.consts import OP, SPANDATA
from sentry_sdk.traces import Span, SpanStatus
from sentry_sdk.tracing_utils import PropagationContext

try:
    from sentry_sdk.integrations.openai import OpenAIIntegration
except Exception:  # pragma: no cover - optional integration import guard
    OpenAIIntegration = None  # type: ignore[assignment]

SPAN_ORIGIN = "manual.ai.relaybench"
_SINKHOLE_IPS = frozenset({"0.0.0.0", "::", "127.0.0.1", "::1"})

_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9._\-]{10,}"),
    re.compile(r"https://[A-Za-z0-9]+@o[0-9]+\.ingest\.[A-Za-z0-9.\-]+/[0-9]+"),
    re.compile(r"/Users/[^/\s]+"),
)


def sanitize_text(value: str, max_chars: int = 8000) -> str:
    """Strip credentials, DSNs, and local usernames before sending telemetry or exporting logs."""
    cleaned = value
    for pat in _SECRET_PATTERNS:
        if "Bearer" in pat.pattern:
            cleaned = pat.sub("Bearer [REDACTED]", cleaned)
        elif pat.pattern.startswith("sk-"):
            cleaned = pat.sub("[REDACTED_KEY]", cleaned)
        elif "ingest" in pat.pattern:
            cleaned = pat.sub("[REDACTED_DSN]", cleaned)
        else:
            cleaned = pat.sub("/workspace", cleaned)
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 32] + f"\n...[truncated {len(cleaned) - max_chars} chars]"
    return cleaned


def sanitize_recursive(obj: Any, max_chars: int = 8000) -> Any:
    """Recursively redact secrets in nested span dicts/lists without mutating caller objects."""
    if isinstance(obj, str):
        return sanitize_text(obj, max_chars=max_chars)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_s = str(k)
            if any(tok in key_s.lower() for tok in ("api_key", "secret", "password", "authorization", "dsn")):
                out[key_s] = "[REDACTED]"
            else:
                out[key_s] = sanitize_recursive(v, max_chars=max_chars)
        return out
    if isinstance(obj, list):
        return [sanitize_recursive(item, max_chars=max_chars) for item in obj]
    return obj


def _before_send(event: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    return sanitize_recursive(event, max_chars=16000)


def _before_send_span(span: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    return sanitize_recursive(span, max_chars=16000)


def check_sentry_ingest_reachable(dsn: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
    """Verify DNS resolution and HTTPS reachability for Sentry ingest without exposing the DSN."""
    resolved_dsn = (dsn if dsn is not None else os.environ.get("SENTRY_DSN") or "").strip()
    if not resolved_dsn:
        return {"reachable": False, "host": "", "resolved_ips": [], "reason": "missing_dsn"}
    parsed = urllib.parse.urlparse(resolved_dsn)
    host = parsed.hostname or ""
    if not host:
        return {"reachable": False, "host": "", "resolved_ips": [], "reason": "invalid_dsn"}
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        return {"reachable": False, "host": host, "resolved_ips": [], "reason": f"dns_error: {exc}"}
    ips: list[str] = []
    for entry in infos:
        sockaddr = entry[4] if len(entry) >= 5 else ()
        if sockaddr:
            ip = str(sockaddr[0])
            if ip not in ips:
                ips.append(ip)
    if not ips:
        return {"reachable": False, "host": host, "resolved_ips": [], "reason": "dns_empty"}
    if any(ip in _SINKHOLE_IPS for ip in ips):
        return {"reachable": False, "host": host, "resolved_ips": ips, "reason": "dns_sinkhole"}
    try:
        resp = httpx.head(f"https://{host}/", timeout=timeout)
    except Exception as exc:
        return {"reachable": False, "host": host, "resolved_ips": ips, "reason": str(exc)}
    return {
        "reachable": True,
        "host": host,
        "resolved_ips": ips,
        "http_status": resp.status_code,
        "reason": "ok",
    }


def init_sentry_for_generation(
    generation: str,
    *,
    dsn: str | None = None,
    environment: str = "relaybench-eval",
    traces_sample_rate: float = 1.0,
    transport: Any | None = None,
) -> sentry_sdk.Client:
    """Initialize Sentry 3.1.0 with GenAI payload collection and release tagging."""
    resolved_dsn = (dsn if dsn is not None else os.environ.get("SENTRY_DSN") or "").strip() or None
    disabled = [OpenAIIntegration()] if OpenAIIntegration is not None else []
    kwargs: dict[str, Any] = {
        "dsn": resolved_dsn,
        "release": f"relaybench@{generation}",
        "environment": environment,
        "traces_sample_rate": traces_sample_rate,
        "data_collection": {"gen_ai": {"inputs": True, "outputs": True}},
        "disabled_integrations": disabled,
        "before_send": _before_send,
        "before_send_span": _before_send_span,
    }
    if transport is not None:
        kwargs["transport"] = transport
    return sentry_sdk.init(**kwargs)


def format_genai_messages(messages: list[dict[str, Any]], max_chars: int = 4000) -> list[dict[str, Any]]:
    """Normalize chat messages to Sentry's GenAI structured message schema."""
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content")
        entry: dict[str, Any] = {"role": role}
        if isinstance(content, list):
            entry["content"] = sanitize_recursive(content, max_chars=max_chars)
        elif content is not None:
            entry["content"] = [{"type": "text", "text": sanitize_text(str(content), max_chars=max_chars)}]
        else:
            entry["content"] = []
        if msg.get("tool_calls"):
            entry["tool_calls"] = sanitize_recursive(msg["tool_calls"], max_chars=max_chars)
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = str(msg["tool_call_id"])
        formatted.append(entry)
    return normalize_message_roles(formatted)


@dataclass
class RecordedSpan:
    """Sanitized local copy of every emitted Sentry span for Web Explorer export & QA."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    op: str
    name: str
    conversation_id: str
    seat: str
    round_num: int
    start_ms: float
    duration_ms: float
    status: str = "ok"
    model: str = ""
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    tool_name: str = ""
    tool_call_id: str = ""
    tool_args_preview: str = ""
    tool_result_preview: str = ""
    error_kind: str = ""
    duplicate_blocked: bool = False
    handoff_from: str = ""
    handoff_to: str = ""
    handoff_chars: int = 0
    finish_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "op": self.op,
            "name": self.name,
            "conversation_id": self.conversation_id,
            "seat": self.seat,
            "round": self.round_num,
            "start_ms": round(self.start_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "tool_args_preview": self.tool_args_preview,
            "tool_result_preview": self.tool_result_preview,
            "error_kind": self.error_kind,
            "duplicate_blocked": self.duplicate_blocked,
            "handoff_from": self.handoff_from,
            "handoff_to": self.handoff_to,
            "handoff_chars": self.handoff_chars,
            "finish_reason": self.finish_reason,
        }


@dataclass
class RunTraceRecorder:
    """Thread-safe local span log bound to one benchmark task conversation."""

    conversation_id: str
    t0_perf: float = field(default_factory=time.perf_counter)
    spans: list[RecordedSpan] = field(default_factory=list)
    trace_ids: list[str] = field(default_factory=list)

    def add_trace_id(self, trace_id: str) -> None:
        if trace_id and trace_id not in self.trace_ids:
            self.trace_ids.append(trace_id)

    def rel_ms(self) -> float:
        return (time.perf_counter() - self.t0_perf) * 1000.0


class SeatTracer:
    """Emits Sentry GenAI spans (invoke_agent -> sibling chat / execute_tool / handoff)."""

    def __init__(
        self,
        *,
        generation: str,
        task_id: str,
        split: str,
        conversation_id: str,
        recorder: RunTraceRecorder,
    ) -> None:
        self.generation = generation
        self.task_id = task_id
        self.split = split
        self.conversation_id = conversation_id
        self.recorder = recorder

    @contextlib.contextmanager
    def invoke_seat(
        self,
        *,
        seat_name: str,
        round_num: int,
        model_id: str,
        system_instructions: str,
        user_message: str,
    ) -> Iterator[tuple[Span, RecordedSpan]]:
        """Open an isolated conversation turn with gen_ai.invoke_agent as root span."""
        req_msgs = format_genai_messages(
            [
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_message},
            ],
            max_chars=6000,
        )
        with sentry_sdk.isolation_scope() as scope:
            scope._propagation_context = PropagationContext()
            set_conversation_id(self.conversation_id)
            scope.set_tag("relaybench.generation", self.generation)
            scope.set_tag("relaybench.task_id", self.task_id)
            scope.set_tag("relaybench.split", self.split)
            scope.set_tag("relaybench.seat", seat_name)
            scope.set_tag("relaybench.round", str(round_num))
            attrs: dict[str, Any] = {
                "sentry.op": OP.GEN_AI_INVOKE_AGENT,
                "sentry.origin": SPAN_ORIGIN,
                SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
                SPANDATA.GEN_AI_AGENT_NAME: seat_name,
                SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
                SPANDATA.GEN_AI_REQUEST_MODEL: model_id,
                "relaybench.generation": self.generation,
                "relaybench.task_id": self.task_id,
                "relaybench.split": self.split,
                "relaybench.round": round_num,
            }
            start_ms = self.recorder.rel_ms()
            with sentry_sdk.start_span(name=f"invoke_agent {seat_name}", attributes=attrs) as span:
                set_data_normalized(span, SPANDATA.GEN_AI_REQUEST_MESSAGES, req_msgs, unpack=False)
                trace_id = span.trace_id
                span_id = span.span_id
                self.recorder.add_trace_id(trace_id)
                rec = RecordedSpan(
                    trace_id=trace_id,
                    span_id=span_id,
                    parent_span_id=None,
                    op=OP.GEN_AI_INVOKE_AGENT,
                    name=f"invoke_agent {seat_name}",
                    conversation_id=self.conversation_id,
                    seat=seat_name,
                    round_num=round_num,
                    start_ms=start_ms,
                    duration_ms=0.0,
                    model=model_id,
                )
                self.recorder.spans.append(rec)
                try:
                    yield span, rec
                finally:
                    rec.duration_ms = max(0.0, self.recorder.rel_ms() - start_ms)

    @staticmethod
    def finish_seat(
        span: Span,
        rec: RecordedSpan,
        *,
        final_text: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        cost_usd: float,
        broken_tool_calls: int,
        duplicate_tool_calls: int,
        silent_truncations: int = 0,
    ) -> None:
        set_data_normalized(span, SPANDATA.GEN_AI_RESPONSE_TEXT, sanitize_text(final_text, 4000), unpack=False)
        span.set_attributes(
            {
                "relaybench.input_tokens": int(input_tokens),
                "relaybench.output_tokens": int(output_tokens),
                "relaybench.cached_tokens": int(cached_tokens),
                "relaybench.cost_usd": round(cost_usd, 8),
                "relaybench.broken_tool_calls": int(broken_tool_calls),
                "relaybench.duplicate_tool_calls": int(duplicate_tool_calls),
                "relaybench.silent_truncations": int(silent_truncations),
            }
        )
        rec.input_tokens = int(input_tokens)
        rec.output_tokens = int(output_tokens)
        rec.cached_tokens = int(cached_tokens)
        rec.cost_usd = round(cost_usd, 8)

    @contextlib.contextmanager
    def chat_call(
        self,
        *,
        parent_span_id: str,
        seat_name: str,
        round_num: int,
        model_id: str,
        provider_name: str,
        system_instructions: str,
        messages: list[dict[str, Any]],
        tool_definitions: list[dict[str, Any]],
    ) -> Iterator[tuple[Span, RecordedSpan]]:
        """Trace a single LLM chat completion call; exits BEFORE tools execute."""
        non_system = [m for m in messages if m.get("role") != "system"]
        req_msgs = format_genai_messages(non_system, max_chars=4000)
        sys_parts = [{"type": "text", "content": sanitize_text(system_instructions, 3000)}]
        attrs: dict[str, Any] = {
            "sentry.op": OP.GEN_AI_CHAT,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "chat",
            SPANDATA.GEN_AI_AGENT_NAME: seat_name,
            SPANDATA.GEN_AI_PROVIDER_NAME: provider_name,
            SPANDATA.GEN_AI_SYSTEM: provider_name,
            SPANDATA.GEN_AI_REQUEST_MODEL: model_id,
            SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
            SPANDATA.GEN_AI_SYSTEM_INSTRUCTIONS: json.dumps(sys_parts, ensure_ascii=False),
            SPANDATA.GEN_AI_TOOL_DEFINITIONS: json.dumps(tool_definitions, ensure_ascii=False),
        }
        start_ms = self.recorder.rel_ms()
        with sentry_sdk.start_span(name=f"chat {model_id}", attributes=attrs) as span:
            set_data_normalized(span, SPANDATA.GEN_AI_REQUEST_MESSAGES, req_msgs, unpack=False)
            rec = RecordedSpan(
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=parent_span_id,
                op=OP.GEN_AI_CHAT,
                name=f"chat {model_id}",
                conversation_id=self.conversation_id,
                seat=seat_name,
                round_num=round_num,
                start_ms=start_ms,
                duration_ms=0.0,
                model=model_id,
            )
            self.recorder.spans.append(rec)
            try:
                yield span, rec
            finally:
                rec.duration_ms = max(0.0, self.recorder.rel_ms() - start_ms)

    @staticmethod
    def record_chat_result(
        span: Span,
        rec: RecordedSpan,
        *,
        response_model: str,
        output_text: str,
        tool_calls: list[dict[str, Any]],
        finish_reason: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
        http_retries: int = 0,
        silent_length_truncation: bool = False,
    ) -> None:
        span.set_attributes(
            {
                SPANDATA.GEN_AI_RESPONSE_MODEL: response_model,
                SPANDATA.GEN_AI_USAGE_INPUT_TOKENS: int(input_tokens),
                SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS: int(output_tokens),
                SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS: int(input_tokens) + int(output_tokens),
                SPANDATA.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: int(cached_tokens),
                SPANDATA.GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: int(reasoning_tokens),
                SPANDATA.GEN_AI_RESPONSE_FINISH_REASONS: json.dumps([finish_reason or "stop"]),
                "relaybench.cost_usd": round(cost_usd, 8),
                "relaybench.http_retries": int(http_retries),
                "relaybench.silent_length_truncation": bool(silent_length_truncation),
            }
        )
        if output_text:
            set_data_normalized(span, SPANDATA.GEN_AI_RESPONSE_TEXT, [sanitize_text(output_text, 4000)])
        if tool_calls:
            span.set_attribute(
                SPANDATA.GEN_AI_RESPONSE_TOOL_CALLS,
                json.dumps(sanitize_recursive(tool_calls, 3000), ensure_ascii=False),
            )
        if silent_length_truncation:
            span.status = SpanStatus.ERROR
            span.set_attribute("relaybench.tool_error_kind", "silent_length_truncation")
            rec.status = "error"
            rec.error_kind = "silent_length_truncation"
        rec.model = response_model
        rec.input_tokens = int(input_tokens)
        rec.cached_tokens = int(cached_tokens)
        rec.output_tokens = int(output_tokens)
        rec.reasoning_tokens = int(reasoning_tokens)
        rec.cost_usd = round(cost_usd, 8)
        rec.finish_reason = finish_reason or "stop"

    @staticmethod
    def record_chat_error(span: Span, rec: RecordedSpan, error_message: str, http_retries: int = 0) -> None:
        span.status = SpanStatus.ERROR
        span.set_attribute("error.type", sanitize_text(error_message, 300))
        span.set_attribute("relaybench.http_retries", int(http_retries))
        rec.status = "error"
        rec.error_kind = sanitize_text(error_message, 200)

    @contextlib.contextmanager
    def execute_tool(
        self,
        *,
        parent_span_id: str,
        seat_name: str,
        round_num: int,
        tool_name: str,
        tool_description: str,
        tool_call_id: str,
        arguments_raw: str,
    ) -> Iterator[tuple[Span, RecordedSpan]]:
        """Trace a single tool call as sibling to chat under invoke_agent."""
        clean_args = sanitize_text(arguments_raw, 3000)
        attrs: dict[str, Any] = {
            "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
            SPANDATA.GEN_AI_AGENT_NAME: seat_name,
            SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
            SPANDATA.GEN_AI_TOOL_NAME: tool_name,
            SPANDATA.GEN_AI_TOOL_DESCRIPTION: sanitize_text(tool_description, 400),
            "gen_ai.tool.type": "function",
            "gen_ai.tool.call.id": tool_call_id,
            SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: clean_args,
        }
        start_ms = self.recorder.rel_ms()
        with sentry_sdk.start_span(name=f"execute_tool {tool_name}", attributes=attrs) as span:
            rec = RecordedSpan(
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=parent_span_id,
                op=OP.GEN_AI_EXECUTE_TOOL,
                name=f"execute_tool {tool_name}",
                conversation_id=self.conversation_id,
                seat=seat_name,
                round_num=round_num,
                start_ms=start_ms,
                duration_ms=0.0,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                tool_args_preview=clean_args[:400],
            )
            self.recorder.spans.append(rec)
            try:
                yield span, rec
            finally:
                rec.duration_ms = max(0.0, self.recorder.rel_ms() - start_ms)

    @staticmethod
    def finish_tool(
        span: Span,
        rec: RecordedSpan,
        *,
        ok: bool,
        result_text: str,
        error_kind: str = "",
        duplicate_blocked: bool = False,
        tokens_saved_est: int = 0,
    ) -> None:
        clean_res = sanitize_text(result_text, 4000)
        span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, clean_res)
        span.set_attribute("relaybench.duplicate_blocked", bool(duplicate_blocked))
        if tokens_saved_est:
            span.set_attribute("relaybench.tokens_saved_est", int(tokens_saved_est))
        if not ok:
            span.status = SpanStatus.ERROR
            span.set_attribute("relaybench.tool_error_kind", error_kind or "tool_error")
            rec.status = "error"
            rec.error_kind = error_kind or "tool_error"
        rec.duplicate_blocked = bool(duplicate_blocked)
        rec.tool_result_preview = clean_res[:500]

    def record_handoff(
        self,
        *,
        parent_span_id: str,
        round_num: int,
        from_seat: str,
        to_seat: str,
        payload: str,
        reason: str,
    ) -> None:
        """Emit a gen_ai.handoff span measuring cross-seat payload size and handoff trigger."""
        start_ms = self.recorder.rel_ms()
        attrs: dict[str, Any] = {
            "sentry.op": OP.GEN_AI_HANDOFF,
            "sentry.origin": SPAN_ORIGIN,
            SPANDATA.GEN_AI_OPERATION_NAME: "handoff",
            SPANDATA.GEN_AI_AGENT_NAME: from_seat,
            SPANDATA.GEN_AI_CONVERSATION_ID: self.conversation_id,
            "relaybench.handoff.from": from_seat,
            "relaybench.handoff.to": to_seat,
            "relaybench.handoff.payload_chars": len(payload),
            "relaybench.handoff.payload_tokens_est": max(1, len(payload) // 4),
            "relaybench.handoff.reason": sanitize_text(reason, 200),
        }
        with sentry_sdk.start_span(name=f"handoff {from_seat} -> {to_seat}", attributes=attrs) as span:
            rec = RecordedSpan(
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=parent_span_id,
                op=OP.GEN_AI_HANDOFF,
                name=f"handoff {from_seat} -> {to_seat}",
                conversation_id=self.conversation_id,
                seat=from_seat,
                round_num=round_num,
                start_ms=start_ms,
                duration_ms=max(0.1, self.recorder.rel_ms() - start_ms),
                handoff_from=from_seat,
                handoff_to=to_seat,
                handoff_chars=len(payload),
                tool_result_preview=sanitize_text(payload, 350),
            )
            self.recorder.spans.append(rec)
