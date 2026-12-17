"""Multi-seat factory orchestrator and independent objective pytest grading."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from relaybench.config import BudgetExceededError, GenerationProfile
from relaybench.llm_client import OpenAICompatClient
from relaybench.seats import SeatRunner, SeatTurnStats
from relaybench.tools import WorkspaceSandbox
from relaybench.tracing import RunTraceRecorder, SeatTracer


@dataclass
class TaskRunResult:
    """Complete execution and objective ground-truth grading record for one task run."""

    generation: str
    task_id: str
    split: str
    conversation_id: str
    trace_ids: list[str]
    model_map: dict[str, str]
    visible_passed: bool
    hidden_passed: bool
    visible_summary: str
    hidden_summary: str
    rounds_used: int
    verifier_verdict: str
    auditor_verdict: str
    total_chat_calls: int
    total_tool_calls: int
    broken_tool_calls: int
    duplicate_tool_calls: int
    silent_truncations: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    status: str = "completed"
    seats: list[dict[str, Any]] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)
    final_diff: str = ""
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "task_id": self.task_id,
            "split": self.split,
            "conversation_id": self.conversation_id,
            "trace_ids": self.trace_ids,
            "model_map": self.model_map,
            "visible_passed": self.visible_passed,
            "hidden_passed": self.hidden_passed,
            "visible_summary": self.visible_summary,
            "hidden_summary": self.hidden_summary,
            "rounds_used": self.rounds_used,
            "verifier_verdict": self.verifier_verdict,
            "auditor_verdict": self.auditor_verdict,
            "total_chat_calls": self.total_chat_calls,
            "total_tool_calls": self.total_tool_calls,
            "broken_tool_calls": self.broken_tool_calls,
            "duplicate_tool_calls": self.duplicate_tool_calls,
            "silent_truncations": self.silent_truncations,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "latency_s": round(self.latency_s, 3),
            "cost_usd": round(self.cost_usd, 8),
            "status": self.status,
            "seats": self.seats,
            "spans": self.spans,
            "final_diff": self.final_diff,
            "error_message": self.error_message,
        }


def run_pytest_ground_truth(workspace_root: pathlib.Path, rel_target: str) -> tuple[bool, str]:
    """Execute pytest out-of-band after seats finish so grading cannot be spoofed."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", rel_target],
        cwd=str(workspace_root),
        capture_output=True,
        text=True,
        timeout=25.0,
    )
    summary = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()
    tail = " | ".join(summary[-3:]) if summary else f"rc={proc.returncode}"
    return proc.returncode == 0, tail


def _parse_verdict(text: str, *, positive: str, negative: str) -> str:
    upper = text.upper()
    if negative in upper:
        return negative.split(":")[-1].strip()
    if positive in upper:
        return positive.split(":")[-1].strip()
    return "UNKNOWN"


def run_task_factory(
    *,
    task_id: str,
    split: str,
    workspace_dir: pathlib.Path,
    issue_text: str,
    profile: GenerationProfile,
    client: OpenAICompatClient,
    conversation_id: str | None = None,
) -> TaskRunResult:
    """Execute Planner -> Builder -> Verifier (-> bounce-back) -> Auditor for one task."""
    conv_id = conversation_id or f"rb_{profile.name}_{task_id}_{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    recorder = RunTraceRecorder(conversation_id=conv_id)
    tracer = SeatTracer(
        generation=profile.name,
        task_id=task_id,
        split=split,
        conversation_id=conv_id,
        recorder=recorder,
    )
    sandbox = WorkspaceSandbox(workspace_dir, profile)
    runner = SeatRunner(client=client, sandbox=sandbox, tracer=tracer, profile=profile)
    seat_logs: list[SeatTurnStats] = []
    status = "completed"
    err_msg = ""
    rounds_used = 1
    verifier_verdict = "UNKNOWN"
    auditor_verdict = "UNKNOWN"

    def _emit_handoff(from_stats: SeatTurnStats, to_seat: str, payload: str, reason: str) -> None:
        if not recorder.spans:
            return
        # Find the seat root invoke_agent span matching this turn.
        parent_id = next(
            (s.span_id for s in reversed(recorder.spans) if s.op == "gen_ai.invoke_agent" and s.seat == from_stats.seat and s.round_num == from_stats.round_num),
            recorder.spans[-1].span_id,
        )
        tracer.record_handoff(
            parent_span_id=parent_id,
            round_num=from_stats.round_num,
            from_seat=from_stats.seat,
            to_seat=to_seat,
            payload=payload,
            reason=reason,
        )

    try:
        # 1. Seat 1: Planner
        planner_stats = runner.run_seat(
            seat_name="planner",
            round_num=1,
            model_id=profile.models["planner"],
            user_prompt=f"Issue Report ({task_id}):\n\n{issue_text}\n\nInspect the codebase and write the repair plan.",
        )
        seat_logs.append(planner_stats)
        builder_handoff_payload = planner_stats.transcript_excerpt
        _emit_handoff(planner_stats, "builder", builder_handoff_payload, "initial_repair_plan")

        # 2. Seat 2 & 3: Builder <-> Verifier (up to profile.max_builder_rounds)
        latest_builder: SeatTurnStats | None = None
        latest_verifier: SeatTurnStats | None = None
        for round_num in range(1, profile.max_builder_rounds + 1):
            rounds_used = round_num
            if round_num == 1:
                b_model = profile.models["builder"]
                b_prompt = (
                    f"Issue Report ({task_id}):\n{issue_text}\n\n"
                    f"Handoff from Planner:\n{builder_handoff_payload}\n\n"
                    "Apply the required code fixes and run tests/test_smoke.py."
                )
            else:
                b_model = profile.models.get("builder_escalation", profile.models["builder"])
                assert latest_verifier is not None
                b_prompt = (
                    f"Round {round_num} Escalation Repair ({task_id}).\n"
                    f"Verifier rejected Round {round_num - 1}:\n{latest_verifier.transcript_excerpt}\n\n"
                    "Inspect current diff and fix every remaining edge case without breaking visible smoke tests."
                )

            latest_builder = runner.run_seat(
                seat_name="builder",
                round_num=round_num,
                model_id=b_model,
                user_prompt=b_prompt,
            )
            seat_logs.append(latest_builder)
            v_payload = latest_builder.transcript_excerpt
            _emit_handoff(latest_builder, "verifier", v_payload, f"build_round_{round_num}_ready")

            latest_verifier = runner.run_seat(
                seat_name="verifier",
                round_num=round_num,
                model_id=profile.models["verifier"],
                user_prompt=(
                    f"Issue Report ({task_id}):\n{issue_text}\n\n"
                    f"Handoff from Builder Round {round_num}:\n{v_payload}\n\n"
                    "Run inspect_diff, run_tests, and run_hidden_tests, then issue VERDICT: PASS or VERDICT: REJECT."
                ),
            )
            seat_logs.append(latest_verifier)
            verifier_verdict = _parse_verdict(
                latest_verifier.final_text, positive="VERDICT: PASS", negative="VERDICT: REJECT"
            )
            if verifier_verdict == "PASS":
                break
            if round_num < profile.max_builder_rounds:
                _emit_handoff(
                    latest_verifier,
                    "builder",
                    latest_verifier.transcript_excerpt,
                    f"verifier_reject_round_{round_num}",
                )

        # 4. Seat 4: Auditor
        assert latest_verifier is not None
        audit_payload = latest_verifier.transcript_excerpt
        _emit_handoff(latest_verifier, "auditor", audit_payload, "final_quality_audit")
        auditor_stats = runner.run_seat(
            seat_name="auditor",
            round_num=rounds_used,
            model_id=profile.models["auditor"],
            user_prompt=(
                f"Issue Report ({task_id}):\n{issue_text}\n\n"
                f"Verifier Verdict ({verifier_verdict}):\n{audit_payload}\n\n"
                "Inspect the workspace diff and issue AUDIT: APPROVE or AUDIT: FLAG."
            ),
        )
        seat_logs.append(auditor_stats)
        auditor_verdict = _parse_verdict(
            auditor_stats.final_text, positive="AUDIT: APPROVE", negative="AUDIT: FLAG"
        )

    except BudgetExceededError as exc:
        status = "budget_stopped"
        err_msg = str(exc)
    except Exception as exc:
        status = "error"
        err_msg = f"{type(exc).__name__}: {exc}"

    vis_ok, vis_sum = run_pytest_ground_truth(workspace_dir, "tests/test_smoke.py")
    hid_ok, hid_sum = run_pytest_ground_truth(workspace_dir, "_hidden_tests/test_adversarial.py")
    final_diff = sandbox.invoke("auditor", "inspect_diff", {}).result_text
    latency_s = time.perf_counter() - t0

    tot_in = sum(s.input_tokens for s in seat_logs)
    tot_cached = sum(s.cached_tokens for s in seat_logs)
    tot_out = sum(s.output_tokens for s in seat_logs)

    return TaskRunResult(
        generation=profile.name,
        task_id=task_id,
        split=split,
        conversation_id=conv_id,
        trace_ids=list(recorder.trace_ids),
        model_map={
            "planner": profile.models["planner"],
            "builder": profile.models["builder"],
            "builder_escalation": profile.models.get("builder_escalation", profile.models["builder"]),
            "verifier": profile.models["verifier"],
            "auditor": profile.models["auditor"],
        },
        visible_passed=vis_ok,
        hidden_passed=hid_ok,
        visible_summary=vis_sum,
        hidden_summary=hid_sum,
        rounds_used=rounds_used,
        verifier_verdict=verifier_verdict,
        auditor_verdict=auditor_verdict,
        total_chat_calls=sum(s.chat_calls for s in seat_logs),
        total_tool_calls=sum(s.tool_calls for s in seat_logs),
        broken_tool_calls=sum(s.broken_tool_calls for s in seat_logs),
        duplicate_tool_calls=sum(s.duplicate_tool_calls for s in seat_logs),
        silent_truncations=sum(s.silent_truncations for s in seat_logs),
        input_tokens=tot_in,
        cached_tokens=tot_cached,
        output_tokens=tot_out,
        total_tokens=tot_in + tot_out,
        latency_s=latency_s,
        cost_usd=sum(s.cost_usd for s in seat_logs),
        status=status,
        seats=[
            {
                "seat": s.seat,
                "round": s.round_num,
                "model": s.model,
                "trace_id": s.trace_id,
                "chat_calls": s.chat_calls,
                "tool_calls": s.tool_calls,
                "broken_tool_calls": s.broken_tool_calls,
                "duplicate_tool_calls": s.duplicate_tool_calls,
                "silent_truncations": s.silent_truncations,
                "input_tokens": s.input_tokens,
                "cached_tokens": s.cached_tokens,
                "output_tokens": s.output_tokens,
                "cost_usd": round(s.cost_usd, 8),
                "final_text": s.final_text[:800],
            }
            for s in seat_logs
        ],
        spans=[sp.to_dict() for sp in recorder.spans],
        final_diff=final_diff[:6000],
        error_message=err_msg,
    )
