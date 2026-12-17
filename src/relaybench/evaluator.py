"""Benchmark runner, honest trials ledger (trials.csv), and sanitized web telemetry exporter."""

from __future__ import annotations

import csv
import json
import pathlib
import statistics
import tempfile
from datetime import datetime, timezone
from typing import Any, Literal

import sentry_sdk

from relaybench.config import (
    DEFAULT_BASE_URL,
    DEFAULT_TRIALS_CSV,
    GENERATION_PROFILES,
    PROJECT_ROOT,
    BudgetGuard,
    GenerationProfile,
    resolve_llm_config,
    resolve_sentry_dsn,
    sum_trials_csv_cost,
)
from relaybench.factory import TaskRunResult, run_task_factory
from relaybench.llm_client import OpenAICompatClient
from relaybench.tasks import TaskSpec, get_tasks, materialize_task
from relaybench.tracing import (
    check_sentry_ingest_reachable,
    init_sentry_for_generation,
    sanitize_recursive,
)

TRIALS_HEADER = [
    "timestamp_utc",
    "generation",
    "task_id",
    "split",
    "conversation_id",
    "trace_ids",
    "model_map",
    "visible_passed",
    "hidden_passed",
    "rounds_used",
    "total_chat_calls",
    "total_tool_calls",
    "broken_tool_calls",
    "duplicate_tool_calls",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "total_tokens",
    "latency_s",
    "cost_usd",
    "status",
]


def append_trial_row(res: TaskRunResult, trials_csv: pathlib.Path = DEFAULT_TRIALS_CSV) -> None:
    """Append one completed task run to reports/trials.csv without cherry-picking."""
    trials_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not trials_csv.is_file() or trials_csv.stat().st_size == 0
    row = [
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        res.generation,
        res.task_id,
        res.split,
        res.conversation_id,
        "|".join(res.trace_ids),
        json.dumps(res.model_map, separators=(",", ":")),
        "1" if res.visible_passed else "0",
        "1" if res.hidden_passed else "0",
        str(res.rounds_used),
        str(res.total_chat_calls),
        str(res.total_tool_calls),
        str(res.broken_tool_calls),
        str(res.duplicate_tool_calls),
        str(res.input_tokens),
        str(res.cached_tokens),
        str(res.output_tokens),
        str(res.total_tokens),
        f"{res.latency_s:.3f}",
        f"{res.cost_usd:.8f}",
        res.status,
    ]
    with trials_csv.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(TRIALS_HEADER)
        writer.writerow(row)


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int((pct / 100.0) * (len(ordered) - 1) + 0.999999)))
    return round(ordered[idx], 3)


def summarize_generation(results: list[TaskRunResult], generation: str) -> dict[str, Any]:
    """Compute dev/holdout pass rates, token/cost totals, seat breakdown, and tool error counts."""
    dev = [r for r in results if r.split == "dev"]
    holdout = [r for r in results if r.split == "holdout"]

    def _agg(subset: list[TaskRunResult]) -> dict[str, Any]:
        latencies = [r.latency_s for r in subset]
        n = len(subset)
        vis = sum(1 for r in subset if r.visible_passed)
        hid = sum(1 for r in subset if r.hidden_passed)
        in_tok = sum(r.input_tokens for r in subset)
        cached_tok = sum(r.cached_tokens for r in subset)
        out_tok = sum(r.output_tokens for r in subset)
        tot_tok = sum(r.total_tokens for r in subset)
        return {
            "count": n,
            "visible_passed": vis,
            "hidden_passed": hid,
            "visible_rate": round(vis / n, 4) if n else 0.0,
            "hidden_rate": round(hid / n, 4) if n else 0.0,
            "chat_calls": sum(r.total_chat_calls for r in subset),
            "tool_calls": sum(r.total_tool_calls for r in subset),
            "broken_tool_calls": sum(r.broken_tool_calls for r in subset),
            "duplicate_tool_calls": sum(r.duplicate_tool_calls for r in subset),
            "silent_truncations": sum(r.silent_truncations for r in subset),
            "input_tokens": in_tok,
            "cached_tokens": cached_tok,
            "cache_hit_rate": round(cached_tok / in_tok, 4) if in_tok else 0.0,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "cost_usd": round(sum(r.cost_usd for r in subset), 6),
            "p50_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
            "p95_latency_s": _percentile(latencies, 95.0),
            "avg_latency_s": round(sum(latencies) / n, 3) if n else 0.0,
        }

    tool_errors: dict[str, int] = {}
    tool_error_by_name: dict[str, int] = {}
    handoff_chars: list[int] = []
    seat_totals: dict[str, dict[str, Any]] = {}

    for r in results:
        for s in r.seats:
            st = seat_totals.setdefault(
                s["seat"],
                {
                    "invocations": 0,
                    "chat_calls": 0,
                    "tool_calls": 0,
                    "broken_tool_calls": 0,
                    "duplicate_tool_calls": 0,
                    "silent_truncations": 0,
                    "input_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            st["invocations"] += 1
            st["chat_calls"] += s["chat_calls"]
            st["tool_calls"] += s["tool_calls"]
            st["broken_tool_calls"] += s["broken_tool_calls"]
            st["duplicate_tool_calls"] += s["duplicate_tool_calls"]
            st["silent_truncations"] += s.get("silent_truncations", 0)
            st["input_tokens"] += s["input_tokens"]
            st["cached_tokens"] += s["cached_tokens"]
            st["output_tokens"] += s["output_tokens"]
            st["cost_usd"] = round(st["cost_usd"] + s["cost_usd"], 6)

        for sp in r.spans:
            if sp.get("op") == "gen_ai.execute_tool" and sp.get("status") == "error":
                ek = sp.get("error_kind") or "unknown"
                tool_errors[ek] = tool_errors.get(ek, 0) + 1
                tn = sp.get("tool_name") or "unknown"
                tool_error_by_name[f"{tn}:{ek}"] = tool_error_by_name.get(f"{tn}:{ek}", 0) + 1
            if sp.get("op") == "gen_ai.handoff":
                handoff_chars.append(int(sp.get("handoff_chars") or 0))

    return {
        "generation": generation,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall": _agg(results),
        "dev": _agg(dev),
        "holdout": _agg(holdout),
        "seats": seat_totals,
        "tool_error_kinds": tool_errors,
        "tool_errors_detailed": tool_error_by_name,
        "handoff_avg_chars": round(sum(handoff_chars) / len(handoff_chars), 1) if handoff_chars else 0.0,
        "handoff_total_chars": sum(handoff_chars),
        "tasks": [
            {
                "task_id": r.task_id,
                "split": r.split,
                "conversation_id": r.conversation_id,
                "trace_ids": r.trace_ids,
                "visible_passed": r.visible_passed,
                "hidden_passed": r.hidden_passed,
                "rounds_used": r.rounds_used,
                "verifier_verdict": r.verifier_verdict,
                "auditor_verdict": r.auditor_verdict,
                "total_tokens": r.total_tokens,
                "broken_tool_calls": r.broken_tool_calls,
                "duplicate_tool_calls": r.duplicate_tool_calls,
                "silent_truncations": r.silent_truncations,
                "latency_s": round(r.latency_s, 3),
                "cost_usd": round(r.cost_usd, 6),
                "status": r.status,
            }
            for r in results
        ],
    }


def run_benchmark(
    *,
    generation: str,
    split: Literal["all", "dev", "holdout"] = "all",
    task_ids: list[str] | None = None,
    cap_usd: float | None = None,
    global_cap_usd: float = 5.00,
    runs_dir: pathlib.Path | None = None,
    trials_csv: pathlib.Path = DEFAULT_TRIALS_CSV,
    profile_override: GenerationProfile | None = None,
    skip_sentry_check: bool = False,
) -> dict[str, Any]:
    """Execute one full generation sweep sequentially with hard spend limits."""
    profile = profile_override or GENERATION_PROFILES[generation]
    dsn = resolve_sentry_dsn()
    if not skip_sentry_check:
        reach = check_sentry_ingest_reachable(dsn)
        if not reach.get("reachable"):
            raise RuntimeError(f"Sentry ingest not reachable: {reach}")

    base_url, api_key = resolve_llm_config(base_url=DEFAULT_BASE_URL)
    if not api_key and profile.provider_name != "ollama":
        raise RuntimeError("Missing API key for Adaption/OpenAI-compatible endpoint.")

    prior_global = sum_trials_csv_cost(trials_csv)
    guard = BudgetGuard(
        run_cap_usd=float(cap_usd if cap_usd is not None else profile.default_cap_usd),
        global_cap_usd=float(global_cap_usd),
        prior_global_spend_usd=prior_global,
    )
    init_sentry_for_generation(profile.name, dsn=dsn)
    client = OpenAICompatClient(
        base_url=base_url,
        api_key=api_key,
        provider_name=profile.provider_name,
        budget_guard=guard,
    )

    out_base = runs_dir or (PROJECT_ROOT / "runs")
    gen_dir = out_base / profile.name
    gen_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[TaskSpec] = get_tasks(split)
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]

    results: list[TaskRunResult] = []
    try:
        for spec in tasks:
            with tempfile.TemporaryDirectory(prefix=f"rb_{profile.name}_{spec.task_id}_") as tmp:
                ws = materialize_task(spec, pathlib.Path(tmp))
                res = run_task_factory(
                    task_id=spec.task_id,
                    split=spec.split,
                    workspace_dir=ws,
                    issue_text=spec.issue_md,
                    profile=profile,
                    client=client,
                )
            sentry_sdk.flush(timeout=10.0)
            append_trial_row(res, trials_csv=trials_csv)
            (gen_dir / f"{spec.task_id}.json").write_text(
                json.dumps(sanitize_recursive(res.to_dict()), indent=2),
                encoding="utf-8",
            )
            results.append(res)
            print(
                f"[{profile.name}] {spec.task_id} ({spec.split}) | "
                f"vis={res.visible_passed} hid={res.hidden_passed} | "
                f"tok={res.total_tokens} err_tools={res.broken_tool_calls} dup={res.duplicate_tool_calls} | "
                f"cost=${res.cost_usd:.5f} | {res.latency_s:.1f}s | conv={res.conversation_id}",
                flush=True,
            )
            if res.status == "budget_stopped":
                break
    finally:
        client.close()
        sentry_sdk.flush(timeout=10.0)

    summary = summarize_generation(results, profile.name)
    summary["global_budget_total_usd"] = round(prior_global + guard.run_spent_usd, 6)
    (out_base / f"{profile.name}_summary.json").write_text(
        json.dumps(sanitize_recursive(summary), indent=2),
        encoding="utf-8",
    )
    return summary


def export_web_data(
    *,
    runs_dir: pathlib.Path | None = None,
    trials_csv: pathlib.Path = DEFAULT_TRIALS_CSV,
    out_path: pathlib.Path | None = None,
) -> pathlib.Path:
    """Bundle sanitized per-generation summaries, span traces, and trials.csv into docs/data/benchmark_runs.json."""
    rdir = runs_dir or (PROJECT_ROOT / "runs")
    dest = out_path or (PROJECT_ROOT / "docs" / "data" / "benchmark_runs.json")
    dest.parent.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, Any] = {}
    runs: dict[str, dict[str, Any]] = {}
    for gen in ("v1", "v2", "v3"):
        sfile = rdir / f"{gen}_summary.json"
        if sfile.is_file():
            summaries[gen] = json.loads(sfile.read_text(encoding="utf-8"))
        gdir = rdir / gen
        if gdir.is_dir():
            runs[gen] = {}
            for jf in sorted(gdir.glob("*.json")):
                runs[gen][jf.stem] = json.loads(jf.read_text(encoding="utf-8"))

    trials: list[dict[str, str]] = []
    if trials_csv.is_file():
        with trials_csv.open("r", encoding="utf-8", newline="") as fh:
            trials = list(csv.DictReader(fh))

    task_catalog = [
        {"task_id": t.task_id, "split": t.split, "title": t.title}
        for t in get_tasks("all")
    ]
    payload = sanitize_recursive(
        {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "task_catalog": task_catalog,
            "summaries": summaries,
            "runs": runs,
            "trials": trials,
        },
        max_chars=16000,
    )
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest
