"""Protocol D QA gate verifying article accuracy, template compliance, and zero secret/PII leaks."""

from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

PROJ = pathlib.Path(__file__).resolve().parents[1]
DRAFT = PROJ / "submission" / "dev-post-draft.md"
WEB_JSON = PROJ / "docs" / "data" / "benchmark_runs.json"
TRIALS_CSV = PROJ / "reports" / "trials.csv"

REQUIRED_HEADINGS = [
    "## What I Built",
    "## Demo",
    "## Code",
    "## How I Traced My Agent with Sentry",
    "## What the Traces Showed",
    "## Traces and Screenshots",
    "## Bonus",
]

SECRET_PATTERNS = [
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{8,}")),
    ("sk_key", re.compile(r"sk-[A-Za-z0-9]{12,}")),
    ("sentry_dsn_host", re.compile(r"ingest\.de\.sentry\.io|@o45[0-9]+")),
    ("local_home_path", re.compile(r"/Users/jim")),
    ("banned_topic", re.compile(r"\b(apart|leash)\b", re.IGNORECASE)),
]

SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".git", "node_modules"}


def main() -> int:
    errors: list[str] = []
    text = DRAFT.read_text(encoding="utf-8")

    # 1. Check required DEV challenge template tags and headings.
    if "#sentrychallenge" not in text and "sentrychallenge" not in text:
        errors.append("Missing sentrychallenge tag")
    if "https://dev.to/challenges/sentry-2026-12-02" not in text:
        errors.append("Missing official challenge attribution link")
    for h in REQUIRED_HEADINGS:
        if h not in text:
            errors.append(f"Missing required template heading: {h}")

    # 2. Cross-verify metrics and Sentry IDs against ground-truth JSON & trials.csv.
    data = json.loads(WEB_JSON.read_text(encoding="utf-8"))
    with TRIALS_CSV.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))

    all_conv_ids = {r["conversation_id"] for r in csv_rows}
    all_trace_ids: set[str] = set()
    for r in csv_rows:
        for tid in (r.get("trace_ids") or "").split("|"):
            if tid:
                all_trace_ids.add(tid)

    # Include v3-pilot trace_ids if referenced from runs/v3-pilot/
    pilot_dir = PROJ / "runs" / "v3-pilot"
    if pilot_dir.is_dir():
        for jf in pilot_dir.glob("*.json"):
            pd = json.loads(jf.read_text(encoding="utf-8"))
            all_conv_ids.add(pd["conversation_id"])
            all_trace_ids.update(pd.get("trace_ids", []))

    cited_convs = set(re.findall(r"\brb_v[123][a-z0-9_]+\b", text))
    for cid in sorted(cited_convs):
        if cid not in all_conv_ids:
            errors.append(f"Cited conversation_id not found in verified trials: {cid}")

    cited_traces = set(re.findall(r"\b[0-9a-f]{32}\b", text))
    for tid in sorted(cited_traces):
        if tid not in all_trace_ids:
            errors.append(f"Cited trace_id not found in verified trials: {tid}")

    # Exact numerical checks against benchmark_runs.json summaries.
    v1_all = data["summaries"]["v1"]["overall"]
    v2_all = data["summaries"]["v2"]["overall"]
    v3_all = data["summaries"]["v3"]["overall"]

    expected_literals = [
        f"{v1_all['hidden_passed']}/12",
        f"{v2_all['hidden_passed']}/12",
        f"{v3_all['hidden_passed']}/12",
        f"{v3_all['visible_passed']}/12",
        f"{v1_all['total_tokens']:,}",
        f"{v2_all['total_tokens']:,}",
        f"{v3_all['total_tokens']:,}",
        f"${v1_all['cost_usd']:.5f}",
        f"${v2_all['cost_usd']:.5f}",
        f"${v3_all['cost_usd']:.5f}",
        str(len(csv_rows)),
    ]
    for lit in expected_literals:
        if lit not in text:
            errors.append(f"Expected verified literal missing from draft: {lit}")

    # 3. Scan repository cleanly for secret/PII/banned-topic leaks.
    leaks: list[str] = []
    for path in sorted(PROJ.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path == pathlib.Path(__file__).resolve():
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(PROJ).as_posix()
        for label, pat in SECRET_PATTERNS:
            m = pat.search(content)
            if m:
                leaks.append(f"{rel}: matched {label} ({m.group(0)[:32]})")

    if leaks:
        errors.extend(leaks)

    print(
        json.dumps(
            {
                "qa_ok": len(errors) == 0,
                "cited_conversations_checked": len(cited_convs),
                "cited_traces_checked": len(cited_traces),
                "literals_checked": len(expected_literals),
                "leaks_found": len(leaks),
                "errors": errors,
            },
            indent=2,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
