"""CLI entry point for RelayBench evaluations and Web Explorer export."""

from __future__ import annotations

import argparse
import json
import sys

from relaybench.config import GENERATION_PROFILES
from relaybench.evaluator import export_web_data, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="relaybench", description="RelayBench Sentry Agent Tracing harness")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("bench", help="Run benchmark evaluation for a harness generation")
    bench.add_argument("--generation", choices=sorted(GENERATION_PROFILES.keys()), required=True)
    bench.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    bench.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task_ids")
    bench.add_argument("--cap-usd", type=float, default=None, help="Per-sweep USD spend ceiling")
    bench.add_argument("--global-cap-usd", type=float, default=5.00, help="Global USD spend ceiling")
    bench.add_argument("--skip-sentry-check", action="store_true")

    sub.add_parser("export-web", help="Export sanitized runs + trials.csv into docs/data/benchmark_runs.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "bench":
        summary = run_benchmark(
            generation=args.generation,
            split=args.split,
            task_ids=args.tasks,
            cap_usd=args.cap_usd,
            global_cap_usd=args.global_cap_usd,
            skip_sentry_check=args.skip_sentry_check,
        )
        print(json.dumps({"generation": args.generation, "overall": summary["overall"], "dev": summary["dev"], "holdout": summary["holdout"], "global_budget_total_usd": summary.get("global_budget_total_usd")}, indent=2))
        return 0
    if args.command == "export-web":
        dest = export_web_data()
        print(f"Exported sanitized web explorer dataset to {dest}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
