"""Configuration, model pricing, generation profiles, and strict budget guardrails."""

from __future__ import annotations

import csv
import os
import pathlib
import threading
from dataclasses import dataclass, field
from typing import Literal

SCRATCH_ROOT = pathlib.Path(__file__).resolve().parents[3]
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_SENTRY_ENV_PATH = SCRATCH_ROOT / "phase2-sentry" / ".env"
DEFAULT_ADAPTION_KEY_PATH = SCRATCH_ROOT / "phase2-adaption" / "api_key"
DEFAULT_BASE_URL = "https://api.prod.adaptionlabs.ai/api/v1"
DEFAULT_TRIALS_CSV = PROJECT_ROOT / "reports" / "trials.csv"

# Pricing in USD credits per 1M tokens (cached rate applies only to cached input subset).
MODEL_PRICING_PER_M: dict[str, dict[str, float]] = {
    "gemma-4-26b-a4b-it": {"input": 0.077, "cached_input": 0.043, "output": 0.26},
    "gemma-4-31b-it": {"input": 0.09, "cached_input": 0.05, "output": 0.34},
    "glm-5.3-flash": {"input": 0.15, "cached_input": 0.03, "output": 0.50},
    "deepseek-v4.1-flash-1017": {"input": 0.30, "cached_input": 0.006, "output": 1.20},
    "qwen3.8-27b": {"input": 0.039, "cached_input": 0.0039, "output": 1.25},
    "qwen3.5-397b": {"input": 0.55, "cached_input": 0.23, "output": 3.50},
    "glm-5.2": {"input": 1.40, "cached_input": 0.26, "output": 4.40},
}


class BudgetExceededError(RuntimeError):
    """Raised before executing an LLM call that would breach the configured spend cap."""


@dataclass(frozen=True)
class GenerationProfile:
    """Harness, handoff, tool, and model routing settings for a single benchmark generation."""

    name: str
    handoff_mode: Literal["raw_transcript", "structured_brief"]
    read_window_lines: int | None
    dedupe_reads: bool
    dedupe_failed_patches: bool
    patch_diagnostics: Literal["terse", "rich"]
    syntax_guard: bool
    test_output_mode: Literal["verbose", "digest"]
    models: dict[str, str]
    max_steps: dict[str, int]
    max_builder_rounds: int = 2
    max_tokens: int = 2048
    recover_silent_truncation: bool = False
    final_step_nudge: bool = False
    seat_scoped_cache: bool = False
    default_cap_usd: float = 1.50
    provider_name: str = "adaption"


GENERATION_PROFILES: dict[str, GenerationProfile] = {
    "v1": GenerationProfile(
        name="v1",
        handoff_mode="raw_transcript",
        read_window_lines=None,
        dedupe_reads=False,
        dedupe_failed_patches=False,
        patch_diagnostics="terse",
        syntax_guard=False,
        test_output_mode="verbose",
        models={
            "planner": "deepseek-v4.1-flash-1017",
            "builder": "deepseek-v4.1-flash-1017",
            "builder_escalation": "deepseek-v4.1-flash-1017",
            "verifier": "deepseek-v4.1-flash-1017",
            "auditor": "deepseek-v4.1-flash-1017",
        },
        max_steps={"planner": 6, "builder": 12, "verifier": 4, "auditor": 3},
        max_builder_rounds=2,
        max_tokens=2048,
        recover_silent_truncation=False,
        final_step_nudge=False,
        default_cap_usd=2.00,
    ),
    "v2": GenerationProfile(
        name="v2",
        handoff_mode="structured_brief",
        read_window_lines=140,
        dedupe_reads=True,
        dedupe_failed_patches=True,
        patch_diagnostics="rich",
        syntax_guard=True,
        test_output_mode="digest",
        models={
            "planner": "deepseek-v4.1-flash-1017",
            "builder": "deepseek-v4.1-flash-1017",
            "builder_escalation": "deepseek-v4.1-flash-1017",
            "verifier": "deepseek-v4.1-flash-1017",
            "auditor": "deepseek-v4.1-flash-1017",
        },
        max_steps={"planner": 6, "builder": 12, "verifier": 5, "auditor": 3},
        max_builder_rounds=2,
        max_tokens=6144,
        recover_silent_truncation=True,
        final_step_nudge=True,
        default_cap_usd=1.50,
    ),
    "v3": GenerationProfile(
        name="v3",
        handoff_mode="structured_brief",
        read_window_lines=140,
        dedupe_reads=True,
        dedupe_failed_patches=True,
        patch_diagnostics="rich",
        syntax_guard=True,
        test_output_mode="digest",
        models={
            "planner": "gemma-4-26b-a4b-it",
            "builder": "deepseek-v4.1-flash-1017",
            "builder_escalation": "qwen3.5-397b",
            "verifier": "gemma-4-26b-a4b-it",
            "auditor": "gemma-4-26b-a4b-it",
        },
        max_steps={"planner": 6, "builder": 12, "verifier": 5, "auditor": 3},
        max_builder_rounds=2,
        max_tokens=6144,
        recover_silent_truncation=True,
        final_step_nudge=True,
        seat_scoped_cache=True,
        default_cap_usd=1.50,
    ),
}


def load_dotenv_file(env_path: pathlib.Path) -> dict[str, str]:
    """Load key=value pairs from an isolated .env file into os.environ when unset."""
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def resolve_sentry_dsn(dsn: str | None = None, env_path: pathlib.Path | None = None) -> str:
    """Resolve Sentry DSN from explicit arg, environment, or isolated phase2-sentry/.env."""
    if dsn and dsn.strip():
        return dsn.strip()
    load_dotenv_file(env_path or DEFAULT_SENTRY_ENV_PATH)
    return (os.environ.get("SENTRY_DSN") or "").strip()


def resolve_llm_config(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    key_path: pathlib.Path | None = None,
) -> tuple[str, str]:
    """Resolve OpenAI-compatible base URL and API key without persisting secrets into the repo."""
    resolved_url = (base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    resolved_key = (
        api_key
        or os.environ.get("ADAPTION_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if not resolved_key:
        candidate = key_path or DEFAULT_ADAPTION_KEY_PATH
        if candidate.is_file():
            resolved_key = candidate.read_text(encoding="utf-8").strip()
    return resolved_url, resolved_key


def estimate_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    provider_name: str = "adaption",
) -> float:
    """Compute exact USD cost from token counts using Adaption published per-million rates."""
    if provider_name == "ollama" or model_id.startswith("ollama/"):
        return 0.0
    clean_model = model_id.split("/", 1)[-1]
    rates = MODEL_PRICING_PER_M.get(clean_model)
    if not rates:
        rates = {"input": 0.30, "cached_input": 0.006, "output": 1.20}
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    cached = min(in_tok, max(0, int(cached_tokens)))
    uncached = in_tok - cached
    total = (
        (uncached * rates["input"])
        + (cached * rates["cached_input"])
        + (out_tok * rates["output"])
    ) / 1_000_000.0
    return round(total, 8)


def sum_trials_csv_cost(trials_csv: pathlib.Path = DEFAULT_TRIALS_CSV) -> float:
    """Sum cumulative recorded USD spend across prior rows in reports/trials.csv."""
    if not trials_csv.is_file():
        return 0.0
    total = 0.0
    with trials_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                total += float(row.get("cost_usd") or 0.0)
            except (TypeError, ValueError):
                continue
    return total


@dataclass
class BudgetGuard:
    """Thread-safe spend limiter enforcing both per-run and global USD hard caps."""

    run_cap_usd: float
    global_cap_usd: float = 5.00
    prior_global_spend_usd: float = 0.0
    run_spent_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def total_global_usd(self) -> float:
        return round(self.prior_global_spend_usd + self.run_spent_usd, 6)

    def check_can_spend(self, estimated_next_usd: float = 0.005) -> None:
        with self._lock:
            if (self.run_spent_usd + estimated_next_usd) > self.run_cap_usd:
                raise BudgetExceededError(
                    f"Run budget cap reached: spent ${self.run_spent_usd:.4f} / ${self.run_cap_usd:.4f}"
                )
            if (self.prior_global_spend_usd + self.run_spent_usd + estimated_next_usd) > self.global_cap_usd:
                raise BudgetExceededError(
                    f"Global budget cap reached: spent ${self.prior_global_spend_usd + self.run_spent_usd:.4f} "
                    f"/ ${self.global_cap_usd:.4f}"
                )

    def record(self, cost_usd: float) -> float:
        with self._lock:
            self.run_spent_usd += max(0.0, float(cost_usd))
            return self.run_spent_usd
