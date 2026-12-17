---
title: "My 4-Seat Coding Agent Burned 2,048 Reasoning Tokens and Returned Empty HTTP 200s. Sentry Caught That — and Our Fix's Side Effect."
published: true
cover_image: https://raw.githubusercontent.com/Jim-wu-coder/relaybench-sentry/main/docs/screenshots/01-sentry-ai-agents-overview.png
description: "How Sentry Agent Tracing across 39 multi-seat runs (12 multi-file tasks, 8 Dev + 4 Blind Holdout) uncovered silent CoT length black holes, raised hidden pass rate from 8.3% to 75.0%, and exposed cross-seat cache amnesia."
tags: devchallenge, sentrychallenge, ai, opensource
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).*

## What I Built

**RelayBench** is an open-source, clean-room **4-seat open-weight coding factory** instrumented end-to-end with **Sentry Agent Tracing (`sentry-sdk 3.1.0`)**.

Instead of trusting a single LLM prompt to grade its own code, RelayBench splits every software bugfix task across four isolated agent seats stitched under one shared `gen_ai.conversation.id`:

1. **Planner**: Inspects the repo read-only (`list_files`, `read_file`, `search_code`) and emits a diagnosis and repair plan.
2. **Builder**: Edits only source modules (`apply_patch`, `run_tests`, `inspect_diff`) and is strictly sandboxed from seeing held-out tests (`_hidden_tests/`).
3. **Verifier**: Independently runs both visible smoke tests and held-out adversarial edge cases (`run_hidden_tests`), issuing `VERDICT: PASS` or `VERDICT: REJECT` to bounce failed patches back to Builder Round 2.
4. **Auditor**: Inspects the final unified diff and emits `AUDIT: APPROVE` or `AUDIT: FLAG`.

To make the evaluation honest, we built **12 multi-file Python engineering tasks** split into **Dev-8** (used to inspect `v1` traces and tune `v2`) and **Blind Holdout-4** (untouched during harness tuning), plus out-of-band `pytest` grading after every run. Across `v1`, `v2`, `v3-pilot`, and `v3`, all **39 runs** (`997` `gen_ai.chat` spans and `1,387` `execute_tool` spans across completed `v1`/`v2`/`v3` sweeps alone) are logged in `reports/trials.csv` with **$1.41734** total open-weight inference spend across trials.

## Demo

- **Interactive Web Trace Replay Explorer (GitHub Pages)**: [RelayBench Trace Replay Explorer](https://jim-wu-coder.github.io/relaybench-sentry/) — scrub step-by-step through any of the 36 `v1`/`v2`/`v3` multi-seat conversations, inspect the cumulative token-burn & reasoning CoT curve, click into any `gen_ai.chat` / `gen_ai.execute_tool` span, and inspect the complete `trials.csv` ledger.
- **3-Minute 1080p Demo Video**: [Watch the 3-Minute 1080p Demo on YouTube](https://youtu.be/-AKQNE5JkJ0) *(Walkthrough of RelayBench multi-seat architecture, live Sentry UI captures catching the `2048`-token silent truncation bug, and interactive `v1 -> v2 -> v3` trace replay.)*

{% embed https://www.youtube.com/watch?v=-AKQNE5JkJ0 %}

## Code

- **Public MIT-licensed Repository**: [https://github.com/Jim-wu-coder/relaybench-sentry](https://github.com/Jim-wu-coder/relaybench-sentry)
- Core Sentry instrumentation lives in [`src/relaybench/tracing.py`](https://github.com/Jim-wu-coder/relaybench-sentry/blob/main/src/relaybench/tracing.py), seat loop & silent-truncation recovery in [`src/relaybench/seats.py`](https://github.com/Jim-wu-coder/relaybench-sentry/blob/main/src/relaybench/seats.py), and sandboxed workspace tools in [`src/relaybench/tools.py`](https://github.com/Jim-wu-coder/relaybench-sentry/blob/main/src/relaybench/tools.py).

## How I Traced My Agent with Sentry

I instrumented `sentry-sdk==3.1.0` directly on the OpenAI Agents GenAI span schema (`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool`, `gen_ai.handoff`) so telemetry populates Sentry's **Dashboards → AI Agents (Overview, Models, Tools)**, **AI Spans**, and **Conversations** views out of the box:

```text
Conversation: rb_v2_dev_01_token_bucket_96670105  (shared gen_ai.conversation.id)
├── Turn 1 (trace 442e001958fc4471b3da5d7f42787796): invoke_agent planner
│   ├── gen_ai.chat            deepseek-v4.1-flash-1017 (tokens + cache_read + reasoning)
│   ├── gen_ai.execute_tool    list_files / read_file
│   └── gen_ai.handoff         planner -> builder (payload_chars, payload_tokens_est)
├── Turn 2 (trace 9f714b963b0b486aa7631b207127d9ba): invoke_agent builder (R1)
├── Turn 3 (trace 054a6e0c857b4858b7771b2c2be731b7): invoke_agent verifier (R1 -> REJECT)
├── Turn 4 (trace b947fe4f9dee4b79b79c2a69940e6057): invoke_agent builder (R2)
├── Turn 5 (trace b651e24b29e04d82adfd88829a0ed601): invoke_agent verifier (R2 -> PASS)
└── Turn 6 (trace 97bb1c3e9ca94db0af38384ef7969de1): invoke_agent auditor  (APPROVE)
```

Three instrumentation details mattered enormously in practice:
1. **Fresh `PropagationContext` per seat invocation**: Each seat turn enters a new `sentry_sdk.isolation_scope()`, initializes a clean `PropagationContext()` so each seat turn gets its own standalone `trace_id`, and calls `sentry_sdk.ai.set_conversation_id(conv_id)` + `gen_ai.conversation.id` span attribute so Sentry **Conversations** stitches all 4–6 turns cleanly.
2. **Sibling span timing**: Every `gen_ai.chat` span closes strictly *before* `gen_ai.execute_tool` begins, preventing local `pytest` subprocess duration from inflating reported model latency.
3. **Explicit failure semantics + recursive secret redaction**: Tool errors (`forbidden_hidden_path`, `invalid_arguments`, `patch_not_found`, `path_not_found`) and silent reasoning cutoffs mark `SpanStatus.ERROR` with `relaybench.tool_error_kind`, while `before_send` and `before_send_span` scrub credentials before spans ever leave the host.

## What the Traces Showed

### 1. Performance Across Three Generations (`Dev-8` + `Blind Holdout-4`)

Every generation was evaluated sequentially across all 12 tasks (`8 Dev` + `4 Blind Holdout`), with zero cherry-picking:

| Generation | Model Routing | Dev-8 Hidden | Holdout-4 Hidden | Overall Visible | Overall Hidden | Total Tokens | Cache Hit | Avg Handoff | Broken Tools | Cost (USD) | p50 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`relaybench@v1`** | Uniform `deepseek-v4.1-flash-1017` | 0/8 (0.0%) | 1/4 (25.0%) | 2/12 (16.7%) | **1/12 (8.3%)** | 973,278 | 55.6% | 10,496 ch | 5 | $0.25663 | 66.0s |
| **`relaybench@v2`** | Same model + trace-driven harness | **6/8 (75.0%)** | **3/4 (75.0%)** | 10/12 (83.3%) | **9/12 (75.0%)** | 1,811,675 | **71.9%** | 1,867 ch | 10 | $0.46607 | 118.2s |
| **`relaybench@v3`** | `gemma-4-26b-a4b-it` + `deepseek` R1 + `qwen3.5-397b` R2 | 5/8 (62.5%) | **3/4 (75.0%)** | **12/12 (100.0%)** | 8/12 (66.7%) | 1,545,163 | 55.6% | **1,166 ch** | **4** | $0.55347 | 157.9s |

*(Total spend across `v1` + `v2` + `v3` = **$1.27617**; adding the 3 aborted `v3-pilot` runs (`$0.14117`) equals **$1.41734** logged in `trials.csv`.)*

### 2. What Went Wrong — Two Pathologies Exposed Only by Sentry Traces

#### Pathology A (`v1`): The 2,048-Token Reasoning Black Hole (`HTTP 200`, `Issues 0`)
In `v1`, `deepseek-v4.1-flash-1017` achieved only **1/12** hidden pass rate and **0/8** on `Dev-8`. Application logs showed zero HTTP errors. Inspecting `gen_ai.chat` spans inside Sentry (`rb_v1_dev_01_token_bucket_d73973f3`, trace `03b4be7cfb1e460190d5f2a28cdc0d4e`) exposed what actually happened:
- Across all 12 `v1` runs, **33 `gen_ai.chat` spans** (`23` in `Dev-8` alone, burning **`151,184` tokens** inside dead `Dev-8` spans) hit `gen_ai.usage.output_tokens == 2048`, `gen_ai.usage.reasoning_output_tokens == 2048`, and `gen_ai.response.finish_reasons == ["length"]`.
- Every single output token was consumed by internal reasoning before emitting a single character of visible text or a single tool call. Because `tool_calls == []`, the naive harness exited cleanly as `"finished"` with `"(empty response)"`! In `dev_01`, Builder Round 1 wrote **zero edits** because its very first `gen_ai.chat` call burned `2,048` reasoning tokens in `13.3s` and returned empty!
- Meanwhile, `gen_ai.handoff` spans averaged **`10,495.6` chars** (`608,747` chars total in `v1`), drowning downstream seats in raw tool transcripts.
- `gen_ai.execute_tool` spans also caught **5 real broken calls** in `v1`, including `apply_patch:invalid_arguments` (2) and Builder attempting unauthorized peeks inside `_hidden_tests/` (`list_files:forbidden_hidden_path` and `read_file:forbidden_hidden_path`, e.g. `rb_v1_dev_08_lease_lock_1efcc2f1`, trace `ebeb9f1a3845422980326d8f7caa73f4`).

#### Pathology B (`v3-pilot` & `v2`): Our Own Optimization Caused Cross-Seat Cache Amnesia
While optimizing `v2`, I added an in-sandbox read deduplication guard (`read_cache`) to stop models from burning context re-reading unchanged files (`189` duplicate reads caught in `v2`, lifting prompt cache hit rate to **71.9%**). Yet when we launched `v3-pilot` with a different Round-2 escalation model (`qwen3.5-397b`), Sentry's `gen_ai.execute_tool` waterfall for `rb_v3_dev_02_ledger_reconcile_85bf59a7` (trace `ec9e234562d04ecfb3710d4050bc987a`) immediately caught a subtle bug in our optimization:
- `read_cache` was scoped per *task workspace* instead of per *seat conversation turn*.
- Because `Planner` and `Builder R1` had already read `reconcile.py` and `tests/test_smoke.py`, `qwen3.5-397b` started Round 2 in a fresh context window, tried calling `read_file` for the very first time in its session, and got blocked **7 times in a row** (`duplicate_blocked=True`) with `"Cached note: unchanged since your earlier read; reuse the excerpt already in context"`. It died blind at `max_steps=12`!

### 3. How I Fixed It (`v1 -> v2 -> v3`) & Honest Trade-Offs

1. **`v1 -> v2` (Pure Harness Fix, Same Model)**:
   - Raised `max_tokens` from `2048` to `6144` and instrumented explicit `silent_length_truncation` error tagging + in-loop recovery nudges (which rescued **7** length cuts in `v2` — e.g., `rb_v2_dev_01_token_bucket_96670105`, trace `b947fe4f9dee4b79b79c2a69940e6057`).
   - Replaced `10,496`-char raw transcripts with **1,867-char structured handoff briefs** (`-82.2%`), added nearest-line `apply_patch` context hints + Python `ast.parse` pre-flight syntax checks, and replaced verbose `pytest` tracebacks with concise failure digests.
   - **Verified Impact (zero model change)**: Hidden pass rate surged from **`1/12` (`8.3%`) to `9/12` (`75.0%`, `+66.7 pp`)**, jumping from **`0/8` to `6/8`** on `Dev-8` and **`1/4` to `3/4`** on `Blind Holdout-4`.
2. **`v2 -> v3` (Per-Seat Cache Fix + Heterogeneous Multi-Model Routing)**:
   - Scoped `reset_turn_cache()` to each `run_seat()` invocation (`seat_scoped_cache=True`) and bypassed dedupe on explicit `start_line`/`end_line` slice requests — reducing cross-seat cache traps from `189` to **`0`**.
   - Routed `Planner`, `Verifier`, and `Auditor` to fast/low-cost **`gemma-4-26b-a4b-it`** while keeping `deepseek-v4.1-flash-1017` for Builder R1 and escalating Round-2 rejects to **`qwen3.5-397b`**.
   - **Verified Impact & Honest Trade-off**: Non-Builder spend dropped dramatically in Sentry `Models` (`Planner` `$0.05593 -> $0.00688` [`-87.7%`], `Verifier` `$0.08688 -> $0.01103` [`-87.3%`, with broken Verifier tool calls dropping `9 -> 0`], `Auditor` `$0.03645 -> $0.00431` [`-88.2%`]). Visible smoke pass hit **`12/12` (`100.0%`)**, and `v3` cracked `dev_06_semver_resolver` (`$0.01366`) and `holdout_02_inventory_hold` (`$0.01845`, `rb_v3_holdout_02_inventory_hold_2abdc5ac`) that `v2` had failed. However, `gemma-4-26b-a4b-it` dropped one `Dev` hidden pass (`8/12` overall vs `9/12` in `v2`) when Verifier R1 omitted structured failure lines on `dev_01`/`dev_02`, triggering expensive uncached `qwen3.5-397b` escalations (`Builder` consumed `$0.53125` — `96.0%` of `v3`'s bill!).

### What These Experiments Don't Prove

- All 12 benchmarks are scoped Python stdlib multi-file repositories (3 modules + visible/hidden suites), not multi-million-line monorepos.
- Each generation ran once sequentially (`N=1` per task under strict budget transparency); stochastic latency varies under API rate limits.

## Traces and Screenshots

> *All 5 screenshots below are unretouched Sentry Cloud captures from live RelayBench runs (`org: na-fbp`, `project: dark-factory-agent`):*

1. **Sentry `Explore → Agents` Overview (`Estimated Cost`, `Agent Runs`, `Tool Calls`)**:
   - Compares cost across `qwen3.5-397b` (`$0.469`), `deepseek-v4.1-flash-1017` (`$0.301`), and `gemma-4-26b-a4b-it` (`$0.0322`), alongside `220` agent runs (`builder 70`, `verifier 69`, `planner 41`) and `1,549` tool calls.
   ![Sentry Explore Agents Overview](https://raw.githubusercontent.com/Jim-wu-coder/relaybench-sentry/main/docs/screenshots/01-sentry-ai-agents-overview.png)
2. **Sentry `Dashboards → AI Agents Overview` — Model Call Split & Token Volume**:
   - Shows `LLM Calls by Model` (`deepseek-v4.1-flash-1017: 774`, `gemma-4-26b-a4b-it: 247`, `qwen3.5-397b: 123`), token distribution (`3,891,017` / `560,929` / `388,591`), top tool calls (`read_file: 823`, `inspect_diff: 166`, `list_files: 148`), and recent traces.
   ![Sentry AI Agents Models and Token Volume](https://raw.githubusercontent.com/Jim-wu-coder/relaybench-sentry/main/docs/screenshots/02-sentry-ai-agents-models.png)
3. **Sentry `Explore → Agents → Conversations` — Per-Run Tools & Errors Ledger**:
   - Tracks invoked `Tools` pills (`apply_patch`, `inspect_diff`, `list_files`, `read_file`, `run_tests`), error flame counters, message counts, timespans, and cost across Blind Holdout conversations (`rb_v3_holdout_04_schema_migrator_406470e2`–`rb_v3_holdout_01_cron_matcher_756a70d2`).
   ![Sentry Agents Conversations and Tools Ledger](https://raw.githubusercontent.com/Jim-wu-coder/relaybench-sentry/main/docs/screenshots/03-sentry-ai-agents-tools.png)
4. **Silent `2,048`-Token Reasoning Truncation (`rb_v1_dev_01_token_bucket_d73973f3`)**:
   - Inspecting the `13.31s` `builder` span in `v1` trace `03b4be7cfb1e460190d5f2a28cdc0d4e` (`Errors 0`) reveals `usage.input_tokens: 3708`, **`usage.output_tokens: 2048`**, and **`usage.reasoning.output_tokens: 2048`** — 100% consumed by reasoning tokens with zero edits (`apply_patch` never called). Contrast with `v2` trace `b947fe4f9dee4b79b79c2a69940e6057`, which recovered from length truncation and fixed all hidden checks.
   ![Sentry AI Spans 2048-Token Silent Reasoning Truncation](https://raw.githubusercontent.com/Jim-wu-coder/relaybench-sentry/main/docs/screenshots/04-sentry-ai-spans-silent-truncation.png)
5. **Sentry `Explore → Agents → Conversations` Timeline — Multi-Seat Handoff & Bounce-Back Repair**:
   - Full timeline for `rb_v2_dev_01_token_bucket_96670105` (`39` LLM calls, `246K` tokens, `$0.0252`, `5+` traces, `4` tool error spans highlighted cleanly in red) stitching all 6 turns across `Planner → Builder R1 → Verifier R1 → Builder R2 → Verifier R2 → Auditor`.
   ![Sentry Multi-Seat Conversation Timeline](https://raw.githubusercontent.com/Jim-wu-coder/relaybench-sentry/main/docs/screenshots/05-sentry-conversations-multiseat.png)

## Bonus

- **Used `Conversations` end-to-end**: Every task run shares a deterministic `gen_ai.conversation.id` across 4–6 independent `gen_ai.invoke_agent` traces (`Planner → Builder → Verifier → Builder R2 → Verifier R2 → Auditor`), turning disconnected model calls into an auditable engineering conversation (`rb_v2_dev_01_token_bucket_96670105`, `rb_v3_dev_03_dag_scheduler_104e8458`).
- **Caught real broken tool calls**: `gen_ai.execute_tool` spans marked `SpanStatus.ERROR` exposed malformed `apply_patch` payloads, missing test targets, and sandbox boundary probes where Builder attempted to list or read `_hidden_tests/` (`rb_v1_dev_08_lease_lock_1efcc2f1`, trace `ebeb9f1a3845422980326d8f7caa73f4`).
- **Eliminated wasted tokens — and caught an optimization side effect**: Shrinking cross-seat handoffs by **`-88.9%`** (`10,496` → `1,166` chars) and catching **`33`** silent reasoning black holes in `v1` rescued accuracy (`8.3% → 75.0%`), while Sentry's tool waterfall simultaneously caught when `read_cache` leaked across seat boundaries in `v3-pilot` (`rb_v3_dev_02_ledger_reconcile_85bf59a7`) and drove **`189`** duplicate reads down to **`0`**.
