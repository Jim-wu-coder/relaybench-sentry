# RelayBench — 4-Seat Clean-Room Coding Factory with Sentry Agent Tracing

- **Live Interactive Trace Replay Explorer (GitHub Pages)**: [https://jim-wu-coder.github.io/relaybench-sentry/](https://jim-wu-coder.github.io/relaybench-sentry/)
- **3-Minute 1080p Demo Video (YouTube)**: [https://youtu.be/-AKQNE5JkJ0](https://youtu.be/-AKQNE5JkJ0)

RelayBench is an open-source, open-weight **4-seat coding factory** (**Planner → Builder → Verifier → Auditor**) instrumented end-to-end with **Sentry Agent Tracing (`sentry-sdk==3.1.0`)**.

Built for reproducible evaluation of closed-loop agent debugging: every seat invocation emits real Sentry GenAI spans (`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool`, `gen_ai.handoff`) linked across repair rounds via `gen_ai.conversation.id` for Sentry **Conversations**, **AI Agents**, and **AI Spans** analysis.

## Repository Structure

```text
relaybench-sentry/
├── src/relaybench/
│   ├── config.py         # Pricing ledger, generation profiles (v1/v2/v3), BudgetGuard
│   ├── tracing.py        # Sentry 3.1.0 GenAI + Conversations span emitter & secret sanitizer
│   ├── llm_client.py     # OpenAI-compatible client with 429/5xx backoff
│   ├── tools.py          # Sandboxed workspace tools, patch hints, syntax & dedupe guards
│   ├── seats.py          # Seat execution loop + silent length-truncation detection/recovery
│   ├── factory.py        # 4-seat orchestrator + out-of-band pytest grading
│   ├── tasks/            # 12 multi-file Python tasks (8 Dev + 4 Blind Holdout)
│   ├── evaluator.py      # Sequential runner, honest trials.csv logger, web data exporter
│   └── cli.py            # `relaybench` CLI
├── scripts/
│   └── smoke_sentry_delivery.py
├── tests/                # Offline Sentry schema, adversarial tool fuzzing, task integrity
├── reports/trials.csv    # Complete unedited ledger of every evaluation run
├── docs/                 # Static Web Trace Replay Explorer (GitHub Pages ready)
└── submission/           # Challenge article draft & Protocol D verification scripts
```

## Quickstart

1. Install dependencies in an isolated virtualenv:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

2. Configure credentials cleanly via environment variables (see `.env.example`):

```bash
export SENTRY_DSN="https://<public>@<host>/<project_id>"
export LLM_BASE_URL="https://api.prod.adaptionlabs.ai/api/v1"
export ADAPTION_API_KEY="<your-key>"
```

3. Run offline QA checks (`0` LLM cost):

```bash
pytest -q tests
```

4. Run a generation sweep or export telemetry to the interactive explorer:

```bash
relaybench bench --generation v3 --split all --cap-usd 1.50
relaybench export-web
```

## Architecture & Evaluation Splits

- **Clean-room seats**:
  - **Planner** (`list_files`, `read_file`, `search_code`): diagnoses defects and plans multi-file edits.
  - **Builder** (`apply_patch`, `run_tests`, `inspect_diff`, read/search): implements source patches (prohibited from reading `_hidden_tests/` or modifying `tests/`).
  - **Verifier** (`inspect_diff`, `run_tests`, `run_hidden_tests`): validates against held-out adversarial edge cases and triggers Round-2 bounce-back repair on rejection.
  - **Auditor** (`inspect_diff`, `read_file`): performs final diff hygiene inspection.
- **Objective grading**: After every run completes, out-of-band `pytest` grades both `tests/test_smoke.py` and `_hidden_tests/test_adversarial.py` independently.
- **8 Dev tasks + 4 Blind Holdout tasks**: `v2` harness and handoff fixes are derived solely from `v1` `Dev-8` Sentry traces; `Holdout-4` remains untouched for blind generalization testing.

## Sentry UI Telemetry Captures

All 5 captures below are unretouched screenshots from Sentry Cloud (`project: dark-factory-agent`, cropped cleanly to remove browser chrome):

1. **Explore → Agents Overview (`Estimated Cost`, `Agent Runs`, `Tool Calls`)**:
   ![Sentry Explore Agents Overview](docs/screenshots/01-sentry-ai-agents-overview.png)
2. **Dashboards → AI Agents Overview (Models, Token Volume & Traces)**:
   ![Sentry AI Agents Models and Token Volume](docs/screenshots/02-sentry-ai-agents-models.png)
3. **Explore → Agents → Conversations (Tools & Error Counts Ledger)**:
   ![Sentry Agents Conversations and Tools Ledger](docs/screenshots/03-sentry-ai-agents-tools.png)
4. **Silent 2,048-Token Reasoning Truncation (`rb_v1_dev_01_token_bucket_d73973f3`)**:
   ![Sentry AI Spans 2048-Token Silent Reasoning Truncation](docs/screenshots/04-sentry-ai-spans-silent-truncation.png)
5. **Multi-Seat Conversation Timeline (`rb_v2_dev_01_token_bucket_96670105`)**:
   ![Sentry Multi-Seat Conversation Timeline](docs/screenshots/05-sentry-conversations-multiseat.png)

## License

MIT License — see [LICENSE](LICENSE).
