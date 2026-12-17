"""Benchmark task registry (8 Dev + 4 Blind Holdout multi-file Python tasks)."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TaskSpec:
    """Self-contained multi-file codebase bugfix task with visible and hidden test suites."""

    task_id: str
    split: Literal["dev", "holdout"]
    title: str
    issue_md: str
    files: dict[str, str]
    smoke_test: str
    hidden_test: str


def _load_all_tasks() -> list[TaskSpec]:
    from relaybench.tasks.dev_part1 import TASKS_DEV_PART1
    from relaybench.tasks.dev_part2 import TASKS_DEV_PART2
    from relaybench.tasks.holdout import TASKS_HOLDOUT

    return [*TASKS_DEV_PART1, *TASKS_DEV_PART2, *TASKS_HOLDOUT]


def get_tasks(split: Literal["all", "dev", "holdout"] = "all") -> list[TaskSpec]:
    """Return tasks filtered by evaluation split."""
    tasks = _load_all_tasks()
    if split == "all":
        return tasks
    return [t for t in tasks if t.split == split]


def materialize_task(spec: TaskSpec, dest_dir: pathlib.Path) -> pathlib.Path:
    """Write task files, issue.md, visible tests, and hidden tests into an isolated temp repo."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in spec.files.items():
        p = dest_dir / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    (dest_dir / "issue.md").write_text(spec.issue_md, encoding="utf-8")

    tests_dir = dest_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_smoke.py").write_text(spec.smoke_test, encoding="utf-8")

    hidden_dir = dest_dir / "_hidden_tests"
    hidden_dir.mkdir(parents=True, exist_ok=True)
    (hidden_dir / "test_adversarial.py").write_text(spec.hidden_test, encoding="utf-8")
    return dest_dir
