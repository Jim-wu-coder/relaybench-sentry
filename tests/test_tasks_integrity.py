"""Verify all 12 tasks materialize cleanly and initial buggy repos fail both visible & hidden tests."""

from __future__ import annotations

import pathlib

from relaybench.factory import run_pytest_ground_truth
from relaybench.tasks import get_tasks, materialize_task


def test_all_12_buggy_tasks_fail_baseline_suites(tmp_path: pathlib.Path):
    tasks = get_tasks("all")
    assert len(tasks) == 12
    assert sum(1 for t in tasks if t.split == "dev") == 8
    assert sum(1 for t in tasks if t.split == "holdout") == 4

    for spec in tasks:
        ws = materialize_task(spec, tmp_path / spec.task_id)
        vis_ok, vis_sum = run_pytest_ground_truth(ws, "tests/test_smoke.py")
        hid_ok, hid_sum = run_pytest_ground_truth(ws, "_hidden_tests/test_adversarial.py")
        assert vis_ok is False, f"{spec.task_id} visible smoke test unexpectedly passed on buggy baseline: {vis_sum}"
        assert hid_ok is False, f"{spec.task_id} hidden adversarial suite unexpectedly passed on buggy baseline: {hid_sum}"
