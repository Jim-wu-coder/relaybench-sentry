"""Protocol D adversarial & fuzzing tests for sandboxed workspace tools."""

from __future__ import annotations

import pathlib

from relaybench.config import GENERATION_PROFILES
from relaybench.tasks import get_tasks, materialize_task
from relaybench.tools import WorkspaceSandbox


def test_tool_fuzzing_zero_crashes_and_strict_boundaries(tmp_path: pathlib.Path):
    spec = get_tasks("dev")[0]
    ws = materialize_task(spec, tmp_path / "repo")
    sandbox = WorkspaceSandbox(ws, GENERATION_PROFILES["v2"])

    malformed_cases = [
        ("planner", "read_file", None),
        ("planner", "read_file", "not-a-dict"),
        ("planner", "read_file", {"path": "../../etc/passwd"}),
        ("planner", "read_file", {"path": "/etc/passwd"}),
        ("planner", "read_file", {"path": "_hidden_tests/test_adversarial.py"}),
        ("builder", "read_file", {"path": "_hidden_tests/test_adversarial.py"}),
        ("builder", "list_files", {"subdir": "_hidden_tests"}),
        ("builder", "run_tests", {"target": "_hidden_tests/test_adversarial.py"}),
        ("builder", "run_hidden_tests", {}),
        ("auditor", "apply_patch", {"path": "rate_limiter/limiter.py", "old_text": "x", "new_text": "y"}),
        ("builder", "apply_patch", {"path": "tests/test_smoke.py", "old_text": "def", "new_text": "broken"}),
        ("builder", "read_file", {"path": "rate_limiter/limiter.py\x00.py"}),
        ("builder", "read_file", {"path": "rate_limiter/limiter.py", "start_line": 9999}),
        ("builder", "read_file", {"path": "rate_limiter/limiter.py", "start_line": True}),
        ("builder", "search_code", {"query": "[unclosed_regex("}),
        ("builder", "search_code", {"query": ""}),
        ("builder", "apply_patch", {"path": "rate_limiter/limiter.py", "old_text": "nonexistent_block", "new_text": "z"}),
        ("builder", "nonexistent_tool", {}),
    ]

    for seat, tool, args in malformed_cases:
        out = sandbox.invoke(seat, tool, args)
        assert isinstance(out.ok, bool)
        assert isinstance(out.result_text, str)
        if not (seat == "builder" and tool == "search_code" and args == {"query": "[unclosed_regex("}):
            assert out.ok is False
            assert out.error_kind != ""

    # Duplicate failed patch must be blocked in v2!
    dup = sandbox.invoke("builder", "apply_patch", {"path": "rate_limiter/limiter.py", "old_text": "nonexistent_block", "new_text": "z"})
    assert dup.ok is False
    assert dup.duplicate_blocked is True
    assert dup.error_kind == "duplicate_failed_patch"

    # Syntax guard in v2 rejects invalid Python syntax without corrupting disk!
    syn = sandbox.invoke("builder", "apply_patch", {"path": "rate_limiter/limiter.py", "old_text": "if cost <= 0:", "new_text": "if cost <= 0 BROKEN:::"})
    assert syn.ok is False
    assert syn.error_kind == "syntax_error"
    assert "BROKEN:::" not in (ws / "rate_limiter/limiter.py").read_text(encoding="utf-8")

    # Duplicate read_file in v2 returns cache pointer & estimates saved tokens!
    r1 = sandbox.invoke("builder", "read_file", {"path": "rate_limiter/limiter.py"})
    assert r1.ok is True and not r1.duplicate_blocked
    r2 = sandbox.invoke("builder", "read_file", {"path": "rate_limiter/limiter.py"})
    assert r2.ok is True and r2.duplicate_blocked and r2.tokens_saved_est > 0

    # Explicit line-range slice bypasses dedupe cleanly so a seat can never stay trapped blind.
    r_slice = sandbox.invoke("builder", "read_file", {"path": "rate_limiter/limiter.py", "start_line": 1, "end_line": 25})
    assert r_slice.ok is True and not r_slice.duplicate_blocked and "=== rate_limiter/limiter.py" in r_slice.result_text

    # Calling reset_turn_cache() prevents cross-seat cache leakage between isolated seat contexts.
    sandbox.reset_turn_cache()
    r3 = sandbox.invoke("builder", "read_file", {"path": "rate_limiter/limiter.py"})
    assert r3.ok is True and not r3.duplicate_blocked and "=== rate_limiter/limiter.py" in r3.result_text
