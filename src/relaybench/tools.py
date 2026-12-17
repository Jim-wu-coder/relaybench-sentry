"""Sandboxed workspace tools with generation-aware diagnostics and safety guards."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import json
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

from relaybench.config import GenerationProfile
from relaybench.tracing import sanitize_text

SEAT_ALLOWED_TOOLS: dict[str, tuple[str, ...]] = {
    "planner": ("list_files", "read_file", "search_code"),
    "builder": ("list_files", "read_file", "search_code", "apply_patch", "run_tests", "inspect_diff"),
    "verifier": ("inspect_diff", "run_tests", "run_hidden_tests"),
    "auditor": ("inspect_diff", "read_file"),
}

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "list_files": {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the repository workspace (excluding hidden holdout tests).",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "Relative subdirectory path (default '.').",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository file, optionally specifying 1-based start_line and end_line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to read."},
                    "start_line": {"type": "integer", "description": "Optional 1-based inclusive start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line."},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    "search_code": {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search source files for a literal or regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Pattern to search for."},
                    "glob": {"type": "string", "description": "Optional filename glob filter (default '*.py')."},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    "apply_patch": {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Replace an exact unique substring in an editable source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to edit."},
                    "old_text": {"type": "string", "description": "Exact existing text block to replace (must match once)."},
                    "new_text": {"type": "string", "description": "Replacement text block."},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    "run_tests": {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on the visible test suite (default 'tests/test_smoke.py').",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Relative visible test path (default 'tests/test_smoke.py')."}
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    "run_hidden_tests": {
        "type": "function",
        "function": {
            "name": "run_hidden_tests",
            "description": "Verifier-only: execute the held-out adversarial edge-case suite.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    "inspect_diff": {
        "type": "function",
        "function": {
            "name": "inspect_diff",
            "description": "Inspect unified git-style diff of all workspace edits relative to initial baseline.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
}


@dataclass
class ToolOutcome:
    """Structured tool return value used to feed both the LLM and Sentry spans."""

    ok: bool
    result_text: str
    error_kind: str = ""
    duplicate_blocked: bool = False
    tokens_saved_est: int = 0


def _digest_pytest_output(raw: str, returncode: int, max_chars: int = 1600) -> str:
    """Extract concise failure summaries and assertions from verbose pytest output."""
    lines = raw.splitlines()
    picked: list[str] = []
    in_short = False
    for line in lines:
        if line.startswith("FAILED ") or line.startswith("ERROR "):
            picked.append(line)
        elif line.startswith("=") and ("short test summary" in line.lower() or "passed" in line.lower() or "failed" in line.lower()):
            in_short = True
            picked.append(line)
        elif in_short:
            picked.append(line)
        elif line.startswith("E   ") or "AssertionError" in line or "SyntaxError" in line:
            picked.append(line)
    if not picked:
        picked = lines[-25:]
    header = f"pytest exit_code={returncode}"
    digest = header + "\n" + "\n".join(picked[:35])
    if len(digest) > max_chars:
        digest = digest[: max_chars - 24] + "\n...[digest truncated]"
    return digest


class WorkspaceSandbox:
    """Path-jailed multi-file workspace tools for a single RelayBench task run."""

    def __init__(self, workspace_root: pathlib.Path, profile: GenerationProfile) -> None:
        self.root = workspace_root.resolve()
        self.profile = profile
        self.initial_files: dict[str, str] = {}
        self.read_cache: dict[tuple[str, str], tuple[str, int]] = {}
        self.failed_patch_signatures: set[str] = set()
        self.last_visible_passed: bool | None = None
        self.last_hidden_passed: bool | None = None
        self._snapshot_initial_files()

    def reset_turn_cache(self) -> None:
        """Clear per-turn read and failed-patch caches at the start of each isolated seat turn."""
        self.read_cache.clear()
        self.failed_patch_signatures.clear()

    def _snapshot_initial_files(self) -> None:
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if self._is_ignored_rel(rel) or rel.startswith("_hidden_tests/"):
                continue
            try:
                self.initial_files[rel] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

    @staticmethod
    def _is_ignored_rel(rel: str) -> bool:
        parts = pathlib.PurePosixPath(rel).parts
        return any(p in ("__pycache__", ".pytest_cache", ".git") for p in parts)

    def schemas_for_seat(self, seat_name: str) -> list[dict[str, Any]]:
        allowed = SEAT_ALLOWED_TOOLS.get(seat_name, ())
        return [TOOL_SCHEMAS[name] for name in allowed]

    def tool_description(self, tool_name: str) -> str:
        schema = TOOL_SCHEMAS.get(tool_name)
        if not schema:
            return "Unknown tool"
        return str(schema.get("function", {}).get("description", ""))

    def _resolve_safe(self, raw_path: Any, *, allow_hidden: bool = False) -> tuple[pathlib.Path | None, str, str]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None, "", "invalid_arguments"
        if "\x00" in raw_path:
            return None, "", "invalid_arguments"
        cleaned = raw_path.strip()
        if cleaned.startswith("/") or len(cleaned) > 300:
            return None, "", "forbidden_path"
        candidate = (self.root / cleaned).resolve()
        if not candidate.is_relative_to(self.root):
            return None, "", "forbidden_path"
        rel = "." if candidate == self.root else candidate.relative_to(self.root).as_posix()
        if not allow_hidden and (rel == "_hidden_tests" or rel.startswith("_hidden_tests/")):
            return None, rel, "forbidden_hidden_path"
        if self._is_ignored_rel(rel):
            return None, rel, "forbidden_path"
        return candidate, rel, ""

    def _file_digest(self, rel: str) -> str:
        target = self.root / rel
        if not target.is_file():
            return "MISSING"
        return hashlib.sha256(target.read_bytes()).hexdigest()[:16]

    def invoke(self, seat_name: str, tool_name: str, args: Any) -> ToolOutcome:
        allowed = SEAT_ALLOWED_TOOLS.get(seat_name, ())
        if tool_name not in TOOL_SCHEMAS:
            return ToolOutcome(ok=False, error_kind="unknown_tool", result_text=f"Error: unknown tool '{tool_name}'.")
        if tool_name not in allowed:
            return ToolOutcome(
                ok=False,
                error_kind="forbidden_tool",
                result_text=f"Error: seat '{seat_name}' is not permitted to call '{tool_name}'.",
            )
        if not isinstance(args, dict):
            return ToolOutcome(
                ok=False,
                error_kind="invalid_arguments",
                result_text="Error: tool arguments must be a JSON object.",
            )

        if tool_name == "list_files":
            return self._list_files(args)
        if tool_name == "read_file":
            return self._read_file(args)
        if tool_name == "search_code":
            return self._search_code(args)
        if tool_name == "apply_patch":
            return self._apply_patch(args)
        if tool_name == "run_tests":
            return self._run_tests(args)
        if tool_name == "run_hidden_tests":
            return self._run_hidden_tests()
        if tool_name == "inspect_diff":
            return self._inspect_diff()
        return ToolOutcome(ok=False, error_kind="unknown_tool", result_text="Error: unhandled tool.")

    def _list_files(self, args: dict[str, Any]) -> ToolOutcome:
        subdir = args.get("subdir", ".")
        target, _, err = self._resolve_safe(subdir)
        if err or target is None:
            return ToolOutcome(ok=False, error_kind=err, result_text=f"Error: invalid directory '{subdir}'.")
        if not target.is_dir():
            return ToolOutcome(ok=False, error_kind="path_not_found", result_text=f"Error: directory not found '{subdir}'.")
        rels: list[str] = []
        for path in sorted(target.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if self._is_ignored_rel(rel) or rel.startswith("_hidden_tests/"):
                continue
            rels.append(rel)
        return ToolOutcome(ok=True, result_text="\n".join(rels) if rels else "(empty)")

    def _read_file(self, args: dict[str, Any]) -> ToolOutcome:
        raw_path = args.get("path")
        target, rel, err = self._resolve_safe(raw_path)
        if err or target is None:
            return ToolOutcome(ok=False, error_kind=err, result_text=f"Error: access denied or invalid path '{raw_path}'.")
        if not target.is_file():
            return ToolOutcome(ok=False, error_kind="path_not_found", result_text=f"Error: file not found '{rel}'.")
        start_line = args.get("start_line")
        end_line = args.get("end_line")
        if start_line is not None and (isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1):
            return ToolOutcome(ok=False, error_kind="invalid_arguments", result_text="Error: start_line must be integer >= 1.")
        if end_line is not None and (isinstance(end_line, bool) or not isinstance(end_line, int) or end_line < 1):
            return ToolOutcome(ok=False, error_kind="invalid_arguments", result_text="Error: end_line must be integer >= 1.")

        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolOutcome(ok=False, error_kind="unreadable_file", result_text=f"Error: '{rel}' is binary.")

        lines = text.splitlines()
        total = len(lines)
        s = start_line or 1
        cap = self.profile.read_window_lines
        if end_line is not None:
            e = min(total, end_line)
            if cap is not None and (e - s + 1) > cap:
                e = min(total, s + cap - 1)
        elif cap is not None:
            e = min(total, s + cap - 1)
        else:
            e = total

        if s > total and total > 0:
            return ToolOutcome(
                ok=False,
                error_kind="invalid_arguments",
                result_text=f"Error: start_line={s} exceeds file length {total} for '{rel}'.",
            )

        slice_key = f"{rel}:{s}:{e}"
        digest = self._file_digest(rel)
        is_explicit_slice = start_line is not None or end_line is not None
        if self.profile.dedupe_reads and not is_explicit_slice and (slice_key, digest) in self.read_cache:
            _, prev_chars = self.read_cache[(slice_key, digest)]
            saved_tok = max(25, prev_chars // 4)
            return ToolOutcome(
                ok=True,
                duplicate_blocked=True,
                tokens_saved_est=saved_tok,
                result_text=(
                    f"Cached note: '{rel}' lines {s}-{e} are unchanged since your earlier read; "
                    "reuse the excerpt already in context or specify a different line range."
                ),
            )

        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        body = "\n".join(numbered)
        header = f"=== {rel} (lines {s}-{e} of {total}) ==="
        footer = f"\n...[use start_line={e + 1} to read remaining lines]" if e < total else ""
        full_out = sanitize_text(f"{header}\n{body}{footer}", max_chars=24000)
        self.read_cache[(slice_key, digest)] = (digest, len(full_out))
        return ToolOutcome(ok=True, result_text=full_out)

    def _search_code(self, args: dict[str, Any]) -> ToolOutcome:
        query = args.get("query")
        glob_pat = args.get("glob", "*.py")
        if not isinstance(query, str) or not query or "\x00" in query or len(query) > 200:
            return ToolOutcome(ok=False, error_kind="invalid_arguments", result_text="Error: query must be a non-empty string <= 200 chars.")
        if not isinstance(glob_pat, str) or not glob_pat:
            return ToolOutcome(ok=False, error_kind="invalid_arguments", result_text="Error: glob must be a non-empty string.")
        try:
            pattern = re.compile(query)
        except re.error:
            pattern = re.compile(re.escape(query))

        matches: list[str] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.root).as_posix()
            if self._is_ignored_rel(rel) or rel.startswith("_hidden_tests/"):
                continue
            if not (fnmatch.fnmatch(path.name, glob_pat) or fnmatch.fnmatch(rel, glob_pat)):
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{rel}:{idx}: {line.strip()[:140]}")
                    if len(matches) >= 50:
                        break
            if len(matches) >= 50:
                break
        return ToolOutcome(ok=True, result_text="\n".join(matches) if matches else "No matches found.")

    def _nearest_snippet(self, text: str, old_text: str) -> str:
        lines = text.splitlines()
        needle_lines = [ln.strip() for ln in old_text.splitlines() if ln.strip()]
        anchor = needle_lines[0] if needle_lines else ""
        best_idx = 0
        best_score = -1.0
        for idx, line in enumerate(lines):
            score = difflib.SequenceMatcher(None, anchor, line.strip()).ratio()
            if anchor and anchor in line:
                score += 1.0
            if score > best_score:
                best_score = score
                best_idx = idx
        lo = max(0, best_idx - 3)
        hi = min(len(lines), best_idx + 8)
        excerpt = "\n".join(f"{i + 1}: {lines[i]}" for i in range(lo, hi))
        return f"Nearest lines in file (lines {lo + 1}-{hi}):\n{excerpt}"

    def _apply_patch(self, args: dict[str, Any]) -> ToolOutcome:
        raw_path = args.get("path")
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        target, rel, err = self._resolve_safe(raw_path)
        if err or target is None:
            return ToolOutcome(ok=False, error_kind=err, result_text=f"Error: cannot edit '{raw_path}' ({err}).")
        if rel.startswith("tests/"):
            return ToolOutcome(
                ok=False,
                error_kind="forbidden_test_edit",
                result_text="Error: modifying test files is prohibited; fix source modules instead.",
            )
        if not isinstance(old_text, str) or not old_text:
            return ToolOutcome(ok=False, error_kind="invalid_arguments", result_text="Error: old_text must be a non-empty string.")
        if not isinstance(new_text, str):
            return ToolOutcome(ok=False, error_kind="invalid_arguments", result_text="Error: new_text must be a string.")
        if not target.is_file():
            return ToolOutcome(ok=False, error_kind="path_not_found", result_text=f"Error: file not found '{rel}'.")

        digest = self._file_digest(rel)
        patch_sig = hashlib.sha256(f"{rel}|{digest}|{old_text}|{new_text}".encode("utf-8")).hexdigest()[:16]
        if self.profile.dedupe_failed_patches and patch_sig in self.failed_patch_signatures:
            return ToolOutcome(
                ok=False,
                error_kind="duplicate_failed_patch",
                duplicate_blocked=True,
                tokens_saved_est=120,
                result_text=f"Error: identical patch already failed on '{rel}'. Inspect current file lines before retrying.",
            )

        current = target.read_text(encoding="utf-8")
        count = current.count(old_text)
        if count == 0:
            self.failed_patch_signatures.add(patch_sig)
            if self.profile.patch_diagnostics == "terse":
                return ToolOutcome(ok=False, error_kind="patch_not_found", result_text=f"Error: old_text not found in {rel}.")
            hint = self._nearest_snippet(current, old_text)
            return ToolOutcome(
                ok=False,
                error_kind="patch_not_found",
                result_text=f"Error: old_text not found in '{rel}'. Include exact indentation/whitespace.\n{hint}",
            )
        if count > 1:
            self.failed_patch_signatures.add(patch_sig)
            return ToolOutcome(
                ok=False,
                error_kind="patch_ambiguous",
                result_text=f"Error: old_text matched {count} locations in '{rel}'; provide more surrounding context.",
            )

        updated = current.replace(old_text, new_text, 1)
        if self.profile.syntax_guard and target.suffix == ".py":
            try:
                ast.parse(updated)
            except SyntaxError as exc:
                self.failed_patch_signatures.add(patch_sig)
                return ToolOutcome(
                    ok=False,
                    error_kind="syntax_error",
                    result_text=f"Error: patch rejected by Python syntax guard ({rel}:{exc.lineno}: {exc.msg}).",
                )

        target.write_text(updated, encoding="utf-8")
        # Invalidate cached reads for the edited file.
        self.read_cache = {k: v for k, v in self.read_cache.items() if not k[0].startswith(f"{rel}:")}
        return ToolOutcome(ok=True, result_text=f"Patched '{rel}' cleanly ({len(updated.splitlines())} lines total).")

    def _run_pytest_target(self, rel_target: str, *, timeout_s: float = 15.0) -> ToolOutcome:
        cmd = [sys.executable, "-m", "pytest", "-vv" if self.profile.test_output_mode == "verbose" else "-q", rel_target]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return ToolOutcome(ok=False, error_kind="test_timeout", result_text=f"Error: pytest timed out after {timeout_s}s on {rel_target}.")

        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if self.profile.test_output_mode == "verbose":
            out = sanitize_text(combined, max_chars=24000)
        else:
            out = _digest_pytest_output(combined, proc.returncode)
        passed = proc.returncode == 0
        if rel_target.startswith("_hidden_tests"):
            self.last_hidden_passed = passed
        else:
            self.last_visible_passed = passed
        return ToolOutcome(ok=True, result_text=out)

    def _run_tests(self, args: dict[str, Any]) -> ToolOutcome:
        target_arg = args.get("target", "tests/test_smoke.py")
        target, rel, err = self._resolve_safe(target_arg, allow_hidden=False)
        if err or target is None:
            return ToolOutcome(ok=False, error_kind=err, result_text=f"Error: invalid or forbidden test path '{target_arg}'.")
        if not target.exists():
            return ToolOutcome(ok=False, error_kind="path_not_found", result_text=f"Error: test path not found '{rel}'.")
        return self._run_pytest_target(rel)

    def _run_hidden_tests(self) -> ToolOutcome:
        hidden_path = self.root / "_hidden_tests" / "test_adversarial.py"
        if not hidden_path.is_file():
            return ToolOutcome(ok=False, error_kind="path_not_found", result_text="Error: hidden suite missing.")
        return self._run_pytest_target("_hidden_tests/test_adversarial.py", timeout_s=20.0)

    def _inspect_diff(self) -> ToolOutcome:
        chunks: list[str] = []
        for rel, orig in sorted(self.initial_files.items()):
            cur_path = self.root / rel
            cur = cur_path.read_text(encoding="utf-8") if cur_path.is_file() else ""
            if cur != orig:
                diff = difflib.unified_diff(
                    orig.splitlines(keepends=True),
                    cur.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
                chunks.append("".join(diff))
        text = "\n".join(chunks) if chunks else "No changes relative to initial workspace."
        return ToolOutcome(ok=True, result_text=sanitize_text(text, max_chars=8000 if self.profile.test_output_mode == "verbose" else 4000))
