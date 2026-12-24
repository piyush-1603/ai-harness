"""Independent verification engine.

Validates candidate fixes against real evidence:
1. Non-empty diff against a snapshot of the workspace taken when the run began
2. AST syntax validity on all modified or newly created Python files
3. Existing tests left unmodified
4. Test suite execution and exit codes
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
from typing import List, Optional

from ai_harness.common.types import (
    FailureClassification,
    ToolResult,
    VerificationReport,
    VerificationStatus,
    VerificationResult,
)
from ai_harness.tools.file_ops import resolve_workspace_path, truncate_output
from ai_harness.tools.sandbox import DockerSandbox
from ai_harness.tools.search import NOISE_DIRS
from ai_harness.tools.shell_ops import default_test_timeout, run_bash


EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
EXCLUDES = [f":(exclude,glob)**/{d}/**" for d in sorted((NOISE_DIRS - {".git"}) | {".harness"})]
TEST_DIRS = {"test", "tests", "__tests__", "spec"}
TEST_NAME = re.compile(r"^test_.*|.*(_test|\.test|\.spec)\.\w+$|.*Tests?\.(java|kt|cs)$")
TEST_CONFIGS = {"conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "sitecustomize.py", "usercustomize.py"}
# At the workspace root these are imported instead of the installed package.
SHADOWS = {"pytest", "_pytest", "pluggy", "unittest"}
SETTINGS_SECTION = re.compile(r"^\s*\[+\s*(?:tool\s*\]|[^\]\n]*pytest).*?(?=^\s*\[|\Z)|^\s*tool\s*\..*?$", re.M | re.S)
MAKEFILES = {"GNUmakefile", "makefile", "Makefile"}


@dataclass
class Snapshot:
    tree: str
    nested_repos: frozenset[str] = frozenset()
    ignored_configs: dict[str, str] = field(default_factory=dict)


def _git(workspace: Path, *args: str, env: Optional[dict[str, str]] = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=workspace,
        env=os.environ | (env or {}),
        capture_output=True,
        check=True,
        timeout=120,
    ).stdout.decode("utf-8", errors="replace")


def take_snapshot(workspace: Path) -> Snapshot:
    """Writes the working tree to a git tree object through a temporary index."""
    untracked = _git(workspace, "ls-files", "-z", "--others", "--exclude-standard", "--", ".", *EXCLUDES).split("\0")
    nested = frozenset(p.rstrip("/") for p in untracked if p.endswith("/"))
    index = workspace / _git(workspace, "rev-parse", "--git-path", "index").rstrip("\n")
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        if index.exists():
            shutil.copy2(index, env["GIT_INDEX_FILE"])
        # Nested repositories without commits cannot be added, so they are tracked by name.
        add = ("add", "-A", "--", ".", *EXCLUDES, *(f":(exclude,literal){n}" for n in nested))
        _git(workspace, *add, env=env)
        # Rebuilding the index drops assume-unchanged and skip-worktree flags, which would hide edits.
        _git(workspace, "read-tree", _git(workspace, "write-tree", env=env).strip(), env=env)
        _git(workspace, *add, env=env)
        return Snapshot(_git(workspace, "write-tree", env=env).strip(), nested, ignored_test_configs(workspace))


def ignored_test_configs(workspace: Path) -> dict[str, str]:
    """Hashes test configuration that .gitignore keeps out of the tree but the test run still loads."""
    names = [f":(glob)**/{name}" for name in sorted(TEST_CONFIGS)] + [f":(glob){s}{end}" for s in sorted(SHADOWS) for end in (".py", "/**")]
    paths = _git(workspace, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", *names, *EXCLUDES).split("\0")
    return {p: hashlib.sha256((workspace / p).read_bytes()).hexdigest() for p in paths if p and (workspace / p).is_file()}


def head_snapshot(workspace: Path) -> Snapshot:
    has_head = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD"], cwd=workspace, capture_output=True)
    return Snapshot(_git(workspace, "rev-parse", "HEAD^{tree}").strip() if has_head.returncode == 0 else EMPTY_TREE)


def require_git_repository(workspace_dir: str) -> None:
    """Fails before any model call when the work could never be verified."""
    if not Path(workspace_dir).is_dir():
        raise RuntimeError(f"Workspace folder does not exist: {workspace_dir}")
    if subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=workspace_dir, capture_output=True).returncode != 0:
        raise RuntimeError(f"Workspace is not a git repository: {workspace_dir}. Run 'git init' and commit your files first.")


def failed_pytest_ids(output: str) -> Optional[set[str]]:
    """Returns the failing test ids, or None unless the list is provably complete."""
    ids = set(re.findall(r"^(?:FAILED|ERROR) (.+?)(?: - .*)?$", output, re.MULTILINE))
    totals = re.findall(r"^(?:=+ )?((?:\d+ \w+, )*\d+ \w+) in [\d.]+s", output, re.MULTILINE)
    count = sum(int(n) for n in re.findall(r"(\d+) (?:failed|errors?)\b", totals[-1])) if totals else 0
    return ids if ids and len(ids) == count else None


def is_protected_test(status: str, path: str) -> bool:
    """Existing tests may not change; test configuration may not change or appear."""
    p = PurePosixPath(path)
    if p.name in TEST_CONFIGS or (status == "A" and p.parts[0].removesuffix(".py") in SHADOWS):
        return True
    return status != "A" and (bool(TEST_NAME.match(p.name)) or bool(TEST_DIRS & set(p.parts[:-1])))


def test_settings(name: str, text: str) -> object:
    """The part of a shared project file that decides which tests run and how."""
    if name in ("pyproject.toml", "setup.cfg", "tox.ini"):
        return [section.strip() for section in SETTINGS_SECTION.findall(text)]
    if name == "package.json":
        try:
            package = json.loads(text)
            return [package.get("scripts", {}).get(k) for k in ("pretest", "test", "posttest")] + [package.get(k) for k in ("jest", "mocha", "ava")]
        except (ValueError, AttributeError):
            return text
    return text if name in MAKEFILES else None


class VerificationEngine:
    """Independently verifies candidate code changes without trusting model assertions."""

    def __init__(self, default_timeout: Optional[int] = None, allow_test_edits: Optional[bool] = None, sandbox: Optional[DockerSandbox] = None):
        self.sandbox = sandbox
        self.default_timeout = default_timeout or default_test_timeout()
        self.allow_test_edits = (
            os.environ.get("HARNESS_ALLOW_TEST_EDITS", "").lower() in ("1", "true", "yes")
            if allow_test_edits is None
            else allow_test_edits
        )
        self._baseline: Optional[Snapshot] = None
        self.baseline_tests: Optional[ToolResult] = None

    def begin(self, workspace_dir: str, test_command: Optional[str] = None) -> None:
        """Records the starting state, so only changes made during the run are credited.

        The tests run first: files they generate then belong to the starting state.
        """
        self._baseline = None
        self.baseline_tests = None
        if test_command and os.environ.get("HARNESS_BASELINE_TESTS", "1") != "0":
            self.baseline_tests = run_bash(
                test_command, timeout=self.default_timeout, workspace_dir=workspace_dir, sandbox=self.sandbox
            )
        try:
            self._baseline = take_snapshot(Path(workspace_dir).resolve())
        except (subprocess.SubprocessError, OSError):
            pass  # verify() reports an unusable repository

    def protects(self, workspace_dir: str, path: str) -> bool:
        """True for tests that existed at begin() and test configuration, so tools can refuse edits early."""
        if self.allow_test_edits or not self._baseline:
            return False
        ws = Path(workspace_dir).resolve()
        target = (ws / path).resolve()
        if not target.is_relative_to(ws):
            return False
        rel = target.relative_to(ws).as_posix()
        spec = f"{self._baseline.tree}:./{rel}"
        existed = subprocess.run(["git", "cat-file", "-e", spec], cwd=ws, capture_output=True).returncode == 0
        return is_protected_test("M" if existed else "A", rel)

    def verify(
        self,
        workspace_dir: str,
        test_command: Optional[str] = None,
    ) -> VerificationReport:
        """Runs the independent verification protocol.

        1. Diffs the workspace against the begin() snapshot, or HEAD without one.
        2. Validates AST syntax on all touched/untracked Python files.
        3. Rejects changes to existing tests.
        4. Executes test_command and checks for exit code 0; without one the result is UNTESTED.
        """
        try:
            ws_path = resolve_workspace_path(".", workspace_dir)
        except PermissionError as e:
            return VerificationReport(
                status=VerificationStatus.FAILED,
                is_verified=False,
                tests_passed=False,
                test_command=test_command or "",
                test_output="",
                files_modified=[],
                git_diff="",
                failure_classification=FailureClassification.UNKNOWN_ERROR,
                syntax_valid=False,
                summary=f"Verification failed: {str(e)}",
            )

        ws_str = str(ws_path)

        # 1. Diff against the starting snapshot
        try:
            current = take_snapshot(ws_path)
            baseline = self._baseline or head_snapshot(ws_path)
            trees = (baseline.tree, current.tree)
            fields = _git(ws_path, "diff", "--name-status", "--no-renames", "--relative", "-z", *trees).split("\0")
            full_diff = _git(ws_path, "diff", "--no-ext-diff", "--no-color", "--relative", *trees).strip()
        except (subprocess.SubprocessError, OSError) as e:
            detail = (getattr(e, "stderr", None) or b"").decode("utf-8", errors="replace").strip() or str(e)
            return VerificationReport(
                status=VerificationStatus.FAILED,
                is_verified=False,
                tests_passed=False,
                test_command=test_command or "",
                test_output="",
                files_modified=[],
                git_diff="",
                failure_classification=FailureClassification.UNKNOWN_ERROR,
                syntax_valid=False,
                summary=f"Verification failed: Git status command failed ({detail}).",
            )

        changes = dict(zip(fields[1::2], fields[0::2]))
        modified_files = sorted({*changes, *(current.nested_repos - baseline.nested_repos)})

        # Check for NO_CHANGES
        if not modified_files:
            return VerificationReport(
                status=VerificationStatus.NO_CHANGES,
                is_verified=False,
                tests_passed=False,
                test_command=test_command or "",
                test_output="",
                files_modified=[],
                git_diff="",
                failure_classification=None,
                syntax_valid=True,
                summary="Verification failed: No changes detected in workspace.",
            )

        # ---------------------------------------------------------------------
        # 2. Syntax Validation on Modified / Untracked Python Files
        # ---------------------------------------------------------------------
        syntax_valid = True
        syntax_err_msg = ""

        # Collect all Python files to validate, expanding any directories
        py_files_to_check: List[Path] = []
        for rel_file in modified_files:
            abs_file = ws_path / rel_file
            if abs_file.is_file() and rel_file.endswith(".py"):
                if abs_file not in py_files_to_check:
                    py_files_to_check.append(abs_file)
            elif abs_file.is_dir():
                for root, dirs, files in os.walk(abs_file):
                    dirs[:] = [d for d in dirs if d not in NOISE_DIRS]
                    dirs.sort()
                    for f in sorted(files):
                        if f.endswith(".py"):
                            p = Path(root) / f
                            if p not in py_files_to_check:
                                py_files_to_check.append(p)

        py_files_to_check = sorted(list(dict.fromkeys(py_files_to_check)), key=lambda p: str(p))

        for abs_file in py_files_to_check:
            try:
                rel_disp = str(abs_file.relative_to(ws_path))
            except ValueError:
                rel_disp = str(abs_file)

            try:
                content = abs_file.read_text(encoding="utf-8", errors="replace")
                ast.parse(content, filename=str(abs_file))
            except SyntaxError as e:
                syntax_valid = False
                syntax_err_msg = f"Syntax error in '{rel_disp}' at line {e.lineno}: {e.msg}"
                break
            except Exception as e:
                syntax_valid = False
                syntax_err_msg = f"Failed to parse '{rel_disp}': {type(e).__name__}: {str(e)}"
                break

        if not syntax_valid:
            return VerificationReport(
                status=VerificationStatus.FAILED,
                is_verified=False,
                tests_passed=False,
                test_command=test_command or "",
                test_output="",
                files_modified=modified_files,
                git_diff=truncate_output(full_diff),
                failure_classification=FailureClassification.SYNTAX_ERROR,
                syntax_valid=False,
                summary=f"Verification failed: {syntax_err_msg}",
            )

        # ---------------------------------------------------------------------
        # 3. Existing tests must be left alone
        # ---------------------------------------------------------------------
        def settings_changed(path: str, status: str) -> bool:
            name = PurePosixPath(path).name
            if name in MAKEFILES and not re.search(r"\bmake\b", test_command or ""):
                return False
            before = "" if status == "A" else _git(ws_path, "show", f"{baseline.tree}:./{path}")
            after = "" if status == "D" else _git(ws_path, "show", f"{current.tree}:./{path}")
            return test_settings(name, before) != test_settings(name, after)

        ignored = baseline.ignored_configs.items() ^ current.ignored_configs.items() if self._baseline else set()
        protected = sorted(
            {p for p, _ in ignored}
            | {p for p, status in changes.items() if is_protected_test(status, p) or settings_changed(p, status)}
        )
        if protected and not self.allow_test_edits:
            return VerificationReport(
                status=VerificationStatus.FAILED,
                is_verified=False,
                tests_passed=False,
                test_command=test_command or "",
                test_output="",
                files_modified=modified_files,
                git_diff=truncate_output(full_diff),
                failure_classification=FailureClassification.TESTS_MODIFIED,
                syntax_valid=True,
                summary=(
                    f"Verification failed: protected tests or test settings were changed: {', '.join(protected)}. "
                    "Restore their original content, fix the source code instead, and put new tests in new files."
                ),
            )

        # ---------------------------------------------------------------------
        # 4. Test Execution Verification
        # ---------------------------------------------------------------------
        effective_cmd = test_command.strip() if (test_command and test_command.strip()) else ""

        if not effective_cmd:
            return VerificationReport(
                status=VerificationStatus.UNTESTED,
                is_verified=False,
                tests_passed=False,
                test_command="",
                test_output="No test command specified.",
                files_modified=modified_files,
                git_diff=truncate_output(full_diff),
                failure_classification=None,
                syntax_valid=True,
                summary=f"Not verified: {len(modified_files)} file(s) modified with valid syntax, but no test command was configured.",
            )

        test_result = run_bash(
            command=effective_cmd,
            timeout=self.default_timeout,
            workspace_dir=ws_str,
            sandbox=self.sandbox,
        )

        test_output = truncate_output(test_result.output)

        if test_result.exit_code == 0:
            return VerificationReport(
                status=VerificationStatus.PASSED,
                is_verified=True,
                tests_passed=True,
                test_command=effective_cmd,
                test_output=test_output,
                files_modified=modified_files,
                git_diff=truncate_output(full_diff),
                failure_classification=None,
                syntax_valid=True,
                summary=f"Verification passed: Tests exited with code 0 across {len(modified_files)} modified file(s).",
            )

        status = VerificationStatus.FAILED
        summary = f"Verification failed: Test command '{effective_cmd}' failed with exit code {test_result.exit_code}."
        before = failed_pytest_ids(self.baseline_tests.output) if self.baseline_tests else None
        after = failed_pytest_ids(test_result.output) if test_result.exit_code == 1 else None
        if before and after:
            new, remaining, fixed = sorted(after - before), sorted(after & before), before - after
            if new:
                status = VerificationStatus.REGRESSION_DETECTED
                summary += f" These tests did not fail before your changes: {', '.join(new[:10])}."
            elif fixed:
                return VerificationReport(
                    status=VerificationStatus.PASSED,
                    is_verified=True,
                    tests_passed=True,
                    test_command=effective_cmd,
                    test_output=test_output,
                    files_modified=modified_files,
                    git_diff=truncate_output(full_diff),
                    summary=(
                        f"Verification passed: fixed {len(fixed)} failing test(s) and broke none. "
                        f"{len(remaining)} test(s) failed before the run and still fail: {', '.join(remaining[:10])}."
                    ),
                )
            else:
                summary += " The same tests failed before your changes, so nothing was fixed."

        # Test failure classification heuristics
        failure_class = FailureClassification.TEST_EXECUTION_ERROR
        if test_result.exit_code == 124:
            failure_class = FailureClassification.TIMEOUT
        elif "ModuleNotFoundError" in test_output or "ImportError" in test_output:
            failure_class = FailureClassification.IMPORT_MISSING
        elif "AssertionError" in test_output or "assert " in test_output or "FAILED" in test_output:
            failure_class = FailureClassification.ASSERTION_FAILED

        return VerificationReport(
            status=status,
            is_verified=False,
            tests_passed=False,
            test_command=effective_cmd,
            test_output=test_output,
            files_modified=modified_files,
            git_diff=truncate_output(full_diff),
            failure_classification=failure_class,
            syntax_valid=True,
            summary=summary,
        )

def adapt_verification_report(report: VerificationReport) -> VerificationResult:
    """Adapts the rich VerificationReport into the canonical VerificationResult."""
    return VerificationResult(
        passed=report.is_verified,
        failing_tests=[],
        stdout=report.test_output,
        stderr="" if report.is_verified else report.test_output,
    )
