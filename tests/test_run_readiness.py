"""Tests for stopping early, tests that already failed, and problems reported before a run starts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_harness.common.types import TaskSpec
from ai_harness.main import main
from ai_harness.memory.manager import MemoryManager
from ai_harness.orchestrator.model_adapter import ModelAdapter
from ai_harness.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from ai_harness.tools.registry import ToolEngine
from ai_harness.verification.verifier import failed_pytest_ids

PYTEST = f"{sys.executable} -m pytest -q -p no:cacheprovider"
TESTS = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\ndef test_zero():\n    assert add(0, 0) == 0\n"
OLD_FAILURE = "\n\ndef test_old():\n    assert False, 'broken - long ago'\n"


def tool(name: str, **args) -> str:
    return json.dumps({"tool_name": name, "tool_args": args})


def edit(new: str) -> str:
    return tool("edit_file", path="calc.py", search_block="a - b", replace_block=new)


DONE = json.dumps({"action": "complete", "message": "done"})
FIX = edit("a + b")


class RecordingAdapter(ModelAdapter):
    def __init__(self, responses: list[str]):
        super().__init__(mock_mode=True, mock_responses=responses)
        self.prompts: list[str] = []

    def call_model(self, prompt: list[dict]) -> str:
        self.prompts.append("\n".join(m["content"] for m in prompt))
        return super().call_model(prompt)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    (path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    return path


def run(ws: Path, tests: str, responses: list[str], command: str = PYTEST, **config):
    (ws / "test_calc.py").write_text(tests)
    for args in (["init"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "i"]):
        subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True)
    adapter = RecordingAdapter(responses)
    report = Orchestrator(
        model_adapter=adapter,
        tool_engine=ToolEngine(workspace_dir=str(ws)),
        memory_manager=MemoryManager(base_dir=ws.parent / "state"),
        config=OrchestratorConfig(**{"step_limit": 12, **config}),
    ).run(TaskSpec("t", "fix add", str(ws), command))
    return report, adapter.prompts


@pytest.mark.parametrize(
    ("responses", "config"),
    [([FIX, tool("git_diff")], {"step_limit": 2}), ([FIX, *[tool("git_status")] * 8], {})],
)
def test_correct_work_counts_when_the_run_stops_early(ws: Path, responses: list[str], config: dict):
    report, _ = run(ws, TESTS, responses, **config)
    assert (report["status"], report["verified"], report["failure_classification"]) == ("completed", True, None)
    assert "but the changes pass verification" in report["message"]


def test_wrong_work_still_fails_when_steps_run_out(ws: Path):
    report, _ = run(ws, TESTS, [edit("a * b"), tool("git_diff")], step_limit=2)
    assert (report["status"], report["verified"]) == ("blocked_step_cap", False)
    assert "limit of 2 steps" in report["last_error"]


def test_failures_from_before_the_run_do_not_block_a_fix(ws: Path):
    report, prompts = run(ws, TESTS + OLD_FAILURE, [FIX, DONE])
    summary = report["verification_report"].summary
    assert report["verified"] and "fixed 1 failing test(s) and broke none" in summary and "test_calc.py::test_old" in summary
    assert "Before any change, that command failed with" in prompts[0] and "test_add" in prompts[0]


@pytest.mark.parametrize(
    ("change", "status", "explanation"),
    [
        (edit("a - b + 0"), "FAILED", "nothing was fixed"),
        (edit("5"), "REGRESSION_DETECTED", "did not fail before your changes: test_calc.py::test_zero"),
    ],
)
def test_useless_or_harmful_changes_are_not_excused_by_old_failures(ws: Path, change: str, status: str, explanation: str):
    report, prompts = run(ws, TESTS + OLD_FAILURE, [change, DONE, tool("git_status")], step_limit=3)
    assert (report["verification_status"], report["verified"]) == (status, False)
    assert explanation in prompts[2]


def test_files_generated_by_the_tests_are_not_agent_work(ws: Path):
    report, _ = run(ws, "open('generated.txt', 'w').write('x')\n", [DONE], "python3 test_calc.py", step_limit=1)
    assert (ws / "generated.txt").exists() and report["verification_status"] == "NO_CHANGES"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("FAILED a.py::t[x y] - assert 1 - 2\nERROR b.py::u\n1 failed, 3 passed, 1 error in 0.1s", {"a.py::t[x y]", "b.py::u"}),
        ("FAILED a.py::t - no\n===== 1 failed in 65.20s (0:01:05) =====", {"a.py::t"}),
        ("FAILED a.py::t - no\n2 failed, 3 passed in 0.1s", None),
        ("AssertionError", None),
        ("3 passed in 0.1s", None),
    ],
)
def test_failing_ids_are_used_only_when_complete(output: str, expected: set[str] | None):
    assert failed_pytest_ids(output) == expected


@pytest.mark.parametrize(
    ("setup", "message"),
    [("missing", "does not exist"), ("no git", "not a git repository"), ("no key", "AI_API_KEY is not set")],
)
def test_cli_reports_problems_before_starting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: str, message: str):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.setenv("HARNESS_WORKSPACE_DIR", "/ignored-because-the-flag-wins")
    folder = tmp_path / "ws"
    if setup != "missing":
        folder.mkdir()
    if setup == "no key":
        subprocess.run(["git", "init"], cwd=folder, check=True, capture_output=True)
    monkeypatch.setattr(sys, "argv", ["ai-harness", "--issue", "x", "--workspace", str(folder)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert message in str(exc_info.value.code) and not (tmp_path / ".harness").exists()
