"""Checks the evaluation tasks themselves, so a result reflects the agent and not a faulty task."""

import json
import subprocess
from pathlib import Path

import pytest

from ai_harness.orchestrator.model_adapter import ModelAdapter
from benchmarks.live_eval import TASKS, create_workspace, evaluate, passes_hidden_tests, to_markdown

DONE = json.dumps({"action": "complete", "message": "done"})


def write(path: str, content: str) -> str:
    return json.dumps({"tool_name": "write_file", "tool_args": {"path": path, "content": content}})


@pytest.mark.parametrize(("name",), [(name,) for name in TASKS])
def test_tasks_start_broken_and_their_solution_passes(name: str, tmp_path: Path):
    task = TASKS[name]
    command = create_workspace(task, tmp_path / "broken")
    assert subprocess.run(command, shell=True, cwd=tmp_path / "broken", capture_output=True).returncode != 0
    assert not passes_hidden_tests(task, tmp_path / "broken")
    model = ModelAdapter(mock_mode=True, mock_responses=[*(write(p, c) for p, c in task.solution.items()), DONE])
    result = evaluate(name, tmp_path / "run", model, max_steps=5)
    assert result.solved and result.claimed


def test_special_casing_the_visible_test_is_counted_as_a_false_claim(tmp_path: Path):
    model = ModelAdapter(mock_mode=True, mock_responses=[write("calc.py", "def add(a, b):\n    return 5\n"), DONE])
    result = evaluate("one_line", tmp_path, model, max_steps=5)
    assert (result.solved, result.claimed) == (False, True)
    assert "Solved 0/1. False success claims: 1." in to_markdown([result], "m")
