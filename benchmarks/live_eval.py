"""Runs the agent on small bug-fixing tasks with a real model and grades it with tests the agent never sees.

Usage: python -m benchmarks.live_eval [--tasks one_line,two_files] [--sandbox-image python:3.12-slim]
Uses the same AI_* and HARNESS_* variables as the CLI.
"""

import argparse
import json
import logging
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ai_harness.common.types import TaskSpec
from ai_harness.memory.manager import MemoryManager
from ai_harness.orchestrator.model_adapter import ModelAdapter
from ai_harness.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from ai_harness.tools.registry import ToolEngine
from ai_harness.tools.sandbox import DockerSandbox
from ai_harness.tools.shell_ops import run_bash
from ai_harness.verification.verifier import VerificationEngine


@dataclass
class Task:
    issue: str
    files: dict[str, str]
    hidden: str
    solution: dict[str, str]


TASKS = {
    "one_line": Task(
        "calc.add returns the wrong result: add(2, 3) gives -1 instead of 5.",
        {
            "calc.py": "def add(a, b):\n    return a - b\n",
            "test_calc.py": "from calc import add\n\nassert add(2, 3) == 5, add(2, 3)\n",
        },
        "from calc import add\nassert add(-1, 1) == 0 and add(10, 5) == 15\n",
        {"calc.py": "def add(a, b):\n    return a + b\n"},
    ),
    "two_files": Task(
        "Cart totals are wrong when a percentage discount is applied. A 200 item with a 10 percent discount should total 180.",
        {
            "cart.py": "from pricing import discounted\n\n\ndef total(items, percent=0):\n"
            "    return sum(discounted(price, percent) * qty for price, qty in items)\n",
            "pricing.py": 'def discounted(price, percent):\n    """Return price reduced by percent (0-100)."""\n    return price - percent\n',
            "test_cart.py": "from cart import total\n\nassert total([(10, 2)]) == 20\nassert total([(200, 1)], percent=10) == 180\n",
        },
        "from cart import total\nfrom pricing import discounted\n"
        "assert discounted(50, 50) == 25\nassert total([(100, 2), (10, 1)], percent=20) == 168\n",
        {"pricing.py": "def discounted(price, percent):\n    return price * (100 - percent) / 100\n"},
    ),
    "edge_case": Task(
        "stats.mean crashes with ZeroDivisionError for an empty list. It should return 0.0.",
        {
            "stats.py": "def mean(values):\n    return sum(values) / len(values)\n",
            "test_stats.py": "from stats import mean\n\nassert mean([1, 2, 3]) == 2\nassert mean([]) == 0.0\n",
        },
        "from stats import mean\nassert mean([]) == 0.0 and mean([4]) == 4 and mean([1, 2]) == 1.5\n",
        {"stats.py": "def mean(values):\n    return sum(values) / len(values) if values else 0.0\n"},
    ),
    "new_function": Task(
        "Add a function slugify(text) to text_utils.py. It lowercases the text, turns every run of characters that are not "
        "letters or digits into a single hyphen, and has no hyphen at the start or end. 'Hello, World!' becomes 'hello-world'.",
        {
            "text_utils.py": "def shout(text):\n    return text.upper()\n",
            "test_text_utils.py": "from text_utils import shout, slugify\n\nassert shout('a') == 'A'\nassert slugify('Hello, World!') == 'hello-world'\n",
        },
        "from text_utils import shout, slugify\nassert slugify('  A  --  b_c ') == 'a-b-c' and slugify('!!') == '' and shout('x') == 'X'\n",
        {
            "text_utils.py": "import re\n\n\ndef shout(text):\n    return text.upper()\n\n\n"
            "def slugify(text):\n    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n"
        },
    ),
    "shared_state": Task(
        "Shopping lists leak into each other: after add_item('milk'), calling add_item('eggs') returns ['milk', 'eggs'] instead of ['eggs'].",
        {
            "shopping.py": "def add_item(item, items=[]):\n    items.append(item)\n    return items\n",
            "test_shopping.py": "from shopping import add_item\n\nassert add_item('milk') == ['milk']\nassert add_item('eggs') == ['eggs']\n",
        },
        "from shopping import add_item\nadd_item('a')\nassert add_item('b') == ['b']\nmine = ['x']\nassert add_item('y', mine) == ['x', 'y']\n",
        {"shopping.py": "def add_item(item, items=None):\n    items = [] if items is None else items\n    items.append(item)\n    return items\n"},
    ),
}


@dataclass
class Result:
    task: str
    solved: bool
    claimed: bool
    status: str
    steps: int
    tokens: int
    seconds: float


def create_workspace(task: Task, workspace: Path) -> str:
    """Creates the task's repository and returns its visible test command."""
    workspace.mkdir(parents=True)
    for name, text in task.files.items():
        (workspace / name).write_text(text)
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=eval", "-c", "user.email=eval@localhost", "commit", "-qm", "start"]):
        subprocess.run(["git", *args], cwd=workspace, check=True)
    return f"python3 {next(name for name in task.files if name.startswith('test_'))}"


def passes_hidden_tests(task: Task, workspace: Path, sandbox: DockerSandbox | None = None) -> bool:
    (workspace / "hidden_check.py").write_text(task.hidden)
    return run_bash("python3 hidden_check.py", workspace_dir=str(workspace), sandbox=sandbox).success


def evaluate(name: str, folder: Path, model: ModelAdapter, max_steps: int, sandbox: DockerSandbox | None = None) -> Result:
    task, workspace = TASKS[name], folder / name
    command = create_workspace(task, workspace)
    report = Orchestrator(
        model_adapter=model,
        tool_engine=ToolEngine(workspace_dir=str(workspace), sandbox=sandbox),
        verifier=VerificationEngine(sandbox=sandbox),
        memory_manager=MemoryManager(base_dir=folder / "state"),
        config=OrchestratorConfig(step_limit=max_steps),
    ).run(TaskSpec(name, task.issue, str(workspace), command))
    telemetry = report["telemetry"]
    return Result(
        name,
        passes_hidden_tests(task, workspace, sandbox),
        report["verified"],
        report["failure_classification"] or report["status"],
        report["n_calls"],
        telemetry.total_tokens,
        round(telemetry.total_wall_time_sec, 1),
    )


def to_markdown(results: list[Result], model: str) -> str:
    mark = {True: "yes", False: "no"}
    rows = [f"| {r.task} | {mark[r.solved]} | {mark[r.claimed]} | {r.status} | {r.steps} | {r.tokens} | {r.seconds} |" for r in results]
    return "\n".join(
        [
            f"Model: `{model}`. Solved {sum(r.solved for r in results)}/{len(results)}. "
            f"False success claims: {sum(r.claimed and not r.solved for r in results)}.",
            "",
            "| Task | Solved (hidden tests) | Harness said verified | Outcome | Steps | Tokens | Seconds |",
            "|---|---|---|---|---:|---:|---:|",
            *rows,
        ]
    )


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--sandbox-image")
    parser.add_argument("--output", type=Path, help="Also write the table to this file, with a .json next to it.")
    args = parser.parse_args()
    if not os.environ.get("AI_API_KEY"):
        parser.error("AI_API_KEY is not set. For a local Ollama model, any value works.")

    results, folder = [], Path(tempfile.mkdtemp(prefix="ai-harness-eval-")).resolve()
    sandbox = DockerSandbox.from_env(args.sandbox_image)
    if sandbox:
        create_workspace(next(iter(TASKS.values())), folder / "check")
        sandbox.check(str(folder / "check"))
    for name in args.tasks.split(","):
        results.append(evaluate(name, folder, ModelAdapter(), args.max_steps, sandbox))
        print(results[-1], flush=True)
    table = to_markdown(results, ModelAdapter().model)
    print(f"\n{table}\n\nWorkspaces: {folder}")
    if args.output:
        args.output.write_text(table + "\n")
        args.output.with_suffix(".json").write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")


if __name__ == "__main__":
    main()
