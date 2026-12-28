"""Runs the agent on real GitHub issues from SWE-bench Verified and writes patches for the official grader.

Usage: python -m benchmarks.swebench_run [--sample 3 | --ids psf__requests-1921] [--list] --output /tmp/run1
Needs Docker with each issue's image pulled (see image_name). The agent gets only the issue text: no hidden
tests, no test names and no hints. It has no network, and its work is graded separately, by the swebench package.
"""

import argparse
import json
import logging
import random
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

from ai_harness.common.types import TaskSpec
from ai_harness.memory.manager import MemoryManager
from ai_harness.orchestrator.model_adapter import ModelAdapter
from ai_harness.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from ai_harness.tools.registry import ToolEngine
from ai_harness.tools.sandbox import DockerSandbox
from ai_harness.verification.verifier import VerificationEngine, _git, take_snapshot

DATASET = "princeton-nlp/SWE-bench_Verified"
CONDA_PATH = "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def image_name(instance_id: str) -> str:
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest"


def load_issues() -> dict[str, str]:
    """Maps instance ids to issue text. Nothing else from the dataset is kept, so solutions cannot leak to the agent."""
    issues: dict[str, str] = {}
    while True:
        query = {"dataset": DATASET, "config": "default", "split": "test", "offset": len(issues), "length": 100}
        with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{urllib.parse.urlencode(query)}", timeout=60) as reply:
            page = json.load(reply)
        issues |= {r["row"]["instance_id"]: r["row"]["problem_statement"] for r in page["rows"]}
        if not page["rows"] or len(issues) >= page["num_rows_total"]:
            return issues


def copy_repository(sandbox: DockerSandbox, target: Path) -> None:
    """Copies the image's repository to the host, where the harness edits it and mounts it back."""
    if target.exists():
        shutil.rmtree(target)
    platform = ["--platform", sandbox.platform] if sandbox.platform else []
    container = subprocess.run(
        ["docker", "create", "--pull", "never", *platform, sandbox.image], check=True, capture_output=True, text=True
    ).stdout.strip()
    try:
        subprocess.run(["docker", "cp", "-q", f"{container}:{sandbox.workdir}", str(target)], check=True)
    finally:
        subprocess.run(["docker", "rm", container], check=True, capture_output=True)


def solve(instance_id: str, issue: str, sandbox: DockerSandbox, folder: Path, model: ModelAdapter, max_steps: int) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    workspace = folder / instance_id
    copy_repository(sandbox, workspace)
    sandbox.check(str(workspace))
    before = take_snapshot(workspace)
    start = time.time()
    report = Orchestrator(
        model_adapter=model,
        tool_engine=ToolEngine(workspace_dir=str(workspace), sandbox=sandbox, default_timeout=180),
        verifier=VerificationEngine(sandbox=sandbox),
        memory_manager=MemoryManager(base_dir=folder / "state"),
        config=OrchestratorConfig(step_limit=max_steps),
    ).run(TaskSpec(instance_id, issue, str(workspace)))
    return {
        "instance_id": instance_id,
        "model_name_or_path": f"ai-harness/{model.model}",
        "model_patch": _git(workspace, "diff", "--binary", "--no-ext-diff", "--no-color", before.tree, take_snapshot(workspace).tree),
        "status": report["status"],
        "last_error": report["last_error"],
        "steps": report["n_calls"],
        "tokens": report["telemetry"].total_tokens,
        "seconds": round(time.time() - start, 1),
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", help="Comma-separated SWE-bench Verified instance ids.")
    parser.add_argument("--sample", type=int, default=3, help="Without --ids, how many issues to pick at random. Always the same ones.")
    parser.add_argument("--list", action="store_true", help="Print the chosen ids and their Docker images, then stop.")
    parser.add_argument("--output", type=Path, default=Path("swebench-run"), help="New folder for workspaces and predictions.jsonl.")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--resume", action="store_true", help="Skip issues already recorded in predictions.jsonl.")
    args = parser.parse_args()
    issues = load_issues()
    # Shuffling once keeps earlier picks when --sample grows, so finished runs stay part of the sample.
    ids = args.ids.split(",") if args.ids else random.Random(2026).sample(sorted(issues), len(issues))[: args.sample]
    if args.list:
        print("\n".join(f"{i} {image_name(i)}" for i in ids))
        return
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=args.resume)
    pred_file = folder / "predictions.jsonl"
    done_ids = {json.loads(line)["instance_id"] for line in pred_file.read_text().splitlines() if line.strip()} if args.resume and pred_file.exists() else set()
    for instance_id in ids:
        if instance_id in done_ids:
            continue
        sandbox = DockerSandbox(image_name(instance_id), workdir="/testbed", platform="linux/amd64", search_path=CONDA_PATH)
        result = solve(instance_id, issues[instance_id], sandbox, folder, ModelAdapter(), args.max_steps)
        if result["status"] == "error":
            # The provider failed, not the agent, so this issue must not be graded.
            raise SystemExit(f"Stopped at {instance_id}, which was not recorded: {result['last_error']}")
        with pred_file.open("a") as predictions:
            predictions.write(json.dumps(result) + "\n")
        print({k: v for k, v in result.items() if k != "model_patch"}, f"patch: {len(result['model_patch'])} characters", flush=True)


if __name__ == "__main__":
    main()
