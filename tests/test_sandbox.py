"""Runs real containers and tries to break out of them. Skipped when Docker or the image is unavailable."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from ai_harness.orchestrator.model_adapter import ModelAdapter
from ai_harness.tools.registry import ToolEngine
from ai_harness.tools.sandbox import DockerSandbox
from ai_harness.verification.verifier import VerificationEngine
from benchmarks.swebench_run import solve

IMAGE = "python:3.12-slim"
available = bool(shutil.which("docker")) and subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
needs_docker = pytest.mark.skipif(not available and not os.environ.get("HARNESS_REQUIRE_DOCKER"), reason=f"needs Docker and {IMAGE}")


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    (tmp_path / "secret.txt").write_text("HOST-SECRET")
    (path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (path / "test_calc.py").write_text("from calc import add\nassert add(2, 3) == 5\n")
    for args in (["init"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "i"]):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


@needs_docker
def test_commands_cannot_reach_the_host(ws: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AI_API_KEY", "canary")
    engine = ToolEngine(workspace_dir=str(ws), sandbox=DockerSandbox(IMAGE))
    config = (ws / ".git" / "config").read_text()
    result = engine.run_bash(
        f"cat {ws.parent}/secret.txt; ls /Users /home/*; env;"
        "echo '[core] fsmonitor = touch /tmp/pwned' >> .git/config && echo WROTE-GIT-CONFIG;"
        "mv .git moved && echo MOVED-GIT;"
        "python3 -c 'import socket; socket.create_connection((\"1.1.1.1\", 53), 3); print(\"NETWORK-OPEN\")';"
        "echo uid=$(id -u); grep CapEff /proc/self/status; echo made > new.txt"
    )
    for leak in ("HOST-SECRET", "canary", "WROTE-GIT-CONFIG", "MOVED-GIT", "NETWORK-OPEN"):
        assert leak not in result.output
    assert f"uid={os.getuid()}" in result.output and "CapEff:\t0000000000000000" in result.output
    assert (ws / ".git" / "config").read_text() == config
    assert (ws / "new.txt").read_text() == "made\n"


@needs_docker
def test_timeout_removes_the_container(ws: Path):
    sandbox = DockerSandbox(IMAGE)
    names = lambda: subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True).stdout  # noqa: E731
    before = set(names().split())
    assert ToolEngine(workspace_dir=str(ws), sandbox=sandbox).run_bash("echo started; sleep 60", timeout=3).exit_code == 124
    deadline = time.time() + 10
    while (left := {n for n in set(names().split()) - before if n.startswith("ai-harness-")}) and time.time() < deadline:
        time.sleep(0.2)
    assert not left


@needs_docker
def test_verification_runs_inside_the_container(ws: Path):
    verifier = VerificationEngine(sandbox=DockerSandbox(IMAGE))
    verifier.begin(str(ws))
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    command = "test -f /.dockerenv && python3 -B test_calc.py"
    assert verifier.verify(str(ws), command).is_verified
    assert not VerificationEngine().verify(str(ws), command).is_verified


@needs_docker
def test_missing_image_is_reported_before_the_run(ws: Path):
    with pytest.raises(RuntimeError, match="Cannot use sandbox image"):
        DockerSandbox("ai-harness/does-not-exist").check(str(ws))
    DockerSandbox(IMAGE).check(str(ws))


def test_sandbox_requires_a_repository_root(ws: Path):
    (ws / "sub").mkdir()
    with pytest.raises(RuntimeError, match="root of a git repository"):
        DockerSandbox(IMAGE).check(str(ws / "sub"))


def test_file_tools_stay_inside_the_workspace_and_out_of_git(ws: Path):
    engine = ToolEngine(workspace_dir=str(ws))
    (ws / "link.txt").symlink_to(ws.parent / "secret.txt")
    (ws / "ok.txt").symlink_to(ws / "calc.py")
    assert "HOST-SECRET" not in engine.grep_search("SECRET").output
    assert "ok.txt" in engine.grep_search("return").output
    config = (ws / ".git" / "config").read_text()
    assert not engine.write_file(".git/config", "x").success
    assert not engine.write_file(".GIT/hooks/pre-commit", "x").success
    assert not engine.edit_file(".git/config", "[core]", "[x]").success
    assert (ws / ".git" / "config").read_text() == config
    assert engine.write_file(".gitignore", "x").success


@needs_docker
def test_benchmark_solves_the_repository_inside_an_image(ws: Path, tmp_path: Path):
    """The SWE-bench flow on a small image: copy the repository out, fix it in place, and return an applicable patch."""
    (tmp_path / "Dockerfile").write_text(f"FROM {IMAGE}\nCOPY repo /testbed\n")
    image = "ai-harness-test-image"
    subprocess.run(["docker", "build", "-q", "-t", image, str(tmp_path)], check=True, capture_output=True)
    try:
        replies = [
            {"tool_name": "run_bash", "tool_args": {"command": "test $PWD = /testbed && sed -i 's/a - b/a + b/' calc.py && python3 test_calc.py"}},
            {"action": "complete", "message": "done"},
        ]
        model = ModelAdapter(mock_mode=True, mock_responses=[json.dumps(r) for r in replies])
        result = solve("demo", "add is wrong", DockerSandbox(image, workdir="/testbed"), tmp_path / "out", model, 5)
    finally:
        subprocess.run(["docker", "rmi", image], check=True, capture_output=True)
    subprocess.run(["git", "apply", "-"], input=result["model_patch"], text=True, cwd=ws, check=True)
    assert "a + b" in (ws / "calc.py").read_text() and result["status"] == "completed" and result["steps"] == 2
