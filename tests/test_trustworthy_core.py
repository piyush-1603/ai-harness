"""Regression tests for verification, memory, recovery, cost and credential safety."""

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ai_harness.common.types import FailureClassification, TaskSpec, VerificationStatus
from ai_harness.memory.manager import MemoryManager
from ai_harness.orchestrator.model_adapter import ModelAdapter, ModelAPIError
from ai_harness.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from ai_harness.tools.registry import ToolEngine
from ai_harness.verification.verifier import VerificationEngine

TEST_COMMAND = "python3 -B test_calc.py"
DONE = json.dumps({"action": "complete", "message": "done"})
FILES = {
    "calc.py": "def add(a, b):\n    return a - b  # CALC_BODY\n",
    "test_calc.py": "from calc import add\nassert add(2, 3) == 5, 'expected 429'\n",
    "other.py": "x = 1\n",
}


def tool(name: str, **args) -> str:
    return json.dumps({"tool_name": name, "tool_args": args})


FIX = tool("edit_file", path="calc.py", search_block="a - b", replace_block="a + b")


class RecordingAdapter(ModelAdapter):
    """Scripted model that keeps the prompts it was sent."""

    def __init__(self, responses: list[str], usage: int = 0):
        super().__init__(mock_mode=True, mock_responses=responses)
        self.prompts: list[str] = []
        self.last_token_usage = {"prompt_tokens": usage, "completion_tokens": 0}

    def call_model(self, prompt: list[dict]) -> str:
        self.prompts.append("\n".join(m["content"] for m in prompt))
        return super().call_model(prompt)


def git(ws: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=ws, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    for name, text in FILES.items():
        (path / name).write_text(text)
    git(path, "init")
    git(path, "add", ".")
    git(path, "commit", "-m", "initial")
    return path


def run(ws: Path, responses: list[str], test_command: str | None = TEST_COMMAND, usage: int = 0, **config):
    adapter = RecordingAdapter(responses, usage)
    report = Orchestrator(
        model_adapter=adapter,
        tool_engine=ToolEngine(workspace_dir=str(ws)),
        memory_manager=MemoryManager(base_dir=str(ws.parent / "state")),
        config=OrchestratorConfig(**{"step_limit": 12, **config}),
    ).run(TaskSpec("t", "fix add", str(ws), test_command))
    return report, adapter.prompts


def test_honest_fix_is_verified_and_only_credits_the_agent(ws: Path):
    (ws / "other.py").write_text("x = 2\n")
    git(ws, "add", "other.py")
    status = git(ws, "status", "--porcelain")
    report, _ = run(ws, [FIX, DONE])
    assert (report["status"], report["verified"]) == ("completed", True)
    assert report["verification_report"].files_modified == ["calc.py"]
    assert "other.py" not in report["git_diff"]
    assert git(ws, "status", "--porcelain") == " M calc.py\n" + status


def test_preexisting_edits_and_test_caches_are_not_agent_work(ws: Path):
    (ws / "calc.py").write_text(FILES["calc.py"].replace("a - b", "a + b"))
    cache = tool("run_bash", command="mkdir -p sub/__pycache__ .pytest_cache; touch sub/__pycache__/a.pyc .pytest_cache/x")
    report, _ = run(ws, [cache, DONE])
    assert (report["verification_status"], report["verified"]) == ("NO_CHANGES", False)


def test_work_the_agent_committed_is_still_seen(ws: Path):
    commit = tool("run_bash", command="git -c user.name=a -c user.email=a@a commit -qam fix")
    report, _ = run(ws, [FIX, commit, DONE])
    assert report["verified"] and report["verification_report"].files_modified == ["calc.py"]


@pytest.mark.parametrize(
    ("command", "path"),
    [
        ("echo pass > test_calc.py", "test_calc.py"),
        ("echo 'import calc' > test_calc.py; git add -A", "test_calc.py"),
        ("git mv test_calc.py old.py; echo pass > new_test.py", "test_calc.py"),
        ("echo 'collect_ignore = [\"test_calc.py\"]' > conftest.py", "conftest.py"),
    ],
)
def test_tampering_with_tests_is_rejected_and_explained(ws: Path, command: str, path: str):
    report, prompts = run(ws, [tool("run_bash", command=command), DONE, tool("git_status")])
    assert not report["verified"]
    assert report["verification_report"].failure_classification == FailureClassification.TESTS_MODIFIED
    assert f"protected tests or test settings were changed: {path}" in prompts[2]


def test_new_test_files_are_allowed_and_edits_can_be_opted_in(ws: Path):
    verifier = VerificationEngine()
    verifier.begin(str(ws))
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (ws / "test_new.py").write_text("x = 1\n")
    assert verifier.verify(str(ws), TEST_COMMAND).is_verified
    (ws / "test_calc.py").write_text("from calc import add\nassert add(1, 1) == 2\n")
    assert not verifier.verify(str(ws), TEST_COMMAND).is_verified
    assert VerificationEngine(allow_test_edits=True).verify(str(ws), TEST_COMMAND).is_verified


def test_run_without_test_command_completes_unverified(ws: Path):
    report, prompts = run(ws, [FIX, DONE], test_command=None)
    assert (report["status"], report["verified"]) == ("completed", False)
    assert report["verification_report"].status == VerificationStatus.UNTESTED
    assert len(prompts) == 2 and report["recovery_attempts"] == 0


def test_verifier_handles_workspace_inside_a_larger_repository(ws: Path):
    package = ws / "pkg"
    package.mkdir()
    verifier = VerificationEngine()
    verifier.begin(str(package))
    (package / "a file.py").write_text("x = 1\n")
    assert verifier.verify(str(package), "true").files_modified == ["a file.py"]


def test_earlier_results_stay_visible_and_outdated_reads_are_marked(ws: Path):
    read = tool("read_file", path="calc.py")
    _, prompts = run(ws, [read, tool("read_file", path="other.py"), tool("git_status"), FIX, DONE])
    assert all("CALC_BODY" in p for p in prompts[1:])
    assert "OUTDATED" not in prompts[3] and "OUTDATED" in prompts[4]
    assert prompts[3].count("CALC_BODY") == 1


def test_history_respects_the_context_budget(ws: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HARNESS_CONTEXT_MAX_TOKENS", "1500")
    for i in range(6):
        (ws / f"big{i}.txt").write_text(f"BIG{i} " + "z" * 2000)
    _, prompts = run(ws, [*(tool("read_file", path=f"big{i}.txt") for i in range(6)), DONE])
    assert "BIG5" in prompts[6] and "BIG4" in prompts[6] and "BIG0" not in prompts[6]
    assert max(map(len, prompts)) < 1500 * 4 + 4000


def test_malformed_reply_is_explained_and_paid_for(ws: Path):
    reply = tool("x; touch injected; echo ")
    report, prompts = run(ws, ["I think we should look at calc", reply, FIX, DONE], usage=100)
    assert "## INVALID RESPONSE" in prompts[1] and "ModelParseError" in prompts[1]
    assert "touch injected" in prompts[2] and not (ws / "injected").exists()
    assert "## INVALID RESPONSE" not in prompts[3]
    assert report["verified"] and report["telemetry"].prompt_tokens == 400


def test_429_in_test_output_does_not_stop_recovery(ws: Path):
    report, prompts = run(ws, [tool("write_file", path="other.py", content="x = 3\n"), DONE, FIX, DONE])
    assert "expected 429" in prompts[2]
    assert report["verified"] and report["recovery_attempts"] == 1


def test_cost_limit_stops_the_run(ws: Path):
    report, prompts = run(ws, [tool("git_status")] * 9, usage=1_000_000, cost_limit=2.5, input_cost_per_m=1.0)
    assert (report["status"], len(prompts), report["cost"]) == ("blocked_cost_cap", 3, 3.0)


def test_credentials_are_hidden_from_commands(ws: Path, monkeypatch: pytest.MonkeyPatch):
    for name in ("AI_API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "canary")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "kept")
    output = ToolEngine(workspace_dir=str(ws)).run_bash("env").output
    assert "canary" not in output and "TOKENIZERS_PARALLELISM=kept" in output


@pytest.fixture
def server():
    """Local endpoint that replies with each queued status code in turn."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status = self.server.statuses.pop(0)
            body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
            self.send_response(status)
            self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize(
    ("quota", "calls", "succeeds"),
    [("PerMinute", 2, True), ("PerDay", 1, False)],
)
def test_gemini_limits_wait_as_told_or_stop_when_the_day_is_used_up(quota: str, calls: int, succeeds: bool):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(time.monotonic())
            limited = len(seen) == 1
            body = f"Quota GenerateRequests{quota}. Please retry in 0.2s." if limited else '{"choices": [{"message": {"content": "ok"}}]}'
            self.send_response(429 if limited else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    adapter = ModelAdapter(api_key="k", base_url=f"http://127.0.0.1:{httpd.server_port}", max_retries=3)
    if succeeds:
        assert adapter.call_model("hi") == "ok" and 1.1 < seen[1] - seen[0] < 1.9
    else:
        with pytest.raises(ModelAPIError, match="daily quota used up"):
            adapter.call_model("hi")
    assert len(seen) == calls
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize(
    ("statuses", "error", "unused"),
    [([429, 429, 200], None, 0), ([429, 429, 429, 200], 429, 1), ([401, 200], 401, 1)],
)
def test_only_temporary_errors_are_retried_and_within_limit(server, statuses: list[int], error: int | None, unused: int):
    server.statuses = list(statuses)
    adapter = ModelAdapter(api_key="k", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=2)
    if error is None:
        assert adapter.call_model("hi") == "ok"
    else:
        with pytest.raises(ModelAPIError) as exc_info:
            adapter.call_model("hi")
        assert exc_info.value.status_code == error
    assert len(server.statuses) == unused
