"""Tests for native tool calling, history, planning, loop detection, index refresh and test detection."""

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ai_harness.common.types import TaskSpec, ToolCall, ToolName
from ai_harness.context.scanner import RepositoryScanner
from ai_harness.memory.manager import MemoryManager
from ai_harness.orchestrator.model_adapter import ModelAdapter, ModelAPIError, ModelParseError
from ai_harness.orchestrator.orchestrator import Orchestrator, OrchestratorConfig
from ai_harness.tools.registry import ToolEngine
from ai_harness.tools.schema import TOOL_SCHEMAS
from ai_harness.verification.detect import detect_test_command

FIX = ("edit_file", {"path": "calc.py", "search_block": "a - b", "replace_block": "a + b"})
DONE = ("complete", {"message": "done"})


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    (path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (path / "test_calc.py").write_text("from calc import add\nassert add(2, 3) == 5\n")
    for args in (["init"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "i"]):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


def protocol_error(messages: list[dict]) -> str | None:
    """Applies the pairing rules strict providers enforce."""
    pending = None
    for m in messages:
        if pending is not None:
            if m["role"] != "tool" or m["tool_call_id"] != pending:
                return "tool call without its result"
            pending = None
        elif m["role"] == "tool":
            return "tool result without a call"
        elif m.get("tool_calls"):
            if len(m["tool_calls"]) != 1:
                return "unanswered parallel call"
            pending = m["tool_calls"][0]["id"]
    return "dangling tool call" if pending else None


@pytest.fixture
def provider():
    """OpenAI-style endpoint that plays back scripted tool calls and validates each request."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append(body)
            if error := protocol_error(body["messages"]) or (None if body.get("tools") else "tools missing"):
                return self.reply(400, {"error": f"{error} for {self.headers['Authorization']}"})
            n = len(self.server.requests)
            calls = [
                {"id": f"c{n}_{i}", "type": "function", "extra": "keep", "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(self.server.script.pop(0))
            ]
            message = {"role": "assistant", "content": None, "tool_calls": calls}
            self.reply(200, {"choices": [{"message": message}], "usage": {"prompt_tokens": 10, "completion_tokens": 1}})

        def reply(self, status: int, data: dict):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def run(ws: Path, provider, script: list, **config):
    provider.script = [turn if isinstance(turn, list) else [turn] for turn in script]
    memory = MemoryManager(base_dir=str(ws.parent / "state"))
    report = Orchestrator(
        model_adapter=ModelAdapter(api_key="secret", base_url=f"http://127.0.0.1:{provider.server_port}", native_tools=True),
        tool_engine=ToolEngine(workspace_dir=str(ws)),
        memory_manager=memory,
        config=OrchestratorConfig(**{"step_limit": 20, **config}),
    ).run(TaskSpec("t", "fix add", str(ws), "python3 -B test_calc.py"))
    return report, provider.requests, memory


def test_native_tool_calls_complete_a_fix_over_http(ws: Path, provider):
    plan = ("set_plan", {"steps": ["find the bug", "fix it"]})
    parallel = [("read_file", {"path": "calc.py"}), ("git_status", {})]
    report, requests, memory = run(ws, provider, [plan, parallel, DONE, FIX, ("run_tests", {}), DONE])
    assert report["verified"] and report["recovery_attempts"] == 1
    assert memory.get_state().plan == ["find the bug", "fix it"]
    assert "1. find the bug" in requests[1]["messages"][-1]["content"]
    final = requests[-1]["messages"]
    assert [m["role"] for m in final] == ["system", "user", *["assistant", "tool"] * 4, "user"]
    assert final[4]["tool_calls"][0]["extra"] == "keep"
    assert "return a - b" in final[5]["content"] and "OUTDATED" in final[5]["content"]
    assert "FAILED" not in final[9]["content"]


def test_request_prefix_is_stable_so_it_can_be_cached(ws: Path, provider):
    _, requests, _ = run(ws, provider, [("git_status", {}), ("list_directory", {}), ("git_diff", {}), FIX, DONE])
    for before, after in zip(requests[1:], requests[2:]):
        assert after["messages"][: len(before["messages"]) - 1] == before["messages"][:-1]


def test_history_budget_keeps_pairs_intact_and_reports_omissions(ws: Path, provider, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HARNESS_CONTEXT_MAX_TOKENS", "1500")
    for i in range(6):
        (ws / f"big{i}.txt").write_text(f"BIG{i} " + "z" * 2000)
    report, requests, _ = run(ws, provider, [*(("read_file", {"path": f"big{i}.txt"}) for i in range(6)), FIX, DONE])
    text = json.dumps(requests[6]["messages"])
    assert report["verified"] and "BIG5" in text and "BIG0 " not in text and "older tool calls were left out" in text


@pytest.mark.parametrize(
    ("cycle",),
    [([("git_status", {})],), ([("git_status", {}), ("list_directory", {})],), ([("bogus", {})],)],
)
def test_loops_are_warned_about_then_stopped(ws: Path, provider, cycle: list):
    report, requests, _ = run(ws, provider, cycle * 20)
    assert (report["status"], report["failure_classification"], len(requests)) == ("failed", "LOOP_DETECTED", 8)
    warned = ["REPEATED ACTIONS" in r["messages"][-1]["content"] for r in requests]
    assert warned == [False] * 4 + [True] * 4


def test_rereading_the_same_lines_in_new_ranges_is_a_loop(ws: Path, provider):
    """Seen on a real Django issue: 50 steps of slightly different ranges of one file, and no edit."""
    (ws / "long.py").write_text("".join(f"x{i} = {i}\n" for i in range(100)))
    ranges = [("read_file", {"path": "long.py", "start_line": 1 + i % 7, "end_line": 60 - i}) for i in range(30)]
    report, requests, _ = run(ws, provider, ranges, step_limit=30)
    assert (report["failure_classification"], len(requests)) == ("LOOP_DETECTED", 13)
    assert "You already have this" not in requests[1]["messages"][-2]["content"]
    assert "You already have this" in requests[2]["messages"][-2]["content"]
    assert "REPEATED ACTIONS" in requests[4]["messages"][-1]["content"]


def test_rereading_is_fine_when_the_lines_are_new_or_changed(ws: Path, provider):
    (ws / "long.py").write_text("".join(f"x{i} = {i}\n" for i in range(100)))
    part = lambda a, b: ("read_file", {"path": "long.py", "start_line": a, "end_line": b})  # noqa: E731
    shell_edit = ("run_bash", {"command": "sed -i.bak 's/x5 = 5/x5 = 6/' long.py"})
    script = [part(1, 50), part(40, 60), shell_edit, part(1, 50), FIX, part(1, 50), DONE]
    report, requests, _ = run(ws, provider, script)
    assert report["verified"] and "You already have this" not in json.dumps(requests)


def test_the_task_comes_first_and_the_last_message_is_only_status(ws: Path, provider):
    _, requests, _ = run(ws, provider, [("read_file", {"path": "calc.py"}), FIX, DONE])
    first, later = requests[0]["messages"], requests[2]["messages"]
    assert "fix add" in first[-1]["content"]
    assert "fix add" in later[1]["content"] and "fix add" not in later[-1]["content"]
    assert "RECENT OBSERVATIONS\n(None)" in later[-1]["content"]
    assert "No file has been edited yet" in requests[1]["messages"][-1]["content"]
    assert "Step 3 of 20. Files changed so far: calc.py." in later[-1]["content"]


def test_edit_and_test_cycles_are_not_loops(ws: Path, provider):
    script = []
    for i in range(6):
        script += [("write_file", {"path": "calc.py", "content": f"def add(a, b):\n    return {i} * 100\n"}), ("run_tests", {})]
    report, requests, _ = run(ws, provider, [*script, ("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}), DONE])
    assert report["verified"] and not any("REPEATED ACTIONS" in r["messages"][-1]["content"] for r in requests)


def test_new_symbols_reach_the_model_after_edits(ws: Path, provider):
    write = ("run_bash", {"command": "printf 'def fresh_symbol():\\n    pass\\n' >> calc.py"})
    _, requests, _ = run(ws, provider, [("read_file", {"path": "calc.py"}), write, FIX, DONE])
    assert "fresh_symbol" not in requests[1]["messages"][-1]["content"]
    assert "fresh_symbol" in requests[2]["messages"][-1]["content"]


def test_rescan_matches_a_fresh_scan(ws: Path):
    scanner = RepositoryScanner()
    scanner.scan(ws)
    (ws / "calc.py").write_text("import test_calc\n\ndef other():\n    pass\n")
    (ws / "new.py").write_text("import calc\n")
    assert scanner.scan(ws).to_dict() == RepositoryScanner().scan(ws).to_dict()


def test_invalid_and_repeated_plans_are_explained(ws: Path, provider):
    plan = ("set_plan", {"steps": ["fix it"]})
    _, requests, memory = run(ws, provider, [("set_plan", {"steps": "fix"}), plan, plan, FIX, DONE])
    results = [m["content"] for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert "non-empty list of strings" in results[0] and "Plan recorded" in requests[2]["messages"][-2]["content"]
    assert "already recorded" in requests[3]["messages"][-2]["content"] and memory.get_state().plan == ["fix it"]


def test_long_test_output_keeps_the_summary_at_the_end(ws: Path, provider):
    (ws / "calc.py").write_text("print('noise ' * 3000)\ndef add(a, b):\n    return 0\n")
    _, requests, _ = run(ws, provider, [("write_file", {"path": "n.txt", "content": "x"}), DONE, FIX, FIX], step_limit=3)
    assert "AssertionError" in requests[2]["messages"][-1]["content"]


def test_rejected_requests_explain_why_without_leaking_the_key(provider):
    adapter = ModelAdapter(api_key="secret", base_url=f"http://127.0.0.1:{provider.server_port}", native_tools=False)
    with pytest.raises(ModelAPIError, match=r"HTTP 400.*tools missing for Bearer \[key\]"):
        adapter.call_model("hi")


@pytest.mark.parametrize(("native",), [(True,), (False,)])
def test_files_containing_fenced_json_can_be_written(native: bool):
    args = {"path": "README.md", "content": '```json\n{"a": 1}\n```\n'}
    call = {"id": "c", "function": {"name": "write_file", "arguments": json.dumps(args)}}
    reply = {"content": None, "tool_calls": [call]} if native else {"tool_name": "write_file", "tool_args": args}
    decision = ModelAdapter(mock_mode=True, mock_responses=[json.dumps(reply)]).decide("p")
    assert (decision.tool_name, decision.tool_args) == (ToolName.WRITE_FILE, args)


def test_schemas_match_what_the_tool_engine_accepts(ws: Path):
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SCHEMAS}
    assert set(schemas) == {t.value for t in ToolName} | {"complete"}
    engine = ToolEngine(workspace_dir=str(ws))
    for name in set(schemas) - {"complete", "set_plan"}:
        error = engine._handlers[ToolName(name)]({}).error or "" if schemas[name]["required"] else ""
        assert not schemas[name]["required"] or schemas[name]["required"][0] in error


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"Makefile": "test:\n\techo hi\n"}, "make test"),
        ({"Makefile": "test := x\n"}, None),
        ({"package.json": '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}'}, None),
        ({"package.json": "not json"}, None),
        ({"readme.md": "hi"}, None),
    ],
)
def test_detects_test_command(tmp_path: Path, files: dict[str, str], expected: str | None):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    assert detect_test_command(str(tmp_path)) == expected


def test_detects_pytest_in_the_projects_own_environment(tmp_path: Path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_a():\n    pass\n")
    python = tmp_path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    assert detect_test_command(str(tmp_path)) == f"{python.resolve()} -m pytest -q"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"name": "grep_search", "arguments": {"query": "def add("}}', {"query": "def add("}),
        ('{"name": "grep_search", "arguments": {"query": "a"}}\n\n{"name": "git_status", "arguments": {}}', {"query": "a"}),
        ('Searching.\n{"name": "grep_search", "arguments": {"query": "}"}', {"query": "}"}),
        ('```json\n{"tool_name": "grep_search", "tool_args": {"query": "a"}}\n```', {"query": "a"}),
    ],
)
def test_reply_styles_of_open_models_are_understood(reply: str, expected: dict):
    decision = ModelAdapter(mock_mode=True, mock_responses=[reply]).decide("p")
    assert (decision.tool_name, decision.tool_args) == (ToolName.GREP_SEARCH, expected)


def test_truncated_file_content_is_never_written():
    reply = '{"name": "write_file", "arguments": {"path": "a.py", "content": "def half('
    with pytest.raises(ModelParseError):
        ModelAdapter(mock_mode=True, mock_responses=[reply]).decide("p")


def test_pointless_and_forbidden_edits_are_refused_immediately(ws: Path, provider):
    tests = (ws / "test_calc.py").read_text()
    same = ("edit_file", {"path": "calc.py", "search_block": "a - b", "replace_block": "a - b"})
    tamper = ("write_file", {"path": "./test_calc.py", "content": "pass"})
    new_test = ("write_file", {"path": "test_more.py", "content": "x = 1\n"})
    report, requests, _ = run(ws, provider, [same, tamper, ("write_file", {"path": "conftest.py", "content": ""}), new_test, FIX, DONE])
    results = [m["content"] for m in requests[-1]["messages"] if m["role"] == "tool"]
    assert "nothing would change" in results[0]
    assert "protected" in results[1] and "protected" in results[2] and "Successfully" in results[3]
    assert (ws / "test_calc.py").read_text() == tests and not (ws / "conftest.py").exists()
    assert report["verified"] and report["recovery_attempts"] == 0


def test_edits_that_break_python_syntax_are_refused_with_the_result_shown(tmp_path: Path):
    engine, file = ToolEngine(workspace_dir=str(tmp_path)), tmp_path / "stats.py"
    file.write_text("def mean(v):\n    return sum(v) / len(v)\n")
    broken = engine.edit_file("stats.py", "return sum(v) / len(v)", "if not v:\nreturn 0.0")
    assert not broken.success and "leading spaces" in broken.error and "3: return 0.0" in broken.error
    assert file.read_text() == "def mean(v):\n    return sum(v) / len(v)\n"
    fixed = engine.edit_file("stats.py", "    return sum(v)", "    if not v:\n        return 0.0\n    return sum(v)")
    assert fixed.success and "2:     if not v:" in fixed.output
    assert "To add code" in engine.execute(ToolCall(ToolName.EDIT_FILE, {"path": "stats.py", "search_block": "", "replace_block": "x"}, "c")).error
    file.write_text("def f(:\n    pass\n")
    assert engine.edit_file("stats.py", "pass", "return 1").success


def test_edits_change_nothing_else_about_a_file(tmp_path: Path):
    engine = ToolEngine(workspace_dir=str(tmp_path))
    script, windows, latin = tmp_path / "run.sh", tmp_path / "w.txt", tmp_path / "l.txt"
    script.write_text("echo a\n")
    script.chmod(0o755)
    windows.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    latin.write_bytes(b"caf\xe9 one")
    assert engine.edit_file("run.sh", "a", "b").success and script.stat().st_mode & 0o777 == 0o755
    assert engine.edit_file("w.txt", "one\ntwo", "1\n2").success and windows.read_bytes() == b"1\r\n2\r\nthree\r\n"
    assert not engine.edit_file("l.txt", "one", "1").success and latin.read_bytes() == b"caf\xe9 one"


def test_dropped_block_indentation_is_restored_only_when_needed(tmp_path: Path):
    engine, file = ToolEngine(workspace_dir=str(tmp_path)), tmp_path / "stats.py"
    file.write_text("def mean(v):\n    return sum(v) / len(v)\n")
    result = engine.edit_file("stats.py", "return sum(v) / len(v)", "if not v:\n    return 0.0\n\nreturn sum(v) / len(v)")
    assert result.success and "indentation was added" in result.output
    assert file.read_text() == "def mean(v):\n    if not v:\n        return 0.0\n\n    return sum(v) / len(v)\n"
    result = engine.edit_file("stats.py", "return 0.0", "x = 0.0\n        return x")
    assert result.success and "indentation" not in result.output
    assert "        x = 0.0\n        return x\n" in file.read_text()
