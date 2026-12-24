"""The UI must survive any task text, keep its shortcuts working and never overstate a result."""

import asyncio
import time
from pathlib import Path

import pytest
from textual.widgets import Input, RichLog, Static, Tree

from ai_harness.context.diagnostics import ContextDiagnosticsEngine
from ai_harness.context.scanner import RepositoryScanner
from ai_harness.memory.manager import MemoryManager
from ai_harness.memory.models import Attempt, Failure, Observation, VerificationResult
from ai_harness.tui.app import HarnessTUI
from ai_harness.tui.data import TUIDataProvider, _local_time

NASTY = "Fix list[int] [/b] x[a-1] [red] C:\\[a] end\\"


def make_app(tmp_path: Path, verified: bool | None = None, interactive: bool = False) -> HarnessTUI:
    (tmp_path / "[id]").mkdir()
    (tmp_path / "[id]" / "[slug].py").write_text("def page():\n    pass\n")
    memory = MemoryManager(base_dir=tmp_path / ".harness")
    memory.initialize_task("t", NASTY)
    memory.record_observation(Observation(type="tool_result", source="run_bash", summary=NASTY, raw_output=NASTY, files=["[id]/[slug].py"]))
    memory.add_attempt(Attempt(id="1", action=f"run_bash({NASTY})", result=NASTY, success=True))
    memory.add_failure(Failure(error_signature=NASTY, summary=NASTY, action="x"))
    memory.add_touched_file("[id]/[slug].py")
    if verified is not None:
        memory.set_verification(VerificationResult(success=verified, summary="x"))
        memory.set_status("DONE")
    memory.save()
    provider = TUIDataProvider(memory, ContextDiagnosticsEngine(), RepositoryScanner().scan(tmp_path), "t")
    return HarnessTUI(provider=provider, live=True, interactive=interactive)


async def visible_text(app: HarnessTUI) -> str:
    parts = [str(s.render()) for s in app.screen.query(Static)]
    parts += [line.text for log in app.screen.query(RichLog) for line in log.lines]
    for tree in app.screen.query(Tree):
        parts += [str(leaf.label) for node in tree.root.children for leaf in [node, *node.children]]
    return "\n".join(parts)


@pytest.mark.parametrize(
    ("key", "expected"),
    [("1", NASTY), ("2", "[id]/[slug].py"), ("3", NASTY), ("4", "[slug].py"), ("5", "Task initialized")],
)
def test_text_with_brackets_is_shown_literally_on_every_screen(tmp_path: Path, key: str, expected: str):
    async def go() -> str:
        app = make_app(tmp_path)
        async with app.run_test(size=(140, 60)) as pilot:
            await pilot.press(key)
            await pilot.pause(0.3)
            return await visible_text(app)

    assert expected in asyncio.run(go())


def test_number_keys_switch_screens_and_never_become_task_text(tmp_path: Path):
    async def go() -> list[str]:
        app = make_app(tmp_path, interactive=True)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert isinstance(app.focused, Input)
            await pilot.press("escape")
            seen = []
            for key in "23451":
                await pilot.press(key)
                await pilot.pause()
                seen.append(type(app.screen).__name__.removesuffix("Screen"))
                assert app.screen.query_one("#prompt-input", Input).value == ""
            return seen

    assert asyncio.run(go()) == ["Context", "Memory", "Repository", "Events", "Overview"]


@pytest.mark.parametrize(("verified", "expected"), [(True, "TASK COMPLETED"), (False, "FINISHED, NOT VERIFIED")])
def test_unverified_work_is_not_shown_as_completed(tmp_path: Path, verified: bool, expected: str):
    async def go() -> str:
        app = make_app(tmp_path, verified)
        async with app.run_test() as pilot:
            await pilot.pause(0.3)
            return await visible_text(app)

    assert expected in asyncio.run(go())


def test_times_are_shown_on_the_local_clock(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    try:
        assert _local_time("2026-12-24T18:31:04.239785+00:00") == "00:01:04"
        assert _local_time("10:00") == "10:00"
    finally:
        monkeypatch.undo()
        time.tzset()
