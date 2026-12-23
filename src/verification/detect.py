"""Finds a repository's test command when the user does not supply one."""

import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def _has_python_tests(ws: Path) -> bool:
    pyproject = ws / "pyproject.toml"
    return (
        any((ws / name).is_file() for name in ("pytest.ini", "conftest.py"))
        or (pyproject.is_file() and "[tool.pytest" in pyproject.read_text(errors="replace"))
        or any(ws.glob("test_*.py"))
        or any(p for d in ("tests", "test") for p in (ws / d).glob("**/test_*.py"))
    )


def _python_with_pytest(ws: Path) -> Optional[str]:
    venvs = [ws / d / "bin" / "python" for d in (".venv", "venv")]
    for python in [*(str(v) for v in venvs if v.is_file()), "python3"]:
        if shutil.which(python) and subprocess.run([python, "-c", "import pytest"], cwd=ws, capture_output=True).returncode == 0:
            return python
    return None


def detect_test_command(workspace_dir: str) -> Optional[str]:
    """Returns a command only when its runner is installed."""
    ws = Path(workspace_dir).resolve()
    if _has_python_tests(ws) and (python := _python_with_pytest(ws)):
        return f"{shlex.quote(python)} -m pytest -q"
    package = ws / "package.json"
    if package.is_file() and shutil.which("npm"):
        try:
            script = json.loads(package.read_text()).get("scripts", {}).get("test", "")
        except (ValueError, AttributeError):
            script = ""
        if script and "no test specified" not in script:
            return "npm test"
    if (ws / "Cargo.toml").is_file() and shutil.which("cargo"):
        return "cargo test"
    if (ws / "go.mod").is_file() and shutil.which("go"):
        return "go test ./..."
    makefile = ws / "Makefile"
    if makefile.is_file() and shutil.which("make") and re.search(r"^test\s*:(?!=)", makefile.read_text(errors="replace"), re.M):
        return "make test"
    return None
