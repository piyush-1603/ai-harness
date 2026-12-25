"""Runs agent commands in a throwaway Docker container instead of on the host."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class DockerSandbox:
    """One container per command. Only the workspace is mounted, and its .git is read-only.

    The harness runs git on the host, so a writable .git would let a command plant host code in git config.
    """

    image: str
    network: str = "none"
    memory: str = "4g"
    workdir: str = "/workspace"
    platform: str = ""
    search_path: str = ""

    @classmethod
    def from_env(cls, image: Optional[str] = None) -> "Optional[DockerSandbox]":
        image = image or os.environ.get("HARNESS_SANDBOX_IMAGE")
        return cls(image, network=os.environ.get("HARNESS_SANDBOX_NETWORK") or "none") if image else None

    def check(self, workspace_dir: str) -> None:
        """Fails early rather than letting every command fail, or run unprotected."""
        if not (Path(workspace_dir).resolve() / ".git").is_dir():
            raise RuntimeError("The sandbox needs a workspace that is the root of a git repository.")
        result = subprocess.run(["docker", "image", "inspect", self.image], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Cannot use sandbox image '{self.image}'. Is Docker running, and is the image pulled? {result.stderr.strip()}")

    def argv(self, command: str, cwd: str, name: str) -> list[str]:
        return [
            "docker", "run", "--rm", "--init", "--pull", "never", "--name", name,
            *(["--platform", self.platform] if self.platform else []),
            *(["--env", f"PATH={self.search_path}"] if self.search_path else []),
            "--network", self.network,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", "512",
            "--memory", self.memory,
            "--user", f"{os.getuid()}:{os.getgid()}",
            "--env", "HOME=/tmp",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--mount", f"type=bind,src={cwd},dst={self.workdir}",
            "--mount", f"type=bind,src={cwd}/.git,dst={self.workdir}/.git,readonly",
            "--workdir", self.workdir,
            "--entrypoint", "sh",
            self.image, "-c", command,
        ]  # fmt: skip

    def kill(self, name: str) -> None:
        """Killing the docker client leaves the container running, so stop it by name."""
        subprocess.run(["docker", "kill", name], capture_output=True)
