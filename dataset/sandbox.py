"""Isolated multi-language code and unit-test verification sandbox."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_ALLOWED_ENV_KEYS = {
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "WINDIR",
    "TMP",
    "TEMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "NODE_PATH",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
}
_SECRET_SUBSTRINGS = ("TOKEN", "KEY", "SECRET", "PASS", "AUTH", "CREDENTIAL", "COOKIE")


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def combined_output(self) -> str:
        text = (self.stdout + "\n" + self.stderr).strip()
        if len(text) > 3500:
            text = text[:1700] + "\n...\n" + text[-1500:]
        return text


def build_safe_subprocess_env() -> dict[str, str]:
    """Build a minimal subprocess env stripping host tokens/credentials."""
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        up = key.upper()
        if any(bad in up for bad in _SECRET_SUBSTRINGS):
            continue
        if up in _ALLOWED_ENV_KEYS or key in _ALLOWED_ENV_KEYS:
            env[key] = val
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def run_sandboxed_subprocess(command: str, cwd: str | Path, timeout: int = 15) -> SandboxResult:
    """Run a shell command with secret-stripped env and process-tree cleanup on timeout."""
    if not command or not command.strip():
        return SandboxResult(passed=False, exit_code=2, stdout="", stderr="Empty test command.")
    popen_kwargs: dict[str, object] = {
        "cwd": str(Path(cwd).resolve()),
        "shell": True,
        "env": build_safe_subprocess_env(),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(command, **popen_kwargs)  # type: ignore[arg-type]
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return SandboxResult(
            passed=proc.returncode == 0,
            exit_code=int(proc.returncode or 0),
            stdout=stdout or "",
            stderr=stderr or "",
        )
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except Exception:
            stdout, stderr = "", ""
        return SandboxResult(
            passed=False,
            exit_code=124,
            stdout=stdout or "",
            stderr=f"Timed out after {timeout}s.",
            timed_out=True,
        )


def run_tests_in_workspace(workspace: str | Path, test_command: str, timeout: int = 15) -> SandboxResult:
    """Execute a test or compiler command inside an existing workspace directory."""
    return run_sandboxed_subprocess(test_command, cwd=workspace, timeout=timeout)


def run_in_sandbox(
    files: dict[str, str],
    language: str,
    test_command: str | None = None,
    timeout: int = 15,
) -> SandboxResult:
    """Materialize files in an isolated temp folder and execute verification checks."""
    lang = language.strip().lower()
    with tempfile.TemporaryDirectory(prefix="varmaan_sb_") as tmp:
        root = Path(tmp).resolve()
        for rel, body in files.items():
            target = (root / rel).resolve()
            if target != root and root not in target.parents:
                return SandboxResult(passed=False, exit_code=1, stdout="", stderr=f"Unsafe path: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")

        cmd = test_command
        if not cmd:
            if lang == "python":
                cmd = "python main.py"
            elif lang in {"javascript", "js", "node"}:
                cmd = "node main.js"
            elif lang in {"cpp", "c++"}:
                if not shutil.which("g++"):
                    return SandboxResult(passed=False, exit_code=127, stdout="", stderr="g++ compiler not installed.")
                exe = "main.exe" if os.name == "nt" else "./main.out"
                cmd = f"g++ -std=c++17 -O2 main.cpp -o {exe} && {exe}"
            else:
                return SandboxResult(passed=False, exit_code=2, stdout="", stderr=f"Unsupported language: {language}")

        return run_tests_in_workspace(root, cmd, timeout=timeout)
