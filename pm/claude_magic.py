"""IPython magics for prompting an authenticated Claude Code CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from IPython import get_ipython
from IPython.core.magic import Magics, cell_magic, line_magic, magics_class
from IPython.core.magic_arguments import argument, magic_arguments, parse_argstring
from IPython.display import Markdown

Runner = Callable[..., subprocess.CompletedProcess[str]]

_DEFAULT_MODEL = "haiku"
_DEFAULT_EFFORT = "low"
_EFFORTS = ("low", "medium", "high", "xhigh", "max")

_CODE_ONLY_PREFIX = """You are generating Python for direct use in a Jupyter code cell.
Return only executable Python code.
Do not use Markdown fences or include surrounding prose.
Avoid comments unless the user explicitly asks for them.

User request:
"""


def _find_claude() -> str:
    """Find Claude Code in GUI and shell environments."""
    configured = os.environ.get("CLAUDE_NOTEBOOK_BIN")
    if configured:
        return configured

    on_path = shutil.which("claude")
    if on_path:
        return on_path

    fixed_candidates = (
        Path.home() / ".local" / "bin" / "claude",
        Path("/opt/homebrew/bin/claude"),
        Path("/usr/local/bin/claude"),
    )
    for candidate in fixed_candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    nvm_candidates = list(Path.home().glob(".nvm/versions/node/*/bin/claude"))
    executable_candidates = [
        candidate
        for candidate in nvm_candidates
        if candidate.is_file() and os.access(candidate, os.X_OK)
    ]
    if executable_candidates:
        return str(max(executable_candidates, key=lambda path: path.stat().st_mtime))

    raise RuntimeError("Claude Code CLI was not found. Install it or set CLAUDE_NOTEBOOK_BIN.")


def _clean_code(answer: str) -> str:
    """Remove one accidental outer Markdown fence."""
    lines = answer.strip().splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return answer.strip()


def _parse_result(stdout: str) -> tuple[str | None, str]:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("Claude Code did not return valid JSON.") from error

    if not isinstance(payload, dict):
        raise RuntimeError("Claude Code did not return a JSON object.")

    result = payload.get("result")
    if payload.get("is_error"):
        detail = result if isinstance(result, str) and result.strip() else "unknown error"
        raise RuntimeError(f"Claude Code failed: {detail}")
    if not isinstance(result, str) or not result.strip():
        raise RuntimeError("Claude Code returned an empty final answer.")

    session_id = payload.get("session_id")
    return (session_id if isinstance(session_id, str) else None, result.strip())


@dataclass
class ClaudeSession:
    """A Claude Code conversation scoped to one running notebook kernel."""

    executable: str | None = None
    runner: Runner = field(default=subprocess.run, repr=False)
    session_id: str | None = None

    def ask(
        self,
        prompt: str,
        *,
        cwd: Path,
        model: str | None = None,
        effort: str = _DEFAULT_EFFORT,
    ) -> str:
        if not prompt.strip():
            raise RuntimeError("The %%cc cell is empty.")

        command = self._command(self.executable or _find_claude(), model, effort)
        result = self.runner(
            command,
            input=prompt,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
            raise RuntimeError(f"Claude Code CLI failed: {detail}")

        new_session_id, answer = _parse_result(result.stdout)
        if self.session_id is None and new_session_id is None:
            raise RuntimeError("Claude Code completed without returning a session ID.")
        if new_session_id is not None:
            self.session_id = new_session_id
        return answer

    def reset(self) -> None:
        self.session_id = None

    def _command(self, executable: str, model: str | None, effort: str) -> list[str]:
        command = [
            executable,
            "-p",
            "--output-format",
            "json",
            "--model",
            model or _DEFAULT_MODEL,
            "--effort",
            effort,
            "--permission-mode",
            "plan",
            "--permission-prompts",
            "none",
            "--restricted",
            "--tools",
            "Read,Glob,Grep",
            "--disallowedTools",
            "mcp__*",
            "--strict-mcp-config",
            "--mcp-config",
            "{}",
            "--no-chrome",
        ]
        if self.session_id is not None:
            command.extend(["--resume", self.session_id])
        return command


@magics_class
class ClaudeMagics(Magics):
    """Notebook interface for a kernel-local Claude Code conversation."""

    def __init__(self, shell: object) -> None:
        super().__init__(shell)
        self.session = ClaudeSession()

    @cell_magic
    @magic_arguments()
    @argument("-m", "--model", help="Override the Claude model for this turn.")
    @argument(
        "--effort",
        choices=_EFFORTS,
        default=_DEFAULT_EFFORT,
        help="Reasoning effort for this turn (default: low).",
    )
    @argument("--new", action="store_true", help="Start a fresh Claude conversation.")
    @argument("--explain", action="store_true", help="Allow a conversational Markdown answer.")
    def cc(self, line: str, cell: str) -> Markdown | None:
        """Generate clean Python by default or explanatory Markdown on request."""
        options = parse_argstring(self.cc, line)
        if options.new:
            self.session.reset()
        prompt = cell if options.explain else f"{_CODE_ONLY_PREFIX}{cell}"
        answer = self.session.ask(
            prompt,
            cwd=Path.cwd(),
            model=options.model,
            effort=options.effort,
        )
        if options.explain:
            return Markdown(answer)
        self.shell.set_next_input(_clean_code(answer), replace=False)
        return None

    @cell_magic
    def claude(self, line: str, cell: str) -> Markdown | None:
        """Alias for ``%%cc``."""
        return self.cc(line, cell)

    @line_magic
    def cc_reset(self, line: str) -> Markdown:
        """Forget the current kernel's Claude conversation."""
        if line.strip():
            raise RuntimeError("%cc_reset does not accept arguments.")
        self.session.reset()
        return Markdown("Claude notebook conversation reset.")

    @line_magic
    def claude_reset(self, line: str) -> Markdown:
        """Alias for ``%cc_reset``."""
        return self.cc_reset(line)


def load_ipython_extension(ipython: object) -> None:
    """Register Claude Code notebook magics with an IPython shell."""
    ipython.register_magics(ClaudeMagics(ipython))


def _auto_register() -> None:
    shell = get_ipython()
    if shell is not None:
        load_ipython_extension(shell)


_auto_register()
