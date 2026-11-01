"""IPython magics for prompting the authenticated Antigravity CLI."""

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

_DEFAULT_MODEL = "gemini-3.8-flash-low"
_DEFAULT_EFFORT = "low"
_EFFORTS = ("low", "medium", "high", "xhigh", "max")

_CODE_ONLY_PREFIX = """You are generating Python for direct use in a Jupyter code cell.
Return only executable Python code.
Do not use Markdown fences or include surrounding prose.
Avoid comments unless the user explicitly asks for them.

User request:
"""


def _find_agy() -> str:
    """Find Antigravity CLI in GUI and shell environments."""
    configured = os.environ.get("AGY_NOTEBOOK_BIN")
    if configured:
        return configured

    on_path = shutil.which("agy")
    if on_path:
        return on_path

    fixed_candidates = (
        Path.home() / ".local" / "bin" / "agy",
        Path("/opt/homebrew/bin/agy"),
        Path("/usr/local/bin/agy"),
    )
    for candidate in fixed_candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    raise RuntimeError("Antigravity CLI was not found. Install it or set AGY_NOTEBOOK_BIN.")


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
        raise RuntimeError("Antigravity did not return valid JSON.") from error

    if not isinstance(payload, dict):
        raise RuntimeError("Antigravity did not return a JSON object.")

    response = payload.get("response")
    if payload.get("status") != "SUCCESS":
        detail = (
            response
            if isinstance(response, str) and response.strip()
            else payload.get("error", "unknown error")
        )
        raise RuntimeError(f"Antigravity failed: {detail}")
    if not isinstance(response, str) or not response.strip():
        raise RuntimeError("Antigravity returned an empty final answer.")

    conversation_id = payload.get("conversation_id")
    return (
        conversation_id if isinstance(conversation_id, str) else None,
        response.strip(),
    )


@dataclass
class AntigravitySession:
    """An Antigravity conversation scoped to one running notebook kernel."""

    executable: str | None = None
    runner: Runner = field(default=subprocess.run, repr=False)
    conversation_id: str | None = None

    def ask(
        self,
        prompt: str,
        *,
        cwd: Path,
        model: str | None = None,
        effort: str = _DEFAULT_EFFORT,
    ) -> str:
        if not prompt.strip():
            raise RuntimeError("The %%agy cell is empty.")

        command = self._command(self.executable or _find_agy(), prompt, model, effort)
        result = self.runner(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
            raise RuntimeError(f"Antigravity CLI failed: {detail}")

        new_conversation_id, answer = _parse_result(result.stdout)
        if self.conversation_id is None and new_conversation_id is None:
            raise RuntimeError("Antigravity completed without returning a conversation ID.")
        if new_conversation_id is not None:
            self.conversation_id = new_conversation_id
        return answer

    def reset(self) -> None:
        self.conversation_id = None

    def _command(
        self,
        executable: str,
        prompt: str,
        model: str | None,
        effort: str,
    ) -> list[str]:
        command = [
            executable,
            "--output-format",
            "json",
            "--mode",
            "plan",
            "--sandbox",
            "--model",
            model or _DEFAULT_MODEL,
            "--effort",
            effort,
            "--print-timeout",
            "60s",
        ]
        if self.conversation_id is not None:
            command.extend(["--conversation", self.conversation_id])
        command.extend(["-p", prompt])
        return command


@magics_class
class AntigravityMagics(Magics):
    """Notebook interface for a kernel-local Antigravity conversation."""

    def __init__(self, shell: object) -> None:
        super().__init__(shell)
        self.session = AntigravitySession()

    @cell_magic
    @magic_arguments()
    @argument("-m", "--model", help="Override the Antigravity model for this turn.")
    @argument(
        "--effort",
        choices=_EFFORTS,
        default=_DEFAULT_EFFORT,
        help="Reasoning effort for this turn (default: low).",
    )
    @argument("--new", action="store_true", help="Start a fresh Antigravity conversation.")
    @argument("--explain", action="store_true", help="Allow a conversational Markdown answer.")
    def agy(self, line: str, cell: str) -> Markdown | None:
        """Generate clean Python by default or explanatory Markdown on request."""
        options = parse_argstring(self.agy, line)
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
    def gemini(self, line: str, cell: str) -> Markdown | None:
        """Alias for ``%%agy``."""
        return self.agy(line, cell)

    @line_magic
    def agy_reset(self, line: str) -> Markdown:
        """Forget the current kernel's Antigravity conversation."""
        if line.strip():
            raise RuntimeError("%agy_reset does not accept arguments.")
        self.session.reset()
        return Markdown("Antigravity notebook conversation reset.")

    @line_magic
    def gemini_reset(self, line: str) -> Markdown:
        """Alias for ``%agy_reset``."""
        return self.agy_reset(line)


def load_ipython_extension(ipython: object) -> None:
    """Register Antigravity notebook magics with an IPython shell."""
    ipython.register_magics(AntigravityMagics(ipython))


def _auto_register() -> None:
    shell = get_ipython()
    if shell is not None:
        load_ipython_extension(shell)


_auto_register()
