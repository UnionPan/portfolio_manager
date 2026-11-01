"""IPython magics for prompting an authenticated Codex CLI from notebooks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from IPython import get_ipython
from IPython.core.magic import Magics, cell_magic, line_magic, magics_class
from IPython.core.magic_arguments import argument, magic_arguments, parse_argstring
from IPython.display import Markdown

Runner = Callable[..., subprocess.CompletedProcess[str]]

_DEFAULT_MODEL = "gpt-5.6-luna"
_DEFAULT_REASONING_EFFORT = "low"
_REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")

_CODE_ONLY_PREFIX = """You are generating Python for direct use in a Jupyter code cell.
Return only executable Python code.
Do not use Markdown fences or include surrounding prose.
Avoid comments unless the user explicitly asks for them.

User request:
"""


def _find_codex() -> str:
    """Find Codex in GUI and shell environments, including common NVM installs."""
    configured = os.environ.get("CX_CODEX_BIN")
    if configured:
        return configured

    on_path = shutil.which("codex")
    if on_path:
        return on_path

    fixed_candidates = (
        Path.home() / ".local" / "bin" / "codex",
        Path("/opt/homebrew/bin/codex"),
        Path("/usr/local/bin/codex"),
    )
    for candidate in fixed_candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    nvm_candidates = list(Path.home().glob(".nvm/versions/node/*/bin/codex"))
    executable_candidates = [
        candidate
        for candidate in nvm_candidates
        if candidate.is_file() and os.access(candidate, os.X_OK)
    ]
    if executable_candidates:
        return str(max(executable_candidates, key=lambda candidate: candidate.stat().st_mtime))

    raise RuntimeError(
        "Codex CLI was not found. Install it or set CX_CODEX_BIN to its full path."
    )


def _thread_id(stdout: str) -> str | None:
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            value = event.get("thread_id")
            return value if isinstance(value, str) else None
    return None


def _clean_code(answer: str) -> str:
    """Remove one accidental outer Markdown fence from an otherwise code-only answer."""
    lines = answer.strip().splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return answer.strip()


@dataclass
class CodexSession:
    """A single Codex conversation scoped to one running notebook kernel."""

    executable: str | None = None
    runner: Runner = field(default=subprocess.run, repr=False)
    session_id: str | None = None

    def ask(
        self,
        prompt: str,
        *,
        cwd: Path,
        model: str | None = None,
        effort: str = _DEFAULT_REASONING_EFFORT,
    ) -> str:
        if not prompt.strip():
            raise RuntimeError("The %%cx cell is empty.")

        executable = self.executable or _find_codex()
        with tempfile.TemporaryDirectory(prefix="cx-") as temp_dir:
            output_path = Path(temp_dir) / "last-message.md"
            command = self._command(executable, output_path, model or _DEFAULT_MODEL, effort)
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
                raise RuntimeError(f"Codex CLI failed: {detail}")

            new_session_id = _thread_id(result.stdout)
            if self.session_id is None and new_session_id is None:
                raise RuntimeError("Codex completed without returning a conversation ID.")
            if new_session_id is not None:
                self.session_id = new_session_id

            if not output_path.exists():
                raise RuntimeError("Codex completed without returning a final answer.")
            answer = output_path.read_text().strip()
            if not answer:
                raise RuntimeError("Codex returned an empty final answer.")
            return answer

    def reset(self) -> None:
        self.session_id = None

    def _command(
        self,
        executable: str,
        output_path: Path,
        model: str,
        effort: str,
    ) -> list[str]:
        if self.session_id is None:
            command = [
                executable,
                "exec",
                "--ignore-user-config",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--json",
                "--output-last-message",
                str(output_path),
            ]
        else:
            command = [
                executable,
                "exec",
                "resume",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "--json",
                "--output-last-message",
                str(output_path),
            ]

        command.extend(
            ["--model", model, "--config", f'model_reasoning_effort="{effort}"']
        )
        if self.session_id is not None:
            command.append(self.session_id)
        command.append("-")
        return command


@magics_class
class CodexMagics(Magics):
    """Notebook interface for a kernel-local Codex conversation."""

    def __init__(self, shell: object) -> None:
        super().__init__(shell)
        self.session = CodexSession()

    @cell_magic
    @magic_arguments()
    @argument("-m", "--model", help="Override the configured Codex model for this turn.")
    @argument(
        "--effort",
        choices=_REASONING_EFFORTS,
        default=_DEFAULT_REASONING_EFFORT,
        help="Reasoning effort for this turn (default: low).",
    )
    @argument("--new", action="store_true", help="Start a fresh Codex conversation.")
    @argument("--explain", action="store_true", help="Allow a conversational Markdown answer.")
    def cx(self, line: str, cell: str) -> Markdown | None:
        """Generate clean Python by default or explanatory Markdown on request."""
        options = parse_argstring(self.cx, line)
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

    @line_magic
    def cx_reset(self, line: str) -> Markdown:
        """Forget the current kernel's Codex conversation."""
        if line.strip():
            raise RuntimeError("%cx_reset does not accept arguments.")
        self.session.reset()
        return Markdown("Codex notebook conversation reset.")


def load_ipython_extension(ipython: object) -> None:
    """Register ``%%cx`` and ``%cx_reset`` with an IPython shell."""
    ipython.register_magics(CodexMagics(ipython))


def _auto_register() -> None:
    shell = get_ipython()
    if shell is not None:
        load_ipython_extension(shell)


_auto_register()
