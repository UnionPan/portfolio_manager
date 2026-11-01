"""Tests for the VSCodium/IPython ``%%cx`` integration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pm import codex_magic
from pm.codex_magic import CodexMagics, CodexSession, load_ipython_extension


def _successful_runner(calls: list[tuple[list[str], str, Path]]):
    def run(
        command: list[str],
        *,
        input: str,
        cwd: Path,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del capture_output, text, check
        output_path = Path(command[command.index("--output-last-message") + 1])
        output_path.write_text("The answer is **42**.\n")
        calls.append((command, input, cwd))
        events = [
            json.dumps(
                {
                    "type": "thread.started",
                    "thread_id": "01a13818-e027-7c33-a84f-2ea262efcb5b",
                }
            )
        ]
        return subprocess.CompletedProcess(command, 0, stdout="\n".join(events), stderr="")

    return run


def test_first_prompt_starts_read_only_session_in_current_project(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str, Path]] = []
    session = CodexSession(executable="/usr/local/bin/codex", runner=_successful_runner(calls))

    answer = session.ask("Explain this model", cwd=tmp_path)

    command, prompt, cwd = calls[0]
    assert command[:2] == ["/usr/local/bin/codex", "exec"]
    assert command[-1] == "-"
    assert "resume" not in command
    assert command[command.index("--sandbox") + 1] == "read-only"
    assert "--skip-git-repo-check" in command
    assert "--ignore-user-config" in command
    assert "--json" in command
    assert "--ephemeral" not in command
    assert command[command.index("--model") + 1] == "gpt-5.6-luna"
    assert command[command.index("--config") + 1] == 'model_reasoning_effort="low"'
    assert prompt == "Explain this model"
    assert cwd == tmp_path
    assert answer == "The answer is **42**."
    assert session.session_id == "01a13818-e027-7c33-a84f-2ea262efcb5b"


def test_later_prompt_resumes_same_kernel_session(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str, Path]] = []
    session = CodexSession(executable="codex", runner=_successful_runner(calls))

    session.ask("Remember QIS", cwd=tmp_path)
    session.ask("What did I ask you to remember?", cwd=tmp_path)

    command, prompt, _ = calls[1]
    assert command[:3] == ["codex", "exec", "resume"]
    assert "01a13818-e027-7c33-a84f-2ea262efcb5b" in command
    assert command[-1] == "-"
    assert prompt == "What did I ask you to remember?"


def test_model_and_effort_overrides_are_forwarded_to_cli(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str, Path]] = []
    session = CodexSession(executable="codex", runner=_successful_runner(calls))

    session.ask("Use this model", cwd=tmp_path, model="gpt-example", effort="medium")

    command = calls[0][0]
    assert command[command.index("--model") + 1] == "gpt-example"
    assert command[command.index("--config") + 1] == 'model_reasoning_effort="medium"'


def test_reset_forgets_session_id() -> None:
    session = CodexSession(executable="codex")
    session.session_id = "existing-thread"

    session.reset()

    assert session.session_id is None


def test_nonzero_cli_exit_surfaces_useful_error(tmp_path: Path) -> None:
    def failing_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        return subprocess.CompletedProcess([], 1, stdout="", stderr="login required")

    session = CodexSession(executable="codex", runner=failing_runner)

    with pytest.raises(RuntimeError, match="login required"):
        session.ask("hello", cwd=tmp_path)


def test_empty_prompt_does_not_launch_cli(tmp_path: Path) -> None:
    session = CodexSession(executable="codex")

    with pytest.raises(RuntimeError, match="empty"):
        session.ask("  \n", cwd=tmp_path)


def test_missing_thread_id_is_rejected(tmp_path: Path) -> None:
    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        output_path = Path(command[command.index("--output-last-message") + 1])
        output_path.write_text("answer")
        return subprocess.CompletedProcess(command, 0, stdout="not-json", stderr="")

    session = CodexSession(executable="codex", runner=runner)

    with pytest.raises(RuntimeError, match="conversation ID"):
        session.ask("hello", cwd=tmp_path)


def test_missing_final_answer_is_rejected(tmp_path: Path) -> None:
    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        event = json.dumps({"type": "thread.started", "thread_id": "thread-1"})
        return subprocess.CompletedProcess(command, 0, stdout=event, stderr="")

    session = CodexSession(executable="codex", runner=runner)

    with pytest.raises(RuntimeError, match="final answer"):
        session.ask("hello", cwd=tmp_path)


def test_find_codex_prefers_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CX_CODEX_BIN", "/custom/codex")

    assert codex_magic._find_codex() == "/custom/codex"


def test_find_codex_uses_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CX_CODEX_BIN", raising=False)
    monkeypatch.setattr(codex_magic.shutil, "which", lambda _name: "/path/codex")

    assert codex_magic._find_codex() == "/path/codex"


def test_magics_forward_options_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, object]] = []

    class FakeShell:
        def __init__(self) -> None:
            self.next_inputs: list[tuple[str, bool]] = []

        def set_next_input(self, text: str, *, replace: bool) -> None:
            self.next_inputs.append((text, replace))

    class FakeSession:
        def reset(self) -> None:
            calls.append(("reset", None))

        def ask(
            self,
            cell: str,
            *,
            cwd: Path,
            model: str | None,
            effort: str,
        ) -> str:
            calls.append((cell, (cwd, model, effort)))
            return "```python\nprint('answer')\n```"

    shell = FakeShell()
    magics = CodexMagics(shell=shell)
    magics.session = FakeSession()
    monkeypatch.setattr(codex_magic.Path, "cwd", lambda: Path("/project"))

    result = magics.cx("--new --model gpt-example --effort medium", "question")
    explanation = magics.cx("--explain", "explain the answer")
    reset_result = magics.cx_reset("")

    assert result is None
    assert shell.next_inputs == [("print('answer')", False)]
    assert explanation.data == "```python\nprint('answer')\n```"
    assert reset_result.data == "Codex notebook conversation reset."
    assert calls[0] == ("reset", None)
    code_prompt, code_options = calls[1]
    assert "Return only executable Python code" in code_prompt
    assert "Do not use Markdown fences" in code_prompt
    assert code_prompt.endswith("question")
    assert code_options == (Path("/project"), "gpt-example", "medium")
    assert calls[2] == ("explain the answer", (Path("/project"), None, "low"))
    assert calls[3] == ("reset", None)

    with pytest.raises(RuntimeError, match="does not accept"):
        magics.cx_reset("unexpected")


def test_load_ipython_extension_registers_magics() -> None:
    class FakeShell:
        registered: object | None = None

        def register_magics(self, magics: object) -> None:
            self.registered = magics

    shell = FakeShell()

    load_ipython_extension(shell)

    assert shell.registered is not None
    assert shell.registered.__class__.__name__ == "CodexMagics"
