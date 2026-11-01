"""Tests for the VSCodium/IPython ``%%agy`` integration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pm import antigravity_magic
from pm.antigravity_magic import (
    AntigravityMagics,
    AntigravitySession,
    load_ipython_extension,
)


def _successful_runner(calls: list[tuple[list[str], Path]]):
    def run(
        command: list[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del capture_output, text, check
        calls.append((command, cwd))
        payload = {
            "conversation_id": "21a13818-e027-7c33-a84f-2ea262efcb5b",
            "status": "SUCCESS",
            "response": "The answer is **42**.",
            "num_turns": 1,
        }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    return run


def test_first_prompt_starts_sandboxed_plan_session(tmp_path: Path) -> None:
    calls: list[tuple[list[str], Path]] = []
    session = AntigravitySession(executable="/usr/local/bin/agy", runner=_successful_runner(calls))

    answer = session.ask("Explain this model", cwd=tmp_path)

    command, cwd = calls[0]
    assert command[0] == "/usr/local/bin/agy"
    assert "--conversation" not in command
    assert command[command.index("--output-format") + 1] == "json"
    assert command[command.index("--model") + 1] == "gemini-3.8-flash-low"
    assert command[command.index("--effort") + 1] == "low"
    assert command[command.index("--mode") + 1] == "plan"
    assert "--sandbox" in command
    assert command[command.index("--print-timeout") + 1] == "60s"
    assert command[-2:] == ["-p", "Explain this model"]
    assert cwd == tmp_path
    assert answer == "The answer is **42**."
    assert session.conversation_id == "21a13818-e027-7c33-a84f-2ea262efcb5b"


def test_later_prompt_resumes_same_kernel_conversation(tmp_path: Path) -> None:
    calls: list[tuple[list[str], Path]] = []
    session = AntigravitySession(executable="agy", runner=_successful_runner(calls))

    session.ask("Remember QIS", cwd=tmp_path)
    session.ask("What did I ask you to remember?", cwd=tmp_path)

    command, _ = calls[1]
    assert command[command.index("--conversation") + 1] == ("21a13818-e027-7c33-a84f-2ea262efcb5b")
    assert command[-1] == "What did I ask you to remember?"


def test_model_and_effort_overrides_are_forwarded_to_cli(tmp_path: Path) -> None:
    calls: list[tuple[list[str], Path]] = []
    session = AntigravitySession(executable="agy", runner=_successful_runner(calls))

    session.ask("Use this model", cwd=tmp_path, model="gemini-example", effort="medium")

    command = calls[0][0]
    assert command[command.index("--model") + 1] == "gemini-example"
    assert command[command.index("--effort") + 1] == "medium"


def test_reset_forgets_conversation_id() -> None:
    session = AntigravitySession(executable="agy")
    session.conversation_id = "existing-conversation"

    session.reset()

    assert session.conversation_id is None


def test_nonzero_cli_exit_surfaces_useful_error(tmp_path: Path) -> None:
    def failing_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        return subprocess.CompletedProcess([], 1, stdout="", stderr="login required")

    session = AntigravitySession(executable="agy", runner=failing_runner)

    with pytest.raises(RuntimeError, match="login required"):
        session.ask("hello", cwd=tmp_path)


def test_empty_prompt_does_not_launch_cli(tmp_path: Path) -> None:
    session = AntigravitySession(executable="agy")

    with pytest.raises(RuntimeError, match="empty"):
        session.ask("  \n", cwd=tmp_path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"status": "SUCCESS", "response": "answer"}, "conversation ID"),
        (
            {
                "conversation_id": "conversation-1",
                "status": "SUCCESS",
                "response": "",
            },
            "empty final answer",
        ),
        (
            {
                "conversation_id": "conversation-1",
                "status": "ERROR",
                "response": "quota exhausted",
            },
            "quota exhausted",
        ),
    ],
)
def test_invalid_result_payload_is_rejected(
    tmp_path: Path, payload: dict[str, object], message: str
) -> None:
    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    session = AntigravitySession(executable="agy", runner=runner)

    with pytest.raises(RuntimeError, match=message):
        session.ask("hello", cwd=tmp_path)


def test_malformed_json_is_rejected(tmp_path: Path) -> None:
    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        return subprocess.CompletedProcess(command, 0, stdout="not-json", stderr="")

    session = AntigravitySession(executable="agy", runner=runner)

    with pytest.raises(RuntimeError, match="valid JSON"):
        session.ask("hello", cwd=tmp_path)


def test_find_agy_prefers_environment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGY_NOTEBOOK_BIN", "/custom/agy")

    assert antigravity_magic._find_agy() == "/custom/agy"


def test_find_agy_uses_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGY_NOTEBOOK_BIN", raising=False)
    monkeypatch.setattr(antigravity_magic.shutil, "which", lambda _name: "/path/agy")

    assert antigravity_magic._find_agy() == "/path/agy"


def test_magics_forward_options_insert_code_and_render_explanation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    magics = AntigravityMagics(shell=shell)
    magics.session = FakeSession()
    monkeypatch.setattr(antigravity_magic.Path, "cwd", lambda: Path("/project"))

    result = magics.agy("--new --model gemini-example --effort medium", "question")
    alias_result = magics.gemini("", "alias question")
    explanation = magics.agy("--explain", "explain the answer")
    reset_result = magics.agy_reset("")
    alias_reset_result = magics.gemini_reset("")

    assert result is None
    assert alias_result is None
    assert shell.next_inputs == [
        ("print('answer')", False),
        ("print('answer')", False),
    ]
    assert explanation.data == "```python\nprint('answer')\n```"
    assert reset_result.data == "Antigravity notebook conversation reset."
    assert alias_reset_result.data == "Antigravity notebook conversation reset."
    assert calls[0] == ("reset", None)
    code_prompt, code_options = calls[1]
    assert "Return only executable Python code" in code_prompt
    assert "Do not use Markdown fences" in code_prompt
    assert code_prompt.endswith("question")
    assert code_options == (Path("/project"), "gemini-example", "medium")
    assert calls[2][0].endswith("alias question")
    assert calls[3] == ("explain the answer", (Path("/project"), None, "low"))
    assert calls[4:] == [("reset", None), ("reset", None)]

    with pytest.raises(RuntimeError, match="does not accept"):
        magics.agy_reset("unexpected")


def test_load_ipython_extension_registers_magics() -> None:
    class FakeShell:
        registered: object | None = None

        def register_magics(self, magics: object) -> None:
            self.registered = magics

    shell = FakeShell()

    load_ipython_extension(shell)

    assert shell.registered is not None
    assert shell.registered.__class__.__name__ == "AntigravityMagics"
