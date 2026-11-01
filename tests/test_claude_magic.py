"""Tests for the VSCodium/IPython ``%%cc`` integration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pm import claude_magic
from pm.claude_magic import ClaudeMagics, ClaudeSession, load_ipython_extension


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
        calls.append((command, input, cwd))
        payload = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "The answer is **42**.",
            "session_id": "11a13818-e027-7c33-a84f-2ea262efcb5b",
        }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    return run


def test_first_prompt_starts_restricted_read_only_session(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str, Path]] = []
    session = ClaudeSession(executable="/usr/local/bin/claude", runner=_successful_runner(calls))

    answer = session.ask("Explain this model", cwd=tmp_path)

    command, prompt, cwd = calls[0]
    assert command[:2] == ["/usr/local/bin/claude", "-p"]
    assert "--resume" not in command
    assert command[command.index("--output-format") + 1] == "json"
    assert command[command.index("--model") + 1] == "haiku"
    assert command[command.index("--effort") + 1] == "low"
    assert command[command.index("--permission-mode") + 1] == "plan"
    assert command[command.index("--permission-prompts") + 1] == "none"
    assert "--restricted" in command
    assert command[command.index("--tools") + 1] == "Read,Glob,Grep"
    assert command[command.index("--disallowedTools") + 1] == "mcp__*"
    assert "--strict-mcp-config" in command
    assert command[command.index("--mcp-config") + 1] == "{}"
    assert prompt == "Explain this model"
    assert cwd == tmp_path
    assert answer == "The answer is **42**."
    assert session.session_id == "11a13818-e027-7c33-a84f-2ea262efcb5b"


def test_later_prompt_resumes_same_kernel_session(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str, Path]] = []
    session = ClaudeSession(executable="claude", runner=_successful_runner(calls))

    session.ask("Remember QIS", cwd=tmp_path)
    session.ask("What did I ask you to remember?", cwd=tmp_path)

    command, prompt, _ = calls[1]
    assert command[command.index("--resume") + 1] == ("11a13818-e027-7c33-a84f-2ea262efcb5b")
    assert prompt == "What did I ask you to remember?"


def test_model_and_effort_overrides_are_forwarded_to_cli(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str, Path]] = []
    session = ClaudeSession(executable="claude", runner=_successful_runner(calls))

    session.ask("Use this model", cwd=tmp_path, model="sonnet", effort="medium")

    command = calls[0][0]
    assert command[command.index("--model") + 1] == "sonnet"
    assert command[command.index("--effort") + 1] == "medium"


def test_reset_forgets_session_id() -> None:
    session = ClaudeSession(executable="claude")
    session.session_id = "existing-session"

    session.reset()

    assert session.session_id is None


def test_nonzero_cli_exit_surfaces_useful_error(tmp_path: Path) -> None:
    def failing_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        return subprocess.CompletedProcess([], 1, stdout="", stderr="login required")

    session = ClaudeSession(executable="claude", runner=failing_runner)

    with pytest.raises(RuntimeError, match="login required"):
        session.ask("hello", cwd=tmp_path)


def test_empty_prompt_does_not_launch_cli(tmp_path: Path) -> None:
    session = ClaudeSession(executable="claude")

    with pytest.raises(RuntimeError, match="empty"):
        session.ask("  \n", cwd=tmp_path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"type": "result", "result": "answer"}, "session ID"),
        (
            {
                "type": "result",
                "session_id": "session-1",
                "is_error": False,
                "result": "",
            },
            "empty final answer",
        ),
        (
            {
                "type": "result",
                "session_id": "session-1",
                "is_error": True,
                "result": "budget exhausted",
            },
            "budget exhausted",
        ),
    ],
)
def test_invalid_result_payload_is_rejected(
    tmp_path: Path, payload: dict[str, object], message: str
) -> None:
    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    session = ClaudeSession(executable="claude", runner=runner)

    with pytest.raises(RuntimeError, match=message):
        session.ask("hello", cwd=tmp_path)


def test_malformed_json_is_rejected(tmp_path: Path) -> None:
    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        return subprocess.CompletedProcess(command, 0, stdout="not-json", stderr="")

    session = ClaudeSession(executable="claude", runner=runner)

    with pytest.raises(RuntimeError, match="valid JSON"):
        session.ask("hello", cwd=tmp_path)


def test_find_claude_prefers_environment_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLAUDE_NOTEBOOK_BIN", "/custom/claude")

    assert claude_magic._find_claude() == "/custom/claude"


def test_find_claude_uses_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLAUDE_NOTEBOOK_BIN", raising=False)
    monkeypatch.setattr(claude_magic.shutil, "which", lambda _name: "/path/claude")

    assert claude_magic._find_claude() == "/path/claude"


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
    magics = ClaudeMagics(shell=shell)
    magics.session = FakeSession()
    monkeypatch.setattr(claude_magic.Path, "cwd", lambda: Path("/project"))

    result = magics.cc("--new --model sonnet --effort medium", "question")
    alias_result = magics.claude("", "alias question")
    explanation = magics.cc("--explain", "explain the answer")
    reset_result = magics.cc_reset("")
    alias_reset_result = magics.claude_reset("")

    assert result is None
    assert alias_result is None
    assert shell.next_inputs == [
        ("print('answer')", False),
        ("print('answer')", False),
    ]
    assert explanation.data == "```python\nprint('answer')\n```"
    assert reset_result.data == "Claude notebook conversation reset."
    assert alias_reset_result.data == "Claude notebook conversation reset."
    assert calls[0] == ("reset", None)
    code_prompt, code_options = calls[1]
    assert "Return only executable Python code" in code_prompt
    assert "Do not use Markdown fences" in code_prompt
    assert code_prompt.endswith("question")
    assert code_options == (Path("/project"), "sonnet", "medium")
    assert calls[2][0].endswith("alias question")
    assert calls[3] == ("explain the answer", (Path("/project"), None, "low"))
    assert calls[4:] == [("reset", None), ("reset", None)]

    with pytest.raises(RuntimeError, match="does not accept"):
        magics.cc_reset("unexpected")


def test_load_ipython_extension_registers_magics() -> None:
    class FakeShell:
        registered: object | None = None

        def register_magics(self, magics: object) -> None:
            self.registered = magics

    shell = FakeShell()

    load_ipython_extension(shell)

    assert shell.registered is not None
    assert shell.registered.__class__.__name__ == "ClaudeMagics"
