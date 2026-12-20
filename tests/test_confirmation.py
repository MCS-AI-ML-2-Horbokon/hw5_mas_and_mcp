"""
Перевірки консольного підтвердження через справжні натискання клавіш.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import common


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keys, expected",
    [
        ("\x1b[A\r", "approve"),
        ("\r", "reject"),
        ("\x1b[B\r", "edit"),
        ("\x03", "reject"),
    ],
)
async def test_keyboard_confirmation(keys, expected, tmp_path, monkeypatch):
    edited = tmp_path / "edited.md"
    edited.write_text("# Відредаговано", encoding="utf-8")
    monkeypatch.setattr(
        common.questionary,
        "path",
        lambda *args: SimpleNamespace(ask_async=AsyncMock(return_value=str(edited))),
    )
    select = common.questionary.select
    with create_pipe_input() as keyboard:
        monkeypatch.setattr(
            common.questionary,
            "select",
            lambda *args, **kwargs: select(
                *args, **kwargs, input=keyboard, output=DummyOutput()
            ),
        )
        keyboard.send_text(keys)
        result = await common.confirm_publication()

    assert result.action == expected
    if expected == "edit":
        assert result.content == "# Відредаговано"
