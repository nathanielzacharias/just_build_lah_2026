"""Unit tests for ``just_build_lah_2026.main``."""

from __future__ import annotations

import pytest

from just_build_lah_2026.main import greet, main


def test_greet_default() -> None:
    """Verify ``greet()`` uses the default target when no argument is given."""
    assert greet() == "Hello, world!"


def test_greet_strips_whitespace() -> None:
    """Verify ``greet()`` trims surrounding whitespace from the input name."""
    assert greet("  Alice  ") == "Hello, Alice!"


def test_greet_rejects_blank_name() -> None:
    """Verify ``greet()`` raises ``ValueError`` for empty or blank names."""
    with pytest.raises(ValueError, match="empty"):
        greet("   ")


def test_main_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify ``main()`` prints the default greeting and exits with 0."""
    exit_code = main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.out.strip() == "Hello, world!"
