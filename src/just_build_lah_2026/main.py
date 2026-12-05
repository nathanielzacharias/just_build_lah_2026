"""Application entry point for Just Build Lah 2026."""

from __future__ import annotations


def greet(name: str = "world") -> str:
    """Build a friendly greeting message.

    Args:
        name: Target name to greet. Defaults to ``"world"``.

    Returns:
        A formatted greeting string.

    Raises:
        ValueError: If ``name`` is empty or whitespace-only.
    """
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("name must not be empty or whitespace")
    return f"Hello, {cleaned}!"


def main() -> int:
    """Run the CLI application and return a POSIX exit code.

    Returns:
        Exit status code (``0`` on success).
    """
    print(greet())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
