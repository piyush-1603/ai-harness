"""Safe display of task text, file names and tool output, which may contain [brackets]."""

from rich.markup import escape
from rich.text import Text
from textual.content import Content

__all__ = ["escape", "fit", "styled"]


def styled(markup: str) -> Content:
    """Renders our own markup. Anything not written by us must go through escape() or fit() first.

    Textual's markup parser misreads some escaped text, so this uses Rich's.
    """
    return Content.from_rich_text(Text.from_markup(markup))


def fit(text: str, width: int, pad: bool = False) -> str:
    """Shortens to one line of at most width characters, optionally padded, and escapes it."""
    text = " ".join((text or "").split())
    text = text if len(text) <= width else text[: width - 1] + "…"
    return escape(text.ljust(width) if pad else text)
