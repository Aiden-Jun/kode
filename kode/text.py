"""Small text helpers shared by the tools and the UI."""

import re

_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text: str) -> str:
    """Drop escape sequences, so output can't restyle or spoof the terminal."""
    text = _ANSI.sub("", text.replace("\r\n", "\n"))
    # A progress bar redraws one line with \r; keep only its final state.
    text = "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n"))
    return _CONTROL.sub("", text)


def visible(text: str) -> str:
    """Show control characters as escapes. For approvals: hide nothing."""
    return _CONTROL.sub(lambda m: m.group().encode("unicode_escape").decode(), text)


def clip_middle(text: str, limit: int) -> str:
    """Keep the start and (mostly) the end, where errors usually are."""
    if len(text) <= limit:
        return text
    head, tail = limit // 3, limit - limit // 3
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-tail:]}"
