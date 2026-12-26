"""Finds the text an edit refers to, forgiving the slips small models make."""

import difflib


class MatchError(Exception):
    pass


_TYPOGRAPHY = str.maketrans(
    dict.fromkeys("‐‑‒–—−", "-") | dict.fromkeys("‘’‚‛", "'") | dict.fromkeys("“”„‟", '"')
    | dict.fromkeys("\u00a0\u2002\u2003\u2009\u202f\u3000", " ")
)


def _plain(line: str) -> str:
    """Models tend to type plain quotes and dashes where the file has typographic ones."""
    return line.translate(_TYPOGRAPHY).strip()


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _shift(found: list[str], wanted: list[str]) -> tuple[str, str] | None:
    """The one indentation change (remove, add) that maps wanted onto found."""
    shifts = set()
    for have, want in zip(found, wanted):
        if not want.strip():
            continue
        a, b = _indent(have), _indent(want)
        if a.endswith(b):
            shifts.add(("", a[: len(a) - len(b)]))
        elif b.endswith(a):
            shifts.add((b[: len(b) - len(a)], ""))
        else:
            return None
    return shifts.pop() if len(shifts) == 1 else None


def _reindent(lines: list[str], shift: tuple[str, str]) -> list[str]:
    remove, add = shift
    return [add + line.removeprefix(remove) if line.strip() else line for line in lines]


def _closest(lines: list[str], wanted: list[str]) -> str:
    first = next((w.strip() for w in wanted if w.strip()), "")
    stripped = [line.strip() for line in lines[:5000]]
    best = difflib.get_close_matches(first, stripped, n=1, cutoff=0.6)
    if not best:
        return "Read the file again and copy the text exactly."
    at = stripped.index(best[0])
    start, end = max(0, at - 2), min(len(lines), at + len(wanted) + 2)
    snippet = "\n".join(lines[start:end][:30])
    return f"The closest text is at lines {start + 1}-{end}:\n{snippet}"


def replace(content: str, old: str, new: str, replace_all: bool = False) -> str:
    """Replace old with new. Tries an exact match, then ignoring trailing
    whitespace, then indentation, then typographic punctuation."""
    count = content.count(old)
    if count == 1 or (count and replace_all):
        return content.replace(old, new)
    if count:
        lines, at = [], content.find(old)
        while at != -1 and len(lines) < 10:
            lines.append(str(content.count("\n", 0, at) + 1))
            at = content.find(old, at + 1)
        raise MatchError(
            f"old_str appears {count} times (lines {', '.join(lines)}). "
            "Include more surrounding lines to make it unique, or set replace_all."
        )

    lines = content.split("\n")
    wanted = old.strip("\n").split("\n")
    size = len(wanted)
    if not any(w.strip() for w in wanted):
        raise MatchError("old_str is only whitespace that isn't in the file.")

    for loosen in (str.rstrip, str.strip, _plain):
        target = [loosen(w) for w in wanted]
        loose = [loosen(line) for line in lines]
        starts = [i for i in range(len(lines) - size + 1) if loose[i : i + size] == target]
        if len(starts) > 1:
            raise MatchError(
                f"old_str matches {len(starts)} places (lines {', '.join(str(s + 1) for s in starts[:10])}). "
                "Include more surrounding lines."
            )
        if starts:
            start = starts[0]
            shift = _shift(lines[start : start + size], wanted)
            if shift is None:
                break
            replacement = _reindent(new.strip("\n").split("\n"), shift) if new.strip("\n") else []
            return "\n".join(lines[:start] + replacement + lines[start + size :])

    raise MatchError(f"old_str was not found. {_closest(lines, wanted)}")
