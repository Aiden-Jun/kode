"""Finds definitions with regular expressions: enough to point a model at the right place."""

import os
import re
from collections import Counter
from typing import Callable

_JS = r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:async\s+)?(?:function\*?|class|interface|type|enum)\s+(\w+)" \
      r"|^(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?(?:\(|function\b|\w+\s*=>)"
_TYPED = r"^\s*(?:[\w<>\[\]@]+\s+)*(?:class|interface|struct|enum|protocol|func|fun|namespace)\s+(\w+)"
_PATTERNS = {
    (".py",): r"^\s*(?:async\s+def|def|class)\s+(\w+)",
    (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte"): _JS,
    (".go",): r"^func\s+(?:\([^)]*\)\s*)?(\w+)|^type\s+(\w+)",
    (".rs",): r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|mod)\s+(\w+)",
    (".rb",): r"^\s*(?:def|class|module)\s+([\w.?!]+)",
    (".java", ".kt", ".swift", ".cs", ".cpp", ".cc", ".hpp", ".h", ".scala", ".php"): _TYPED,
}
_BY_EXTENSION = {ext: re.compile(p) for exts, p in _PATTERNS.items() for ext in exts}


def definitions(path: str, lines: list[str]) -> list[tuple[int, str, str]]:
    """(line number, name, source line) for each definition."""
    pattern = _BY_EXTENSION.get(os.path.splitext(path)[1].lower())
    if not pattern:
        return []
    found = []
    for number, line in enumerate(lines, 1):
        match = pattern.match(line[:300])
        if match:
            found.append((number, next(g for g in match.groups() if g), line.strip()[:100]))
    return found


def repo_map(files: list[str], read: Callable[[str], str], budget: int) -> str:
    """The project's main definitions, most referenced files first, within a character budget."""
    defined, used_in = {}, Counter()
    total = 0
    for path in files:
        if os.path.splitext(path)[1].lower() not in _BY_EXTENSION:
            continue
        text = read(path)
        total += len(text)
        if len(defined) >= 500 or total > 4_000_000:
            break
        names = [name for _, name, _ in definitions(path, text.split("\n")) if not name.startswith("__")]
        defined[path] = list(dict.fromkeys(names))
        used_in.update(set(re.findall(r"\w+", text)))

    def score(path):
        is_test = "test" in path.lower()
        return (is_test, -sum(used_in[name] - 1 for name in defined[path]), path)

    rows, used = [], 0
    for path in sorted((p for p in defined if defined[p]), key=score):
        names = sorted(defined[path], key=lambda n: -used_in[n])[:12]
        row = f"{path}: {', '.join(names)}"
        if used + len(row) > budget:
            break
        rows.append(row)
        used += len(row) + 1
    return "\n".join(rows)
