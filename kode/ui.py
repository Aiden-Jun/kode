"""Terminal output and questions. Everything printed goes through here."""

import re
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from typing import Callable

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Heading, Markdown
from rich.segment import Segment, Segments
from rich.text import Text
from rich.theme import Theme

from .agent import Decision
from .permissions import approval_rule
from .terminal import Editor, Keyboard, Listener, Status, choose, fit, frame, layout
from .text import clean, visible

ACCENT = "magenta"
SPINNER = "·✢✳✶✻✽✻✶✳✢"
THEME = Theme({
    "markdown.code": "cyan", "markdown.item.number": "default", "markdown.item.bullet": "default",
    "markdown.hr": "dim", "markdown.block_quote": "dim italic",
})
# Explicit text colours, so diffs stay readable on light terminals too.
DIFF_STYLES = {"+": "#d7f5dc on #1d4428", "-": "#f7d9dc on #5a2329", " ": "dim"}
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class PlainHeading(Heading):
    """Left aligned and bold, instead of Rich's centred boxes."""

    def __rich_console__(self, console, options):
        self.text.justify = "left"
        self.text.stylize("bold underline" if self.tag == "h1" else "bold")
        yield self.text


class ReplyMarkdown(Markdown):
    elements = {**Markdown.elements, "heading_open": PlainHeading}


def split_blocks(text: str) -> tuple[str, str]:
    """Split streamed Markdown into (finished blocks, the part still growing)."""
    cut = offset = 0
    fence = ""
    blank = False
    for line in text.splitlines(keepends=True):
        match = _FENCE.match(line)
        if blank and not fence and line.strip() and not line[0].isspace():
            cut = offset
        if match and not fence:
            fence = match.group(1)
        elif match and match.group(1).startswith(fence) and not line.strip().strip(fence[0]):
            fence = ""
        blank = not line.strip()
        offset += len(line)
    return text[:cut], text[cut:]


def plural(count: int, word: str) -> str:
    ending = "" if count == 1 else "es" if word.endswith("ch") else "s"
    return f"{count} {word}{ending}"


class Activity:
    """The live area while Kode works: a spinner above the input box."""

    def __init__(self, ui: "UI", label: str = "Working"):
        self.ui = ui
        self.console = ui.console
        self.label = label
        self.detail = ""
        self.room = 3  # rows available above the spinner
        self.pieces = 0  # Ollama streams about one token at a time
        self.started = time.monotonic()
        self.live = None
        if ui.console.is_terminal:
            self.live = Live(get_renderable=self._render, console=ui.console, transient=True, refresh_per_second=10)

    @contextmanager
    def running(self):
        with self.ui.listener.listening() if self.ui.listener else nullcontext():
            if self.live:
                self.live.start()
            try:
                yield self
            finally:
                self.finish()
                if self.live:
                    self.live.stop()

    def finish(self):
        pass

    def body(self) -> list:
        """Lines shown above the spinner."""
        return [Text(fit(f"  ⎿  {self.detail}", self.console.width - 1), style="dim")] if self.detail else []

    def _render(self):
        elapsed = time.monotonic() - self.started
        spinner = Text(f"{SPINNER[int(elapsed * 8) % len(SPINNER)]} {self.label}… ", style=ACCENT)
        tokens = f" · ↓ {self.pieces} tokens" if self.pieces else ""
        spinner.append(f"({int(elapsed)}s{tokens} · esc to interrupt)", style="dim")
        box = self._box()
        # Whatever happens above it, the box always stays whole.
        self.room = max(3, self.console.height - len(box) - 4)
        return Group(*self.body(), spinner, *box)

    def _box(self) -> list:
        listener = self.ui.listener
        if not listener:
            return []
        width = self.console.width - 1
        queued = [Text(fit(f"  > {q.splitlines()[0]}  (queued)", width), style="dim") for q in listener.queue]
        rows, _ = listener.editor.view(caret=True)
        return [Text(), *queued, *map(Text.from_ansi, rows)]


class ReplyView(Activity):
    """Shows a reply as it streams: finished blocks scroll away, the rest stays live."""

    def __init__(self, ui: "UI"):
        self.show_text = ui.interactive
        self.tail = self.thoughts = ""
        self.printed = False
        self.thinking_since = 0.0
        super().__init__(ui)  # last, because creating the live area draws it once

    def _lines(self, text: str) -> list:
        """Rendered Markdown without outer blank lines, hanging off a bullet."""
        options = self.console.options.update(width=max(20, self.console.width - 3))
        lines = self.console.render_lines(ReplyMarkdown(clean(text), code_theme="ansi_dark"), options)
        blank = [not "".join(s.text for s in line).strip() for line in lines]
        while blank and blank[-1]:
            lines.pop()
            blank.pop()
        while blank and blank[0]:
            lines.pop(0)
            blank.pop(0)
        return [
            [Segment("● " if i == 0 and not self.printed else "  "), *line] for i, line in enumerate(lines)
        ]

    @staticmethod
    def _joined(lines: list) -> Segments:
        return Segments([s for line in lines for s in (*line, Segment.line())])

    def body(self) -> list:
        if self.thinking_since:
            text = Text(clean(self.thoughts[-2000:]).strip(), style="dim italic")
            width = self.console.options.update(width=max(20, self.console.width - 3))
            return [self._joined([[Segment("  "), *line] for line in self.console.render_lines(text, width)[-5:]])]
        if self.tail.strip() and self.show_text:
            gap = [Text()] if self.printed else []
            return [*gap, self._joined(self._lines(self.tail)[-self.room:]), Text()]
        return []

    def _print(self, text: str):
        if text.strip() and self.show_text:
            if self.printed:
                self.console.print()
            self.console.print(self._joined(self._lines(text)), end="")
            self.printed = True

    def _end_thinking(self):
        if self.thinking_since:
            seconds = time.monotonic() - self.thinking_since
            self.thinking_since = 0.0
            self.label = "Working"
            if seconds >= 1:
                self.console.print(Text(f"∴ Thought for {seconds:.0f}s (/thoughts to read)\n", style="dim italic"))

    def finish(self):
        self._end_thinking()
        text, self.tail = self.tail, ""
        self._print(text)
        if self.printed:
            self.console.print()

    def thinking(self, text: str):
        self.thinking_since = self.thinking_since or time.monotonic()
        self.label = "Thinking"
        self.thoughts += text
        self.pieces += 1

    def content(self, text: str):
        self._end_thinking()
        self.pieces += 1
        done, self.tail = split_blocks(self.tail + text)
        self._print(done)


class UI:
    """With interactive=False (kode -p), activity goes to stderr and nothing is asked."""

    def __init__(self, interactive: bool = True):
        self.interactive = interactive
        self.console = Console(stderr=not interactive, highlight=False, theme=THEME)
        self.keyboard = Keyboard() if interactive else None
        self.status_line: Callable[[], Status] = Status
        self.editor = Editor(self.keyboard, status=lambda: self.status_line()) if interactive else None
        self.listener = Listener(self.keyboard, self.editor) if interactive else None
        self.opened = ""  # the tool call whose header is on screen, waiting for its result

    # -- messages ------------------------------------------------------------

    def say(self, text="", style=""):
        self.console.print(Text(clean(text), style=style))

    def note(self, text: str):
        self.say(text, "dim")

    def error(self, text: str):
        self.say(f"● {text}", "red")

    def result(self, text: str, style: str = "dim"):
        """Text under a header, joined to it by a corner."""
        lines = clean(text).split("\n")
        out = Text("\n".join(("  ⎿  " if i == 0 else "     ") + line for i, line in enumerate(lines)), style=style)
        self.console.print(out)

    def markdown(self, text: str):
        ReplyView(self)._print(text)

    def user(self, text: str):
        """Echo a sent message into the conversation."""
        lines = visible(text).replace("\\x0a", "\n").split("\n")
        width = self.console.width - 1
        rows = [part for line in lines for part in layout(line, 0, max(8, width - 4))[0]]
        body = [("> " if i == 0 else "  ") + row for i, row in enumerate(rows)]
        self.console.print()
        for row in frame(body, [], width):
            self.console.print(Text.from_ansi(row))
        self.console.print()

    def stopped(self):
        if not self.opened:
            self.console.print()
        self.result("Interrupted. What should Kode do instead?", "red")
        self.opened = ""

    def reply(self):
        return ReplyView(self).running()

    def status(self, text: str):
        return Activity(self, text).running()

    # -- tools ---------------------------------------------------------------

    def _open(self, title: str, style: str = ""):
        if self.opened == title:
            return
        self.opened = title
        name, _, rest = visible(title).partition("(")
        text = Text("● ", style=style or "default")
        text.append(name, style="bold default")
        text.append(f"({rest}" if rest else "", style="default")
        self.console.print(text)

    def _close(self):
        self.opened = ""
        self.console.print()

    def diff(self, diff: str, limit: int = 60):
        """A diff with line numbers and coloured rows."""
        rows, old, new = [], 0, 0
        for line in clean(diff).split("\n"):
            hunk = _HUNK.match(line)
            if line.startswith("+++ b/") or not line:
                continue
            if line.startswith("--- a/"):
                rows.append(("file", "", line[6:]))
            elif hunk:
                if old:
                    rows.append(("gap", "", "⋯"))
                old, new = int(hunk.group(1)), int(hunk.group(2))
            else:
                mark = line[0]
                rows.append((mark, str(old if mark == "-" else new), line[1:]))
                old += mark != "+"
                new += mark != "-"
        files = sum(kind == "file" for kind, _, _ in rows)
        digits = max((len(number) for _, number, _ in rows), default=1)
        width = max(20, self.console.width - 7)
        shown = 0
        for kind, number, text in rows:
            if kind == "file":
                if files > 1:
                    self.console.print(Text(f"     {text}", style="bold"))
                continue
            if shown == limit:
                self.note(f"     … {len(rows) - files - limit} more lines")
                break
            shown += 1
            row = Text(f"{number:>{digits}} {kind if kind in '+-' else ' '} {text}",
                       style=DIFF_STYLES.get(kind, "dim"))
            for part in row.wrap(self.console, width, overflow="fold", tab_size=4) or [row]:
                if kind in "+-":
                    part.append(" " * (width - part.cell_len))
                self.console.print(Text("     ").append_text(part))

    def _edit(self, action, limit: int):
        body = [line for line in action.diff.split("\n")[2:]]
        added = sum(line.startswith("+") for line in body)
        removed = sum(line.startswith("-") for line in body)
        parts = [f"{plural(added, 'line')} added"] * bool(added) + [f"{plural(removed, 'line')} removed"] * bool(removed)
        self.result(", ".join(parts) or "Empty file")
        self.diff(action.diff, limit)

    @contextmanager
    def running(self, action):
        if action.kind != "shell":
            yield lambda line: None
            return
        self._open(action.title)
        view = Activity(self, "Running")

        def progress(line: str):
            view.detail = line

        with view.running():
            yield progress

    def tool_done(self, action, result: str):
        previewed = self.opened == action.title
        failed = action.kind == "shell" and result.split("\n")[-1].startswith(("[exit code", "[stopped"))
        self._open(action.title, "blue" if action.kind == "read" else "green")
        lines = clean(result).split("\n")
        if action.kind == "read":
            if result.startswith("No ") or result.startswith("[the file is empty"):
                self.result(result.strip("[]"))
            else:
                self.result(f"{action.verb} {plural(len(lines), action.unit)}")
        elif action.kind == "edit":
            if not previewed:
                self._edit(action, 40)
            if len(lines) > 1:  # a syntax warning
                self.result(lines[1], "yellow")
        else:
            hidden = len(lines) - 6
            shown = [f"… {hidden} more lines", *lines[-6:]] if hidden > 1 else lines
            self.result("\n".join(shown), "red" if failed else "dim")
        self._close()

    def tool_failed(self, title: str, reason: str):
        self._open(title, "red")
        self.result(reason.split("\n")[0][:300], "red")
        self._close()

    # -- questions -----------------------------------------------------------

    def choose(self, question: str, options: list[str], hint: str = "", selected: int = 0) -> int | None:
        return choose(self.keyboard, question, options, hint, selected, self.status_line().right)

    def confirm(self, question: str) -> bool:
        return self.interactive and self.choose(question, ["Yes", "No"]) == 0

    def approve(self, action) -> Decision:
        if not self.interactive:
            self.note("Needs approval. Allow it with --mode edits or --mode yolo.")
            return Decision(False)
        # The proposal stays on screen, so afterwards only its outcome is added.
        self._open(action.title)
        if action.kind == "edit":
            self._edit(action, 200)
            question = "Make this edit?"
            always = "Yes, and allow all edits this session"
        else:
            question = "Run this command?"
            rule, prefix = approval_rule(action.command)
            always = f"Yes, and don't ask again for: {visible(rule)} …" if prefix else \
                "Yes, and don't ask again for this exact command"
        answer = self.choose(question, ["Yes", always, "No, and tell Kode what to do instead"])
        if answer in (0, 1):
            return Decision(True, always=answer == 1)
        if answer is None:
            return Decision(False)
        try:
            feedback = Editor(
                self.keyboard, status=self.status_line, placeholder="What should Kode do instead?"
            ).read()
        except EOFError:
            feedback = ""
        if feedback:
            self.result(f"You said: {feedback}", "default")
        return Decision(False, feedback=feedback)

    def clear_screen(self):
        if self.console.is_terminal:
            sys.stdout.write("\x1b[2J\x1b[3J\x1b[H")
            sys.stdout.flush()

    @property
    def width(self) -> int:
        return shutil.get_terminal_size().columns
