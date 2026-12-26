"""Keyboard input: decoding keys, the input box, menus, and typing while Kode works."""

import codecs
import os
import re
import select
import shutil
import signal
import sys
import termios
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

from rich.cells import cell_len, set_cell_size

from .text import clean

ACCENT, DIM, BOLD = "35", "2", "1"
FILL = "\x1b[38;5;254;48;5;238m"  # 256 colours, because macOS Terminal may not support more
_CSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
_PASTE_START, _PASTE_END = b"\x1b[200~", b"\x1b[201~"

_SEQUENCES = {
    b"\x1b[A": "up", b"\x1b[B": "down", b"\x1b[C": "right", b"\x1b[D": "left",
    b"\x1bOA": "up", b"\x1bOB": "down", b"\x1bOC": "right", b"\x1bOD": "left",
    b"\x1b[H": "home", b"\x1b[F": "end", b"\x1bOH": "home", b"\x1bOF": "end",
    b"\x1b[1~": "home", b"\x1b[4~": "end", b"\x1b[3~": "delete", b"\x1b[Z": "shift-tab",
    b"\x1b[1;5C": "word-right", b"\x1b[1;5D": "word-left", b"\x1b[1;3C": "word-right",
    b"\x1b[1;3D": "word-left", b"\x1bf": "word-right", b"\x1bb": "word-left",
    b"\x1b\r": "newline", b"\x1b\n": "newline", b"\x1b[13;2u": "newline", b"\x1b[27;2;13~": "newline",
    b"\x1b\x7f": "delete-word",
}
_CONTROLS = {
    b"\r": "enter", b"\n": "newline", b"\t": "tab", b"\x7f": "backspace", b"\x08": "backspace",
    b"\x01": "home", b"\x05": "end", b"\x02": "left", b"\x06": "right", b"\x0b": "kill-end",
    b"\x15": "kill-start", b"\x17": "delete-word", b"\x03": "ctrl-c", b"\x04": "ctrl-d",
    b"\x0c": "ctrl-l", b"\x10": "up", b"\x0e": "down",
}


def paint(text: str, *codes: str) -> str:
    if os.environ.get("NO_COLOR"):
        return text
    return f"\x1b[{';'.join(codes)}m{text}\x1b[0m"


def fit(text: str, width: int) -> str:
    """Cut plain text to a width in terminal cells."""
    return text if cell_len(text) <= width else set_cell_size(text, max(0, width - 1)) + "…"


class Keyboard:
    """Reads keys as ("key", name), ("text", character) or ("paste", text)."""

    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.buffer = b""

    @contextmanager
    def raw(self, signals: bool = False):
        """Keys arrive one by one, unechoed. With signals, ctrl-c still interrupts."""
        saved = termios.tcgetattr(self.fd)
        mode = termios.tcgetattr(self.fd)
        mode[0] &= ~(termios.ICRNL | termios.INLCR | termios.IXON)
        mode[3] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN | (0 if signals else termios.ISIG))
        mode[6][termios.VMIN], mode[6][termios.VTIME] = 1, 0
        try:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, mode)
            os.write(sys.stdout.fileno(), b"\x1b[?2004h")  # mark pastes
            yield
        finally:
            os.write(sys.stdout.fileno(), b"\x1b[?2004l")
            termios.tcsetattr(self.fd, termios.TCSADRAIN, saved)

    def discard(self):
        self.buffer = b""
        termios.tcflush(self.fd, termios.TCIFLUSH)

    def _fill(self, timeout: float) -> bool:
        if not select.select([self.fd], [], [], timeout)[0]:
            return False
        data = os.read(self.fd, 4096)
        if not data:
            raise EOFError
        self.buffer += data
        return True

    def _take(self, size: int) -> bytes:
        taken, self.buffer = self.buffer[:size], self.buffer[size:]
        return taken

    def read(self, timeout: float) -> tuple[str, str] | None:
        if not self.buffer and not self._fill(timeout):
            return None
        if self.buffer[:1] == b"\x1b":
            return self._escape()
        first = self.buffer[0]
        if first < 32 or first == 127:
            return ("key", _CONTROLS.get(self._take(1), ""))
        size = 1 if first < 0xC0 else 2 if first < 0xE0 else 3 if first < 0xF0 else 4
        while len(self.buffer) < size and self._fill(0.05):
            pass
        return ("text", clean(self._take(size).decode("utf-8", "replace")))

    def _escape(self) -> tuple[str, str]:
        # A lone Esc and the start of a sequence look the same until more arrives.
        if len(self.buffer) == 1 and not self._fill(0.05):
            self._take(1)
            return ("key", "esc")
        if self.buffer.startswith(b"\x1b["):
            while not (match := _CSI.match(self.buffer)):
                if len(self.buffer) > 64 or not self._fill(0.05):
                    self._take(2)
                    return ("key", "")
            sequence = self._take(match.end())
            if sequence == _PASTE_START:
                while _PASTE_END not in self.buffer and self._fill(2):
                    pass
                pasted, _, self.buffer = self.buffer.partition(_PASTE_END)
                text = codecs.decode(pasted, "utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
                return ("paste", clean(text).replace("\t", "    "))
            return ("key", _SEQUENCES.get(sequence, ""))
        if self.buffer.startswith(b"\x1b\x1b"):
            self._take(1)
            return ("key", "esc")
        size = 3 if self.buffer.startswith(b"\x1bO") else 2
        return ("key", _SEQUENCES.get(self._take(size), ""))


class Screen:
    """A block of lines at the bottom of the terminal that can be redrawn in place."""

    def __init__(self):
        self.cursor_row = 0

    def draw(self, rows: list[str], cursor: tuple[int, int] | None = None):
        row, column = cursor or (len(rows) - 1, 0)
        out = self._home() + "\r\n".join(rows)
        if len(rows) - 1 - row:
            out += f"\x1b[{len(rows) - 1 - row}A"
        out += "\r" + (f"\x1b[{column}C" if column else "")
        out += "\x1b[?25h" if cursor else "\x1b[?25l"
        self.cursor_row = row
        self._write(out)

    def _home(self) -> str:
        return "\r" + (f"\x1b[{self.cursor_row}A" if self.cursor_row else "") + "\x1b[J"

    def clear(self):
        self._write(self._home() + "\x1b[?25h")
        self.cursor_row = 0

    @staticmethod
    def _write(text: str):
        sys.stdout.write(text)
        sys.stdout.flush()


@dataclass
class Completion:
    insert: str
    label: str
    about: str = ""
    submit: bool = False  # Enter runs it straight away


@dataclass
class Status:
    """The line under the input box."""

    left: str = ""
    right: str = ""
    style: str = DIM


def status_row(status: Status, width: int) -> str:
    right = fit(status.right, width // 2)
    left = fit(status.left, max(0, width - cell_len(right) - 5))
    gap = " " * max(1, width - 4 - cell_len(left) - cell_len(right))
    return "  " + paint(left, status.style) + gap + paint(right, DIM)


def layout(text: str, cursor: int, width: int) -> tuple[list[str], tuple[int, int]]:
    """Wrap text to a width and locate the cursor in it."""
    rows, used, at = [""], 0, (0, 0)
    for i, char in enumerate(text):
        size = 0 if char == "\n" else cell_len(char)
        if used + size > width:
            rows.append("")
            used = 0
        if i == cursor:
            at = (len(rows) - 1, used)
        if char == "\n":
            rows.append("")
            used = 0
        else:
            rows[-1] += char
            used += size
    if cursor >= len(text):
        if used >= width:
            rows.append("")
            used = 0
        at = (len(rows) - 1, used)
    return rows, at


def window(count: int, selected: int, size: int) -> range:
    """The slice of a long menu that keeps the selection visible."""
    start = max(0, min(selected - size // 2, count - size))
    return range(start, min(count, start + size))


def fill(row: str, width: int) -> str:
    """Put a row on the box's background. Text colour is set too, for light terminals."""
    if os.environ.get("NO_COLOR"):
        return row
    row += " " * (width - cell_len(clean(row)))
    # Styled pieces end with a full reset, so the background has to be picked up again.
    return FILL + row.replace("\x1b[0m", "\x1b[0m" + FILL) + "\x1b[0m"


def frame(body: list[str], below: list[str], width: int) -> list[str]:
    """The one shape everything at the bottom of the screen has: a filled block, then hints."""
    if os.environ.get("NO_COLOR"):
        edge = "─" * width  # without colours, only lines can set the box apart
        return [edge, *(f" {row}" for row in body), edge, *below]
    return [fill(row, width) for row in ("", *(f" {row}" for row in body), "")] + below


def with_caret(row: str, column: int) -> str:
    """Draw a cursor into a row, for when the terminal's own one is hidden."""
    at = used = 0
    while at < len(row) and used < column:
        used += cell_len(row[at])
        at += 1
    return f"{row[:at]}\x1b[7m{row[at:at + 1] or ' '}\x1b[0m{row[at + 1:]}"


@dataclass
class Editor:
    """The input box. The same one is used at the prompt and while Kode works."""

    keyboard: Keyboard
    history: list[str] = field(default_factory=list)
    complete: Callable[[str], tuple[int, list[Completion]]] = lambda text: (0, [])
    status: Callable[[], Status] = Status
    cycle_mode: Callable[[], None] = lambda: None
    shortcuts: list[tuple[str, str]] = field(default_factory=list)

    placeholder: str = ""

    def __post_init__(self):
        self.lock = threading.RLock()  # drawn and edited from different threads while Kode works
        self.screen = Screen()
        self.reset()

    def reset(self):
        self.text, self.cursor = "", 0
        self.pastes: dict[str, str] = {}
        self.position, self.draft = len(self.history), ""
        self.notice, self.help = "", False
        self.quitting = 0.0
        self.start, self.selected, self.matches = 0, 0, []

    def take(self) -> str:
        """The finished message, with collapsed pastes put back. Empties the box."""
        text = self.text
        for mark, pasted in self.pastes.items():
            text = text.replace(mark, pasted)
        self.reset()
        return text.strip()

    def handle(self, kind: str, value: str) -> bool:
        """Apply a key. True means the message is ready to take."""
        with self.lock:
            return self._handle(kind, value)

    def read(self) -> str:
        """Let the user write a message, continuing with whatever is in the box.
        Raises EOFError when they want to quit."""
        self.position = min(self.position, len(self.history)) if self.text else len(self.history)
        size = None
        with self.keyboard.raw():
            try:
                while True:
                    if size != shutil.get_terminal_size():
                        size = shutil.get_terminal_size()
                        self._draw()
                    key = self.keyboard.read(0.25)
                    if key is None:
                        if self.notice and time.monotonic() > self.quitting:
                            self.notice = ""
                            self._draw()
                        continue
                    if self.handle(*key):
                        return self.take()
                    self._draw()
            finally:
                self.screen.clear()

    # -- drawing -------------------------------------------------------------

    def _draw(self):
        rows, cursor = self.view()
        self.screen.draw(rows, cursor)

    def view(self, caret: bool = False) -> tuple[list[str], tuple[int, int]]:
        """The box as terminal rows, and where the cursor is."""
        with self.lock:
            columns, height = shutil.get_terminal_size()
            width = columns - 1
            rows, (row, column) = layout(self.text, self.cursor, max(8, width - 4))
            if caret:
                rows[row] = with_caret(rows[row], column)
            shown = window(len(rows), row, max(3, height - 14))
            body = [(paint(">", BOLD) + " " if i == 0 else "  ") + rows[i] for i in shown]
            if not self.text and self.placeholder:
                body[0] += paint(fit(self.placeholder, width - 5), DIM)
            return frame(body, self._below(width), width), (1 + row - shown.start, 3 + column)

    def _below(self, width: int) -> list[str]:
        if self.matches:
            size = min(28, max(cell_len(m.label) for m in self.matches) + 2)
            size = max(size, min(width - 4, max(cell_len(m.label) for m in self.matches if not m.about) + 2)) \
                if any(not m.about for m in self.matches) else size
            rows = []
            for i in window(len(self.matches), self.selected, 8):
                m = self.matches[i]
                label = fit(m.label, size)
                line = fit(label + " " * (size - cell_len(label)) + m.about, width - 2)
                rows.append("  " + paint(line, ACCENT if i == self.selected else DIM))
            return rows
        if self.help:
            return [paint(fit(f"  {key:<16} {about}", width), DIM) for key, about in self.shortcuts]
        if self.notice:
            return ["  " + paint(self.notice, DIM)]
        if self.text.startswith("!"):
            return [status_row(Status("shell command, runs without asking", self.status().right), width)]
        return [status_row(self.status(), width)]

    # -- editing -------------------------------------------------------------

    def _refresh(self):
        """Recompute the completion menu after the text changed."""
        self.selected = 0
        self.start, self.matches = self.complete(self.text[: self.cursor])

    def _insert(self, text: str):
        self.text = self.text[: self.cursor] + text + self.text[self.cursor :]
        self.cursor += len(text)

    def _erase(self, start: int, end: int):
        self.text = self.text[:start] + self.text[end:]
        self.cursor = start

    def _word(self, step: int) -> int:
        at = self.cursor
        if step < 0:
            return len(re.sub(r"\S+\s*$", "", self.text[:at]))
        return at + re.match(r"\s*\S*", self.text[at:]).end()

    def _line(self) -> tuple[int, int]:
        start = self.text.rfind("\n", 0, self.cursor) + 1
        end = self.text.find("\n", self.cursor)
        return start, len(self.text) if end < 0 else end

    def _accept(self) -> Completion:
        match = self.matches[self.selected]
        self.text = self.text[: self.start] + match.insert + self.text[self.cursor :]
        self.cursor = self.start + len(match.insert)
        return match

    def _vertical(self, step: int):
        if self.matches:
            self.selected = (self.selected + step) % len(self.matches)
            return
        start, end = self._line()
        column = self.cursor - start
        if step < 0 and start > 0:
            above = self.text.rfind("\n", 0, start - 1) + 1
            self.cursor = min(above + column, start - 1)
        elif step > 0 and end < len(self.text):
            below = self.text.find("\n", end + 1)
            self.cursor = min(end + 1 + column, len(self.text) if below < 0 else below)
        elif 0 <= self.position + step <= len(self.history):
            if self.position == len(self.history):
                self.draft = self.text
            self.position += step
            self.text = self.draft if self.position == len(self.history) else self.history[self.position]
            self.cursor = len(self.text)

    def _handle(self, kind: str, value: str) -> bool:
        """Apply a key. True means submit."""
        self.notice = ""
        if kind == "paste":
            if value.count("\n") >= 8:
                mark = f"[Pasted text #{len(self.pastes) + 1}, {value.count(chr(10)) + 1} lines]"
                self.pastes[mark] = value
                value = mark
            self._insert(value)
            self._refresh()
            return False
        if kind == "text":
            if value == "?" and not self.text and self.shortcuts:
                self.help = not self.help
                return False
            self.help = False
            self._insert(value)
            self._refresh()
            return False

        if value in ("up", "down"):
            self._vertical(-1 if value == "up" else 1)
            return False
        if value == "esc":
            self.matches, self.help = [], False
            return False
        if value == "shift-tab":
            self.cycle_mode()
            return False
        if value == "tab":
            if self.matches:
                self._accept()
                self._refresh()
            return False
        if value == "enter":
            if self.matches:
                submit = self._accept().submit
                self._refresh()
                return submit
            if self.text[: self.cursor].endswith("\\"):
                self._erase(self.cursor - 1, self.cursor)
                self._insert("\n")
                return False
            return bool(self.text.strip())
        if value == "ctrl-c":
            if self.text:
                self.text, self.cursor = "", 0
            elif time.monotonic() < self.quitting:
                raise EOFError
            else:
                self.quitting = time.monotonic() + 2
                self.notice = "Press ctrl-c again to exit"
            self.matches, self.help = [], False
            return False
        if value == "ctrl-d" and not self.text:
            raise EOFError

        start, end = self._line()
        moves = {"left": max(0, self.cursor - 1), "right": min(len(self.text), self.cursor + 1),
                 "home": start, "end": end, "word-left": self._word(-1), "word-right": self._word(1)}
        if value in moves:
            self.cursor = moves[value]
        elif value == "newline":
            self._insert("\n")
        elif value == "backspace" and self.cursor:
            # A collapsed paste disappears as a whole.
            before = self.text[: self.cursor]
            mark = next((m for m in self.pastes if before.endswith(m)), " ")
            self._erase(self.cursor - len(mark), self.cursor)
        elif value in ("delete", "ctrl-d"):
            self._erase(self.cursor, self.cursor + 1)
        elif value == "delete-word":
            self._erase(self._word(-1), self.cursor)
        elif value == "kill-start":
            self._erase(start, self.cursor)
        elif value == "kill-end":
            self._erase(self.cursor, end)
        elif value == "ctrl-l":
            sys.stdout.write("\x1b[2J\x1b[H")
            self.screen.cursor_row = 0
        self._refresh()
        return False


def choose(
    keyboard: Keyboard, question: str, options: list[str], hint: str = "", selected: int = 0, right: str = ""
) -> int | None:
    """An arrow-key menu in place of the input box. Returns the index, or None on Esc."""
    screen = Screen()
    keyboard.discard()  # keys pressed before the question appeared don't answer it
    with keyboard.raw():
        try:
            while True:
                columns, height = shutil.get_terminal_size()
                width = columns - 1
                body = [paint(fit(question, width - 2), BOLD)]
                for i in window(len(options), selected, max(3, height - 8)):
                    text = fit(f"{'>' if i == selected else ' '} {i + 1}. {options[i]}", width - 2)
                    body.append(paint(text, ACCENT) if i == selected else text)
                status = Status(hint or "enter to choose · esc to cancel", right)
                rows = ["", *frame(body, [status_row(status, width)], width)]
                screen.draw(rows)
                key = keyboard.read(0.5)
                if key is None:
                    continue
                kind, value = key
                if value == "up":
                    selected = (selected - 1) % len(options)
                elif value == "down":
                    selected = (selected + 1) % len(options)
                elif value == "enter":
                    return selected
                elif value == "esc":
                    return None
                elif value in ("ctrl-c", "ctrl-d"):
                    raise KeyboardInterrupt
                elif kind == "text" and value.isdecimal() and 1 <= int(value) <= min(9, len(options)):
                    return int(value) - 1
        finally:
            screen.clear()


class Listener:
    """Keeps the input box working while Kode does: Esc interrupts, messages are queued."""

    def __init__(self, keyboard: Keyboard, editor: Editor):
        self.keyboard = keyboard
        self.editor = editor
        self.queue: list[str] = []  # messages sent while Kode was busy
        self.active = False

    @contextmanager
    def listening(self):
        if self.active:
            yield
            return
        self.active = True
        stop = threading.Event()
        thread = threading.Thread(target=self._watch, args=(stop,), daemon=True)
        with self.keyboard.raw(signals=True):
            thread.start()
            try:
                yield
            finally:
                stop.set()
                thread.join()
                self.active = False

    def _watch(self, stop: threading.Event):
        while not stop.is_set():
            try:
                key = self.keyboard.read(0.05)
            except (OSError, EOFError):
                return
            if key is None or key[1] in ("ctrl-l", "ctrl-c"):
                continue
            if key == ("key", "esc") and not (self.editor.matches or self.editor.help):
                # Aimed at the main thread, so that it wakes from a blocking read.
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
                return
            try:
                if self.editor.handle(*key):
                    self.queue.append(self.editor.take())
            except EOFError:
                pass  # ctrl-d only quits at the prompt
