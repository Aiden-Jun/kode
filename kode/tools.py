"""The tools offered to the model.

prepare() validates a call and returns an Action describing what it would do,
so the permission check and the preview happen before anything changes.
Results are plain text: JSON escaping wastes tokens and confuses small models.
"""

import difflib
import fnmatch
import json
import os
import re
import signal
import subprocess
import tempfile
import time
import warnings
from dataclasses import dataclass
from typing import Callable

from .matching import MatchError, replace
from .outline import definitions
from .text import clean, clip_middle

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", "target",
    ".idea", ".vscode", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".next",
}
MAX_FILE_BYTES = 5_000_000
MAX_COMMAND_OUTPUT = 20_000_000


class ToolError(Exception):
    """Reported to the model so it can correct itself."""


@dataclass
class Action:
    kind: str  # "read", "edit" or "shell"
    title: str  # e.g. "Read(main.py)"
    run: Callable[[], str]
    diff: str = ""
    command: str = ""
    verb: str = ""  # for "Read 12 lines"
    unit: str = "line"


def _tool(name, description, required, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in params.items()},
                "required": required,
            },
        },
    }


SCHEMAS = [
    _tool(
        "read_file", "Read a text file. Long files come in parts.", ["path"],
        path=("string", "File path"),
        start_line=("integer", "First line to read"),
        end_line=("integer", "Last line to read"),
    ),
    _tool(
        "list_files", "List project files, optionally only those matching a glob.", [],
        path=("string", "Directory to list, default is the whole project"),
        pattern=("string", "Glob such as *.py"),
    ),
    _tool(
        "search", "Search file contents with a regular expression. Returns path:line: text.", ["pattern"],
        pattern=("string", "Regular expression"),
        path=("string", "File or directory to search in"),
    ),
    _tool(
        "edit_file", "Replace text in an existing file.", ["path", "old_str", "new_str"],
        path=("string", "File path"),
        old_str=("string", "Text to replace, copied exactly from the file, with enough lines to be unique"),
        new_str=("string", "Replacement text"),
        replace_all=("boolean", "Replace every occurrence"),
    ),
    _tool(
        "write_file", "Create a new file, or completely overwrite one you have read.", ["path", "content"],
        path=("string", "File path"),
        content=("string", "The complete file content"),
    ),
    _tool(
        "run_command",
        "Run a shell command in the project directory. No interactive input. "
        "Background processes stop when the command ends.",
        ["command"],
        command=("string", "Shell command"),
        timeout=("integer", "Seconds to allow"),
    ),
]
NAMES = {s["function"]["name"] for s in SCHEMAS}
WRITE_TOOLS = {"edit_file", "write_file"}

_ALIASES = {
    "path": ("file_path", "filepath", "filename", "file", "directory", "dir"),
    "old_str": ("old_string", "old_text", "old"),
    "new_str": ("new_string", "new_text", "new", "replacement"),
    "content": ("contents", "text", "file_content"),
    "command": ("cmd", "shell_command"),
    "pattern": ("query", "regex", "glob"),
    "start_line": ("start", "offset"),
    "end_line": ("end",),
}


def normalize(name: str, args) -> dict:
    """Accept common wrong argument names and types, and reject the rest clearly."""
    schema = next((s["function"]["parameters"] for s in SCHEMAS if s["function"]["name"] == name), None)
    if schema is None:
        raise ToolError(f"There is no tool named '{name}'. Available: {', '.join(sorted(NAMES))}.")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    if not isinstance(args, dict):
        raise ToolError("The arguments must be a JSON object.")

    result = {}
    for key, spec in schema["properties"].items():
        value = next((args[k] for k in (key, *_ALIASES.get(key, ())) if args.get(k) is not None), None)
        if value is None:
            if key in schema["required"]:
                raise ToolError(f"{name} needs the argument '{key}'.")
            continue
        kind = spec["type"]
        try:
            if kind == "integer":
                value = int(value)
            elif kind == "boolean":
                value = value if isinstance(value, bool) else str(value).lower() in ("true", "1", "yes")
            elif not isinstance(value, str):
                # A model writing a JSON file may pass the object itself.
                value = json.dumps(value, indent=2)
        except (TypeError, ValueError):
            raise ToolError(f"'{key}' must be of type {kind}.") from None
        result[key] = value
    return result


def describe(name: str, args) -> str:
    """A title for a call that couldn't be prepared."""
    label = {"read_file": "Read", "list_files": "List", "search": "Search", "edit_file": "Update",
             "write_file": "Write", "run_command": "Bash"}.get(name, name)
    args = args if isinstance(args, dict) else {}
    subject = next((str(args[k]) for k in ("command", "pattern", "path", *_ALIASES["path"]) if args.get(k)), "")
    return f"{label}({subject[:200]})"


def unified_diff(before: str, after: str, path: str) -> str:
    lines = difflib.unified_diff(
        before.splitlines(), after.splitlines(), f"a/{path}", f"b/{path}", lineterm=""
    )
    return "\n".join(lines)


def _syntax_problem(path: str, content: str) -> str:
    """Tell the model at once when an edit broke the file."""
    try:
        if path.endswith(".py"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compile(content, path, "exec", dont_inherit=True)
        elif path.endswith(".json"):
            json.loads(content)
    except SyntaxError as e:
        return f"\nWarning: the file now has a syntax error on line {e.lineno}: {e.msg}. Fix it."
    except (ValueError, RecursionError, MemoryError) as e:
        return f"\nWarning: the file is not valid now: {e}. Fix it."
    return ""


class Toolbox:
    def __init__(self, root: str, output_limit: int = 14000, command_timeout: int = 120):
        self.root = os.path.realpath(root)
        self.output_limit = output_limit  # characters per result, set from the context size
        self.command_timeout = command_timeout
        self.on_output: Callable[[str], None] = lambda line: None  # live command output
        self.seen: set[str] = set()  # files the model has read or written
        self.turns: list[dict[str, list]] = []  # per request: path -> [before, after]
        self.originals: dict[str, str | None] = {}  # content before Kode first touched it
        self.edits = 0  # successful file changes so far
        self.outputs: dict[str, str] = {}  # long command output, readable as "output:1"

    # -- paths ---------------------------------------------------------------

    def resolve(self, path: str) -> str:
        if "\0" in path:
            raise ToolError("Invalid path.")
        full = os.path.realpath(os.path.join(self.root, path))
        if full != self.root and not full.startswith(self.root.rstrip(os.sep) + os.sep):
            raise ToolError(f"{path} is outside the project. Use paths relative to the project directory.")
        return full

    def rel(self, full: str) -> str:
        return os.path.relpath(full, self.root)

    def _read(self, full: str) -> str:
        """File content with its line endings intact."""
        path = self.rel(full)
        if os.path.isdir(full):
            raise ToolError(f"{path} is a directory. Use list_files.")
        if not os.path.exists(full):
            name = os.path.basename(full)
            similar = [f for f in self.files() if os.path.basename(f) == name][:3]
            hint = f" Did you mean {' or '.join(similar)}?" if similar else ""
            raise ToolError(f"{path} does not exist.{hint}")
        if not os.path.isfile(full):
            raise ToolError(f"{path} is not a regular file.")
        try:
            if os.path.getsize(full) > MAX_FILE_BYTES:
                raise ToolError(f"{path} is too large to open.")
            with open(full, encoding="utf-8", newline="") as f:
                content = f.read()
        except UnicodeDecodeError:
            raise ToolError(f"{path} is not a UTF-8 text file.") from None
        except OSError as e:
            raise ToolError(f"Can't read {path}: {e.strerror}") from None
        if "\0" in content:
            raise ToolError(f"{path} is a binary file.")
        return content

    def files(self, under: str = "") -> list[str]:
        """Project files relative to the root, honouring .gitignore when there is one."""
        start = self.resolve(under or ".")
        if os.path.isfile(start):
            return [self.rel(start)]
        try:
            out = subprocess.run(
                ["git", "ls-files", "-coz", "--exclude-standard"],
                cwd=start, capture_output=True, timeout=20, stdin=subprocess.DEVNULL,
            )
            if out.returncode == 0:
                names = {os.path.join(start, n) for n in os.fsdecode(out.stdout).split("\0") if n}
                found = [self.rel(n) for n in names if os.path.isfile(n)]
                if found:
                    return sorted(found)
        except (OSError, subprocess.TimeoutExpired):
            pass
        found = []
        for folder, dirs, names in os.walk(start):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            found += [self.rel(os.path.join(folder, n)) for n in names if n != ".DS_Store"]
            if len(found) > 20000:
                break
        return sorted(found)

    # -- saved command output --------------------------------------------------

    def keep_output(self, text: str) -> str:
        """Save output that is being shortened. Returns the path that reads it back."""
        name = f"output:{int(next(reversed(self.outputs), 'output:0').split(':')[1]) + 1}"
        self.outputs[name] = text
        while len(self.outputs) > 50:
            del self.outputs[next(iter(self.outputs))]
        return name

    def _saved(self, path: str) -> str | None:
        if not re.fullmatch(r"output:\d+", path):
            return None
        if path not in self.outputs:
            raise ToolError(f"{path} is no longer available. Run the command again.")
        return self.outputs[path]

    # -- dispatch ------------------------------------------------------------

    def prepare(self, name: str, args) -> Action:
        args = normalize(name, args)  # also rejects unknown tool names
        return getattr(self, f"_{name}")(**args)

    def _limited(self, lines: list[str], more: str) -> str:
        """Join as many lines as fit; `more` describes how to get the rest."""
        kept, used = [], 0
        for line in lines:
            line = line if len(line) <= 500 else line[:500] + " [line cut]"
            if used + len(line) > self.output_limit:
                return "\n".join(kept) + f"\n[{len(lines) - len(kept)} more. {more}]"
            kept.append(line)
            used += len(line) + 1
        return "\n".join(kept)

    # -- reading -------------------------------------------------------------

    def _read_file(self, path, start_line=None, end_line=None) -> Action:
        saved = self._saved(path)
        full = path if saved is not None else self.resolve(path)

        def run():
            content = saved if saved is not None else self._read(full)
            lines = content.replace("\r\n", "\n").split("\n")
            if lines[-1] == "":
                lines.pop()
            total = len(lines)
            self.seen.add(full)
            if not total:
                return "[the file is empty]"
            start = max(1, start_line or 1)
            end = min(total, end_line or total)
            if start > total:
                raise ToolError(f"The file has only {total} lines.")
            if end < start:
                raise ToolError("end_line is before start_line.")
            kept, used = [], 0
            for line in lines[start - 1 : end]:
                if kept and used + len(line) > self.output_limit:
                    break
                kept.append(clip_middle(line, self.output_limit))
                used += len(line) + 1
            last = start + len(kept) - 1
            text = "\n".join(kept)
            if start == 1 and last == total:
                return text
            hint = f" Continue with start_line={last + 1}." if last < end else ""
            below = [f"{n}: {code}" for n, _, code in definitions(full, lines) if n > last] if hint else []
            more = "\n[defined further down]\n" + "\n".join(below[:25]) if below else ""
            return f"[lines {start}-{last} of {total}.{hint}]\n{text}{more}"

        span = f", from line {start_line}" if start_line else ""
        name = path if saved is not None else self.rel(full)
        return Action("read", f"Read({name}{span})", run, verb="Read")

    def _list_files(self, path="", pattern="") -> Action:
        full = self.resolve(path or ".")
        if not os.path.exists(full):
            raise ToolError(f"{path} does not exist.")

        def run():
            names = self.files(path)
            if pattern:
                names = [
                    n for n in names
                    if fnmatch.fnmatch(n, pattern) or fnmatch.fnmatch(os.path.basename(n), pattern)
                    or fnmatch.fnmatch(n, pattern.replace("**/", ""))
                ]
            return self._limited(names, "Use path or pattern to narrow it down.") or "No files found."

        where = os.path.join(self.rel(full), pattern) if path or not pattern else pattern
        return Action("read", f"List({where})", run, verb="Found", unit="file")

    def _search(self, pattern, path="") -> Action:
        saved = self._saved(path)
        if saved is None and not os.path.exists(self.resolve(path or ".")):
            raise ToolError(f"{path} does not exist.")
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))  # probably meant literally, e.g. "foo("

        def run():
            hits = []
            for name in [path] if saved is not None else self.files(path):
                try:
                    content = saved if saved is not None else self._read(self.resolve(name))
                except ToolError:
                    continue  # binary, huge, unreadable, or a link out of the project
                for number, line in enumerate(content.splitlines(), 1):
                    if regex.search(line):
                        hits.append(f"{name}:{number}: {line.strip()[:200]}")
                if len(hits) >= 500:
                    break
            return self._limited(hits, "Use a narrower pattern or path.") or "No matches."

        where = f", in {path}" if path else ""
        return Action("read", f"Search({pattern}{where})", run, verb="Found", unit="match")

    # -- writing -------------------------------------------------------------

    def _change(self, full: str, before: str | None, after: str, verb: str) -> Action:
        path = self.rel(full)
        if ".git" in path.split(os.sep):
            raise ToolError("Files inside .git can't be changed.")

        def run():
            current = self._read(full) if os.path.exists(full) else None
            if current != before:
                raise ToolError(f"{path} changed in the meantime. Read it again.")
            try:
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8", newline="") as f:
                    f.write(after)
            except (OSError, UnicodeEncodeError) as e:
                raise ToolError(f"Can't write {path}: {e}") from None
            self.edits += 1
            self.seen.add(full)
            self.originals.setdefault(full, before)
            if not self.turns:
                self.turns.append({})
            self.turns[-1].setdefault(full, [before, after])[1] = after
            return f"{verb} {path}." + _syntax_problem(full, after)

        title = f"{'Update' if verb == 'Edited' else 'Write'}({path})"
        return Action("edit", title, run, diff=unified_diff(before or "", after, path))

    def _edit_file(self, path, old_str, new_str, replace_all=False) -> Action:
        full = self.resolve(path)
        before = self._read(full)
        if not old_str:
            raise ToolError("old_str is empty. To create or fill a file, use write_file.")
        # Models write \n, so match in \n and restore Windows endings afterwards.
        crlf = "\r\n" in before
        content = before.replace("\r\n", "\n")
        old_str, new_str = old_str.replace("\r\n", "\n"), new_str.replace("\r\n", "\n")
        if old_str == new_str:
            raise ToolError("old_str and new_str are identical, so nothing would change.")
        try:
            after = replace(content, old_str, new_str, replace_all)
        except MatchError as e:
            raise ToolError(str(e)) from None
        if after == content:
            raise ToolError("The edit would not change the file.")
        return self._change(full, before, after.replace("\n", "\r\n") if crlf else after, "Edited")

    def _write_file(self, path, content) -> Action:
        full = self.resolve(path)
        if full == self.root:
            raise ToolError("path must name a file.")
        if not os.path.lexists(full):
            return self._change(full, None, content, "Created")
        before = self._read(full)
        if before and full not in self.seen:
            raise ToolError(f"{path} already exists. Read it first, then prefer edit_file for changes.")
        if before == content:
            raise ToolError("The file already has exactly this content.")
        return self._change(full, before, content, "Rewrote")

    # -- undo ----------------------------------------------------------------

    def begin_turn(self):
        if not self.turns or self.turns[-1]:
            self.turns.append({})

    def undo(self) -> tuple[list[str], list[str]]:
        """Revert the last request's file edits. Returns (restored, skipped)."""
        while self.turns and not self.turns[-1]:
            self.turns.pop()
        restored, skipped = [], []
        for full, (before, after) in (self.turns.pop() if self.turns else {}).items():
            try:
                if self._read(full) != after:  # changed since; don't destroy that work
                    raise ToolError("changed")
                if before is None:
                    os.remove(full)
                else:
                    with open(full, "w", encoding="utf-8", newline="") as f:
                        f.write(before)
                restored.append(self.rel(full))
            except (ToolError, OSError):
                skipped.append(self.rel(full))
        return restored, skipped

    def session_diff(self) -> str:
        parts = []
        for full, before in self.originals.items():
            try:
                now = self._read(full)
            except ToolError:
                now = ""
            parts.append(unified_diff(before or "", now, self.rel(full)))
        return "\n".join(p for p in parts if p)

    # -- shell ---------------------------------------------------------------

    def _run_command(self, command, timeout=None) -> Action:
        if not command.strip():
            raise ToolError("command is empty.")
        if "\0" in command:
            raise ToolError("command contains a null byte.")
        limit = min(max(1, timeout or self.command_timeout), 1800)
        return Action("shell", f"Bash({command})", lambda: self.shell(command, limit), command=command)

    def shell(self, command: str, timeout: int) -> str:
        env = {
            **os.environ, "PAGER": "cat", "GIT_PAGER": "cat", "GIT_TERMINAL_PROMPT": "0",
            "NO_COLOR": "1", "TERM": "dumb",
        }
        # Output goes to a file rather than a pipe: a background process holding
        # a pipe open would otherwise make us wait for it.
        with tempfile.TemporaryFile() as out:
            try:
                process = subprocess.Popen(
                    command, shell=True, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                )
            except OSError as e:
                raise ToolError(f"Can't run the command: {e}") from None
            fd, deadline, stopped, shown = out.fileno(), time.monotonic() + timeout, "", 0
            try:
                while True:
                    try:
                        process.wait(0.1)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    size = os.fstat(fd).st_size
                    if size != shown:
                        shown = size
                        lines = clean(os.pread(fd, 2000, max(0, size - 2000)).decode("utf-8", "replace"))
                        self.on_output(lines.strip().rsplit("\n", 1)[-1])
                    if time.monotonic() > deadline:
                        stopped = f"[stopped: no result after {timeout}s]"
                        break
                    if size > MAX_COMMAND_OUTPUT:
                        stopped = "[stopped: too much output]"
                        break
            finally:
                # Also runs on Ctrl-C, and clears up background children.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                process.wait()

            size = os.fstat(fd).st_size
            window = max(self.output_limit * 4, 2_000_000)
            raw = os.pread(fd, window, 0)
            if size > window:
                raw = raw[: window // 2] + b"\n[...]\n" + os.pread(fd, window // 2, size - window // 2)
        text = clean(raw.decode("utf-8", "replace")).strip()
        if len(text) > self.output_limit:
            name = self.keep_output(text)
            text = f"{clip_middle(text, self.output_limit)}\n[to see all of it: read_file or search with path={name}]"
        status = stopped or (f"[exit code {process.returncode}]" if process.returncode else "")
        return "\n".join(p for p in (text, status) if p) or "[no output, exit code 0]"
