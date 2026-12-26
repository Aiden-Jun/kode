"""End to end: the real program against a fake Ollama server."""

import io
import json
import os
import pty
import select
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path

from kode.config import Config
from kode.terminal import Completion, Editor, Keyboard, frame, layout
from kode.text import clean
from kode.ui import split_blocks

from .helpers import call, ollama_server

REPO = Path(__file__).resolve().parent.parent


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.project = base / "project"
        self.project.mkdir()
        (self.project / "f.txt").write_text("hello\n")
        self.env = {**os.environ, "KODE_HOME": str(base / "home"), "PYTHONPATH": str(REPO), "TERM": "xterm-256color"}

    def kode(self, url, *args, stdin=""):
        return subprocess.run(
            [sys.executable, "-m", "kode", "--host", url, "-m", "fake", "-C", str(self.project), *args],
            env=self.env, input=stdin, capture_output=True, text=True, timeout=30,
        )

    def test_print_mode(self):
        with ollama_server([call("read_file", path="f.txt")], "It says **hello**") as (url, requests):
            result = self.kode(url, "-p", "summarise", stdin="piped text")
        self.assertEqual((result.returncode, result.stdout), (0, "It says **hello**\n"), result.stderr)
        self.assertIn("Read(f.txt)", result.stderr)
        self.assertIn("piped text", str(requests[0]["messages"]))
        self.assertEqual(requests[0]["options"]["num_ctx"], 16384)
        self.assertNotIn("think", requests[0])

    def test_print_mode_never_edits_unasked(self):
        with ollama_server([call("write_file", path="x", content="x")], "ok") as (url, _):
            self.kode(url, "-p", "go")
        self.assertFalse((self.project / "x").exists())
        with ollama_server([call("write_file", path="x", content="x")], "ok") as (url, _):
            self.kode(url, "-p", "go", "--mode", "edits")
        self.assertTrue((self.project / "x").exists())

    def test_continue(self):
        with ollama_server("one", "two") as (url, requests):
            self.kode(url, "-p", "first question")
            self.kode(url, "-c", "-p", "second question")
        self.assertIn("first question", str(requests[1]["messages"]))

    def test_errors_are_readable(self):
        with ollama_server() as (url, _):
            result = self.kode(url, "-p", "x", "-m", "missing")
            self.assertIn("ollama pull missing", result.stderr)
            self.assertEqual(result.returncode, 1)
        with ollama_server(capabilities=["completion"]) as (url, _):
            self.assertIn("doesn't support tool calling", self.kode(url, "-p", "x").stderr)
        result = self.kode("http://127.0.0.1:9", "-p", "x")
        self.assertIn("Can't reach Ollama", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    @contextmanager
    def terminal(self, url):
        """Runs Kode in a pseudo terminal. Yields (send, expect)."""
        pid, fd = pty.fork()
        if pid == 0:
            os.execve(sys.executable, [
                sys.executable, "-m", "kode", "--host", url, "-m", "fake", "-C", str(self.project),
            ], self.env)
        self.addCleanup(os.close, fd)
        seen = ""

        def expect(text):
            nonlocal seen
            deadline = time.monotonic() + 8
            while text not in clean(seen):
                if time.monotonic() > deadline:
                    self.fail(f"never saw {text!r} in:\n{clean(seen)}")
                if select.select([fd], [], [], 0.1)[0]:
                    seen += os.read(fd, 65536).decode("utf-8", "replace")
            seen = ""

        def send(keys):
            time.sleep(0.1)
            os.write(fd, keys.encode())

        expect("? for shortcuts")
        yield send, expect
        deadline = time.monotonic() + 5
        while select.select([fd], [], [], 0.4)[0]:  # until Kode is idle at the prompt
            data = os.read(fd, 65536)
            if not data or time.monotonic() > deadline:
                self.fail(f"Kode never became idle: {clean(data.decode('utf-8', 'replace'))[-600:]!r}")
        send("\x03")
        expect("again to exit")
        send("\x03")
        expect("Bye!")
        try:  # keep reading like a real terminal would, or Kode can't finish writing
            while select.select([fd], [], [], 5)[0] and os.read(fd, 65536):
                pass
        except OSError:
            pass  # closed: Kode has exited
        self.assertEqual(os.waitpid(pid, 0)[1], 0)

    def test_interactive_edit(self):
        edit = [call("edit_file", path="f.txt", old_str="hello", new_str="goodbye")]
        with ollama_server(edit, "# Done\n\nChanged it.\n", "Bye then") as (url, requests), \
                self.terminal(url) as (send, expect):
            send("change @f.t")
            expect("f.txt")
            send("\tplease\r")
            expect("tell Kode what to do instead")
            self.assertEqual((self.project / "f.txt").read_text(), "hello\n")
            send("1")
            expect("Changed it.")
            expect("context used")
            self.assertEqual((self.project / "f.txt").read_text(), "goodbye\n")
            self.assertIn("Content of f.txt:\nhello", str(requests[0]["messages"][-1]["content"]))
            send("/diff\r")
            expect("goodbye")
            send("/undo\r")
            expect("Reverted f.txt")
            self.assertEqual((self.project / "f.txt").read_text(), "hello\n")
            send("\x1b[200~line one\nline two\x1b[201~\r")
            expect("Bye then")
            self.assertEqual(requests[-1]["messages"][-1]["content"], "line one\nline two")
            send("/clear\r")
            expect("new conversation")
            send("/resume\r")
            expect("just now")
            send("\r")
            expect("Resumed")

    def test_interactive_commands(self):
        with ollama_server() as (url, _), self.terminal(url) as (send, expect):
            for keys, expected in (
                ("/hel\r", "attach a file"), ("/ctx\r", "for the conversation"), ("/bogus\r", "Unknown command"),
                ("\x1b[Z", "edits allowed"), ("\x1b[Z", "plan mode"), ("\x1b[Z", "? for shortcuts"),
                ("?", "earlier messages"), ("/model\r", "other:latest"), ("\x1b[B\r", "Now using other:latest"),
                ("!echo $((6*7))\r", "42"), ("/think\r", "doesn't support"),
                ("/check true", "true"), ("\r", "Kode runs: true"), ("/mode plan\r", "plan mode"),
            ):
                send(keys)
                expect(expected)
        home = Path(self.env["KODE_HOME"])
        config = json.loads((home / "config.json").read_text())
        self.assertEqual((config["model"], config["mode"], config["host"]), ("other:latest", "ask", ""))
        self.assertEqual(json.loads((home / "projects.json").read_text()), {str(self.project): {"check": "true"}})

    def test_typing_while_kode_works(self):
        with ollama_server([call("run_command", command="sleep 1.5")], "ok") as (url, requests), \
                self.terminal(url) as (send, expect):
            send("go\r")
            expect("Run this command?")
            send("1")
            expect("Running")
            send("use tabz\x7fs\r")
            expect("(queued)")
            send("half a thou")
            expect("half a thou")
            expect("ok")
            self.assertEqual(requests[1]["messages"][-1]["content"], "use tabs")
            send("ght")  # the box carries on where it was
            expect("half a thought")
            send("\x03")

    def test_escape_interrupts_a_running_command(self):
        with ollama_server([call("run_command", command="sleep 30")], "never") as (url, requests), \
                self.terminal(url) as (send, expect):
            send("go\r")
            expect("Run this command?")
            send("1")
            expect("Running")
            send("\x1b")
            expect("Interrupted")
            self.assertEqual(len(requests), 1)


class FakeKeyboard:
    """Feeds bytes through the real key decoder."""

    def __init__(self, data):
        self.keys = Keyboard.__new__(Keyboard)
        self.keys.buffer = data
        self.keys._fill = lambda timeout: False
        self.raw = nullcontext

    def read(self, timeout):
        key = self.keys.read(timeout)
        if key is None:
            raise AssertionError("ran out of keys")
        return key


class EditorTests(unittest.TestCase):
    def type(self, data, **kwargs):
        with redirect_stdout(io.StringIO()):
            return Editor(FakeKeyboard(data.encode()), **kwargs).read()

    def test_editing(self):
        for keys, expected in (
            ("héllo\r", "héllo"), ("ab\x7fc\r", "ac"), ("b\x01a\r", "ab"), ("one two\x17x\r", "one x"),
            ("abc\x1b[D\x1b[DX\r", "aXbc"), ("one\\\rtwo\r", "one\ntwo"), ("a\nb\r", "a\nb"),
            ("a b\x1bbX\r", "a Xb"), ("junk\x15ok\r", "ok"), ("junk\x03ok\r", "ok"), ("\r\rx\r", "x"),
            ("ab\ncd\x1b[AX\r", "abX\ncd"), ("\x1b[99;99zx\r", "x"),
        ):
            self.assertEqual(self.type(keys), expected, repr(keys))

    def test_history(self):
        self.assertEqual(self.type("\x1b[A\x1b[A\r", history=["old", "new"]), "old")
        self.assertEqual(self.type("dra\x1b[A\x1b[Bft\r", history=["old"]), "draft")

    def test_long_paste_is_collapsed_but_sent_whole(self):
        pasted = "\n".join(map(str, range(30)))
        self.assertEqual(self.type(f"see \x1b[200~{pasted}\x1b[201~ ok\r"), f"see {pasted} ok")
        self.assertEqual(self.type(f"see \x1b[200~{pasted}\x1b[201~\x7fx\r"), "see x")

    def test_paste_cannot_submit_or_send_escapes(self):
        self.assertEqual(self.type("\x1b[200~a\rb\x1b[31m\x1b[201~\r"), "a\nb")

    def test_box_is_identical_at_the_prompt_and_while_working(self):
        for text in ("", "hello", "!ls", "one\ntwo", "x" * 200, "/m"):
            editor = Editor(None, complete=lambda t: (0, [Completion("/mode", "/mode")] if t == "/m" else []))
            editor.handle("paste", text)
            idle, working = editor.view()[0], editor.view(caret=True)[0]
            self.assertEqual([clean(r).rstrip() for r in idle], [clean(r).rstrip() for r in working])
            self.assertEqual(idle[0], frame([], [], len(clean(idle[0])))[0])  # same border in every state

    def test_quit(self):
        for keys in ("\x04", "\x03\x03"):
            with self.assertRaises(EOFError):
                self.type(keys)

    def test_layout(self):
        self.assertEqual(layout("abcd", 4, 4), (["abcd", ""], (1, 0)))
        self.assertEqual(layout("日本語", 1, 4), (["日本", "語"], (0, 2)))
        self.assertEqual(layout("a\nb", 2, 9), (["a", "b"], (1, 0)))


class SmallPieces(unittest.TestCase):
    def test_split_blocks(self):
        self.assertEqual(split_blocks("a\n\nb"), ("a\n\n", "b"))
        code = "```py\na\n\nb\n"
        self.assertEqual(split_blocks(code), ("", code))
        self.assertEqual(split_blocks(code + "```\n\nend"), (code + "```\n\n", "end"))

    def test_clean(self):
        self.assertEqual(clean("\x1b[31mred\x1b[0m\r\n10%\r100%\x07"), "red\n100%")

    def test_config_is_validated(self):
        with tempfile.TemporaryDirectory() as home:
            os.environ["KODE_HOME"] = home
            self.addCleanup(os.environ.pop, "KODE_HOME")
            self.assertEqual(Config.load(), Config())
            for bad in ('{"num_ctx": "big"}', '{"mode": "x"}', "[]", "{"):
                (Path(home) / "config.json").write_text(bad)
                with self.assertRaises(ValueError):
                    Config.load()
