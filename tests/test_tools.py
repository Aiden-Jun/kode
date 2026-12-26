import os
import tempfile
import time
import unittest
from pathlib import Path

from kode.matching import MatchError, replace
from kode.outline import repo_map
from kode.tools import Toolbox, ToolError, normalize


class Matching(unittest.TestCase):
    def test_exact_and_replace_all(self):
        self.assertEqual(replace("a b", "b", "c"), "a c")
        self.assertEqual(replace("x x", "x", "y", True), "y y")

    def test_ambiguous_reports_lines(self):
        with self.assertRaisesRegex(MatchError, "2 times.*lines 1, 3"):
            replace("x\ny\nx", "x", "z")

    def test_wrong_indentation_is_corrected(self):
        source = "class A:\n    def f(self):\n        return 1\n"
        fixed = replace(source, "def f(self):\n    return 1", "def f(self):\n    if x:\n        return 2")
        self.assertEqual(fixed, "class A:\n    def f(self):\n        if x:\n            return 2\n")

    def test_trailing_whitespace_is_ignored(self):
        self.assertEqual(replace("a  \nb\nc", "a\nb", "z"), "z\nc")

    def test_inconsistent_indentation_is_not_guessed(self):
        with self.assertRaises(MatchError):
            replace("if a:\n    b\n", "  if a:\n  b", "c")

    def test_typographic_punctuation(self):
        self.assertEqual(replace("say “hi” – now\nx", 'say "hi" - now', "bye"), "bye\nx")

    def test_miss_shows_closest_text(self):
        with self.assertRaisesRegex(MatchError, "def hello"):
            replace("def hello(name):\n    pass\n", "def hello(nam):", "x")


class Tools(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "proj"
        self.root.mkdir()
        self.box = Toolbox(str(self.root))

    def run_tool(self, name, **args):
        return self.box.prepare(name, args).run()

    def test_paths_stay_inside(self):
        sibling = self.root.parent / "proj-secret"
        sibling.mkdir()
        (sibling / "key").write_text("secret")
        (self.root / "link").symlink_to(sibling / "key")
        for path in ("../proj-secret/key", str(sibling / "key"), "link", "/etc/passwd"):
            with self.assertRaisesRegex(ToolError, "outside"):
                self.run_tool("read_file", path=path)
        self.assertEqual(self.run_tool("search", pattern="secret"), "No matches.")

    def test_read_in_parts(self):
        (self.root / "f").write_text("".join(f"line {i}\n" for i in range(1, 5001)))
        self.box.output_limit = 2000
        first = self.run_tool("read_file", path="f")
        self.assertLess(len(first), 2200)
        self.assertRegex(first, r"lines 1-\d+ of 5000. Continue with start_line=")
        self.assertIn("line 4999", self.run_tool("read_file", path="f", start_line="4999"))

    def test_helpful_errors(self):
        (self.root / "src").mkdir()
        (self.root / "src/app.py").write_text("x")
        (self.root / "bin").write_bytes(b"\0\1")
        with self.assertRaisesRegex(ToolError, "Did you mean src/app.py"):
            self.run_tool("read_file", path="app.py")
        with self.assertRaisesRegex(ToolError, "binary"):
            self.run_tool("read_file", path="bin")
        with self.assertRaisesRegex(ToolError, "needs the argument 'path'"):
            normalize("read_file", {"bogus": 1})
        with self.assertRaisesRegex(ToolError, "no tool named"):
            normalize("nope", {})

    def test_argument_aliases(self):
        self.assertEqual(
            normalize("edit_file", '{"file_path": "a", "old_string": "x", "new_string": ""}'),
            {"path": "a", "old_str": "x", "new_str": ""},
        )

    def test_write_needs_a_read_first(self):
        (self.root / "f").write_text("old")
        with self.assertRaisesRegex(ToolError, "Read it first"):
            self.run_tool("write_file", path="f", content="new")
        self.run_tool("read_file", path="f")
        self.run_tool("write_file", path="f", content="new")
        self.assertEqual((self.root / "f").read_text(), "new")

    def test_edit_keeps_windows_line_endings(self):
        (self.root / "f").write_bytes(b"a\r\nb\r\n")
        self.run_tool("edit_file", path="f", old_str="a\nb", new_str="a\nc")
        self.assertEqual((self.root / "f").read_bytes(), b"a\r\nc\r\n")

    def test_syntax_warning(self):
        self.assertIn("syntax error on line 1", self.run_tool("write_file", path="a.py", content="def f(:\n"))

    def test_git_internals_are_protected(self):
        with self.assertRaises(ToolError):
            self.run_tool("write_file", path=".git/hooks/pre-commit", content="x")

    def test_stale_preview_is_refused(self):
        (self.root / "f").write_text("a")
        action = self.box.prepare("edit_file", {"path": "f", "old_str": "a", "new_str": "b"})
        (self.root / "f").write_text("a!")
        with self.assertRaisesRegex(ToolError, "changed"):
            action.run()

    def test_undo_and_diff(self):
        (self.root / "f").write_text("one\n")
        self.box.begin_turn()
        self.run_tool("edit_file", path="f", old_str="one", new_str="two")
        self.run_tool("edit_file", path="f", old_str="two", new_str="three")
        self.run_tool("write_file", path="new", content="x")
        self.assertIn("+three", self.box.session_diff())
        self.box.begin_turn()  # a request without edits doesn't hide the previous one
        self.assertEqual(sorted(self.box.undo()[0]), ["f", "new"])
        self.assertEqual((self.root / "f").read_text(), "one\n")
        self.assertFalse((self.root / "new").exists())
        self.assertEqual(self.box.undo(), ([], []))

    def test_undo_spares_later_changes(self):
        self.run_tool("write_file", path="f", content="kode")
        (self.root / "f").write_text("mine")
        self.assertEqual(self.box.undo(), ([], ["f"]))
        self.assertEqual((self.root / "f").read_text(), "mine")

    def test_list_and_search(self):
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules/x.py").write_text("foo(")
        (self.root / "a.py").write_text("foo(1)\n")
        (self.root / "b.txt").write_text("bar\n")
        self.assertEqual(self.run_tool("list_files"), "a.py\nb.txt")
        self.assertEqual(self.run_tool("list_files", pattern="**/*.py"), "a.py")
        self.assertEqual(self.run_tool("search", pattern="foo("), "a.py:1: foo(1)")

    def test_command_output_and_exit_code(self):
        self.assertEqual(self.run_tool("run_command", command="echo out; echo err >&2; exit 3"),
                         "out\nerr\n[exit code 3]")
        self.assertEqual(self.run_tool("run_command", command="true"), "[no output, exit code 0]")
        self.assertEqual(self.run_tool("run_command", command="echo $HOME"), os.environ["HOME"])

    def test_command_timeout_and_background(self):
        start = time.monotonic()
        self.assertIn("stopped", self.run_tool("run_command", command="echo hi; sleep 30", timeout=1))
        self.assertEqual(self.run_tool("run_command", command="sleep 30 & echo done"), "done")
        self.assertLess(time.monotonic() - start, 5)

    def test_command_output_is_limited(self):
        self.box.output_limit = 2000
        out = self.run_tool("run_command", command="seq 1 100000")
        self.assertLess(len(out), 2200)
        self.assertTrue(out.startswith("1\n") and "\n100000\n" in out)
        self.assertIn("path=output:1", out)
        self.assertIn("50001", self.run_tool("read_file", path="output:1", start_line=50000))
        self.assertEqual(self.run_tool("search", path="output:1", pattern="^77777$"), "output:1:77777: 77777")
        with self.assertRaisesRegex(ToolError, "no longer available"):
            self.run_tool("read_file", path="output:9")

    def test_long_files_list_what_is_further_down(self):
        (self.root / "a.py").write_text("x = 1\n" * 900 + "def far_away():\n    pass\n")
        self.box.output_limit = 2000
        self.assertIn("901: def far_away():", self.run_tool("read_file", path="a.py"))

    def test_repo_map_puts_shared_code_first(self):
        sources = {"a.py": "def lonely(): pass", "core.py": "class Engine:\n    def go(self): pass",
                   "b.py": "Engine().go()\ndef b(): pass", "c.ts": "Engine\nexport function c() {}"}
        lines = repo_map(list(sources), sources.get, 1000).split("\n")
        self.assertEqual(lines[0], "core.py: Engine, go")
        self.assertIn("c.ts: c", lines)
        self.assertLessEqual(len(repo_map(list(sources), sources.get, 25)), 25)
