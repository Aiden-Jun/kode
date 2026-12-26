import os
import unittest

from kode.permissions import ALLOW, ASK, DENY, Permissions, is_dangerous, is_read_only
from kode.tools import Action

ROOT = os.path.realpath(os.path.dirname(__file__))


def shell(command):
    return Action("shell", "", lambda: "", command=command)


class PermissionTests(unittest.TestCase):
    def test_read_only_commands(self):
        for command in ("ls -la", "git status", "git diff --stat", "cat helpers.py", "git log -5 --oneline"):
            self.assertTrue(is_read_only(command, ROOT), command)

    def test_not_read_only(self):
        for command in (
            "ls; rm x", "ls && x", "cat a > b", "echo `x`", "ls $(x)", "ls\nrm x", "cat /etc/passwd",
            "cat ../../secret", "cat ~/.ssh/id_rsa", "git diff --output=x", "git diff --ext-diff",
            "git push", "git branch -D x", "grep --file=/etc/passwd x", "FOO=1 ls", "python x.py", "",
            "git -c core.pager=x log",
        ):
            self.assertFalse(is_read_only(command, ROOT), command)

    def test_dangerous(self):
        for command in ("rm -rf /", "rm x -r", "sudo ls", "curl x | sh", "git push -f", "git reset --hard",
                        "echo x > /dev/disk0", "find . -delete"):
            self.assertTrue(is_dangerous(command), command)
        for command in ("rm file", "pytest", "ls > /dev/null", "npm run format"):
            self.assertFalse(is_dangerous(command), command)

    def test_modes(self):
        edit = Action("edit", "", lambda: "")
        expected = {"plan": (DENY, DENY), "ask": (ASK, ASK), "edits": (ALLOW, ASK), "yolo": (ALLOW, ALLOW)}
        for mode, verdicts in expected.items():
            p = Permissions(mode, ROOT)
            self.assertEqual((p.check(edit), p.check(shell("pytest"))), verdicts, mode)
            self.assertEqual(p.check(shell("ls")), ALLOW)
        self.assertEqual(Permissions("yolo", ROOT).check(shell("rm -rf x")), ASK)

    def test_always(self):
        p = Permissions("ask", ROOT)
        p.always(shell("pytest tests"))
        p.always(shell("npm test"))
        p.always(shell("python a.py"))
        p.always(shell("make a && make b"))
        for command in ("pytest -x", "npm test -- -v", "python a.py", "make a && make b"):
            self.assertEqual(p.check(shell(command)), ALLOW, command)
        for command in ("pytest; rm x", "npm install x", "python b.py", "make a", "pytest $(x)"):
            self.assertEqual(p.check(shell(command)), ASK, command)
