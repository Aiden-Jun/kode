"""Decides whether an action runs, needs approval, or is refused."""

import os
import re
import shlex

ALLOW, ASK, DENY = "allow", "ask", "deny"

# Anything here means the shell does more than run one plain command.
_SHELL_SYNTAX = re.compile(r"[;&|<>`$(){}\[\]*?!\\\n\r#~]")
_READ_ONLY = {"ls", "pwd", "cat", "head", "tail", "wc", "grep", "which"}
_READ_ONLY_GIT = {"status", "diff", "log", "show"}
_GIT_FLAGS = re.compile(
    r"-(?:\d+|n|p|s|b)|--(?:oneline|stat|short|branch|porcelain|cached|staged|name-only|"
    r"name-status|graph|all|patch|numstat|no-color|max-count=\d+)"
)

# These always ask, even in yolo mode. A safety net for mistakes, not a sandbox.
_DANGEROUS = re.compile(
    r"\b(?:sudo|doas|mkfs\S*|shutdown|reboot|halt|diskutil)\b"
    r"|\bdd\b.*\bof="
    r"|\brm\b(?=.*\s(?:-\w*[rR]|--recursive))"
    r"|\bfind\b.*-(?:delete|exec)\b"
    r"|\bgit\s+(?:push|reset\s+--hard|clean|checkout\s+(?:--\s+)?\.|restore)\b"
    r"|\b(?:curl|wget)\b.*\|\s*(?:\w+/)*(?:ba|z|da)?sh\b"
    r"|>\s*/dev/(?!null\b)"
    r"|\bch(?:mod|own)\b.*\s-\w*R",
    re.DOTALL,
)

# Programs whose second word is what actually matters.
_SUBCOMMANDS = {"git", "npm", "pnpm", "yarn", "cargo", "go", "pip", "uv", "poetry", "docker", "brew", "make"}
# "Always allow" on these would allow anything, so only the exact command is remembered.
_EXACT_ONLY = {
    "python", "python3", "node", "ruby", "perl", "php", "bash", "sh", "zsh", "env", "xargs", "eval",
    "exec", "rm", "mv", "cp", "find", "curl", "wget", "ssh", "npx", "uvx", "osascript", "awk", "sed",
}


def _words(command: str) -> list[str] | None:
    """Split a single plain command, or None if it uses shell syntax."""
    if _SHELL_SYNTAX.search(command):
        return None
    try:
        return shlex.split(command) or None
    except ValueError:
        return None


def is_dangerous(command: str) -> bool:
    return bool(_DANGEROUS.search(command))


def is_read_only(command: str, root: str) -> bool:
    """True for simple look-but-don't-touch commands that stay in the project."""
    words = _words(command)
    if not words:
        return False
    program, args = words[0], words[1:]
    if program == "git":
        if not args or args[0] not in _READ_ONLY_GIT:
            return False
        args = args[1:]
        if any(a.startswith("-") and not _GIT_FLAGS.fullmatch(a) for a in args):
            return False
    elif program not in _READ_ONLY:
        return False
    for arg in args:
        if arg.startswith("-"):
            if "/" in arg or ".." in arg:
                return False
            continue
        full = os.path.realpath(os.path.join(root, arg))
        if full != root and not full.startswith(root + os.sep):
            return False
    return True


def approval_rule(command: str) -> tuple[str, bool]:
    """What "always" remembers: (text, whether it matches as a prefix)."""
    words = _words(command)
    if not words or words[0] in _EXACT_ONLY or "=" in words[0] or is_dangerous(command):
        return command, False
    if words[0] in _SUBCOMMANDS:
        if len(words) < 2 or words[1].startswith("-") or words[1] in ("run", "exec", "x"):
            return command, False
        return " ".join(words[:2]), True
    return words[0], True


class Permissions:
    def __init__(self, mode: str, root: str):
        self.mode = mode
        self.root = root
        self.rules: set[tuple[str, bool]] = set()

    def check(self, action) -> str:
        if action.kind == "read":
            return ALLOW
        if action.kind == "edit":
            return {"plan": DENY, "ask": ASK}.get(self.mode, ALLOW)

        if is_read_only(action.command, self.root):
            return ALLOW
        if self.mode == "plan":
            return DENY
        if (action.command, False) in self.rules:
            return ALLOW
        if is_dangerous(action.command):
            return ASK
        rule = approval_rule(action.command)
        return ALLOW if self.mode == "yolo" or rule in self.rules else ASK

    def always(self, action):
        """The user answered "always" for this action."""
        if action.kind == "edit":
            self.mode = "edits"
        else:
            self.rules.add(approval_rule(action.command))
