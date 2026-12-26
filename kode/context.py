"""Keeps the conversation inside the model's context window.

Ollama silently drops the oldest text when a prompt is too long, so Kode has to
stay under the limit itself. In order of cost: drop old tool output, summarise
older messages, and as a last resort discard them.

Messages are plain dicts in Ollama's format. Keys starting with "_" are ours:
"_request" is what the user typed, "_summary" marks a compacted history, which
carries "_requests" and "_files" along so they never depend on the model's notes.
"""

import json
import re
from typing import Callable

from .text import clip_middle

REMOVED = "[old output removed to save space, run the tool again if you need it]"
SAVED = "[old output removed to save space, read_file path={name} shows it]"
_REFERENCE = re.compile(r"path=(output:\d+)\]")
_CHANGED = re.compile(r"(?:Edited|Created|Rewrote) (.+)\.")
KEEP_RESULTS = 4  # most recent tool results that are never pruned
CHARS_PER_TOKEN = 3.5


def _size(message: dict) -> float:
    chars = len(message.get("content") or "")
    if message.get("tool_calls"):
        chars += len(json.dumps(message["tool_calls"], ensure_ascii=False))
    return chars / CHARS_PER_TOKEN + 5


class Context:
    def __init__(self, num_ctx: int):
        self.num_ctx = num_ctx
        self.messages: list[dict] = []
        self.overhead = 0.0  # system prompt and tool schemas
        self.ratio = 1.0  # real tokens per estimated token, learned from Ollama

    @property
    def limit(self) -> int:
        """Prompt size to stay under, leaving room for the reply."""
        return self.num_ctx - min(self.num_ctx // 4, 4096)

    def set_overhead(self, system: str, tools: list):
        self.overhead = (len(system) + len(json.dumps(tools))) / CHARS_PER_TOKEN + 5

    def _raw(self) -> float:
        return self.overhead + sum(map(_size, self.messages))

    def tokens(self) -> int:
        return int(self._raw() * self.ratio)

    def calibrate(self, prompt_tokens: int):
        """Learn from a real count. Must be called before the reply is added."""
        measured = prompt_tokens / self._raw()
        # Some Ollama versions leave cached tokens out of the count; ignore those.
        if 0.5 <= measured <= 2.5:
            self.ratio = measured

    def payload(self) -> list[dict]:
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in self.messages]

    # -- shrinking -----------------------------------------------------------

    def _old_results(self, keep: int) -> list[dict]:
        results = [m for m in self.messages if m["role"] == "tool"]
        return [m for m in results[: max(0, len(results) - keep)] if len(m["content"]) > 400]

    def prunable(self) -> int:
        """Tokens that prune() would free."""
        return int(sum(len(m["content"]) - 80 for m in self._old_results(KEEP_RESULTS)) / CHARS_PER_TOKEN * self.ratio)

    def prune(self, archive: Callable[[str], str], keep: int = KEEP_RESULTS) -> bool:
        """Drop the content of old tool results. Command output can't always be
        reproduced, so archive() saves it and returns where to read it."""
        old = self._old_results(keep)
        for message in old:
            if message.get("tool_name") == "run_command":
                reference = _REFERENCE.search(message["content"])
                name = reference.group(1) if reference else archive(message["content"])
                message["content"] = SAVED.format(name=name)
            else:
                message["content"] = REMOVED
        return bool(old)

    def _split(self) -> int:
        """Where the recent part, kept word for word, begins."""
        budget = self.limit * 0.35 / self.ratio
        start = len(self.messages)
        used = 0.0
        for i in range(len(self.messages) - 1, -1, -1):
            used += _size(self.messages[i])
            if used > budget:
                break
            if self.messages[i]["role"] != "tool":  # never part a result from its call
                start = i
        return start

    def transcript(self, messages: list[dict]) -> str:
        """Older messages as text, sized so the summary request itself fits."""
        parts = []
        for m in messages:
            text = m.get("content") or ""
            if m["role"] == "tool":
                parts.append(f"RESULT of {m.get('tool_name', 'tool')}: {clip_middle(text, 600)}")
                continue
            if text:
                parts.append(f"{m['role'].upper()}: {clip_middle(text, 3000)}")
            for call in m.get("tool_calls") or []:
                f = call["function"]
                args = clip_middle(json.dumps(f["arguments"], ensure_ascii=False), 400)
                parts.append(f"CALL {f['name']} {args}")
        room = int(self.limit * 0.8 * CHARS_PER_TOKEN / max(self.ratio, 1))
        return clip_middle("\n\n".join(parts), room)

    def compact(self, summarize: Callable[[str], str], everything: bool = False) -> bool:
        """Replace older messages with a summary. False if there was nothing to replace."""
        split = len(self.messages) if everything else self._split()
        old, recent = self.messages[:split], self.messages[split:]
        if not old or (len(old) == 1 and old[0].get("_summary")):
            return False
        summary = summarize(self.transcript(old)).strip()

        requests, files = [], []
        for m in old:
            requests += m.get("_requests", [])
            files += m.get("_files", [])
            if m.get("_request"):
                requests.append(m["_request"])
            changed = _CHANGED.match(m["content"]) if m["role"] == "tool" else None
            if changed:
                files.append(changed.group(1))
        files = list(dict.fromkeys(files))[-40:]
        share = self.limit * CHARS_PER_TOKEN
        requests = [clip_middle(r, int(share * 0.15)) for r in requests[-6:]]
        # Only the latest request is kept at length. It may be the one in progress.
        requests = [clip_middle(r, 300) for r in requests[:-1]] + requests[-1:]

        notes = [
            "[Earlier conversation, shortened to save space]",
            clip_middle(summary, int(share * 0.2)) or "(no notes available)",
        ]
        if files:
            notes.append("Files changed so far: " + ", ".join(files))
        if requests:
            notes.append("The user's messages, oldest first:\n" + "\n".join(f"- {r}" for r in requests))
            if not everything and not any(m.get("_request") for m in recent):
                notes.append("The last one is still in progress. Continue with it.")
        self.messages = [
            {"role": "user", "content": "\n\n".join(notes), "_summary": True, "_requests": requests, "_files": files},
            *recent,
        ]
        return True
