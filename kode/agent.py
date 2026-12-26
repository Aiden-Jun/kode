"""The agent loop: ask the model, run its tools, repeat until it answers."""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from . import prompts
from .backend import BackendError
from .context import Context
from .outline import repo_map
from .permissions import ALLOW, ASK, Permissions
from .tools import NAMES, SCHEMAS, WRITE_TOOLS, Toolbox, ToolError, describe


@dataclass
class Reply:
    content: str = ""
    thinking: str = ""
    tool_calls: list = field(default_factory=list)
    done_reason: str = ""
    interrupted: bool = False
    chanting: bool = False  # stuck repeating itself


@dataclass
class Decision:
    """The user's answer to an approval question."""

    allowed: bool
    always: bool = False
    feedback: str = ""  # what to do instead


@dataclass
class TurnStats:
    output_tokens: int = 0
    seconds: float = 0.0


_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_CALL_XML = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM_XML = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_FENCED = re.compile(r"\A```(?:json)?\s*\n(.*?)\n?```\Z", re.DOTALL)


def is_chanting(text: str) -> bool:
    """True when the text ends in the same passage over and over."""
    recent = text[-3000:]
    end = recent[-40:]
    if len(end) < 40 or len(set(end)) < 5 or text.count("```") % 2:
        return False  # too short, a divider line, or code, which may well repeat
    passages = recent.split(end)[1:-1]
    return len(passages) >= 8 and len(set(passages)) <= 2


def _json_call(text: str) -> dict | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    args = data.get("arguments", data.get("parameters"))
    if data.get("name") in NAMES and isinstance(args, dict):
        return {"name": data["name"], "arguments": args}
    return None


def calls_in_text(content: str) -> tuple[str, list]:
    """Recover tool calls a model wrote as text. Returns (remaining text, calls).

    Only the known call formats count, or a reply that is nothing but the call,
    so that explaining a tool call isn't mistaken for making one.
    """
    text = content.strip()
    calls = [
        {"name": name, "arguments": dict(_PARAM_XML.findall(body))}
        for name, body in _CALL_XML.findall(text) if name in NAMES
    ]
    if calls:
        rest = _CALL_XML.sub("", text)
        return re.sub(r"</?tool_call>", "", rest).strip(), calls
    tagged = [_json_call(body) for body in _CALL_TAG.findall(text)]
    if any(tagged):
        return _CALL_TAG.sub("", text).strip(), [c for c in tagged if c]
    fenced = _FENCED.match(text)
    call = _json_call(fenced.group(1) if fenced else text)
    return ("", [call]) if call else (content, [])


class Agent:
    def __init__(self, backend, toolbox: Toolbox, permissions: Permissions, ui, think=False, max_steps=50):
        self.backend = backend
        self.toolbox = toolbox
        self.permissions = permissions
        self.ui = ui
        self.think = think
        self.max_steps = max_steps
        self.stats = TurnStats()
        self.last_thinking = ""
        self.check_command = ""  # run after edits, failures go back to the model
        self.steer: Callable[[], list[tuple[str, str]]] = list  # messages typed meanwhile: (typed, full)
        self.on_progress: Callable[[], None] = lambda: None  # history is complete, a good time to save
        self.context = Context(backend.num_ctx)
        self.apply_context_size()
        self.refresh_project()

    def apply_context_size(self):
        """Call after the model changes. One tool result may fill a fifth of the window."""
        self.context.num_ctx = self.backend.num_ctx
        self.context.ratio = 1.0
        self.toolbox.output_limit = min(40000, max(2000, int(self.backend.num_ctx * 0.2 * 3.5)))

    def refresh_project(self):
        room = self.backend.num_ctx * 3.5  # characters
        files = self.toolbox.files()
        self.project = prompts.project_context(
            self.toolbox.root, files, int(room * 0.1), repo_map(files, self._source, int(min(room * 0.04, 6000)))
        )

    def _source(self, path: str) -> str:
        try:
            return self.toolbox._read(self.toolbox.resolve(path))
        except ToolError:
            return ""

    @property
    def system(self) -> str:
        plan = prompts.PLAN if self.permissions.mode == "plan" else ""
        return f"{prompts.SYSTEM}{plan}\n\n{self.project}"

    @property
    def tools(self) -> list:
        if self.permissions.mode != "plan":
            return SCHEMAS
        return [t for t in SCHEMAS if t["function"]["name"] not in WRITE_TOOLS]

    def used_tokens(self) -> int:
        self.context.set_overhead(self.system, self.tools)
        return self.context.tokens()

    # -- context -------------------------------------------------------------

    def _summarize(self, transcript: str) -> str:
        room = max(256, self.context.num_ctx // 6)
        messages = [{"role": "system", "content": self.system}, *self.context.payload()]
        messages.append({"role": "user", "content": prompts.SUMMARIZE_HERE})
        if self.used_tokens() + room + 250 <= self.context.num_ctx:
            # The cheap way: only the last message is new, the rest is still in Ollama's cache.
            notes = self._notes(messages, self.tools, room)
            if len(notes) > 80:
                return notes
        return self._notes([{"role": "user", "content": prompts.SUMMARIZE.format(transcript=transcript)}], None, room)

    def _notes(self, messages: list, tools: list | None, room: int) -> str:
        notes = ""
        for chunk in self.backend.chat(messages, tools=tools, think=False, max_tokens=room):
            if chunk.tool_calls:
                return ""  # it kept working instead of writing notes
            notes += chunk.content
        return "" if calls_in_text(notes)[1] else notes.strip()

    def compact(self, everything=False) -> bool:
        with self.ui.status("Summarising"):
            return self.context.compact(self._summarize, everything)

    def _fit(self):
        """Make the next request fit, using the cheapest method that works."""
        context, limit = self.context, self.context.limit
        used = self.used_tokens()
        if used <= limit:
            return
        # Pruning breaks the prompt cache, so it's only worth it if it lasts a while.
        if used - context.prunable() <= limit * 0.75:
            context.prune(self.toolbox.keep_output)
            self.ui.note("  Removed old tool output to free up context")
            return
        try:
            compacted = self.compact()
        except BackendError as e:
            self.ui.note(f"  Couldn't summarise ({e}); dropping the oldest messages")
            compacted = context.compact(lambda _: "")
        if compacted:
            self.ui.note(f"  Summarised older messages ({used:,} → {self.used_tokens():,} tokens)")
        if self.used_tokens() > limit:
            context.prune(self.toolbox.keep_output, keep=1)
        if self.used_tokens() > self.context.num_ctx * 0.95:
            raise BackendError(
                "The conversation doesn't fit in the context window. "
                "Use /clear, attach less, or raise it with /ctx."
            )

    # -- one model call ------------------------------------------------------

    def _generate(self) -> Reply:
        reply = Reply()
        checked = 0
        room = max(256, self.context.num_ctx - self.used_tokens())
        messages = [{"role": "system", "content": self.system}, *self.context.payload()]
        stream = self.backend.chat(messages, tools=self.tools, think=self.think, max_tokens=room)
        with self.ui.reply() as view:
            try:
                for chunk in stream:
                    if chunk.thinking:
                        reply.thinking += chunk.thinking
                        view.thinking(chunk.thinking)
                    if chunk.content:
                        reply.content += chunk.content
                        view.content(chunk.content)
                    reply.tool_calls += chunk.tool_calls
                    size = len(reply.content) + len(reply.thinking)
                    if size - checked > 200:
                        checked = size
                        if is_chanting(reply.content or reply.thinking):
                            reply.chanting = True
                            break
                    if chunk.done:
                        reply.done_reason = chunk.done_reason
                        self.stats.output_tokens += chunk.output_tokens
                        self.stats.seconds += chunk.seconds
                        if chunk.prompt_tokens:
                            self.context.calibrate(chunk.prompt_tokens)
            except KeyboardInterrupt:
                reply.interrupted = True
            finally:
                stream.close()  # stops generation on the server
        self.last_thinking = reply.thinking or self.last_thinking
        if not reply.tool_calls and not reply.interrupted and not reply.chanting:
            reply.content, reply.tool_calls = calls_in_text(reply.content)
        return reply

    # -- one tool call -------------------------------------------------------

    def _execute(self, call: dict) -> tuple[str, bool]:
        """Run one call. Returns (result for the model, whether to stop the turn)."""
        try:
            action = self.toolbox.prepare(call["name"], call["arguments"])
        except ToolError as e:
            self.ui.tool_failed(describe(call["name"], call["arguments"]), str(e))
            return f"Error: {e}", False

        verdict = self.permissions.check(action)
        if verdict == ASK:
            decision = self.ui.approve(action)
            if not decision.allowed:
                self.ui.tool_failed(action.title, "Declined")
                if decision.feedback:
                    return f"{prompts.DECLINED} They said: {decision.feedback}", False
                return prompts.DECLINED, self.ui.interactive
            if decision.always:
                self.permissions.always(action)
        elif verdict != ALLOW:
            self.ui.tool_failed(action.title, "Not allowed in plan mode")
            return prompts.PLAN_DENIED, False

        try:
            with self.ui.running(action) as progress:
                self.toolbox.on_output = progress
                result = action.run()
        except ToolError as e:
            self.ui.tool_failed(action.title, str(e))
            return f"Error: {e}", False
        self.ui.tool_done(action, result)
        return result, False

    # -- one user request ----------------------------------------------------

    def _add(self, role: str, content: str, **extra):
        self.context.messages.append({"role": role, "content": content, **extra})

    def run(self, request: str, typed: str = "") -> str | None:
        """Work on a request until the model gives its answer. None if it didn't finish.

        typed is the request without attachments, for when the history is shortened.
        """
        messages = self.context.messages
        self.toolbox.begin_turn()
        self.stats = TurnStats()
        self._add("user", request, _request=typed or request)
        added = messages[-1]
        try:
            return self._loop()
        except BackendError as e:
            self.ui.error(str(e))
            # Nothing happened yet: forget the request so it can simply be retried.
            if self.context.messages and self.context.messages[-1] is added:
                self.context.messages.pop()
            return None
        except KeyboardInterrupt:
            self.ui.stopped()
            return None

    def _loop(self) -> str | None:
        seen = Counter()
        steps = nudges = failed_checks = 0
        checked = self.toolbox.edits
        while True:
            if steps >= self.max_steps:
                if not self.ui.confirm(f"Kode has taken {steps} steps. Keep going?"):
                    self.ui.note("Paused. Say 'continue' to pick it up again.")
                    return None
                steps = 0
            steps += 1
            self._fit()
            reply = self._generate()

            if reply.interrupted:
                self._add("assistant", (reply.content + "\n[interrupted by the user]").strip())
                self.ui.stopped()
                return None

            cut_off = reply.done_reason == "length"
            nudge = ""
            if reply.chanting:
                reply.content = reply.content[:500]
                nudge = prompts.CHANTING
            elif cut_off and not reply.tool_calls:
                nudge = prompts.CUT_OFF
            elif not reply.tool_calls and not reply.content.strip():
                nudge = prompts.EMPTY_REPLY
            if nudge or (cut_off and reply.tool_calls):
                nudges += 1
                if nudges > 2:
                    self.ui.error("The model stopped without finishing. Try rephrasing, or a larger model.")
                    return None

            if nudge:
                if reply.content.strip():
                    self._add("assistant", reply.content)
                self._add("user", nudge)
                continue

            if not reply.tool_calls:
                self._add("assistant", reply.content)
                if self.check_command and self.toolbox.edits != checked and failed_checks < 3:
                    checked = self.toolbox.edits
                    problem = self._check()
                    if problem:
                        failed_checks += 1
                        self._add("user", problem)
                        continue
                return reply.content

            # The model has to see its own calls, or the results make no sense to it.
            self._add(
                "assistant", reply.content,
                tool_calls=[{"function": c} for c in self._valid_arguments(reply.tool_calls)],
            )
            if cut_off:
                # Arguments can be cut short and still look valid: half a file, for instance.
                for call in reply.tool_calls:
                    self.ui.tool_failed(describe(call["name"], call["arguments"]), "Not run, the reply was cut off")
                    self._add("tool", prompts.TRUNCATED, tool_name=call["name"])
                continue
            stop = self._run_calls(reply.tool_calls, seen)
            self.on_progress()
            if stop:
                return None
            for typed, full in self.steer():
                self.ui.user(typed)
                self._add("user", full, _request=typed)

    def _check(self) -> str:
        """Run the user's check command. Returns a message for the model if it fails."""
        action = self.toolbox.prepare("run_command", {"command": self.check_command})
        try:
            with self.ui.running(action) as progress:
                self.toolbox.on_output = progress
                result = action.run()
        except ToolError as e:
            self.ui.tool_failed(action.title, str(e))
            return ""
        self.ui.tool_done(action, result)
        if not result.split("\n")[-1].startswith(("[exit code ", "[stopped")):
            return ""
        return prompts.CHECK_FAILED.format(command=self.check_command, result=result)

    @staticmethod
    def _valid_arguments(calls: list) -> list:
        return [c if isinstance(c["arguments"], dict) else {**c, "arguments": {}} for c in calls]

    def _run_calls(self, calls: list, seen: Counter) -> bool:
        """Run a batch of calls. Every call gets a result, even when stopping early."""
        stop = False
        edits = self.toolbox.edits
        for i, call in enumerate(calls):
            try:
                result, stop = self._execute(call)
            except KeyboardInterrupt:
                for skipped in calls[i:]:
                    self._add("tool", prompts.CANCELLED, tool_name=skipped["name"])
                raise
            if self.toolbox.edits != edits:
                # The code changed, so running the same test again is progress, not a loop.
                edits = self.toolbox.edits
                for key in [k for k in seen if k[0] not in WRITE_TOOLS]:
                    del seen[key]
            key = (call["name"], json.dumps(call["arguments"], sort_keys=True, default=str), result)
            seen[key] += 1
            if seen[key] >= 5:
                self.ui.error("The model is repeating itself, so Kode stopped it. Try giving it a hint.")
                stop = True
            elif seen[key] >= 3:
                result += prompts.REPEATED.format(n=seen[key])
            self._add("tool", result, tool_name=call["name"])
            if stop:
                for skipped in calls[i + 1 :]:
                    self._add("tool", prompts.CANCELLED, tool_name=skipped["name"])
                return True
        return False
