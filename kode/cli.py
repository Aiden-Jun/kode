"""Command line entry point and the interactive prompt."""

import argparse
import json
import os
import re
import signal
import sys
import time

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__, prompts
from .agent import Agent
from .backend import BackendError, OllamaBackend
from .config import MODES, Config, home, write_private
from .permissions import Permissions
from .session import Session, ago
from .terminal import ACCENT as ACCENT_CODE
from .terminal import DIM, Completion, Status
from .tools import Toolbox, ToolError
from .ui import ACCENT, UI

COMMANDS = {
    "/help": "Show this help",
    "/model": "Show installed models, or switch: /model NAME",
    "/mode": "Show or set permissions: /mode plan|ask|edits|yolo",
    "/think": "Turn thinking on or off",
    "/nothink": "Turn thinking off",
    "/thoughts": "Show the last thinking in full",
    "/ctx": "Show context use, or set the window: /ctx 32768",
    "/compact": "Summarise the conversation to free up context",
    "/clear": "Start a new conversation",
    "/resume": "Go back to an earlier conversation: /resume [NUMBER]",
    "/check": "Command to run after edits, e.g. /check pytest -q (/check off to stop)",
    "/diff": "Show every file change made this session",
    "/undo": "Revert the file edits from the last request",
    "/init": "Write a KODE.md describing this project for Kode",
    "/exit": "Quit",
}

SHORTCUTS = [
    ("/", "commands"),
    ("@", "attach a file or directory"),
    ("!", "run a shell command yourself"),
    ("shift+tab", "switch between ask, edits and plan mode"),
    ("\\ then enter", "new line (ctrl+j and option+enter work too)"),
    ("up / down", "earlier messages"),
    ("esc", "interrupt Kode while it works"),
    ("type + enter", "while Kode works: send it a correction or addition"),
    ("ctrl+c twice", "exit"),
]
CYCLE = ("ask", "edits", "plan")  # yolo has to be asked for by name

_MENTION = re.compile(r"(?<!\S)@([^\s@]+)")


class App:
    def __init__(self, config: Config, root: str, ui: UI):
        self.config = config
        self.root = root
        self.ui = ui
        self.backend = self._backend(config.model)
        self.toolbox = Toolbox(root, command_timeout=config.command_timeout)
        self.permissions = Permissions(config.mode, self.toolbox.root)
        self.agent = Agent(
            self.backend, self.toolbox, self.permissions, ui, think=config.think, max_steps=config.max_steps
        )
        self.session = Session(self.toolbox.root, config.model)
        ui.status_line = self.status
        self.agent.steer = self.steer
        self.agent.on_progress = self.save
        self.agent.check_command = self.project_settings().get("check", "")

    def _backend(self, model: str) -> OllamaBackend:
        c = self.config
        backend = OllamaBackend(model, c.num_ctx, c.host, c.keep_alive, c.options)
        backend.inspect()
        return backend

    # -- requests ------------------------------------------------------------

    def attach(self, text: str) -> str:
        """Append the files mentioned as @path."""
        attached = []
        for name in dict.fromkeys(_MENTION.findall(text)):
            candidates = [name, name.rstrip(".,;:!?)")]
            path = next((p for p in candidates if p and os.path.exists(os.path.join(self.root, p))), None)
            if not path:
                continue
            tool = "list_files" if os.path.isdir(os.path.join(self.root, path)) else "read_file"
            try:
                content = self.toolbox.prepare(tool, {"path": path}).run()
            except ToolError as e:
                self.ui.error(f"@{path}: {e}")
                continue
            attached.append(f"Content of {path}:\n{content}")
        return "\n\n".join([text, *attached])

    def ask(self, text: str) -> str | None:
        request = self.attach(text)
        self.session.title = self.session.title or text.strip().split("\n")[0][:80]
        answer = self.agent.run(request, text)
        self.save()
        return answer

    def steer(self) -> list[tuple[str, str]]:
        """Messages typed while Kode works. Commands wait until it's done."""
        if not self.ui.listener:
            return []
        queue, ready = self.ui.listener.queue, []
        while queue and not queue[0].startswith(("/", "!")):
            text = queue.pop(0)
            ready.append((text, self.attach(text)))
        return ready

    def project_settings(self) -> dict:
        """Settings the user made for this directory. Kept out of the project itself,
        because a downloaded repository must not get to choose what runs."""
        try:
            settings = json.loads((home() / "projects.json").read_text(encoding="utf-8"))
            return settings.get(self.toolbox.root, {})
        except (OSError, ValueError, AttributeError):
            return {}

    def save(self):
        self.session.messages = self.agent.context.messages
        self.session.model = self.backend.model
        try:
            self.session.save()
        except OSError as e:
            self.ui.error(f"Couldn't save the conversation: {e}")

    def restore(self, session: Session):
        self.session = session
        self.agent.context.messages = session.messages
        self.ui.note(f"Resumed: {session.title} ({ago(session.updated)})")

    def status(self) -> Status:
        """The line under the input box."""
        used = self.agent.used_tokens() / self.agent.context.num_ctx
        left, style = {
            "ask": ("? for shortcuts", DIM),
            "edits": ("⏵⏵ edits allowed (shift+tab to cycle)", ACCENT_CODE),
            "plan": ("⏸ plan mode (shift+tab to cycle)", "36"),
            "yolo": ("⏵⏵ yolo: everything allowed (shift+tab to leave)", "31"),
        }[self.permissions.mode]
        return Status(left, f"{self.backend.model} · {used:.0%} context used", style)

    def cycle_mode(self):
        mode = self.permissions.mode
        self.permissions.mode = CYCLE[(CYCLE.index(mode) + 1) % len(CYCLE)] if mode in CYCLE else CYCLE[0]

    def work(self, text: str):
        """Run a request from the prompt and say how long it took."""
        started = time.monotonic()
        answer = self.ask(text)
        seconds = int(time.monotonic() - started)
        if answer is not None and seconds:
            took = f"{seconds // 60}m {seconds % 60}s" if seconds >= 60 else f"{seconds}s"
            stats = self.agent.stats
            speed = f" · {stats.output_tokens / stats.seconds:.0f} tokens/s" if stats.seconds else ""
            self.ui.note(f"✻ Worked for {took}{speed}")

    # -- slash commands ------------------------------------------------------

    def command(self, line: str) -> bool:
        """Handle a slash command. Returns False to quit."""
        name, _, arg = line.partition(" ")
        name, arg = name.lower(), arg.strip()
        if name in ("/exit", "/quit"):
            return False
        if name not in COMMANDS:
            close = [c for c in COMMANDS if c.startswith(name)]
            hint = f"Did you mean {close[0]}?" if close else "Type /help for the list."
            self.ui.error(f"Unknown command {name}. {hint}")
            return True
        getattr(self, f"cmd_{name[1:]}")(arg)
        return True

    def cmd_help(self, _):
        table = Table.grid(padding=(0, 3))
        rows = [*COMMANDS.items(), ("", ""), *SHORTCUTS]
        for left, right in rows:
            table.add_row(Text(left, style=ACCENT), Text(right))
        self.ui.console.print(table)

    def cmd_model(self, arg):
        if not arg:
            models = self.backend.models()
            current = models.index(self.backend.model) if self.backend.model in models else 0
            pick = self.ui.choose("Choose a model", models, selected=current) if models else None
            if pick is None:
                return
            arg = models[pick]
        new = self._backend(arg)  # raises before anything changes
        old, self.backend = self.backend, new
        self.agent.backend = new
        self.agent.apply_context_size()
        if old.model != new.model:
            self._unload(old)
        Config.remember(model=arg)
        self.ui.say(f"Now using {arg}, {new.num_ctx:,} tokens of context")

    def cmd_mode(self, arg):
        if arg and arg not in MODES:
            self.ui.error(f"Modes: {', '.join(MODES)}")
            return
        if not arg:
            names = list(MODES)
            pick = self.ui.choose("What may Kode do without asking?", [f"{m:<6} {about}" for m, about in MODES.items()],
                                  selected=names.index(self.permissions.mode))
            if pick is None:
                return
            arg = names[pick]
        self.permissions.mode = arg
        self.ui.say(f"{arg} mode: {MODES[arg]}")

    def cmd_think(self, arg):
        wanted = {"on": True, "off": False}.get(arg.lower(), not self.agent.think)
        if wanted and not self.backend.supports_thinking:
            self.ui.error(f"{self.backend.model} doesn't support thinking")
            return
        self.agent.think = wanted
        self.ui.say(f"Thinking {'on' if wanted else 'off'}")

    def cmd_nothink(self, _):
        self.cmd_think("off")

    def cmd_thoughts(self, _):
        self.ui.say(self.agent.last_thinking.strip() or "No thinking yet. Turn it on with /think.", "dim italic")

    def cmd_ctx(self, arg):
        if arg:
            if not arg.isdigit() or int(arg) < 2048:
                self.ui.error("Give a number of tokens, at least 2048")
                return
            self.config.num_ctx = int(arg)
            self.backend.requested_ctx = int(arg)
            self.backend.inspect()
            self.agent.apply_context_size()
            if self.backend.num_ctx < int(arg):
                self.ui.note(f"This model's limit is {self.backend.num_ctx:,}")
        context = self.agent.context
        used, total = self.agent.used_tokens(), context.num_ctx
        fixed = int(context.overhead * context.ratio)
        filled = min(40, round(40 * used / total))
        self.ui.say("█" * filled + "░" * (40 - filled), ACCENT)
        self.ui.say(f"~{used:,} of {total:,} tokens ({used / total:.0%})")
        self.ui.note(f"{fixed:,} for instructions and tools, {used - fixed:,} for the conversation. "
                     f"Kode shortens it at {context.limit:,}.")

    def cmd_compact(self, _):
        before = self.agent.used_tokens()
        if not self.agent.compact(everything=True):
            self.ui.note("Nothing to compact")
            return
        self.save()
        self.ui.markdown(self.agent.context.messages[0]["content"])
        self.ui.note(f"{before:,} → {self.agent.used_tokens():,} tokens")

    def cmd_clear(self, _):
        self.agent.context.messages = []
        self.agent.last_thinking = ""
        self.toolbox.seen.clear()
        self.session = Session(self.toolbox.root, self.backend.model)
        self.agent.refresh_project()
        self.ui.clear_screen()
        self.welcome()
        self.ui.note("Started a new conversation")

    def cmd_resume(self, arg):
        sessions = [s for s in Session.recent(self.toolbox.root) if s.id != self.session.id][:15]
        if not sessions:
            self.ui.note("No earlier conversations in this directory")
            return
        if not arg:
            pick = self.ui.choose("Resume which conversation?", [f"{ago(s.updated):<9} {s.title}" for s in sessions])
            if pick is None:
                return
            arg = str(pick + 1)
        if arg.isdigit() and 1 <= int(arg) <= len(sessions):
            self.toolbox.seen.clear()
            self.restore(sessions[int(arg) - 1])
        else:
            self.ui.error(f"Pick a number from 1 to {len(sessions)}")

    def cmd_check(self, arg):
        if arg:
            command = "" if arg == "off" else arg
            path = home() / "projects.json"
            try:
                settings = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                settings = {}
            settings[self.toolbox.root] = {"check": command}
            write_private(path, json.dumps(settings, indent=2) + "\n")
            self.agent.check_command = command
        current = self.agent.check_command
        self.ui.say(f"After edits, Kode runs: {current}" if current else "No check command set")
        if not current:
            self.ui.note("Set one with /check COMMAND. If it fails, Kode gets the output and tries to fix it.")

    def cmd_diff(self, _):
        diff = self.toolbox.session_diff()
        if diff:
            self.ui.diff(diff, 1000)
        else:
            self.ui.note("No file changes yet")

    def cmd_undo(self, _):
        restored, skipped = self.toolbox.undo()
        if restored:
            self.ui.say(f"Reverted {', '.join(restored)}")
            self.agent.context.messages.append(
                {"role": "user", "content": f"[I undid your last edits to: {', '.join(restored)}]"}
            )
            self.save()
        if skipped:
            self.ui.error(f"Left alone, because they changed since: {', '.join(skipped)}")
        if not restored and not skipped:
            self.ui.note("Nothing to undo (changes made by shell commands aren't tracked)")

    def cmd_init(self, _):
        self.work(prompts.INIT)
        self.agent.refresh_project()

    def shell(self, command: str):
        """!command: run by the user, so no approval, and shared with the model."""
        action = self.toolbox.prepare("run_command", {"command": command})
        with self.ui.running(action) as progress:
            self.toolbox.on_output = progress
            result = action.run()
        self.ui.tool_done(action, result)
        self.agent.context.messages.append({"role": "user", "content": f"[I ran `{command}`]\n{result}"})
        self.save()

    # -- interactive prompt --------------------------------------------------

    def complete(self, text: str) -> tuple[int, list[Completion]]:
        """What the menu under the input box offers: (where the word starts, matches)."""
        if re.fullmatch(r"/\w*", text):
            return 0, [Completion(c, c, about, submit=True) for c, about in COMMANDS.items() if c.startswith(text)]
        word = re.search(r"(?<!\S)@(\S*)$", text)
        if not word:
            return 0, []
        needle = word.group(1).lower()
        if self.files is None:
            self.files = self.toolbox.files()
        found = [f for f in self.files if needle in f.lower()]
        found.sort(key=lambda f: (not os.path.basename(f).lower().startswith(needle), len(f)))
        return word.start(), [Completion(f"@{f} ", f) for f in found[:50]]

    def load_history(self) -> list[str]:
        try:
            lines = (home() / "history.jsonl").read_text(encoding="utf-8").splitlines()
            return [e for e in map(json.loads, lines) if isinstance(e, str)]
        except (OSError, ValueError):
            return []

    def remember_input(self, text: str):
        history = self.ui.editor.history
        if history and history[-1] == text:
            return
        history.append(text)
        del history[:-500]
        try:
            write_private(home() / "history.jsonl", "".join(json.dumps(h) + "\n" for h in history))
        except OSError:
            pass

    def read(self) -> str:
        """The next message: one queued while Kode was busy, or from the input box."""
        self.files = None  # list them again, but only once per message
        queue = self.ui.listener.queue
        text = queue.pop(0) if queue else self.ui.editor.read()
        self.remember_input(text)
        return text

    def welcome(self):
        root = self.toolbox.root
        user = os.path.expanduser("~")
        shown = "~" + root[len(user):] if root == user or root.startswith(user + os.sep) else root
        info = Text.assemble(
            (">_ ", "dim"), ("Kode", "bold"), (f" (v{__version__})\n\n", "dim"),
            ("model:     ", "dim"), self.backend.model, ("   /model", ACCENT), (" to change\n", "dim"),
            ("context:   ", "dim"), f"{self.agent.context.num_ctx:,} tokens\n",
            ("directory: ", "dim"), shown,
        )
        self.ui.console.print(Panel(info, expand=False, border_style="dim"))
        self.ui.console.print()

    def handle(self, text: str) -> bool:
        if text.startswith("/") and re.match(r"/\w*(\s|$)", text):
            return self.command(text)
        if text.startswith("!") and text[1:].strip():
            self.shell(text[1:].strip())
            return True
        self.work(text)
        return True

    def interactive(self, first: str = ""):
        self.files = None
        editor = self.ui.editor
        editor.history, editor.shortcuts = self.load_history(), SHORTCUTS
        editor.complete, editor.cycle_mode = self.complete, self.cycle_mode
        editor.reset()
        self.welcome()
        with self.ui.status(f"Loading {self.backend.model}"):
            self.backend.load()
        try:
            running = True
            while running:
                try:
                    text, first = first or self.read(), ""
                    self.ui.user(text)
                except EOFError:
                    break
                except KeyboardInterrupt:
                    continue  # pressed just before the input box took over; quitting takes two
                try:
                    running = self.handle(text)
                except KeyboardInterrupt:
                    self.ui.stopped()
                except (BackendError, ToolError, ValueError) as e:
                    self.ui.error(str(e))
                self.ui.console.print()
        finally:
            Session.tidy()
            self._unload(self.backend)
        self.ui.note("Bye! Pick up where you left off with: kode -c")

    def _unload(self, backend):
        if self.config.unload_on_exit:
            try:
                backend.unload()
            except (BackendError, KeyboardInterrupt):
                pass


def choose_model(config: Config, ui: UI) -> str:
    """First run: pick from what's installed."""
    models = OllamaBackend("", config.num_ctx, config.host).models()
    if not models:
        raise BackendError("No models are installed. Try: ollama pull qwen3.5:4b")
    if not ui.interactive:
        raise BackendError("Choose a model with --model. Installed: " + ", ".join(models))
    pick = ui.choose("Which model should Kode use?", models)
    if pick is None:
        raise KeyboardInterrupt
    Config.remember(model=models[pick])
    return models[pick]


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="kode", description="Agentic coding tool for local models with small context windows."
    )
    parser.add_argument("prompt", nargs="*", help="what to do; starts interactively when left out")
    parser.add_argument("-p", "--print", action="store_true", help="answer once, print the result and exit")
    parser.add_argument("-c", "--continue", dest="resume", action="store_true",
                        help="continue the last conversation in this directory")
    parser.add_argument("-m", "--model", help="Ollama model to use")
    parser.add_argument("-C", "--dir", default=".", help="project directory (default: current)")
    parser.add_argument("--mode", choices=MODES, help="what Kode may do without asking")
    parser.add_argument("--ctx", type=int, metavar="TOKENS", help="context window size")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, help="let the model think first")
    parser.add_argument("--host", help="Ollama address")
    parser.add_argument("--models", action="store_true", help="list installed models and exit")
    parser.add_argument("--version", action="version", version=f"kode {__version__}")
    return parser.parse_args(argv)


def start(args) -> int:
    config = Config.load()
    for name, value in (("model", args.model), ("mode", args.mode), ("num_ctx", args.ctx),
                        ("think", args.think), ("host", args.host)):
        if value is not None:
            setattr(config, name, value)
    config.validate()

    if args.models:
        print("\n".join(OllamaBackend("", config.num_ctx, config.host).models()))
        return 0

    root = os.path.realpath(os.path.expanduser(args.dir))
    if not os.path.isdir(root):
        raise ValueError(f"No such directory: {args.dir}")
    prompt = " ".join(args.prompt)
    if args.print:
        if not sys.stdin.isatty():
            prompt = "\n\n".join(p for p in (prompt, sys.stdin.read().strip()) if p)
        if not prompt:
            raise ValueError("Nothing to do: give a prompt, or pipe one in")
    elif not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("Input isn't a terminal. Use -p to run a single prompt.")

    ui = UI(interactive=not args.print)
    config.model = config.model or choose_model(config, ui)
    app = App(config, root, ui)
    if config.think and not app.backend.supports_thinking:
        app.agent.think = False
        ui.note(f"{config.model} doesn't support thinking, so it's off")
    if args.resume:
        sessions = Session.recent(app.toolbox.root)
        if sessions:
            app.restore(sessions[0])
        else:
            ui.note("No earlier conversation here, starting a new one")

    if args.print:
        answer = app.ask(prompt)
        if answer is None:
            return 1
        print(answer.strip())
        return 0
    # Launchers can leave interrupts ignored, and then nothing could stop the model.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # Held for the whole session, so keys typed between two screens aren't echoed or altered.
    with ui.keyboard.raw(signals=True):
        app.interactive(prompt)
    return 0


def main(argv=None) -> int:
    try:
        return start(parse_args(argv))
    except (BackendError, ValueError) as e:
        print(f"kode: {e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print(file=sys.stderr)
        return 130
