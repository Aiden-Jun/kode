"""Stand-ins for the model and the user, so no test needs Ollama."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from kode.agent import Decision
from kode.backend import Chunk


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


class FakeBackend:
    """Plays back a script: strings, lists of calls, Chunks, or exceptions."""

    model = "fake"
    supports_thinking = True

    def __init__(self, *script, num_ctx=16384):
        self.script = list(script)
        self.num_ctx = num_ctx
        self.requests = []

    def chat(self, messages, tools=None, think=False, max_tokens=None):
        self.requests.append(json.loads(json.dumps(messages)))
        step = self.script.pop(0)
        if isinstance(step, BaseException) or (isinstance(step, type) and issubclass(step, BaseException)):
            raise step
        if isinstance(step, str):
            step = Chunk(content=step)
        elif isinstance(step, list):
            step = Chunk(tool_calls=step)
        yield step
        yield Chunk(done=True, done_reason=step.done_reason or "stop", output_tokens=5, seconds=0.1)


class FakeUI:
    interactive = True

    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.asked, self.errors, self.notes = [], [], []
        self.stops = 0

    @contextmanager
    def reply(self):
        yield self

    def thinking(self, text): pass
    def content(self, text): pass

    @contextmanager
    def status(self, text):
        yield

    @contextmanager
    def running(self, action):
        yield lambda line: None

    def note(self, text): self.notes.append(text)
    def error(self, text): self.errors.append(text)
    def tool_done(self, action, result): pass
    def tool_failed(self, title, reason): pass
    def user(self, text): pass
    def stopped(self): self.stops += 1
    def confirm(self, question): return False

    def approve(self, action):
        self.asked.append(action)
        decision = self.decisions.pop(0) if self.decisions else Decision(True)
        if isinstance(decision, type):
            raise decision
        return decision


@contextmanager
def ollama_server(*replies, capabilities=("completion", "tools"), context_length=32768):
    """A fake Ollama speaking the real HTTP protocol. Yields (url, chat requests)."""
    replies, requests = list(replies), []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def send(self, *objects, status=200):
            body = "".join(json.dumps(o) + "\n" for o in objects).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send({"models": [{"model": "fake:latest"}, {"model": "other:latest"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/show":
                if body["model"].startswith("missing"):
                    return self.send({"error": "not found"}, status=404)
                return self.send({"capabilities": list(capabilities),
                                  "model_info": {"fake.context_length": context_length}})
            if self.path == "/api/generate":
                return self.send({"model": body["model"], "response": "", "done": True})
            requests.append(body)
            reply = replies.pop(0)
            message = {"role": "assistant", "content": ""}
            if isinstance(reply, str):
                parts = [{"message": {**message, "content": p}, "done": False} for p in reply.splitlines(True)]
            else:
                calls = [{"function": c} for c in reply]
                parts = [{"message": {**message, "tool_calls": calls}, "done": False}]
            self.send(*parts, {"message": message, "done": True, "done_reason": "stop",
                               "prompt_eval_count": 900, "eval_count": 20, "eval_duration": 10**9})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
