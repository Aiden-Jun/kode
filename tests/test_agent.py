import tempfile
import unittest
from pathlib import Path

from kode import prompts
from kode.agent import Agent, Decision, calls_in_text, is_chanting
from kode.backend import BackendError, Chunk
from kode.context import REMOVED, Context
from kode.permissions import Permissions
from kode.tools import Toolbox

from .helpers import FakeBackend, FakeUI, call


class AgentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "f.txt").write_text("hello\n")

    def agent(self, *script, ui=None, mode="ask", num_ctx=16384, **kwargs):
        self.backend = FakeBackend(*script, num_ctx=num_ctx)
        self.ui = ui or FakeUI()
        return Agent(self.backend, Toolbox(str(self.root)), Permissions(mode, str(self.root)), self.ui, **kwargs)

    def assert_valid_history(self, agent):
        """Every tool call is followed by exactly one result."""
        waiting = 0
        for m in agent.context.messages:
            if m["role"] == "tool":
                waiting -= 1
            else:
                self.assertEqual(waiting, 0)
                waiting = len(m.get("tool_calls", []))
        self.assertEqual(waiting, 0)

    def test_model_sees_its_calls_and_results(self):
        agent = self.agent([call("read_file", path="f.txt")], "It says hello")
        self.assertEqual(agent.run("what's in f.txt?"), "It says hello")
        assistant, result = self.backend.requests[1][-2:]
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(result, {"role": "tool", "content": "hello", "tool_name": "read_file"})
        self.assertNotIn("_request", self.backend.requests[0][1])

    def test_bad_calls_are_reported_not_fatal(self):
        agent = self.agent([call("read_file", wrong=1), call("nope"), call("read_file", path="gone")], "ok")
        self.assertEqual(agent.run("x"), "ok")
        self.assertTrue(all(m["content"].startswith("Error:") for m in self.backend.requests[1][-3:]))

    def test_decline_stops_and_feedback_continues(self):
        write = [call("write_file", path="a", content="x"), call("read_file", path="f.txt")]
        agent = self.agent(write, ui=FakeUI(Decision(False)))
        self.assertIsNone(agent.run("x"))
        self.assert_valid_history(agent)
        self.assertFalse((self.root / "a").exists())

        agent = self.agent(write, "ok", ui=FakeUI(Decision(False, feedback="use b")))
        self.assertEqual(agent.run("x"), "ok")
        self.assertIn("use b", str(self.backend.requests[1]))

    def test_always_allows_later_edits(self):
        agent = self.agent([call("write_file", path="a", content="x"), call("write_file", path="b", content="x")],
                           "ok", ui=FakeUI(Decision(True, always=True)))
        agent.run("x")
        self.assertEqual(len(self.ui.asked), 1)
        self.assertTrue((self.root / "b").exists())

    def test_interrupts_keep_history_valid(self):
        agent = self.agent([call("write_file", path="a", content="x"), call("read_file", path="f.txt")],
                           ui=FakeUI(KeyboardInterrupt))
        self.assertIsNone(agent.run("x"))
        self.assert_valid_history(agent)
        agent = self.agent(KeyboardInterrupt)
        self.assertIsNone(agent.run("x"))
        self.assertIn("interrupted", agent.context.messages[-1]["content"])

    def test_failed_request_is_forgotten(self):
        agent = self.agent(BackendError("down"))
        self.assertIsNone(agent.run("x"))
        self.assertEqual(agent.context.messages, [])
        self.assertEqual(self.ui.errors, ["down"])

    def test_plan_mode(self):
        agent = self.agent([call("write_file", path="a", content="x")], "plan", mode="plan")
        self.assertEqual(agent.run("x"), "plan")
        self.assertFalse((self.root / "a").exists())
        self.assertNotIn("write_file", str(agent.tools))
        self.assertIn("Plan mode", agent.system)

    def test_repetition_is_stopped(self):
        agent = self.agent(*[[call("read_file", path="f.txt")]] * 9)
        self.assertIsNone(agent.run("x"))
        self.assertEqual(len(self.backend.requests), 5)
        self.assertIn("exact call 3 times", str(self.backend.requests[3]))

    def test_empty_and_cut_off_replies_are_nudged(self):
        self.assertEqual(self.agent("", "done").run("x"), "done")
        self.assertEqual(self.agent(Chunk(content="par", done_reason="length"), "done").run("x"), "done")
        self.assertIsNone(self.agent("", "", "").run("x"))

    def test_step_limit(self):
        agent = self.agent(*[[call("read_file", path="f.txt")]] * 3, max_steps=2)
        self.assertIsNone(agent.run("x"))
        self.assertEqual(len(self.backend.requests), 2)

    def test_calls_written_as_text(self):
        expected = [call("read_file", path="a")]
        blob = '{"name": "read_file", "arguments": {"path": "a"}}'
        for text in (blob, f"```json\n{blob}\n```", f"<tool_call>\n{blob}\n</tool_call>",
                     "<tool_call><function=read_file>\n<parameter=path>\na\n</parameter>\n</function></tool_call>"):
            self.assertEqual(calls_in_text(text), ("", expected), text)
        for text in ("hello", f"You could send:\n```json\n{blob}\n```", '{"name": "bob", "arguments": {}}'):
            self.assertEqual(calls_in_text(text), (text, []))

    def test_long_sessions_stay_inside_the_window(self):
        (self.root / "big.txt").write_text("some words here\n" * 5000)
        script = []
        for i in range(30):
            script.append([call("read_file", path="big.txt", start_line=1 + i * 100)])

        class Backend(FakeBackend):
            summaries = 0

            def chat(self, messages, tools=None, think=False, max_tokens=None):
                if messages[-1]["content"] == prompts.SUMMARIZE_HERE or "<transcript>" in messages[0]["content"]:
                    self.summaries += 1
                    yield Chunk(content="Goal: read. " * 20)
                    return
                yield from super().chat(messages, tools, think, max_tokens)

        backend = Backend(*script, "done", num_ctx=4096)
        ui = FakeUI()
        agent = Agent(backend, Toolbox(str(self.root)), Permissions("ask", str(self.root)), ui)
        self.assertEqual(agent.run("read ALL of big.txt"), "done")
        self.assertGreater(backend.summaries, 0)
        for request in backend.requests:
            self.assertLess(sum(len(str(m)) for m in request) / 3.5, 4096)
            self.assertIn("read ALL of big.txt", str(request))  # the task is never lost
        self.assert_valid_history(agent)


    def test_calls_from_a_cut_off_reply_never_run(self):
        half = Chunk(tool_calls=[call("write_file", path="a", content="half a fi")], done_reason="length")
        agent = self.agent(half, "sorry")
        self.assertEqual(agent.run("x"), "sorry")
        self.assertFalse((self.root / "a").exists())
        self.assertIn("Not run", self.backend.requests[1][-1]["content"])
        self.assert_valid_history(agent)

    def test_messages_typed_meanwhile_reach_the_model(self):
        agent = self.agent([call("read_file", path="f.txt")], "ok")
        waiting = [("use tabs", "use tabs")]
        agent.steer = lambda: [waiting.pop()] if waiting else []
        agent.run("x")
        self.assertEqual(self.backend.requests[1][-1], {"role": "user", "content": "use tabs"})

    def test_check_command_feeds_failures_back(self):
        fix = [call("write_file", path="ok", content="x")]
        agent = self.agent([call("write_file", path="a", content="x")], "done", fix, "fixed")
        agent.check_command = "test -f ok"
        self.assertEqual(agent.run("x"), "fixed")
        self.assertIn("Automatic check", self.backend.requests[2][-1]["content"])
        agent = self.agent("just talk")
        agent.check_command = "false"
        self.assertEqual(agent.run("x"), "just talk")  # nothing edited, nothing to check

    def test_check_gives_up(self):
        script = []
        for i in range(4):
            script += [[call("write_file", path=f"n{i}", content="x")], f"try {i}"]
        agent = self.agent(*script)
        agent.check_command = "false"
        self.assertEqual(agent.run("x"), "try 3")

    def test_same_test_after_each_edit_is_not_a_loop(self):
        script = []
        for i in range(7):
            script += [[call("write_file", path=f"n{i}", content="x")], [call("run_command", command="false")]]
        self.assertEqual(self.agent(*script, "done").run("x"), "done")

    def test_chanting_is_stopped(self):
        self.assertTrue(is_chanting("So I need to check the file again. " * 60))
        self.assertFalse(is_chanting("\n".join(f"- step {i}: update module number {i} and its tests" for i in range(90))))
        self.assertFalse(is_chanting("-" * 3000))
        self.assertFalse(is_chanting("```\n" + "x = compute_the_value(1, 2, 3, 4, 5)\n" * 60))
        agent = self.agent(Chunk(content="I should look at this once more now. " * 60), "ok")
        self.assertEqual(agent.run("x"), "ok")
        self.assertLess(len(agent.context.messages[1]["content"]), 600)

    def test_progress_is_reported_with_valid_history(self):
        agent = self.agent([call("read_file", path="f.txt")], [call("read_file", path="f.txt")], "ok")
        saves = []
        agent.on_progress = lambda: (self.assert_valid_history(agent), saves.append(1))
        agent.run("x")
        self.assertEqual(len(saves), 2)

    def test_summary_reuses_the_prompt_and_falls_back(self):
        notes = "Goal: something specific that is worth remembering for the rest of this session, really."
        for script in ([notes], [[call("read_file", path="f.txt")], notes]):
            agent = self.agent("hi", *script)
            agent.run("hello")
            self.assertTrue(agent.compact(everything=True))
            self.assertIn(notes, agent.context.messages[0]["content"])
        self.assertEqual(self.backend.requests[1][:2], self.backend.requests[0][:2])
        self.assertIn("<transcript>", self.backend.requests[2][0]["content"])


class ContextTests(unittest.TestCase):
    def test_prune_keeps_recent_results_and_saves_commands(self):
        c = Context(8192)
        c.messages = [{"role": "tool", "content": "x" * 1000, "tool_name": n}
                      for n in ("read_file", "run_command", *["read_file"] * 4)]
        self.assertGreater(c.prunable(), 400)
        self.assertTrue(c.prune(lambda text: "output:7"))
        self.assertEqual(c.messages[0]["content"], REMOVED)
        self.assertIn("path=output:7", c.messages[1]["content"])
        self.assertTrue(all(len(m["content"]) == 1000 for m in c.messages[2:]))
        self.assertFalse(c.prune(lambda text: ""))

    def test_requests_and_files_survive_repeated_compaction(self):
        c = Context(8192)
        for name in ("a.py", "b.py"):
            c.messages += [
                {"role": "user", "content": f"change {name} + attachment", "_request": f"change {name}"},
                {"role": "assistant", "content": "", "tool_calls": []},
                {"role": "tool", "content": f"Edited {name}.", "tool_name": "edit_file"},
            ]
            self.assertTrue(c.compact(lambda t: "", everything=True))
        text = c.messages[0]["content"]
        self.assertIn("Files changed so far: a.py, b.py", text)
        self.assertIn("- change a.py\n- change b.py", text)

    def test_calibration_ignores_nonsense(self):
        c = Context(8192)
        c.messages = [{"role": "user", "content": "x" * 3500}]
        c.calibrate(3)
        self.assertEqual(c.ratio, 1.0)
        c.calibrate(1500)
        self.assertEqual(c.tokens(), 1500)

    def test_nothing_to_compact(self):
        self.assertFalse(Context(8192).compact(lambda t: "s", everything=True))
