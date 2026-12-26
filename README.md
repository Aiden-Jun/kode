# Kode

Agentic coding tool designed for LLMs with small context windows

![Example session: Kode asks before fixing a bug in calc.py](images/kode.png)

## Install
You need Python 3.10+ and [Ollama](https://ollama.com/).

```bash
pip install -e .
```

This adds the `kode` command. Without installing, use `python main.py` instead.

## Use

```bash
kode                          # start in the current directory
kode "fix the failing test"   # start with a request
kode -c                       # continue the last conversation here
kode -p "explain main.py"     # answer once and exit, for scripts
git diff | kode -p "review this"
```

The first run asks which model to use and remembers it. `kode --help` lists all options.

In a conversation:

| | |
|---|---|
| `/` | commands, `/help` lists them all |
| `@` | attach a file or directory |
| `!` | run a shell command yourself and share the output |
| shift+tab | switch between ask, edits and plan mode |
| esc | interrupt Kode |
| type while Kode works | your message reaches it after the current step |
| `\` then enter, ctrl+j or option+enter | new line |
| `/check pytest -q` | run this after every change; if it fails, Kode tries to fix it |
| `/diff` `/undo` | see or revert Kode's file edits |
| `/compact` `/clear` `/resume` | manage conversations |
| `/init` | write a `KODE.md` with project notes that Kode reads every time |

Kode runs on macOS and Linux.

## Permissions

| Mode | File edits | Shell commands |
|---|---|---|
| `plan` | no | read-only ones |
| `ask` (default) | asks | asks, except read-only ones |
| `edits` | yes | asks, except read-only ones |
| `yolo` | yes | yes, but asks for dangerous ones like `rm -r` or `git push` |

File tools can't leave the project directory. Shell commands you approve can do anything you can:
the checks catch mistakes, they are not a sandbox.

## Small context windows

- Kode sets Ollama's context size itself. Otherwise Ollama uses its own default and silently drops the oldest text.
- The prompt includes a small map of the project's most used definitions, so the model explores less blindly.
- Tool output is limited to a fifth of the window. Long files are read in parts, and long command output
  is saved so the model can look up the rest.
- When the window fills up, Kode removes old tool output first, then summarises older messages. The list of
  changed files and your latest messages are kept by Kode itself instead of relying on the summary.
- Tool calls from a reply that was cut off never run, since they may be incomplete.
- Slightly wrong edits (indentation, trailing spaces, curly quotes) and tool calls written as text still work.
- A model that gets stuck repeating itself is stopped.

These ideas owe a lot to Aider, Codex, Gemini CLI, OpenCode and Pi.

## Models
The model must have the "tools" tag on Ollama

![Example](images/model_example.png)

Lighter: [Qwen 3.5 4B](https://ollama.com/library/qwen3.5:4b)

Heavier: [Qwen 3.5 9B](https://ollama.com/library/qwen3.5:9b), [Ministral 3 8B](https://ollama.com/library/ministral-3:8b)

## Settings
`~/.kode/config.json`, all optional:

```json
{
  "model": "qwen3.5:4b",
  "num_ctx": 16384,
  "mode": "ask",
  "think": false,
  "max_steps": 50,
  "command_timeout": 120,
  "keep_alive": "30m",
  "unload_on_exit": true,
  "host": "",
  "options": {"temperature": 0.3}
}
```

A larger `num_ctx` needs more memory.

## Tests
They use a fake Ollama, so no model is needed.

```bash
python -m unittest
```
