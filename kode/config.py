"""User configuration, stored in ~/.kode/config.json (override with KODE_HOME)."""

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MODES = {
    "plan": "read-only: explore and propose, change nothing",
    "ask": "ask before edits and shell commands",
    "edits": "edit files freely, ask before shell commands",
    "yolo": "do everything without asking (dangerous commands still ask)",
}


def home() -> Path:
    return Path(os.environ.get("KODE_HOME") or Path.home() / ".kode")


def write_private(path: Path, text: str):
    """Write atomically, readable only by the current user."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


@dataclass
class Config:
    model: str = ""
    host: str = ""  # empty: OLLAMA_HOST, then Ollama's default
    num_ctx: int = 16384  # capped at what the model supports
    mode: str = "ask"
    think: bool = False
    max_steps: int = 50  # model calls per request before pausing
    command_timeout: int = 120
    keep_alive: str = "30m"
    unload_on_exit: bool = True
    options: dict = field(default_factory=dict)  # extra Ollama options

    @classmethod
    def load(cls) -> "Config":
        path = home() / "config.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as e:
            raise ValueError(f"Can't read {path}: {e}") from e
        if not isinstance(raw, dict):
            raise ValueError(f"{path} must contain a JSON object")

        config = cls()
        for f in fields(cls):
            if f.name not in raw:
                continue
            value, expected = raw[f.name], type(getattr(config, f.name))
            if type(value) is not expected:
                raise ValueError(f"{path}: {f.name} must be of type {expected.__name__}")
            setattr(config, f.name, value)
        config.validate()
        return config

    def validate(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of: {', '.join(MODES)}")
        if self.num_ctx < 2048:
            raise ValueError("num_ctx must be at least 2048")
        if self.max_steps < 1 or self.command_timeout < 1:
            raise ValueError("max_steps and command_timeout must be positive")

    @staticmethod
    def remember(**changes):
        """Persist only these settings, leaving one-off CLI flags out of the file."""
        stored = asdict(Config.load())
        stored.update(changes)
        write_private(home() / "config.json", json.dumps(stored, indent=2) + "\n")
