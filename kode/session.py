"""Saved conversations, one JSON file each in ~/.kode/sessions."""

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field

from .config import home, write_private

KEEP = 100


@dataclass
class Session:
    cwd: str
    model: str = ""
    id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4])
    title: str = ""
    updated: float = 0.0
    messages: list = field(default_factory=list)

    def save(self):
        if not self.messages:
            return
        self.updated = time.time()
        write_private(home() / "sessions" / f"{self.id}.json", json.dumps(asdict(self), ensure_ascii=False))

    @staticmethod
    def recent(cwd: str) -> list["Session"]:
        """Sessions for this directory, newest first."""
        found = []
        for path in (home() / "sessions").glob("*.json"):
            try:
                session = Session(**json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                continue  # damaged, or from another version
            if session.cwd == cwd:
                found.append(session)
        return sorted(found, key=lambda s: s.updated, reverse=True)

    @staticmethod
    def tidy():
        """Keep the newest sessions only."""
        paths = sorted((home() / "sessions").glob("*.json"), key=lambda p: p.name, reverse=True)
        for path in paths[KEEP:]:
            try:
                os.remove(path)
            except OSError:
                pass


def ago(timestamp: float) -> str:
    seconds = max(0, time.time() - timestamp)
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size:
            return f"{int(seconds // size)}{unit} ago"
    return "just now"
