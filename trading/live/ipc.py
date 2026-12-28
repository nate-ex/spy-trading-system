"""Commands to, and status from, the trading process, through two small files."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

DIR = Path("run")
ACTIONS = ("pause", "resume", "kill")


def _write(path: Path, data: dict) -> None:
    """Write then rename, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def send(action: str) -> dict:
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}, expected one of {ACTIONS}")
    command = {"id": str(uuid.uuid4()), "action": action, "at": datetime.now(UTC).isoformat()}
    _write(DIR / "command.json", command)
    return command


def pending(last_id: str | None) -> dict | None:
    command = _read(DIR / "command.json")
    return command if command and command.get("id") != last_id else None


def write_status(**status) -> None:
    _write(DIR / "status.json", {**status, "updated": datetime.now(UTC).isoformat()})
