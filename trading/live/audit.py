"""Append-only JSONL record of every order intent, result and safety action."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

LOG_DIR = Path("logs")


def log(event: str, **data) -> None:
    now = datetime.now(UTC)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / f"orders_{now:%Y%m%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": now.isoformat(), "event": event, **data}, default=str) + "\n")
