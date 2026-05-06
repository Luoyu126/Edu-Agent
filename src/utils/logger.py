"""Structured session logging utilities."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def get_log_dir() -> Path:
    """Return root log directory and ensure it exists."""
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def get_sessions_log_dir() -> Path:
    """Directory for per-session jsonl logs."""
    path = get_log_dir() / "sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_summaries_log_dir() -> Path:
    """Directory for end-of-session summary json logs."""
    path = get_log_dir() / "summaries"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_session_log_path(session_id: str) -> Path:
    """Path of session event stream file."""
    return get_sessions_log_dir() / f"{session_id}.jsonl"


def get_session_summary_path(session_id: str) -> Path:
    """Path of session summary file."""
    return get_summaries_log_dir() / f"{session_id}.json"


def append_session_event(session_id: str, event: dict[str, Any]) -> None:
    """Append one jsonl log event."""
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        **event,
    }
    log_path = get_session_log_path(session_id)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_session_events(session_id: str) -> list[dict[str, Any]]:
    """Read all events for a session."""
    log_path = get_session_log_path(session_id)
    if not log_path.exists():
        return []

    events: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def write_session_summary(session_id: str, summary: dict[str, Any]) -> Path:
    """Write summary JSON and return file path."""
    summary_path = get_session_summary_path(session_id)
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        **summary,
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path
