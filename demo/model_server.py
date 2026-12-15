"""AEGIS local monitoring server entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.backend.app import app  # noqa: E402


if __name__ == "__main__":
    print("AEGIS Autonomous Network Defense Agent")
    print("Dashboard & API: http://127.0.0.1:8000/")
    print("WebSocket:       ws://127.0.0.1:8000/ws/events")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
