"""Logging-hook format shared by every component and read by the visualization.

Each event is one JSON object per line (JSON Lines):
    {"component": "mdp", "event": "vi_sweep", "step": 3, "data": {...}}

component: "search" | "csp" | "game" | "mdp" | "rl" | "bayes" | "loop"
event:     a short snake_case name defined by the component
step:      sweep / iteration / episode / time-step counter
data:      any JSON-serializable payload
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, List, Optional


class EventLogger:
    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None
        self.events: List[dict] = []
        self.listeners: List[Callable[[dict], None]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def subscribe(self, fn: Callable[[dict], None]) -> None:
        """Visualization registers here to receive events live."""
        self.listeners.append(fn)

    def log(self, component: str, event: str, step: int, data: Any) -> None:
        rec = {"component": component, "event": event, "step": step, "data": data}
        self.events.append(rec)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        for fn in self.listeners:
            fn(rec)


NULL_LOGGER = EventLogger()
