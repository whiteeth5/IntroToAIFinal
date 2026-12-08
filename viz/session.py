"""Simulation side of the viewer: steps the episode generator and keeps every
frame, so the window can go forward live and back through history.

No Pygame here: the frame loop (viz/pygame_view.py) only reads Session.frame.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional

from search.grid_search import WarehouseLayout, build_warehouse
from shared.logging_hooks import EventLogger
from sim.episode import RunConfig, RunResult, iter_episode
from sim.partner_b import HighLevelPolicy

DIFFICULTIES = ("easy", "medium", "hard")
POLICIES = ("mdp", "q")
GAMES = ("expectimax", "alphabeta")
INSPECTIONS = ("vpi", "never", "always")

# events too frequent to be worth showing in the feed
_QUIET = {("bayes", "jam_belief"), ("loop", "turn"), ("search", "path_found")}


class Session:
    def __init__(self, cfg: Optional[RunConfig] = None):
        self._policies: Dict[str, HighLevelPolicy] = {}
        self.restart(cfg or RunConfig())

    # --- lifecycle -----------------------------------------------------------
    def restart(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        self.layout: WarehouseLayout = build_warehouse(cfg.difficulty)
        self.result = RunResult(config={})
        self.logger = EventLogger()
        self._buffer: List[dict] = []
        self.logger.subscribe(self._buffer.append)
        if cfg.policy not in self._policies:          # Q-learning trains once, then cached
            self._policies[cfg.policy] = HighLevelPolicy(cfg.policy)
        self._gen = iter_episode(cfg, self.logger, self._policies[cfg.policy], self.result)
        self.frames: List[dict] = []
        self.index = -1
        self.finished = False
        self.step_forward()                            # show turn 0 right away

    def change(self, **kw) -> None:
        self.restart(replace(self.cfg, **kw))

    def cycle(self, field: str, options) -> None:
        cur = getattr(self.cfg, field)
        self.change(**{field: options[(options.index(cur) + 1) % len(options)]})

    # --- stepping ------------------------------------------------------------
    @property
    def frame(self) -> Optional[dict]:
        return self.frames[self.index] if self.index >= 0 else None

    @property
    def at_live_edge(self) -> bool:
        return self.index == len(self.frames) - 1

    def step_forward(self) -> bool:
        if not self.at_live_edge:
            self.index += 1
            return True
        if self.finished:
            return False
        self._buffer.clear()
        try:
            frame = next(self._gen)
        except StopIteration:
            self.finished = True
            return False
        frame["events"] = [e for e in self._buffer
                           if (e["component"], e["event"]) not in _QUIET]
        frame["utility_history"] = (self.frames[-1]["utility_history"] if self.frames else []) \
            + [frame["net_utility"]]
        frame["trail"] = ((self.frames[-1]["trail"] if self.frames else []) + [frame["robot"]])[-25:]
        last_pkg = frame["packages"][-1] if frame["packages"] else \
            (self.frames[-1]["last_package"] if self.frames else None)
        frame["last_package"] = last_pkg
        last_csp = frame["csp_solved"] or (self.frames[-1]["last_csp"] if self.frames else None)
        frame["last_csp"] = last_csp
        last_game = frame["game"] or (self.frames[-1]["last_game"] if self.frames else None)
        frame["last_game"] = last_game if frame["game"] else \
            (dict(last_game, stale=True) if last_game else None)
        self.frames.append(frame)
        self.index += 1
        return True

    def step_back(self) -> None:
        self.index = max(0, self.index - 1)
