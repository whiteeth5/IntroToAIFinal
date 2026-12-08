"""Visualization: the session steps the real episode, and every control works headless."""
import os

import pytest

from sim.episode import RunConfig, run_episode
from viz.session import Session


def test_session_matches_batch_run():
    s = Session(RunConfig(difficulty="medium"))
    while s.step_forward():
        pass
    batch = run_episode(RunConfig(difficulty="medium"))
    assert len(s.frames) == 300
    assert s.frame["net_utility"] == batch.net_utility
    assert s.result.delivered_on_time == batch.delivered_on_time


def test_step_back_and_forward_replays_history():
    s = Session()
    for _ in range(10):
        s.step_forward()
    t = s.frame["t"]
    s.step_back(); s.step_back()
    assert s.frame["t"] == t - 2
    s.step_forward()
    assert s.frame["t"] == t - 1 and len(s.frames) == 11


def test_viewer_controls_headless():
    pygame = pytest.importorskip("pygame")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from viz.pygame_view import Viewer
    v = Viewer(Session(), headless=True)
    for key in ("step", "step", "back", "play", "play", "difficulty", "policy", "game",
                "inspection", "restart"):
        assert v.act(key)
        v.draw()
    for k in (pygame.K_3, pygame.K_UP, pygame.K_DOWN, pygame.K_RIGHTBRACKET, pygame.K_LEFTBRACKET):
        v.handle_key(k)
        v.draw()
    assert v.s.cfg.difficulty == "hard" and v.s.cfg.downtime_cost == 5.0
    assert not v.act("quit")
