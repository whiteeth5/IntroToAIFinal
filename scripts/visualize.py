"""Live Pygame view of the integrated agent (Day 7 demo).

    python -m scripts.visualize                      # open the window (easy, MDP, expectimax)
    python -m scripts.visualize --difficulty hard --policy q --game alphabeta
    python -m scripts.visualize --gif                # backup: results/viz/episode_<difficulty>.gif

Keys: SPACE play/pause, RIGHT step, LEFT back, UP/DOWN speed, R restart,
1/2/3 difficulty, P policy, G game, I inspection, [ ] downtime cost, S screenshot, ESC quit.
"""
from __future__ import annotations

import argparse

from sim.episode import RunConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    d = RunConfig()                     # defaults from config.toml [sim.run]
    ap.add_argument("--policy", default=d.policy, choices=["mdp", "q"])
    ap.add_argument("--game", default=d.game, choices=["expectimax", "alphabeta"])
    ap.add_argument("--inspection", default=d.inspection, choices=["vpi", "never", "always"])
    ap.add_argument("--downtime", type=float, default=d.downtime_cost, help="camera downtime cost ($)")
    ap.add_argument("--gif", action="store_true", help="save a backup GIF + still image instead of opening a window")
    ap.add_argument("--turns", type=int, default=300, help="turns to record with --gif")
    args = ap.parse_args()
    cfg = RunConfig(difficulty=args.difficulty, policy=args.policy, game=args.game,
                    inspection=args.inspection, downtime_cost=args.downtime)

    if args.gif:
        from viz.pygame_view import save_gif
        path = save_gif(cfg, f"results/viz/episode_{args.difficulty}.gif", turns=args.turns,
                        still_at=min(args.turns - 1, 120))
        print(f"saved {path} (and a still .png next to it)")
        return

    from viz.pygame_view import Viewer
    from viz.session import Session
    Viewer(Session(cfg)).run()


if __name__ == "__main__":
    main()
