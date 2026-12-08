from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

from search.grid_search import WarehouseLayout, astar_search
from shared.logging_hooks import EventLogger, NULL_LOGGER
from shared.schemas import Cell, WorldState, make_rng


@dataclass(frozen=True)
class GameState:
    """
    Two-turn local game slice from a WorldState:
      - MAX (picker/drone): chooses next movement/action cell or holds position
      - MIN (adversarial congestion/aisle blocker) or CHANCE (stochastic congestion shift)
    """

    robot_cell: Cell
    goal_cell: Cell
    congested_cells: Tuple[Cell, ...]
    battery_kwh: float
    battery_capacity: float
    step: int
    depth: int


class WarehouseGameSolver:
    """
    Implements:
      - Minimax with alpha-beta pruning (adversarial congestion / aisle contention)
      - Expectimax (stochastic congestion / arrival outcomes using make_rng)
    """

    def __init__(
        self,
        layout: WarehouseLayout,
        seed: int = 11,
        logger: EventLogger = NULL_LOGGER,
    ):
        self.layout = layout
        self.seed = seed
        self.rng = make_rng(seed)
        self.logger = logger
        self.stats = {
            "nodes_evaluated": 0,
            "pruned_branches": 0,
            "chance_branches": 0,
            "runtime_ms": 0.0,
        }

    def _reset_stats(self) -> None:
        self.stats = {
            "nodes_evaluated": 0,
            "pruned_branches": 0,
            "chance_branches": 0,
            "runtime_ms": 0.0,
        }

    def max_actions(self, state: GameState) -> List[Cell]:
        blocked = set(state.congested_cells)
        moves = self.layout.neighbors(state.robot_cell, extra_blocked=blocked)
        # Allow waiting in place if battery is low or path is congested
        if state.robot_cell not in blocked:
            moves.append(state.robot_cell)
        return moves if moves else [state.robot_cell]

    def min_actions(self, state: GameState) -> List[Tuple[Cell, ...]]:
        """
        Adversary places or shifts up to 1 congestion cell near the robot or goal.
        Keeps branching factor compact and realistic for bounded depth search.
        """
        forbidden = {
            state.robot_cell,
            state.goal_cell,
            self.layout.packing_cell,
            self.layout.charging_cell,
        } | set(self.layout.blocked_cells)

        candidates: List[Cell] = []
        for anchor in (state.robot_cell, state.goal_cell):
            for nb in self.layout.neighbors(anchor):
                if nb not in forbidden and nb not in candidates:
                    candidates.append(nb)

        if not candidates:
            return [state.congested_cells]

        options: List[Tuple[Cell, ...]] = [state.congested_cells]
        for c in candidates[:3]:
            options.append((c,))
        return options

    def chance_outcomes(self, state: GameState) -> List[Tuple[float, Tuple[Cell, ...]]]:
        """
        Stochastic congestion distribution:
          - 0.60: no new congestion
          - 0.40 split evenly across up to 2 neighbor cells of goal/robot
        """
        forbidden = {
            state.robot_cell,
            state.goal_cell,
            self.layout.packing_cell,
            self.layout.charging_cell,
        } | set(self.layout.blocked_cells)

        hotspots: List[Cell] = []
        for anchor in (state.goal_cell, state.robot_cell):
            for nb in self.layout.neighbors(anchor):
                if nb not in forbidden and nb not in hotspots:
                    hotspots.append(nb)

        if not hotspots:
            return [(1.0, state.congested_cells)]

        chosen = hotspots[:2]
        p_each = 0.40 / len(chosen)
        outcomes: List[Tuple[float, Tuple[Cell, ...]]] = [(0.60, state.congested_cells)]
        for c in chosen:
            outcomes.append((p_each, (c,)))
        return outcomes

    def evaluate(self, state: GameState) -> float:
        """
        Higher score is better for MAX (closer to goal, enough battery, fewer congestions).
        """
        if state.robot_cell == state.goal_cell:
            return 100.0

        path, _ = astar_search(
            self.layout,
            state.robot_cell,
            state.goal_cell,
            congested=set(state.congested_cells),
        )
        if not path:
            # Congestion is temporary: score the clear-route distance plus a wait
            # cost instead of a flat -50, so a single blocked cell in a corridor
            # does not make every move tie (which made minimax stand still).
            free_path, _ = astar_search(self.layout, state.robot_cell, state.goal_cell)
            dist_penalty = -float(len(free_path) - 1) - 5.0 if free_path else -50.0
        else:
            dist_penalty = -float(len(path) - 1)

        battery_ratio = (
            state.battery_kwh / state.battery_capacity if state.battery_capacity > 0 else 1.0
        )
        battery_bonus = 10.0 * battery_ratio if battery_ratio > 0.15 else -25.0
        congestion_penalty = -3.0 * len(state.congested_cells)
        return dist_penalty + battery_bonus + congestion_penalty

    def minimax_alpha_beta(
        self,
        world: WorldState,
        goal_cell: Cell,
        depth: int = 3,
    ) -> Tuple[Optional[Cell], float, dict]:
        t0 = time.perf_counter()
        self._reset_stats()

        root = GameState(
            robot_cell=world.robot_cell,
            goal_cell=goal_cell,
            congested_cells=world.congested_cells,
            battery_kwh=world.battery_kwh,
            battery_capacity=world.battery_capacity,
            step=world.t,
            depth=depth,
        )

        def max_node(s: GameState, d: int, alpha: float, beta: float) -> Tuple[float, Optional[Cell]]:
            self.stats["nodes_evaluated"] += 1
            if d == 0 or s.robot_cell == s.goal_cell:
                return self.evaluate(s), None

            best_val = float("-inf")
            best_move: Optional[Cell] = None

            for move in self.max_actions(s):
                next_s = GameState(
                    robot_cell=move,
                    goal_cell=s.goal_cell,
                    congested_cells=s.congested_cells,
                    battery_kwh=max(0.0, s.battery_kwh - (0.05 if move != s.robot_cell else 0.01)),
                    battery_capacity=s.battery_capacity,
                    step=s.step + 1,
                    depth=d - 1,
                )
                val, _ = min_node(next_s, d - 1, alpha, beta)
                if val > best_val:
                    best_val = val
                    best_move = move
                alpha = max(alpha, best_val)
                if beta <= alpha:
                    self.stats["pruned_branches"] += 1
                    break

            return best_val, best_move

        def min_node(s: GameState, d: int, alpha: float, beta: float) -> Tuple[float, Optional[Cell]]:
            self.stats["nodes_evaluated"] += 1
            if d == 0 or s.robot_cell == s.goal_cell:
                return self.evaluate(s), None

            best_val = float("inf")
            for cong in self.min_actions(s):
                next_s = GameState(
                    robot_cell=s.robot_cell,
                    goal_cell=s.goal_cell,
                    congested_cells=cong,
                    battery_kwh=s.battery_kwh,
                    battery_capacity=s.battery_capacity,
                    step=s.step,
                    depth=d - 1,
                )
                val, _ = max_node(next_s, d - 1, alpha, beta)
                if val < best_val:
                    best_val = val
                beta = min(beta, best_val)
                if beta <= alpha:
                    self.stats["pruned_branches"] += 1
                    break

            return best_val, None

        score, chosen_move = max_node(root, depth, float("-inf"), float("inf"))
        self.stats["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
        payload = {
            "algorithm": "minimax_alpha_beta",
            "chosen_move": chosen_move,
            "score": score,
            **self.stats,
        }
        self.logger.log("game", "minimax_decision", world.t, payload)
        return chosen_move, score, payload

    def expectimax(
        self,
        world: WorldState,
        goal_cell: Cell,
        depth: int = 3,
    ) -> Tuple[Optional[Cell], float, dict]:
        t0 = time.perf_counter()
        self._reset_stats()

        root = GameState(
            robot_cell=world.robot_cell,
            goal_cell=goal_cell,
            congested_cells=world.congested_cells,
            battery_kwh=world.battery_kwh,
            battery_capacity=world.battery_capacity,
            step=world.t,
            depth=depth,
        )

        def max_val(s: GameState, d: int) -> Tuple[float, Optional[Cell]]:
            self.stats["nodes_evaluated"] += 1
            if d == 0 or s.robot_cell == s.goal_cell:
                return self.evaluate(s), None

            best_score = float("-inf")
            best_move: Optional[Cell] = None
            for move in self.max_actions(s):
                next_s = GameState(
                    robot_cell=move,
                    goal_cell=s.goal_cell,
                    congested_cells=s.congested_cells,
                    battery_kwh=max(0.0, s.battery_kwh - (0.05 if move != s.robot_cell else 0.01)),
                    battery_capacity=s.battery_capacity,
                    step=s.step + 1,
                    depth=d - 1,
                )
                val = chance_val(next_s, d - 1)
                if val > best_score:
                    best_score = val
                    best_move = move
            return best_score, best_move

        def chance_val(s: GameState, d: int) -> float:
            self.stats["nodes_evaluated"] += 1
            if d == 0 or s.robot_cell == s.goal_cell:
                return self.evaluate(s)

            outcomes = self.chance_outcomes(s)
            self.stats["chance_branches"] += len(outcomes)
            expected = 0.0
            for prob, cong in outcomes:
                next_s = GameState(
                    robot_cell=s.robot_cell,
                    goal_cell=s.goal_cell,
                    congested_cells=cong,
                    battery_kwh=s.battery_kwh,
                    battery_capacity=s.battery_capacity,
                    step=s.step,
                    depth=d - 1,
                )
                move_score, _ = max_val(next_s, d - 1)
                expected += prob * move_score
            return expected

        score, chosen_move = max_val(root, depth)
        self.stats["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
        payload = {
            "algorithm": "expectimax",
            "chosen_move": chosen_move,
            "expected_score": score,
            **self.stats,
        }
        self.logger.log("game", "expectimax_decision", world.t, payload)
        return chosen_move, score, payload