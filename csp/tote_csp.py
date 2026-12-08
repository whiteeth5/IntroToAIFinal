from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

from search.grid_search import WarehouseLayout, bfs_search
from shared.logging_hooks import EventLogger, NULL_LOGGER
from shared.schemas import Cell, Order


@dataclass(frozen=True)
class ToteSlot:
    

    slot_id: str
    picker_id: str
    max_weight: float
    max_items: int


class TotePackingCSP:
    """
    Packs Orders into ToteSlots and assigns pickers under explicit constraints:
      1. Tote weight capacity (global/tote weight limit)
      2. Tote item count capacity
      3. Fragility vs heavy items: fragile items cannot share a tote with heavy
         items (weight >= 5.0), and no fragile item can sit beneath heavy items
      4. Picker capacity limit (max items assigned to a single picker)
      5. Deadline feasibility: estimated travel time from packing station to item
         and back must not exceed item.deadline from current_step
    """

    def __init__(
        self,
        layout: WarehouseLayout,
        orders: List[Order],
        slots: List[ToteSlot],
        current_step: int = 0,
        max_items_per_picker: int = 6,
        use_mrv: bool = True,
        use_lcv: bool = True,
        use_forward_checking: bool = True,
        use_ac3: bool = True,
        logger: EventLogger = NULL_LOGGER,
    ):
        self.layout = layout
        self.orders = orders
        self.slots = slots
        self.current_step = current_step
        self.max_items_per_picker = max_items_per_picker
        self.use_mrv = use_mrv
        self.use_lcv = use_lcv
        self.use_forward_checking = use_forward_checking
        self.use_ac3 = use_ac3
        self.logger = logger

        self._order_by_id: Dict[int, Order] = {o.order_id: o for o in orders}
        self._slot_by_id: Dict[str, ToteSlot] = {s.slot_id: s for s in slots}
        self._round_trip_cache: Dict[Cell, int] = {}

        self.stats = {
            "backtracks": 0,
            "assignments_tried": 0,
            "pruned": 0,
            "ac3_revisions": 0,
            "runtime_ms": 0.0,
        }
        self.domains: Dict[int, List[str]] = self._init_domains()

    def _round_trip_steps(self, cell: Cell) -> int:
        if cell not in self._round_trip_cache:
            path, _ = bfs_search(self.layout, self.layout.packing_cell, cell)
            one_way_steps = len(path) - 1 if path else 999999
            self._round_trip_cache[cell] = 2 * one_way_steps
        return self._round_trip_steps_cached(cell, one_way_steps if path else 999999)

    def _round_trip_steps_cached(self, cell: Cell, steps: int) -> int:
        self._round_trip_cache[cell] = steps
        return steps

    def _get_round_trip(self, cell: Cell) -> int:
        if cell not in self._round_trip_cache:
            path, _ = bfs_search(self.layout, self.layout.packing_cell, cell)
            self._round_trip_cache[cell] = 2 * (len(path) - 1) if path else 999999
        return self._round_trip_cache[cell]

    @staticmethod
    def _is_heavy(order: Order) -> bool:
        return order.weight >= 5.0

    def _unary_valid(self, order: Order, slot: ToteSlot) -> bool:
        if order.weight > slot.max_weight + 1e-9:
            return False
        if slot.max_items < 1 or self.max_items_per_picker < 1:
            return False
        if self._get_round_trip(order.item_cell) > order.deadline:
            return False
        return True
    def _binary_compatible(self, o1: Order, s1: ToteSlot, o2: Order, s2: ToteSlot) -> bool:
        """
        Checks pairwise compatibility when both orders are placed into the SAME tote slot.
        Different tote slots do not conflict with each other directly except via picker count.
        """
        if s1.slot_id != s2.slot_id:
            return True
        if o1.weight + o2.weight > s1.max_weight + 1e-9:
            return False
        if s1.max_items < 2:
            return False
        if (o1.fragile and self._is_heavy(o2)) or (o2.fragile and self._is_heavy(o1)):
            return False
        return True

    def _global_slot_and_picker_valid(
        self, order: Order, slot_id: str, assignment: Dict[int, str]
    ) -> bool:
        slot = self._slot_by_id[slot_id]
        if not self._unary_valid(order, slot):
            return False

        in_slot = [self._order_by_id[oid] for oid, sid in assignment.items() if sid == slot_id]
        if len(in_slot) + 1 > slot.max_items:
            return False
        if sum(x.weight for x in in_slot) + order.weight > slot.max_weight + 1e-9:
            return False

        for existing in in_slot:
            if not self._binary_compatible(order, slot, existing, slot):
                return False

        # Picker global item cap
        picker_count = sum(
            1 for sid in assignment.values() if self._slot_by_id[sid].picker_id == slot.picker_id
        )
        if picker_count + 1 > self.max_items_per_picker:
            return False

        return True

    def _init_domains(self) -> Dict[int, List[str]]:
        domains: Dict[int, List[str]] = {}
        for order in self.orders:
            valid_slots = [s.slot_id for s in self.slots if self._unary_valid(order, s)]
            domains[order.order_id] = valid_slots
        return domains

    def _ac3(self, domains: Dict[int, List[str]], assigned_ids: set) -> bool:
        """Maintains arc consistency across unassigned order pairs."""
        unassigned = [o.order_id for o in self.orders if o.order_id not in assigned_ids]
        queue: List[Tuple[int, int]] = [
            (xi, xj) for xi in unassigned for xj in unassigned if xi != xj
        ]

        while queue:
            xi, xj = queue.pop(0)
            if self._revise(domains, xi, xj):
                if not domains[xi]:
                    return False
                for xk in unassigned:
                    if xk != xi and xk != xj:
                        queue.append((xk, xi))
        return True

    def _revise(self, domains: Dict[int, List[str]], xi: int, xj: int) -> bool:
        revised = False
        oi = self._order_by_id[xi]
        oj = self._order_by_id[xj]
        keep: List[str] = []

        for val_i in domains[xi]:
            si = self._slot_by_id[val_i]
            has_support = any(
                self._binary_compatible(oi, si, oj, self._slot_by_id[val_j])
                for val_j in domains[xj]
            )
            if has_support:
                keep.append(val_i)
            else:
                revised = True
                self.stats["pruned"] += 1

        if revised:
            domains[xi] = keep
            self.stats["ac3_revisions"] += 1
        return revised

    def _select_variable(
        self, assignment: Dict[int, str], domains: Dict[int, List[str]]
    ) -> Optional[Order]:
        unassigned = [o for o in self.orders if o.order_id not in assignment]
        if not unassigned:
            return None
        if not self.use_mrv:
            return unassigned[0]
        # Minimum Remaining Values, tie-breaking by earliest deadline
        return min(unassigned, key=lambda o: (len(domains[o.order_id]), o.deadline))

    def _order_values(
        self, order: Order, assignment: Dict[int, str], domains: Dict[int, List[str]]
    ) -> List[str]:
        candidates = list(domains[order.order_id])
        if not self.use_lcv:
            return candidates

        remaining = [o for o in self.orders if o.order_id != order.order_id and o.order_id not in assignment]

        def eliminated_options(slot_id: str) -> int:
            slot = self._slot_by_id[slot_id]
            in_slot = [self._order_by_id[oid] for oid, sid in assignment.items() if sid == slot_id] + [order]
            penalties = 0
            for rem in remaining:
                if slot_id in domains[rem.order_id]:
                    if not self._global_slot_and_picker_valid(rem, slot_id, {**assignment, order.order_id: slot_id}):
                        penalties += 1
                    elif sum(x.weight for x in in_slot) + rem.weight > slot.max_weight + 1e-9:
                        penalties += 1
            return penalties

        return sorted(candidates, key=eliminated_options)

    def solve(self) -> Optional[Dict[int, str]]:
        t0 = time.perf_counter()
        working_domains = {k: list(v) for k, v in self.domains.items()}

        if any(len(d) == 0 for d in working_domains.values()):
            self.stats["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            self.logger.log("csp", "unsolvable_domain", self.current_step, self.stats)
            return None

        if self.use_ac3 and not self._ac3(working_domains, set()):
            self.stats["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
            self.logger.log("csp", "ac3_inconsistent", self.current_step, self.stats)
            return None

        sol = self._backtrack({}, working_domains)
        self.stats["runtime_ms"] = (time.perf_counter() - t0) * 1000.0
        self.logger.log(
            "csp",
            "solve_complete",
            self.current_step,
            {"solved": sol is not None, "assignment": sol, **self.stats},
        )
        return sol

    def _backtrack(
        self, assignment: Dict[int, str], domains: Dict[int, List[str]]
    ) -> Optional[Dict[int, str]]:
        var = self._select_variable(assignment, domains)
        if var is None:
            return dict(assignment)

        for slot_id in self._order_values(var, assignment, domains):
            self.stats["assignments_tried"] += 1
            if not self._global_slot_and_picker_valid(var, slot_id, assignment):
                self.stats["pruned"] += 1
                continue

            assignment[var.order_id] = slot_id
            next_domains = {k: list(v) for k, v in domains.items()}
            next_domains[var.order_id] = [slot_id]

            feasible = True
            if self.use_forward_checking:
                for other in self.orders:
                    if other.order_id in assignment:
                        continue
                    filtered = [
                        sid
                        for sid in next_domains[other.order_id]
                        if self._global_slot_and_picker_valid(other, sid, assignment)
                    ]
                    if not filtered:
                        feasible = False
                        self.stats["pruned"] += 1
                        break
                    next_domains[other.order_id] = filtered

            if feasible and self.use_ac3:
                if not self._ac3(next_domains, set(assignment.keys())):
                    feasible = False

            if feasible:
                result = self._backtrack(assignment, next_domains)
                if result is not None:
                    return result

            del assignment[var.order_id]
            self.stats["backtracks"] += 1

        return None