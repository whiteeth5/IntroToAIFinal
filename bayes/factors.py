"""Factors over binary variables, Variable Elimination, and brute-force enumeration.

A factor is (variables, table) where table has one axis of size 2 per variable;
index 0 = False, 1 = True.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Factor:
    vars: Tuple[str, ...]
    table: np.ndarray

    def __post_init__(self):
        assert self.table.shape == (2,) * len(self.vars), (self.vars, self.table.shape)

    # -- operations -----------------------------------------------------------
    def multiply(self, other: "Factor") -> "Factor":
        vars_ = tuple(dict.fromkeys(self.vars + other.vars))
        a = _expand(self, vars_)
        b = _expand(other, vars_)
        return Factor(vars_, a * b)

    def sum_out(self, var: str) -> "Factor":
        ax = self.vars.index(var)
        return Factor(self.vars[:ax] + self.vars[ax + 1:], self.table.sum(axis=ax))

    def restrict(self, evidence: Dict[str, bool]) -> "Factor":
        t, vars_ = self.table, list(self.vars)
        for v, val in evidence.items():
            if v in vars_:
                ax = vars_.index(v)
                t = np.take(t, int(val), axis=ax)
                vars_.pop(ax)
        return Factor(tuple(vars_), t)


def _expand(f: Factor, vars_: Sequence[str]) -> np.ndarray:
    """Broadcast f's table to the axis order of vars_."""
    order = [f.vars.index(v) for v in vars_ if v in f.vars]
    t = np.transpose(f.table, order) if order else f.table
    shape = [2 if v in f.vars else 1 for v in vars_]
    return t.reshape(shape)


# ---------------------------------------------------------------- inference
@dataclass
class VEStats:
    order: List[str]
    max_factor_vars: int     # largest intermediate factor (number of variables)


def min_degree_order(factors: List[Factor], hidden: Sequence[str]) -> List[str]:
    """Greedy: repeatedly eliminate the hidden variable with the fewest neighbours."""
    scopes = [set(f.vars) for f in factors]
    remaining, order = set(hidden), []
    while remaining:
        def degree(v):
            nb = set().union(*[s for s in scopes if v in s]) if any(v in s for s in scopes) else set()
            return (len(nb - {v}), v)
        v = min(remaining, key=degree)
        merged = set().union(*[s for s in scopes if v in s]) - {v}
        scopes = [s for s in scopes if v not in s] + [merged]
        order.append(v)
        remaining.remove(v)
    return order


def variable_elimination(factors: List[Factor], query: str, evidence: Dict[str, bool],
                         order: Optional[List[str]] = None) -> Tuple[np.ndarray, VEStats]:
    """P(query | evidence) as [P(False), P(True)]. The query must not be in evidence."""
    assert query not in evidence
    fs = [f.restrict(evidence) for f in factors]
    all_vars = set().union(*[f.vars for f in fs])
    hidden = [v for v in all_vars if v != query]
    order = order or min_degree_order(fs, hidden)
    biggest = max(len(f.vars) for f in fs)
    for v in order:
        involved = [f for f in fs if v in f.vars]
        if not involved:
            continue
        prod = involved[0]
        for f in involved[1:]:
            prod = prod.multiply(f)
        biggest = max(biggest, len(prod.vars))
        fs = [f for f in fs if v not in f.vars] + [prod.sum_out(v)]
    result = fs[0]
    for f in fs[1:]:
        result = result.multiply(f)
    assert result.vars == (query,), result.vars
    t = result.table
    return t / t.sum(), VEStats(order, biggest)


def enumerate_query(factors: List[Factor], query: str, evidence: Dict[str, bool]) -> np.ndarray:
    """Brute force: sum the full joint over every assignment."""
    vars_ = sorted(set().union(*[f.vars for f in factors]))
    out = np.zeros(2)
    for values in itertools.product((False, True), repeat=len(vars_)):
        a = dict(zip(vars_, values))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        p = 1.0
        for f in factors:
            p *= f.table[tuple(int(a[v]) for v in f.vars)]
        out[int(a[query])] += p
    return out / out.sum()
