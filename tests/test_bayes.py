"""Component 5 unit tests: CPTs, VE vs enumeration, VPI properties."""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from bayes.decision import Utilities, analyse, should_inspect
from bayes.factors import enumerate_query, variable_elimination
from bayes.network import (B, C, CORE_NODES, CPTs, D, J, M, R, W, build_factors,
                           sample_evidence)


def test_structure_meets_brief():
    fs = build_factors()
    assert 5 <= len(fs) <= 7 and {f.vars[-1] for f in fs} == set(CORE_NODES)
    assert any(len(f.vars) == 3 for f in fs)          # a node with two parents
    assert len(build_factors(with_camera=True)) == 7


@pytest.mark.parametrize("cam", [False, True])
def test_cpt_rows_sum_to_one(cam):
    for f in build_factors(with_camera=cam):
        assert np.allclose(f.table.sum(axis=-1), 1.0)


@pytest.mark.parametrize("congestion", [False, True])
def test_ve_matches_enumeration_on_every_single_evidence_query(congestion):
    fs = build_factors(congestion_high=congestion, with_camera=True)
    nodes = [f.vars[-1] for f in fs]
    n = 0
    for q in nodes:
        others = [v for v in nodes if v != q]
        for ev_vars in itertools.combinations(others, 2):
            for vals in itertools.product((False, True), repeat=2):
                e = dict(zip(ev_vars, vals))
                ve, _ = variable_elimination(fs, q, e)
                assert np.allclose(ve, enumerate_query(fs, q, e), atol=1e-12)
                n += 1
    assert n >= 3


def test_explaining_away():
    fs = build_factors()
    p_w = variable_elimination(fs, D, {W: True})[0][1]
    p_wm = variable_elimination(fs, D, {W: True, M: True})[0][1]
    assert p_wm < p_w        # a hot motor points to a jam, which explains the scale reading


def test_vpi_is_never_negative():
    fs_nodes = [R, W, B, M]
    for vals in itertools.product((None, False, True), repeat=len(fs_nodes)):
        e = {k: v for k, v in zip(fs_nodes, vals) if v is not None}
        assert analyse(e)["vpi"] >= -1e-9


def test_vpi_zero_when_camera_is_pure_noise():
    noise = replace(CPTs(), camera_sensitivity=0.5, camera_specificity=0.5)
    for e in ({}, {B: True}, {W: True}):
        assert abs(analyse(e, cpts=noise)["vpi"]) < 1e-9


def test_vpi_with_perfect_camera_hand_computed():
    perfect = replace(CPTs(), camera_sensitivity=1.0, camera_specificity=1.0)
    a = analyse({}, cpts=perfect)
    p = a["p_damaged"]
    U = Utilities()
    # perfect info: ship if OK, discard if damaged
    eu_info = (1 - p) * U.ship_ok + p * U.discard_damaged
    eu_now = max((1 - p) * U.ship_ok + p * U.ship_damaged, (1 - p) * U.discard_ok + p * U.discard_damaged)
    assert a["vpi"] == pytest.approx(eu_info - eu_now)


def test_sensing_gate_follows_vpi():
    v = analyse({B: True})["vpi"]
    assert should_inspect({B: True}, v - 0.01) and not should_inspect({B: True}, v + 0.01)


def test_sampler_matches_marginal():
    rng = np.random.default_rng(0)
    n = 40000
    hits = sum(sample_evidence(rng)[D] for _ in range(n))
    p = variable_elimination(build_factors(), D, {})[0][1]
    assert abs(hits / n - p) < 0.006
