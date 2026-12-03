"""认证误差界驱动的贪心快照采样测试。"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.heat_1d import Heat1DParams, solve_fom
from src.fom.heat_1d_affine import affine_operators, params_from_heat1d
from src.pipeline.runner import run_pipeline
from src.rom.estimators import BoundContext, placeholder_bound
from src.rom.sampler import AdaptiveSampler, GreedySampler
from src.rom.sampling import greedy_certified_sampling
from src.rom.snapshot import SnapshotManager

BOUNDS = {"k": (1.0, 3.0), "h_right": (500.0, 3000.0),
          "q_gen": (3e4, 2.7e5)}


def params(k, h=1000.0):
    return {"k": float(k), "h_right": float(h), "q_gen": 5e4}


def solve(mu):
    p = Heat1DParams(n_x=31, t_end=20.0, **mu)
    fom = solve_fom(p)
    return fom.t, fom.snapshots


@pytest.fixture
def assets():
    ops = affine_operators(Heat1DParams(n_x=31, t_end=20.0))
    mgr = SnapshotManager()
    for mu in (params(1.5), params(2.5)):
        t, snapshots = solve(mu)
        mgr.add_run(mu, t, snapshots)
    candidates = [params(1.1, 600.0), params(2.0, 1500.0),
                  params(2.8, 2800.0)]

    def context(mu):
        p = Heat1DParams(n_x=31, t_end=20.0, **mu)
        T0 = np.full(p.n_x, p.t_init)
        T0[0] = p.t_left
        return BoundContext(full_ops=ops, kind="time", T0=T0,
                            dt=p.dt, t_end=p.t_end, param_bounds=BOUNDS)

    return mgr, ops, candidates, context


def test_greedy_adds_worst_certificate_point(assets):
    mgr, ops, candidates, context = assets
    result = greedy_certified_sampling(
        mgr, ops, candidates, solve, context, tolerance=0.01,
        max_new_snapshots=1, param_bounds=BOUNDS)
    assert len(result.snapshot_mgr.runs) == 3
    assert result.selected_params[0] == result.history[0]["selected"]
    assert result.history[0]["max_delta"] == max(
        item["delta"] for item in result.history[0]["candidates"])
    assert [item["n_runs"] for item in result.history] == [2, 3]
    assert result.stop_reason == "snapshot_budget"
    assert result.snapshot_mgr.runs[-1].tag == "greedy-0"
    assert isinstance(result.sampler, GreedySampler)
    assert isinstance(result.sampler, AdaptiveSampler)
    assert result.sampler.batch_size == 1


def test_greedy_stops_at_tolerance_without_new_fom(assets):
    mgr, ops, candidates, context = assets
    result = greedy_certified_sampling(
        mgr, ops, candidates, solve, context, tolerance=100.0,
        max_new_snapshots=2, param_bounds=BOUNDS)
    assert result.converged and result.stop_reason == "tolerance_met"
    assert result.selected_params == []
    assert len(result.snapshot_mgr.runs) == 2


def test_uncertified_estimator_rejected(assets):
    mgr, ops, candidates, context = assets
    with pytest.raises(ValueError, match="certified=True"):
        greedy_certified_sampling(
            mgr, ops, candidates, solve, context,
            estimator=placeholder_bound, max_new_snapshots=1,
            param_bounds=BOUNDS)


def test_custom_sampler_protocol_can_be_injected(assets):
    mgr, ops, candidates, context = assets

    class FirstCandidateSampler:
        def __init__(self):
            self.calls = 0

        def suggest(self, snapshot_mgr, basis, *, domain=None, estimator=None):
            self.calls += 1
            estimator(domain[0])
            return [domain[0]]

    custom = FirstCandidateSampler()
    result = greedy_certified_sampling(
        mgr, ops, candidates, solve, context, max_new_snapshots=0,
        param_bounds=BOUNDS, sampler=custom)
    assert result.sampler is custom
    assert custom.calls == 1
    assert result.selected_params == []
    assert result.stop_reason == "snapshot_budget"


def test_pipeline_adaptive_sampling_updates_offline_report():
    report = run_pipeline({
        "case": "heat_1d", "fom_overrides": {"n_x": 31, "t_end": 20.0},
        "offline": {
            "explicit": [{"k": 1.5}, {"k": 2.5}],
            "ranges": {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]},
            "adaptive_sampling": {"n_candidates": 4, "max_new_snapshots": 1,
                                  "tolerance": 0.01, "seed": 9},
        },
        "online": {"params": []},
        "error_monitor": {"estimator": "fast_scm"},
        "output": {"prefix": "test_pipe_greedy"},
    })
    adaptive = report["offline"]["adaptive_sampling"]
    assert report["offline"]["n_runs"] == 3
    assert len(adaptive["selected_params"]) == 1
    assert len(report["offline"]["params"]) == 3
    assert adaptive["stop_reason"] == "snapshot_budget"
    assert adaptive["wall_time_s"] >= adaptive["fom_time_s"] > 0
