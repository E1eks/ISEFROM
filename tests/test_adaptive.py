"""证书驱动自适应 ROM 与完整在线成本测试。"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.runner import run_pipeline
from src.rom.adaptive import solve_certified_adaptive
from src.rom.estimators import BoundContext, BoundResult
from src.rom.operators import AffineOperators
from src.rom.pod import PODBasis


@pytest.fixture
def synthetic_assets():
    basis = PODBasis(mean=np.zeros(3), V=np.eye(3),
                     sigma=np.array([3.0, 2.0, 1.0]),
                     energy_ratio=np.array([0.6, 0.9, 1.0]))
    ops = AffineOperators(
        A_terms=[-sp.eye(3, format="csr")], b_terms=[np.zeros(3)],
        theta_A=lambda mu: [1.0], theta_b=lambda mu: [1.0])
    ctx = BoundContext(full_ops=ops, kind="steady")
    return basis, ops, ctx


def test_rank_increases_until_certificate_meets_tolerance(synthetic_assets):
    basis, ops, ctx = synthetic_assets
    fom_calls = []

    def estimator(model, params, ctx):
        assert params == {"mu": 1.0}
        return BoundResult(delta=0.2 if model.r == 1 else 0.03,
                           beta_lb=1.0, residual_norm=0.0,
                           certified=True, method="fake")

    result = solve_certified_adaptive(
        basis, ops, initial_r=1, max_r=3, tolerance=0.05, params={"mu": 1.0},
        solve_rom=lambda model: np.full((3, 1), model.r, dtype=float),
        solve_fom=lambda: fom_calls.append(True) or np.ones((3, 1)),
        estimator=estimator, ctx=ctx)

    assert result.accepted and not result.used_fom_fallback
    assert result.rom_model.r == 2
    assert [a["r"] for a in result.attempts] == [1, 2]
    assert fom_calls == []
    assert result.online_time_s == pytest.approx(
        result.rom_time_s + result.certification_time_s)


def test_uncertified_result_always_falls_back(synthetic_assets):
    basis, ops, ctx = synthetic_assets

    def estimator(model, params, ctx):
        return BoundResult(delta=0.0, beta_lb=1.0, residual_norm=0.0,
                           certified=False, method="fake")

    result = solve_certified_adaptive(
        basis, ops, initial_r=1, max_r=2, tolerance=1.0, params={},
        solve_rom=lambda model: np.zeros((3, 1)),
        solve_fom=lambda: np.ones((3, 1)), estimator=estimator, ctx=ctx)

    assert not result.accepted and result.used_fom_fallback
    np.testing.assert_array_equal(result.snapshots, np.ones((3, 1)))
    assert len(result.attempts) == 2
    assert result.fom_time_s > 0


def pipeline_config(tolerance, prefix):
    return {
        "case": "heat_1d",
        "offline": {"n_samples": 4, "seed": 7,
                    "ranges": {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]},
                    "energy_threshold": 0.999},
        "online": {"params": [{"k": 2.0, "h_right": 1500.0, "q_gen": 8e4}],
                   "validate_against_fom": True},
        "error_monitor": {"estimator": "scm"},
        "adaptive": {"tolerance": tolerance, "r_max": 2},
        "output": {"prefix": prefix},
    }


def test_pipeline_accepts_certified_rom_and_reports_full_cost():
    report = run_pipeline(pipeline_config(2.0, "test_adaptive_accept"))
    entry = report["online"][0]
    adaptive = entry["adaptive"]
    assert adaptive["accepted"] and not adaptive["used_fom_fallback"]
    assert len(adaptive["attempts"]) == 1
    assert entry["online_time_s"] == pytest.approx(
        entry["rom_time_s"] + entry["certification_time_s"])
    assert entry["speedup"] == pytest.approx(
        entry["fom_time_s"] / entry["online_time_s"])
    assert report["offline"]["fom_time_s"] > 0


def test_pipeline_falls_back_and_reports_rom_error_separately():
    report = run_pipeline(pipeline_config(1e-12, "test_adaptive_fallback"))
    entry = report["online"][0]
    assert entry["adaptive"]["used_fom_fallback"]
    assert entry["rel_error"] == 0.0
    assert entry["rom_rel_error"] > 0.0
    assert entry["error_bound"]["effectivity"] >= 1.0
    assert entry["online_time_s"] == pytest.approx(
        entry["rom_time_s"] + entry["certification_time_s"]
        + entry["fallback_time_s"])
    assert entry["speedup"] < 1.0
    assert entry["break_even_queries"] is None


def test_adaptive_requires_estimator():
    config = pipeline_config(0.1, "test_adaptive_invalid")
    del config["error_monitor"]
    with pytest.raises(ValueError, match="需要配置"):
        run_pipeline(config)
