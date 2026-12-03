"""
认证误差界接口测试（任务 #14 挂载点冻结 / 任务 #22 收尾）
==========================================================
运行: python -m pytest tests/test_estimators.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.battery_2d import (BatteryParams, build_affine_operators as battery_ops,
                                params_from_battery, solve_fom as solve_battery)
from src.fom.heat_1d import Heat1DParams, solve_fom
from src.fom.heat_1d_affine import affine_operators, params_from_heat1d
from src.fom.poisson_2d import (PoissonParams, build_affine_operators as poisson_ops,
                                params_from_poisson, solve_fom as solve_poisson)
from src.pipeline.runner import run_pipeline
from src.rom.budget import budget_certificate
from src.rom.estimators import (BoundContext, BoundResult,
                                box_metric_beta_lb, fast_scm_bound,
                                full_residual_trajectory, metric_beta_lb,
                                placeholder_bound, prepare_fast_scm,
                                residual_out_trajectory, scm_bound,
                                scm_metric_beta_lb, spectral_beta_lb)
from src.rom.pod import PODDecomposer
from src.rom.reduced import ReducedModelBuilder, ROMSolver, solve_steady
from src.rom.snapshot import SnapshotManager


@pytest.fixture(scope="module")
def assets():
    p = Heat1DParams()
    mgr = SnapshotManager()
    for k in (1.5, 2.5):
        pk = Heat1DParams(k=k)
        fom = solve_fom(pk)
        mgr.add_run(params_from_heat1d(pk), fom.t, fom.snapshots)
    basis = PODDecomposer().fit(mgr.basis_input())
    ops = affine_operators()
    model = ReducedModelBuilder().build(basis, ops, 2)
    T0 = np.where(np.arange(p.n_x) == 0, p.t_left, p.t_init).astype(float)
    ctx = BoundContext(full_ops=ops, kind="time", T0=T0, dt=p.dt, t_end=p.t_end)
    return p, ops, model, T0, ctx


class TestContract:
    def test_residual_trajectory_shape(self, assets):
        """残差轨迹：非负、长度 n_t-1、与 ROM 结果一同返回。"""
        p, ops, model, T0, _ = assets
        mu = params_from_heat1d(p)
        norms, rom = residual_out_trajectory(model, mu, T0, p.dt, p.t_end, ops)
        assert len(norms) == len(rom.t) - 1
        assert (norms >= 0).all() and norms.max() > 0
        full_norms, _ = full_residual_trajectory(
            model, mu, T0, p.dt, p.t_end, ops, ops.free_dofs)
        np.testing.assert_allclose(full_norms, norms, rtol=1e-9, atol=1e-9)

    def test_spectral_beta_positive(self, assets):
        """热传导 -A 对称正定 → 谱下界为正。"""
        p, ops, _, _, _ = assets
        assert spectral_beta_lb(ops, params_from_heat1d(p)) > 0

    def test_placeholder_result_fields(self, assets):
        """占位界走通冻结签名：字段齐全、delta>0、明确标未认证。"""
        p, _, model, _, ctx = assets
        res = placeholder_bound(model, params_from_heat1d(p), ctx)
        assert isinstance(res, BoundResult)
        assert res.delta > 0 and res.beta_lb > 0 and res.residual_norm > 0
        assert res.certified is False and res.method == "placeholder"
        assert res.per_step is not None
        d = res.to_dict()
        assert set(d) >= {"delta", "beta_lb", "residual_norm",
                          "certified", "method", "n_steps"}

    def test_parabolic_ctx_required(self, assets):
        """抛物型缺 T0/dt/t_end 必须报错（接口契约）。"""
        p, ops, model, _, _ = assets
        bad = BoundContext(full_ops=ops, kind="time")
        with pytest.raises(ValueError, match="T0/dt/t_end"):
            placeholder_bound(model, params_from_heat1d(p), bad)


class TestCertifiedBound:
    def test_heat_bound_covers_every_step(self, assets):
        p0, ops, model, T0, ctx = assets
        p = Heat1DParams(k=2.0, q_gen=8e4)
        mu = params_from_heat1d(p)
        result = scm_bound(model, mu, ctx)
        rom = ROMSolver(dt=p.dt, t_end=p.t_end).solve(model, mu, T0)
        fom = solve_fom(p)
        true_by_step = np.linalg.norm(rom.snapshots - fom.snapshots, axis=0)
        bound_by_step = np.concatenate(([np.linalg.norm(rom.snapshots[:, 0] - T0)],
                                        result.per_step))
        np.testing.assert_array_less(true_by_step, bound_by_step * (1 + 1e-10) + 1e-12)
        ref = np.linalg.norm(rom.snapshots[:, -1] - model.mean)
        true_rel = true_by_step[-1] / ref
        assert result.certified is True and result.method == "scm"
        assert result.delta >= true_rel
        assert result.delta / true_rel < 1e4

    def test_fast_heat_matches_qr_residual_and_covers_fom(self, assets):
        p, ops, model, T0, _ = assets
        mu = params_from_heat1d(p)
        bounds = {"k": (1.0, 3.0), "h_right": (500.0, 3000.0),
                  "q_gen": (3e4, 2.7e5)}
        ctx = BoundContext(full_ops=ops, kind="time", T0=T0,
                           dt=p.dt, t_end=p.t_end, param_bounds=bounds)
        prepare_fast_scm(model, ops, mu, bounds)
        exact = scm_bound(model, mu, ctx)
        fast = fast_scm_bound(model, mu, ctx)
        rom = ROMSolver(dt=p.dt, t_end=p.t_end).solve(model, mu, T0)
        fom = solve_fom(p)
        true_rel = (np.linalg.norm(rom.snapshots[:, -1] - fom.snapshots[:, -1])
                    / np.linalg.norm(rom.snapshots[:, -1] - model.mean))
        assert fast.residual_norm == pytest.approx(exact.residual_norm, rel=1e-9)
        assert 0 < fast.beta_lb <= exact.beta_lb
        box = box_metric_beta_lb(ops, mu, bounds)
        scm = scm_metric_beta_lb(ops, mu, bounds)
        assert box <= scm <= metric_beta_lb(ops, mu) * (1.0 + 1e-8)
        assert fast.beta_lb == pytest.approx(scm)
        data = next(iter(ops._scm_constraint_cache.values()))
        assert data["n_candidates"] == 9
        assert len(data["selected"]) < 5
        assert data["max_gap"] <= 0.02
        assert (data["rho"] > 0).all()
        assert fast.certified and fast.delta >= true_rel
        outside = dict(mu, k=4.0)
        assert box_metric_beta_lb(ops, outside, bounds) == pytest.approx(
            metric_beta_lb(ops, outside))

    def test_poisson_bound_uses_constrained_space(self):
        mgr = SnapshotManager()
        for k1, k2 in ((0.5, 0.5), (0.5, 5.0), (5.0, 0.5), (5.0, 5.0)):
            p = PoissonParams(n=11, k1=k1, k2=k2)
            fom = solve_poisson(p)
            mgr.add_run(params_from_poisson(p), np.array([0.0]),
                        fom.solution[:, None])
        basis = PODDecomposer().fit(mgr.basis_input())
        ops = poisson_ops(PoissonParams(n=11))
        model = ReducedModelBuilder().build(basis, ops, 3)
        p = PoissonParams(n=11, k1=2.0, k2=1.5, f_amp=300.0)
        mu = params_from_poisson(p)
        bounds = {"k1": (0.5, 5.0), "k2": (0.5, 5.0)}
        ctx = BoundContext(full_ops=ops, kind="steady", param_bounds=bounds)
        result = scm_bound(model, mu, ctx)
        prepare_fast_scm(model, ops, mu, bounds, kind="steady")
        fast = fast_scm_bound(model, mu, ctx)
        u_rom = solve_steady(model, mu)
        u_fom = solve_poisson(p).solution
        true_rel = (np.linalg.norm(u_rom - u_fom)
                    / np.linalg.norm(u_rom - model.mean))
        assert ops.free_dofs.size == 81
        assert result.beta_lb > 0
        assert result.certified and result.delta >= true_rel
        assert fast.certified and fast.delta >= true_rel
        assert fast.delta >= result.delta
        simple_delta = (fast.residual_norm / fast.beta_lb
                        / np.linalg.norm(u_rom - model.mean))
        assert fast.delta < simple_delta

    def test_battery_bound_handles_nonsymmetric_operator(self):
        coarse = BatteryParams(nx=12, ny=8, t_end=5.0)
        mgr = SnapshotManager()
        for k_cell in (1.2, 2.8):
            p = BatteryParams(nx=12, ny=8, t_end=5.0, k_cell=k_cell)
            fom = solve_battery(p)
            mgr.add_run(params_from_battery(p), fom.t, fom.snapshots)
        basis = PODDecomposer().fit(mgr.basis_input())
        ops = battery_ops(coarse)
        model = ReducedModelBuilder().build(basis, ops, 2)
        p = BatteryParams(nx=12, ny=8, t_end=5.0, k_cell=2.0)
        mu = params_from_battery(p)
        T0 = np.full(p.n_nodes, p.t_init)
        bounds = {"k_cell": (1.0, 3.0), "h": (500.0, 3000.0),
                  "q_gen": (7.5e3, 2.7e5)}
        ctx = BoundContext(full_ops=ops, kind="time", T0=T0,
                           dt=p.dt, t_end=p.t_end, param_bounds=bounds)
        result = scm_bound(model, mu, ctx)
        prepare_fast_scm(model, ops, mu, bounds)
        fast = fast_scm_bound(model, mu, ctx)
        rom = ROMSolver(dt=p.dt, t_end=p.t_end).solve(model, mu, T0)
        fom = solve_battery(p)
        true_rel = (np.linalg.norm(rom.snapshots[:, -1] - fom.snapshots[:, -1])
                    / np.linalg.norm(rom.snapshots[:, -1] - model.mean))
        assert result.certified and result.delta >= true_rel
        assert fast.certified and fast.delta >= true_rel
        assert fast.method == "fast_scm"
        assert box_metric_beta_lb(ops, mu, bounds) <= fast.beta_lb
        assert fast.beta_lb <= metric_beta_lb(ops, mu) * (1.0 + 1e-8)
        A_full, b_full = ops.assemble(mu)
        current = rom.snapshots[:, 1:]
        residual = ((current - rom.snapshots[:, :-1]) / p.dt
                    - A_full @ current - b_full[:, None])
        weighted = np.sqrt(ops.mass)[:, None] * residual
        expected = np.linalg.norm(weighted, axis=0).max()
        assert fast.residual_norm == pytest.approx(expected, rel=1e-9)


class TestBudgetIntegration:
    @staticmethod
    def _fake_fn(delta, certified):
        def fn(model, params, ctx):
            assert isinstance(ctx, BoundContext)
            return BoundResult(delta=delta, beta_lb=1.0, residual_norm=0.0,
                               certified=certified, method="fake")
        return fn

    def test_certified_bound_counts_in_total(self, assets):
        """certified=True 的 delta 计入 total_bound。"""
        p, ops, model, T0, _ = assets
        cert = budget_certificate(model, _fixture_basis(model),
                                  params_from_heat1d(p), T0, p.dt, p.t_end,
                                  ops, certified_bound_fn=self._fake_fn(0.5, True))
        assert cert.certified_bound == 0.5
        assert cert.total_bound == 0.5
        assert cert.total_bound == cert.certified_bound
        assert cert.bound_details["method"] == "fake"

    def test_uncertified_bound_excluded(self, assets):
        """未认证占位界不计入 total_bound，但详情保留（防 failure log #02 重演）。"""
        p, ops, model, T0, _ = assets
        cert = budget_certificate(model, _fixture_basis(model),
                                  params_from_heat1d(p), T0, p.dt, p.t_end,
                                  ops, certified_bound_fn=self._fake_fn(0.5, False))
        assert cert.certified_bound is None
        assert cert.total_bound is None
        assert cert.bound_details["delta"] == 0.5


def _fixture_basis(model):
    """budget_certificate 仅需 basis 算 E_proj；从 model 反推一个最小 PODBasis。"""
    from src.rom.pod import PODBasis
    n_modes = model.V.shape[1]
    return PODBasis(mean=model.mean, V=model.V,
                    sigma=np.ones(n_modes),
                    energy_ratio=np.linspace(0.5, 0.9, n_modes))


class TestPipelineWiring:
    def test_estimator_reachable_via_config(self):
        """配置启用 placeholder → 在线条目带 error_bound + effectivity。"""
        report = run_pipeline({
            "case": "heat_1d",
            "offline": {"n_samples": 4, "seed": 7,
                        "ranges": {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]},
                        "energy_threshold": 0.999},
            "online": {"params": [{"k": 2.0, "h_right": 1500.0, "q_gen": 8e4}],
                       "validate_against_fom": True},
            "error_monitor": {"estimator": "placeholder"},
            "output": {"prefix": "test_pipe_est"},
        })
        bound = report["online"][0]["error_bound"]
        assert bound["certified"] is False
        assert bound["delta"] > 0
        assert bound["effectivity"] > 0
        # 占位界未认证 → 不得出现 η<1 告警（告警只对 certified=True）
        assert "warning" not in bound

    def test_scm_estimator_reachable_via_config(self):
        report = run_pipeline({
            "case": "heat_1d",
            "offline": {"n_samples": 4, "seed": 7,
                        "ranges": {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]},
                        "energy_threshold": 0.999},
            "online": {"params": [{"k": 2.0, "h_right": 1500.0, "q_gen": 8e4}],
                       "validate_against_fom": True},
            "error_monitor": {"estimator": "scm"},
            "output": {"prefix": "test_pipe_scm"},
        })
        bound = report["online"][0]["error_bound"]
        entry = report["online"][0]
        assert bound["certified"] is True and bound["method"] == "scm"
        assert bound["effectivity"] >= 1.0
        assert "warning" not in bound
        assert entry["online_time_s"] == pytest.approx(
            entry["rom_time_s"] + entry["certification_time_s"])
        assert entry["speedup"] == pytest.approx(
            entry["fom_time_s"] / entry["online_time_s"])

    def test_fast_scm_estimator_prepares_offline(self):
        report = run_pipeline({
            "case": "heat_1d",
            "offline": {"n_samples": 4, "seed": 7,
                        "ranges": {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]},
                        "energy_threshold": 0.999},
            "online": {"params": [{"k": 2.0, "h_right": 1500.0, "q_gen": 8e4}],
                       "validate_against_fom": True},
            "error_monitor": {"estimator": "fast_scm"},
            "output": {"prefix": "test_pipe_fast_scm"},
        })
        entry = report["online"][0]
        assert report["offline"]["certification_preparation_s"] > 0
        assert report["offline"]["scm"]["n_references"] <= 6
        assert report["offline"]["scm"]["max_gap"] <= 0.02
        assert entry["error_bound"]["method"] == "fast_scm"
        assert entry["error_bound"]["certified"] is True
        assert entry["error_bound"]["effectivity"] >= 1.0

    def test_fast_steady_estimator_prepares_dual_offline(self):
        report = run_pipeline({
            "case": "poisson_2d",
            "offline": {"n_samples": 4, "seed": 3,
                        "ranges": {"k1": [0.5, 5.0], "k2": [0.5, 5.0]},
                        "energy_threshold": 0.9999},
            "online": {"params": [{"k1": 2.0, "k2": 1.5, "f_amp": 200.0}],
                       "validate_against_fom": True},
            "error_monitor": {"estimator": "fast_scm"},
            "output": {"prefix": "test_pipe_fast_steady"},
        })
        entry = report["online"][0]
        assert report["offline"]["certification_preparation_s"] > 0
        assert entry["error_bound"]["method"] == "fast_scm"
        assert entry["error_bound"]["effectivity"] >= 1.0

    def test_unknown_estimator_rejected(self):
        with pytest.raises(ValueError, match="未知估计器"):
            run_pipeline({"case": "heat_1d", "offline": {"n_samples": 2},
                          "online": {"params": []},
                          "error_monitor": {"estimator": "does_not_exist"}})
