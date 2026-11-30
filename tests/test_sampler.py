"""
自适应采样器单元测试（任务 #10 / A6）
=======================================
运行: python -m pytest tests/test_sampler.py -v
覆盖：协议符合性、贪心选点正确性、去重、预算/停止判据、domain 覆盖、
      输入校验、真实 ROM 打分集成（placeholder 非认证贪心）。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.heat_1d import Heat1DParams, solve_fom
from src.fom.heat_1d_affine import affine_operators, params_from_heat1d
from src.rom.estimators import (BoundContext, ESTIMATOR_REGISTRY,
                                placeholder_bound)
from src.rom.pod import PODDecomposer
from src.rom.reduced import ReducedModelBuilder
from src.rom.sampler import (AdaptiveSampler, GreedySampler,
                             normalized_distance)
from src.rom.snapshot import SnapshotManager

RANGES = {"k": (1.0, 3.0), "h_right": (500.0, 3000.0)}


def _mgr_with_one_run():
    """造一个只有 1 条快照的库（k=2.0, h_right=1000）。"""
    mgr = SnapshotManager()
    mgr.add_run({"k": 2.0, "h_right": 1000.0},
                np.array([0.0, 1.0]), np.ones((3, 2)), tag="init")
    return mgr


# ---------------- 协议与基础 ----------------
class TestProtocol:
    def test_greedy_satisfies_protocol(self):
        """GreedySampler 结构上符合 AdaptiveSampler 协议（无需继承）。"""
        s = GreedySampler(RANGES, score_fn=lambda mu: 1.0)
        assert isinstance(s, AdaptiveSampler)

    def test_normalized_distance(self):
        """归一化距离：角落到角落 = √2；量纲差异被消掉。"""
        a = {"k": 1.0, "h_right": 500.0}
        b = {"k": 3.0, "h_right": 3000.0}
        assert normalized_distance(a, b, RANGES) == pytest.approx(np.sqrt(2))
        assert normalized_distance(a, a, RANGES) == 0.0


# ---------------- 贪心逻辑 ----------------
class TestGreedy:
    def test_picks_highest_score(self):
        """给定 domain，必须挑分数最高的点。"""
        domain = [
            {"k": 1.2, "h_right": 800.0},
            {"k": 2.8, "h_right": 2800.0},   # 分数最高
            {"k": 2.0, "h_right": 1500.0},
        ]
        s = GreedySampler(
            RANGES, score_fn=lambda mu: mu["k"] + mu["h_right"] / 1000)
        picked = s.suggest(_mgr_with_one_run(), None, domain=domain)
        assert len(picked) == 1
        assert picked[0]["k"] == pytest.approx(2.8)
        assert picked[0]["h_right"] == pytest.approx(2800.0)

    def test_filters_sampled_points(self):
        """已采过的点（含归一化距离极近的点）不应再被建议。"""
        domain = [
            {"k": 2.0, "h_right": 1000.0},          # 已采，精确相同
            {"k": 2.0 + 1e-9, "h_right": 1000.0},   # 已采，距离极近
            {"k": 2.9, "h_right": 2900.0},          # 新点
        ]
        s = GreedySampler(RANGES, score_fn=lambda mu: mu["k"])
        picked = s.suggest(_mgr_with_one_run(), None, domain=domain)
        assert len(picked) == 1
        assert picked[0]["k"] == pytest.approx(2.9)

    def test_batch_size(self):
        """batch_size=2 时一轮返回两个点，且按分数从高到低。"""
        domain = [{"k": v, "h_right": 1000.0} for v in (1.1, 2.5, 2.9)]
        s = GreedySampler(RANGES, score_fn=lambda mu: mu["k"], batch_size=2)
        picked = s.suggest(_mgr_with_one_run(), None, domain=domain)
        assert [pt["k"] for pt in picked] == pytest.approx([2.9, 2.5])

    def test_budget_exhausted(self):
        """预算用尽后 suggest 返回空列表。"""
        mgr = _mgr_with_one_run()
        s = GreedySampler(RANGES, score_fn=lambda mu: 1.0, budget=1)
        assert s.suggest(mgr, None) == []

    def test_all_domain_sampled(self):
        """候选池全被采过时返回空列表（不报错）。"""
        mgr = _mgr_with_one_run()
        domain = [{"k": 2.0, "h_right": 1000.0}]
        s = GreedySampler(RANGES, score_fn=lambda mu: 1.0)
        assert s.suggest(mgr, None, domain=domain) == []

    def test_rejects_negative_score(self):
        """score_fn 返回负分数必须报错（误差指示器约定非负）。"""
        s = GreedySampler(RANGES, score_fn=lambda mu: -1.0)
        with pytest.raises(ValueError, match="非负"):
            s.suggest(_mgr_with_one_run(), None,
                      domain=[{"k": 2.5, "h_right": 2000.0}])

    def test_estimator_override(self):
        """可选 estimator 参数能覆盖构造时的 score_fn。"""
        domain = [{"k": 1.2, "h_right": 800.0}, {"k": 2.8, "h_right": 2800.0}]
        s = GreedySampler(RANGES, score_fn=lambda mu: mu["k"])  # 默认选 k 大的
        picked = s.suggest(_mgr_with_one_run(), None, domain=domain,
                           estimator=lambda mu: -mu["k"] + 3.0)  # 覆盖后选 k 小的
        assert picked[0]["k"] == pytest.approx(1.2)


# ---------------- 停止与追溯 ----------------
class TestStopAndTrace:
    def test_should_stop(self):
        """max Δ < tol 或预算用尽，两种停止条件都生效。"""
        mgr = _mgr_with_one_run()
        s = GreedySampler(RANGES, score_fn=lambda mu: 1.0, tol=0.05, budget=2)
        assert s.should_stop(0.03, mgr) is True     # Δ 够小
        assert s.should_stop(0.5, mgr) is False    # Δ 还大、预算没满
        mgr.add_run({"k": 2.5, "h_right": 2000.0},
                    np.array([0.0, 1.0]), np.ones((3, 2)))
        assert s.should_stop(0.5, mgr) is True     # 预算用尽

    def test_iteration_tag(self):
        """tag 带轮次，便于快照溯源。"""
        mgr = _mgr_with_one_run()
        s = GreedySampler(RANGES, score_fn=lambda mu: 1.0)
        assert s.iteration_tag(mgr) == "greedy-iter-1"


# ---------------- 输入校验 ----------------
class TestValidation:
    def test_empty_ranges(self):
        with pytest.raises(ValueError, match="ranges"):
            GreedySampler({}, score_fn=lambda mu: 1.0)

    def test_bad_range(self):
        with pytest.raises(ValueError, match="hi > lo"):
            GreedySampler({"k": (3.0, 1.0)}, score_fn=lambda mu: 1.0)

    def test_bad_candidate(self):
        s = GreedySampler(RANGES, score_fn=lambda mu: 1.0)
        with pytest.raises(ValueError, match="缺参数"):
            s.suggest(_mgr_with_one_run(), None, domain=[{"k": 2.5}])


# ---------------- 真实 ROM 打分集成 ----------------
class TestRealROMScoring:
    def test_placeholder_greedy_end_to_end(self):
        """真实 heat_1d 模型 + placeholder 界打分：建议点合法、分数为正。

        注意：placeholder certified=False，此测试只验证管线通畅，
        不宣称严格认证贪心（等 #14 的 SCM 实现替换）。
        """
        p = Heat1DParams()
        mgr = SnapshotManager()
        for k in (1.5, 2.5):
            pk = Heat1DParams(k=k)
            fom = solve_fom(pk)
            mgr.add_run(params_from_heat1d(pk), fom.t, fom.snapshots,
                        tag=f"init-k{k}")
        basis = PODDecomposer().fit(mgr.basis_input())
        ops = affine_operators()
        model = ReducedModelBuilder().build(basis, ops, 2)
        T0 = np.where(np.arange(p.n_x) == 0, p.t_left, p.t_init).astype(float)

        # 候选域必须覆盖模型算子需要的全部参数（heat_1d 要 k/h_right/q_gen 三个）
        full_ranges = {**RANGES, "q_gen": (3e4, 2.7e5)}

        def score_fn(mu):
            ctx = BoundContext(full_ops=ops, kind="time", T0=T0,
                               dt=p.dt, t_end=p.t_end)
            return placeholder_bound(model, mu, ctx).delta

        s = GreedySampler(full_ranges, score_fn=score_fn, n_candidates=8, budget=6)
        picked = s.suggest(mgr, basis)
        assert len(picked) == 1
        assert full_ranges["k"][0] <= picked[0]["k"] <= full_ranges["k"][1]
        assert full_ranges["h_right"][0] <= picked[0]["h_right"] <= full_ranges["h_right"][1]
        assert score_fn(picked[0]) > 0
