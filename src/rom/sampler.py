"""
自适应快照采样器（任务 #10 / A6 · 架构文档 §3.5 协议实现）
==========================================================
负责人：同学 A ｜ 首次实现：2026-11-30

职责：给定已采快照与当前 POD 基，建议"下一个（批）该跑全阶仿真的参数点"，
      使有限的全阶预算尽可能快地降低 ROM 误差。

算法（memo §3 的标准贪心，引用 Binev 2011 / DeVore 的最优性结果，不证新定理）：
    1. 在参数域内生成候选池（LHS 或外部传入 domain）
    2. 滤掉已采过的点（归一化参数距离 < dup_tol 视为重复）
    3. 对每个候选点调用 score_fn(mu) 快速打分
       —— score_fn 是注入的回调，采样器本身不依赖 model/full_ops/ctx
          （A2 评审 §7.4 的方案 (c)，最解耦；#14 完成前可用 placeholder 界）
    4. 返回分数最高的 batch_size 个点

设计决定（写进论文/答辩可讲的理由）：
    Q1 打分器从哪来 → 注入 score_fn，采样器对 PDE/模型零依赖，换算例不改采样器。
    Q2 一轮选几个点 → 默认 1（纯贪心，便于与基线公平对比）；batch_size 可调。
    Q3 何时停止 → 由外部循环判断 max_delta < tol 或预算用尽；should_stop() 提供判定。

认证声明：本模块只负责"选点"，delta 的严格性完全由注入的 score_fn 决定。
    若 score_fn 来自 certified=True 的 #14 实现，则为认证贪心；
    若来自 placeholder（当前默认），须如实标注 non-certified greedy。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.stats import qmc

# 参数点 = 参数名 → 数值，如 {"k": 1.5, "h_right": 1000.0}
ParamSet = dict[str, float]

# 打分回调：输入参数点，输出"该点有多大把握需要补采样"的分数（越大越该采）。
# 约定：分数即误差指示器 Δ(μ) 或其单调代理；必须非负。
ScoreFn = Callable[[ParamSet], float]


@runtime_checkable
class AdaptiveSampler(Protocol):
    """架构文档 §3.5 的协议签名（A2 review 建议加两个可选参数，向后兼容）。

    任何类只要有匹配的方法即自动符合（结构化类型 / duck typing），无需继承。
    """

    def suggest(self, snapshot_mgr, basis, *,
                domain: Sequence[ParamSet] | None = None,
                estimator: ScoreFn | None = None) -> list[ParamSet]:
        """根据现有快照与 POD 基，建议下一批全阶采样参数点。"""
        ...


def normalized_distance(mu: ParamSet, nu: ParamSet,
                        ranges: dict[str, tuple[float, float]]) -> float:
    """两个参数点在归一化 [0,1]^d 空间的欧氏距离。

    为什么要归一化：k ∈ [1,3] 与 h_right ∈ [500,3000] 量纲差三个数量级，
    直接算距离会被 h_right 主导，去重判断失真。
    """
    keys = list(ranges)
    a = np.array([(mu[k] - ranges[k][0]) / (ranges[k][1] - ranges[k][0]) for k in keys])
    b = np.array([(nu[k] - ranges[k][0]) / (ranges[k][1] - ranges[k][0]) for k in keys])
    return float(np.linalg.norm(a - b))


@dataclass
class GreedySampler:
    """误差指示器驱动的贪心采样器（满足 AdaptiveSampler 协议）。

    参数:
        ranges: 每个参数的范围 {name: (lo, hi)}，候选池与去重都在此空间。
        score_fn: 打分回调 mu -> 非负分数（如 #14 的 Δ(μ) 或其代理）。
        n_candidates: 每轮生成的候选点数（默认 64）。
        batch_size: 每轮返回的点数（默认 1 = 纯贪心）。
        budget: 总全阶采样预算（含初始快照），超出后 suggest 返回空列表。
        tol: 收敛容差（供 should_stop 用，max Δ < tol 即停）。
        seed: LHS 随机种子（可复现，答辩要求）。
        dup_tol: 归一化空间去重阈值（默认 1e-6）。
        tag_prefix: 入库 tag 前缀（如 "greedy-iter"，便于追溯）。
    """

    ranges: dict[str, tuple[float, float]]
    score_fn: ScoreFn
    n_candidates: int = 64
    batch_size: int = 1
    budget: int = 12
    tol: float = 0.05
    seed: int = 42
    dup_tol: float = 1e-6
    tag_prefix: str = "greedy"

    def __post_init__(self):
        if not self.ranges:
            raise ValueError("ranges 不能为空")
        for k, (lo, hi) in self.ranges.items():
            if not hi > lo:
                raise ValueError(f"参数 {k} 的范围必须 hi > lo，得到 ({lo}, {hi})")
        if self.n_candidates < 1 or self.batch_size < 1:
            raise ValueError("n_candidates 与 batch_size 必须 ≥ 1")
        if self.budget < 1 or self.tol <= 0 or self.dup_tol <= 0:
            raise ValueError("budget ≥ 1、tol > 0、dup_tol > 0")

    # ---------------- 内部工具 ----------------
    def _candidate_pool(self, domain: Sequence[ParamSet] | None) -> list[ParamSet]:
        """生成候选池：外部 domain 优先；否则用 LHS 在 ranges 内撒点。"""
        keys = list(self.ranges)
        if domain is not None:
            pool: list[ParamSet] = []
            for mu in domain:
                missing = set(keys) - set(mu)
                if missing:
                    raise ValueError(f"候选点缺参数 {missing}：{mu}")
                pool.append({k: float(mu[k]) for k in keys})
            return pool
        u = qmc.LatinHypercube(d=len(keys), seed=self.seed).random(self.n_candidates)
        lo = np.array([self.ranges[k][0] for k in keys])
        hi = np.array([self.ranges[k][1] for k in keys])
        pts = lo + u * (hi - lo)
        return [dict(zip(keys, pt)) for pt in pts]

    def _sampled_points(self, snapshot_mgr) -> list[ParamSet]:
        """从快照库取出已采参数点（只保留 ranges 中的键）。"""
        keys = list(self.ranges)
        return [{k: float(row[k]) for k in keys}
                for row in snapshot_mgr.param_table() if all(k in row for k in keys)]

    def _is_duplicate(self, mu: ParamSet, sampled: Sequence[ParamSet]) -> bool:
        """归一化距离小于 dup_tol 即视为已采过，避免浪费全阶预算。"""
        return any(normalized_distance(mu, nu, self.ranges) < self.dup_tol
                   for nu in sampled)

    # ---------------- 协议方法 ----------------
    def suggest(self, snapshot_mgr, basis, *,
                domain: Sequence[ParamSet] | None = None,
                estimator: ScoreFn | None = None) -> list[ParamSet]:
        """建议下一批采样点。

        snapshot_mgr / basis 保留协议签名（basis 供未来"按基空间距离筛点"扩展，
        当前贪心用 score_fn 打分，暂不读 basis）。
        estimator 是可选的打分器覆盖；缺省用 __init__ 的 score_fn。
        """
        if len(snapshot_mgr.runs) >= self.budget:
            return []  # 预算用尽，外部循环据此停止

        score = estimator if estimator is not None else self.score_fn
        pool = self._candidate_pool(domain)
        sampled = self._sampled_points(snapshot_mgr)
        fresh = [mu for mu in pool if not self._is_duplicate(mu, sampled)]
        if not fresh:
            return []  # 候选池全被采过（domain 太小时会发生）

        scored = [(score(mu), mu) for mu in fresh]
        if any(not np.isfinite(s) or s < 0 for s, _ in scored):
            raise ValueError("score_fn 必须返回非负有限值（误差指示器约定）")
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [dict(mu) for _, mu in scored[:self.batch_size]]

    def should_stop(self, max_delta: float, snapshot_mgr) -> bool:
        """停止判据：max Δ < tol，或全阶预算用尽。"""
        return max_delta < self.tol or len(snapshot_mgr.runs) >= self.budget

    def iteration_tag(self, snapshot_mgr) -> str:
        """给新快照的入库 tag，如 'greedy-iter-3'（第 3 轮）。"""
        return f"{self.tag_prefix}-iter-{len(snapshot_mgr.runs)}"


# 便捷别名：文献里这个策略就叫 "certified greedy"（当 score_fn 严格时）
GreedySampler.__doc__ += "\n别名说明：score_fn 若来自严格 #14 界，即为 certified greedy。"
