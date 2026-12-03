"""认证误差界驱动的贪心快照采样（任务 #10）。"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .estimators import (BoundContext, CertifiedBoundFn, fast_scm_bound,
                         prepare_fast_scm)
from .operators import AffineOperators
from .pod import PODBasis, PODDecomposer
from .reduced import ReducedModel, ReducedModelBuilder
from .snapshot import SnapshotManager


@dataclass
class GreedySamplingResult:
    snapshot_mgr: SnapshotManager
    basis: PODBasis
    model: ReducedModel
    history: list[dict]
    selected_params: list[dict]
    converged: bool
    stop_reason: str


def greedy_certified_sampling(
        snapshot_mgr: SnapshotManager,
        ops: AffineOperators,
        candidates: list[dict],
        solve_fom: Callable[[dict], tuple[np.ndarray, np.ndarray]],
        context_factory: Callable[[dict], BoundContext],
        estimator: CertifiedBoundFn = fast_scm_bound,
        energy_threshold: float = 0.999,
        time_subsample: int = 1,
        tolerance: float = 0.01,
        max_new_snapshots: int = 4,
        param_bounds: dict | None = None,
        ) -> GreedySamplingResult:
    """选择认证界最大的候选点运行 FOM，直到满足容限或耗尽预算。

    max_new_snapshots 以参数点对应的整条 FOM 时间轨迹为一次新快照 run；
    POD 均值、rank 和相对参考范数会变化，因此 Δ 不保证随 run 数单调下降。
    """
    if not snapshot_mgr.runs:
        raise ValueError("贪心采样需要非空初始快照库")
    if not 0.0 < tolerance < np.inf:
        raise ValueError("采样容限必须是有限正数")
    if max_new_snapshots < 0 or time_subsample < 1:
        raise ValueError("max_new_snapshots 必须非负，time_subsample 必须为正")

    def context(params: dict) -> BoundContext:
        ctx = context_factory(params)
        if ctx.param_bounds is None:
            ctx.param_bounds = param_bounds
        return ctx

    def rebuild() -> tuple[PODBasis, ReducedModel]:
        S = np.concatenate([run.snapshots[:, ::time_subsample]
                            for run in snapshot_mgr.runs], axis=1)
        basis = PODDecomposer().fit(S)
        r = basis.rank_for_energy(energy_threshold)
        model = ReducedModelBuilder().build(basis, ops, r)
        if estimator is fast_scm_bound:
            base_ctx = context(snapshot_mgr.runs[0].params)
            prepare_fast_scm(model, ops, snapshot_mgr.runs[0].params,
                             param_bounds, kind=base_ctx.kind)
        return basis, model

    basis, model = rebuild()
    remaining = [dict(mu) for mu in candidates]
    selected_params: list[dict] = []
    history: list[dict] = []
    converged = False
    stop_reason = "candidate_exhausted"

    while True:
        if not remaining:
            stop_reason = "candidate_exhausted"
            break
        evaluations = []
        for mu in remaining:
            bound = estimator(model, mu, context(mu))
            if not bound.certified:
                raise ValueError("贪心快照采样要求 certified=True 的误差界")
            evaluations.append((mu, bound))
        worst = max(evaluations, key=lambda item: item[1].delta)
        worst_mu, worst_bound = worst
        history.append({
            "iteration": len(history),
            "n_runs": len(snapshot_mgr.runs),
            "r": model.r,
            "max_delta": worst_bound.delta,
            "selected": dict(worst_mu),
            "candidates": [
                {"params": dict(mu), "delta": bound.delta,
                 "beta_lb": bound.beta_lb, "residual_norm": bound.residual_norm}
                for mu, bound in evaluations],
        })
        if worst_bound.delta <= tolerance:
            converged = True
            stop_reason = "tolerance_met"
            break
        if len(selected_params) >= max_new_snapshots:
            stop_reason = "snapshot_budget"
            break

        selected_params.append(dict(worst_mu))
        t, snapshots = solve_fom(worst_mu)
        snapshot_mgr.add_run(worst_mu, t, snapshots,
                             tag=f"greedy-{len(selected_params) - 1}")
        remaining.remove(worst_mu)
        basis, model = rebuild()

    return GreedySamplingResult(
        snapshot_mgr=snapshot_mgr, basis=basis, model=model, history=history,
        selected_params=selected_params, converged=converged,
        stop_reason=stop_reason)
