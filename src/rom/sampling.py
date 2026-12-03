"""认证误差界驱动的贪心快照采样（任务 #10）。"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .estimators import (BoundContext, CertifiedBoundFn, fast_scm_bound,
                         prepare_fast_scm)
from .operators import AffineOperators
from .pod import PODBasis, PODDecomposer
from .reduced import ReducedModel, ReducedModelBuilder
from .sampler import AdaptiveSampler, GreedySampler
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
    sampler: AdaptiveSampler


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
        sampler: AdaptiveSampler | None = None,
        ) -> GreedySamplingResult:
    """A 的 GreedySampler 选点，认证执行器负责 FOM、入库和 POD 重建。

    max_new_snapshots 以参数点对应的整条 FOM 时间轨迹为一次新快照 run；
    POD 均值、rank 和相对参考范数会变化，因此 Δ 不保证随 run 数单调下降。
    """
    if not snapshot_mgr.runs:
        raise ValueError("贪心采样需要非空初始快照库")
    if not 0.0 < tolerance < np.inf:
        raise ValueError("采样容限必须是有限正数")
    if max_new_snapshots < 0 or time_subsample < 1:
        raise ValueError("max_new_snapshots 必须非负，time_subsample 必须为正")
    if sampler is None:
        if not param_bounds:
            raise ValueError("默认 GreedySampler 需要 param_bounds 作为参数域")
        sampler = GreedySampler(
            ranges=param_bounds, score_fn=lambda mu: 0.0,
            n_candidates=max(1, len(candidates)), batch_size=1,
            budget=10**9, tol=tolerance)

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

    def key(mu):
        return tuple(sorted((name, float(value)) for name, value in mu.items()))

    basis, model = rebuild()
    selected_params: list[dict] = []
    history: list[dict] = []
    converged = False
    stop_reason = "candidate_exhausted"

    while True:
        evaluated = {}

        def score(mu):
            bound = estimator(model, mu, context(mu))
            if not bound.certified:
                raise ValueError("贪心快照采样要求 certified=True 的误差界")
            evaluated[key(mu)] = (dict(mu), bound)
            return float(bound.delta)

        chosen = sampler.suggest(snapshot_mgr, basis,
                                 domain=candidates, estimator=score)
        if not chosen:
            stop_reason = "candidate_exhausted"
            break
        if not evaluated:
            raise RuntimeError("采样器返回候选但未调用认证打分器")
        worst_mu = chosen[0]
        worst_bound = evaluated[key(worst_mu)][1]
        history.append({
            "iteration": len(history),
            "n_runs": len(snapshot_mgr.runs),
            "r": model.r,
            "max_delta": max(bound.delta for _, bound in evaluated.values()),
            "selected": dict(worst_mu),
            "candidates": [
                {"params": mu, "delta": bound.delta,
                 "beta_lb": bound.beta_lb, "residual_norm": bound.residual_norm}
                for mu, bound in evaluated.values()],
        })
        if worst_bound.delta <= tolerance:
            converged = True
            stop_reason = "tolerance_met"
            break
        if len(selected_params) >= max_new_snapshots:
            stop_reason = "snapshot_budget"
            break

        for mu in chosen:
            if len(selected_params) >= max_new_snapshots:
                break
            selected_params.append(dict(mu))
            t, snapshots = solve_fom(mu)
            snapshot_mgr.add_run(mu, t, snapshots,
                                 tag=f"greedy-{len(selected_params) - 1}")
        basis, model = rebuild()

    return GreedySamplingResult(
        snapshot_mgr=snapshot_mgr, basis=basis, model=model, history=history,
        selected_params=selected_params, converged=converged,
        stop_reason=stop_reason, sampler=sampler)
