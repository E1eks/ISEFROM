"""证书驱动的自适应 ROM：自动升维，无法满足容限时回退 FOM。"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .estimators import BoundContext, BoundResult, CertifiedBoundFn
from .operators import AffineOperators
from .pod import PODBasis
from .reduced import ReducedModel, ReducedModelBuilder


@dataclass
class AdaptiveROMResult:
    """一次自适应查询的输出及完整在线成本。"""

    snapshots: np.ndarray
    rom_snapshots: np.ndarray
    fom_snapshots: np.ndarray | None
    rom_model: ReducedModel
    bound: BoundResult
    attempts: list[dict]
    accepted: bool
    used_fom_fallback: bool
    rom_time_s: float
    certification_time_s: float
    fom_time_s: float

    @property
    def online_time_s(self) -> float:
        return self.rom_time_s + self.certification_time_s + self.fom_time_s


def solve_certified_adaptive(
        basis: PODBasis,
        ops: AffineOperators,
        initial_r: int,
        max_r: int,
        tolerance: float,
        params: dict,
        solve_rom: Callable[[ReducedModel], np.ndarray],
        solve_fom: Callable[[], np.ndarray],
        estimator: CertifiedBoundFn,
        ctx: BoundContext,
        ) -> AdaptiveROMResult:
    """逐步增加 POD 维度，只有认证界满足容限才接受 ROM。

    未认证估计器不能触发接受。所有候选维度都不满足容限时，返回 FOM，
    同时保留最后一个 ROM 及其证书用于误差和告警分析。
    """
    if not 0.0 < tolerance < np.inf:
        raise ValueError("自适应误差容限必须是有限正数")
    available_r = basis.V.shape[1]
    max_r = min(max_r, available_r)
    if initial_r < 1 or initial_r > max_r:
        raise ValueError(f"自适应维度范围无效: initial_r={initial_r}, max_r={max_r}")

    builder = ReducedModelBuilder()
    attempts: list[dict] = []
    rom_time_s = 0.0
    certification_time_s = 0.0

    for r in range(initial_r, max_r + 1):
        model = builder.build(basis, ops, r)
        t0 = time.perf_counter()
        rom_snapshots = np.asarray(solve_rom(model))
        rom_elapsed = time.perf_counter() - t0
        rom_time_s += rom_elapsed

        t0 = time.perf_counter()
        bound = estimator(model, params, ctx)
        certification_elapsed = time.perf_counter() - t0
        certification_time_s += certification_elapsed
        accepted = bool(bound.certified and bound.delta <= tolerance)
        attempts.append({
            "r": r,
            "delta": bound.delta,
            "beta_lb": bound.beta_lb,
            "certified": bound.certified,
            "accepted": accepted,
            "rom_time_s": rom_elapsed,
            "certification_time_s": certification_elapsed,
        })
        if accepted:
            return AdaptiveROMResult(
                snapshots=rom_snapshots, rom_snapshots=rom_snapshots,
                fom_snapshots=None, rom_model=model, bound=bound,
                attempts=attempts, accepted=True, used_fom_fallback=False,
                rom_time_s=rom_time_s, certification_time_s=certification_time_s,
                fom_time_s=0.0)

    t0 = time.perf_counter()
    fom_snapshots = np.asarray(solve_fom())
    fom_time_s = time.perf_counter() - t0
    return AdaptiveROMResult(
        snapshots=fom_snapshots, rom_snapshots=rom_snapshots,
        fom_snapshots=fom_snapshots, rom_model=model, bound=bound,
        attempts=attempts, accepted=False, used_fom_fallback=True,
        rom_time_s=rom_time_s, certification_time_s=certification_time_s,
        fom_time_s=fom_time_s)
