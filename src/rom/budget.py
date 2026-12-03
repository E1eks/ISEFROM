"""
误差预算仪表盘（任务 #26 / 方向②主攻）
==========================================
ISEF 2028 ROM 项目
负责人：同学 B（工程实现）｜ 各组分上界严格推导：同学 A（任务 #14）

方向②核心交付：每个参数查询点输出一张误差证书，区分三个层次：

1. 离散 FOM → ROM 的认证后验界 `certified_bound`，已包含投影/参数近似；
2. `E_proj` 训练集谱尾与 `E_time` Richardson 差值仅作诊断，不重复相加；
3. 连续 PDE 总误差另需空间离散和 FOM 时间离散证书，当前未实现。

`total_bound` 等于离散 FOM 认证界，或在没有认证时为 None。
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .estimators import BoundContext, BoundResult, residual_out_trajectory
from .pod import PODBasis
from .reduced import ReducedModel, ROMSolver


def projection_error(basis: PODBasis, r: int) -> float:
    """E_proj：基截断误差（相对谱尾，Eckart-Young）。

    等于 best rank-r 重构的相对 Frobenius 误差 sqrt(Σ_{i>r}σ_i² / Σσ_i²)。
    """
    if r < 1 or r > basis.V.shape[1]:
        raise ValueError(f"r={r} 超出 [1, {basis.V.shape[1]}]")
    if r == basis.V.shape[1]:
        return 0.0
    return float(np.sqrt(1.0 - basis.energy_ratio[r - 1]))


def time_error_estimate(model: ReducedModel, params: dict, T0: np.ndarray,
                        dt: float, t_end: float) -> tuple[float, np.ndarray]:
    """E_time：Richardson 外推（向后欧拉一阶 → err(dt) ≈ ||u(dt) - u(dt/2)||）。

    返回 (相对时间误差估计, dt 解的末时刻场)。
    相对基准：dt/2 细解的涨落范数。
    """
    rom_coarse = ROMSolver(dt=dt, t_end=t_end).solve(model, params, T0)
    rom_fine = ROMSolver(dt=dt / 2, t_end=t_end).solve(model, params, T0)
    u_c = rom_coarse.snapshots[:, -1]
    u_f = rom_fine.snapshots[:, -1]
    den = np.linalg.norm(u_f - model.mean)
    est = np.linalg.norm(u_c - u_f) / max(den, 1e-14)
    return float(est), u_c


def residual_indicator(model: ReducedModel, params: dict, T0: np.ndarray,
                       dt: float, t_end: float, full_ops) -> dict:
    """E_param 的无认证指示器：基空间外残差 ||(I-VVᵀ)r|| 的轨迹统计。

    注意：这不是严格上界——认证版见 estimators.scm_bound。
    """
    norms, _ = residual_out_trajectory(model, params, T0, dt, t_end, full_ops)
    return {"max": float(norms.max()), "mean": float(norms.mean()),
            "final": float(norms[-1]), "certified": False}


# ----------------------------------------------------------------------
# 误差预算证书
# ----------------------------------------------------------------------
@dataclass
class BudgetCertificate:
    """单参数查询点的误差预算证书（方向②核心交付物）。"""

    params: dict
    r: int
    e_proj: float
    e_time: float
    param_indicator: dict
    e_aff: float = 0.0
    certified_bound: float | None = None     # 严格界（certified=True）才填
    bound_details: dict | None = None        # BoundResult.to_dict()（含未认证占位）
    true_error: float | None = None          # 有全阶对照时填（调试用）

    @property
    def total_bound(self) -> float | None:
        """当前可认证的离散 FOM 总误差界；没有认证界时为 None。

        后验界已包含 ROM 投影/参数近似，训练集 E_proj 不得重复相加；
        Richardson E_time 和连续空间离散误差不是当前认证对象。
        """
        return self.certified_bound

    def to_dict(self) -> dict:
        return {
            "params": self.params, "r": self.r,
            "E_proj": self.e_proj, "E_time": self.e_time,
            "E_aff": self.e_aff,
            "E_param_indicator (uncertified)": self.param_indicator,
            "certified_bound": self.certified_bound,
            "bound_details": self.bound_details,
            "total_bound": self.total_bound,
            "true_error (debug)": self.true_error,
            "note": "total_bound 仅为离散FOM认证界或 None；E_proj/E_time 仅作诊断，禁止重复相加",
            "certification_scope": "discrete_fom" if self.certified_bound is not None else "unavailable",
        }

    def summary(self) -> str:
        lines = [
            "=" * 56,
            f"误差预算证书  r={self.r}  params={self.params}",
            "-" * 56,
            f"  E_proj  (训练集投影诊断)       : {self.e_proj:.3e}",
            f"  E_time  (Richardson，非认证)  : {self.e_time:.3e}",
            f"  E_aff   (仿射近似, 已证=0)      : {self.e_aff:.3e}",
            f"  残差指示器（非认证）          : max {self.param_indicator['max']:.3e} [K/s]",
        ]
        if self.certified_bound is not None:
            lines.append(f"  RB认证上界（离散FOM, #14）     : {self.certified_bound:.3e}")
        elif self.bound_details is not None:
            lines.append(f"  占位界（未认证）              : {self.bound_details['delta']:.3e}"
                         f"  [{self.bound_details['method']}]")
        if self.total_bound is not None:
            lines.append(f"  离散FOM认证总误差界           : {self.total_bound:.3e}")
        else:
            lines.append("  离散FOM认证总误差界           : 不可用")
        if self.true_error is not None:
            lines.append(f"  [调试] 真实误差 = {self.true_error:.3e}")
            if self.certified_bound is not None and self.true_error > 0:
                eta = self.certified_bound / self.true_error
                lines.append(f"  [调试] 认证 effectivity η = {eta:.1f}")
        lines.append("=" * 56)
        return "\n".join(lines)


def budget_certificate(model: ReducedModel, basis: PODBasis, params: dict,
                       T0: np.ndarray, dt: float, t_end: float, full_ops,
                       certified_bound_fn: Callable | None = None,
                       true_field: np.ndarray | None = None) -> BudgetCertificate:
    """生成单点误差预算证书。

    参数:
        certified_bound_fn: 认证误差界函数（冻结签名见 src/rom/estimators.py），
                            fn(model, params, ctx) -> BoundResult，可传 scm_bound；
                            certified=True 的 delta 才计入 total_bound
        true_field: 调试用的全阶对照场（末时刻）
    """
    e_proj = projection_error(basis, model.r)
    e_time, u_rom = time_error_estimate(model, params, T0, dt, t_end)
    indicator = residual_indicator(model, params, T0, dt, t_end, full_ops)

    cert = None
    details = None
    if certified_bound_fn is not None:
        ctx = BoundContext(full_ops=full_ops, kind="time",
                           T0=T0, dt=dt, t_end=t_end)
        res: BoundResult = certified_bound_fn(model, params, ctx)
        details = res.to_dict()
        if res.certified:
            cert = res.delta

    true_err = None
    if true_field is not None:
        den = np.linalg.norm(u_rom - model.mean)
        true_err = float(np.linalg.norm(u_rom - true_field) / max(den, 1e-14))

    return BudgetCertificate(params=params, r=model.r, e_proj=e_proj,
                             e_time=e_time, param_indicator=indicator,
                             certified_bound=cert, bound_details=details,
                             true_error=true_err)


# ----------------------------------------------------------------------
# 权衡曲线（任务 #26 原定义：r vs 预估误差 vs 加速比）
# ----------------------------------------------------------------------
@dataclass
class TradeoffCurve:
    r_list: list[int]
    e_proj: list[float]
    rom_time_ms: list[float]
    true_error: list[float] | None = field(default=None)

    def plot(self, save_path: str, fom_time_s: float | None = None) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        ax = axes[0]
        ax.semilogy(self.r_list, self.e_proj, "o-", label="E_proj (a priori)")
        if self.true_error:
            ax.semilogy(self.r_list, self.true_error, "s--",
                        label="true error (FOM ref)")
        ax.set_xlabel("ROM dimension r")
        ax.set_ylabel("relative error")
        ax.set_title("Accuracy vs dimension")
        ax.legend()
        ax.grid(alpha=0.3)

        ax = axes[1]
        ax.plot(self.r_list, self.rom_time_ms, "o-", color="tab:green")
        ax.set_xlabel("ROM dimension r")
        ax.set_ylabel("online solve time [ms]")
        if fom_time_s:
            ax2 = ax.twinx()
            ax2.plot(self.r_list,
                     [fom_time_s * 1000 / t for t in self.rom_time_ms],
                     "s--", color="tab:red", label="ROM-only speedup")
            ax2.set_ylabel("speedup vs FOM", color="tab:red")
            ax2.tick_params(axis="y", labelcolor="tab:red")
        ax.set_title("Cost vs dimension")
        ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(save_path, dpi=150)


def tradeoff_curve(basis: PODBasis, ops, builder, params: dict,
                   T0: np.ndarray, dt: float, t_end: float,
                   r_list: list[int] | None = None,
                   true_snapshots_fn: Callable[[], np.ndarray] | None = None,
                   ) -> TradeoffCurve:
    """扫描 ROM 维度，输出末时刻精度与纯 ROM 求解成本。"""
    import time

    if r_list is None:
        r_list = list(range(1, min(8, basis.V.shape[1]) + 1))
    curve = TradeoffCurve(r_list=r_list, e_proj=[], rom_time_ms=[],
                          true_error=[] if true_snapshots_fn else None)
    S_true = true_snapshots_fn() if true_snapshots_fn else None

    for r in r_list:
        model = builder.build(basis, ops, r)
        curve.e_proj.append(projection_error(basis, r))
        t0 = time.perf_counter()
        rom = ROMSolver(dt=dt, t_end=t_end).solve(model, params, T0)
        curve.rom_time_ms.append((time.perf_counter() - t0) * 1000)
        if S_true is not None:
            rom_final = rom.snapshots[:, -1]
            numerator = np.linalg.norm(rom_final - S_true[:, -1])
            denominator = np.linalg.norm(rom_final - model.mean)
            curve.true_error.append(float(numerator / max(denominator, 1e-14)))
    return curve
