"""
认证后验误差界插件接口（任务 #14 挂载点 · 接口已冻结 2026-10-20）
================================================================
ISEF 2028 ROM 项目 ｜ 接口冻结：同学 B ｜ 严格实现：同学 A（任务 #14）

这份模块定义认证误差界 Δ(μ)=‖r‖/β_LB 插入框架的统一入口。
精确版 `scm` 和快速版 `fast_scm` 已实现；新估计器需满足
CertifiedBoundFn 签名并注册到 ESTIMATOR_REGISTRY。流水线（#22）、
误差预算（#26）和贪心采样（#10）复用同一接口。

数学契约（memo_A_certified_error_bound.md §1-2）：
    ‖T(μ) - V a(μ)‖ ≤ Δ(μ)  必须恒成立  ⇔  effectivity η = Δ/真实误差 ≥ 1
    η < 1 即实现有 bug（自我诊断器，failure log #02 的教训）

约定：
    - delta 为**相对**误差界，参考范数 = 末时刻场相对快照均值的涨落范数
      ‖u(·,t_end) - mean‖₂（与 pipeline 的 rel_error、budget 的 true_error 同约定）
    - certified=True 仅当 Δ 是严格上界；占位/启发式实现必须 False，
      未认证的 delta 不会计入 BudgetCertificate.total_bound
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linprog

from .operators import AffineOperators
from .reduced import ReducedModel, ROMResult, ROMSolver, solve_steady


@dataclass
class BoundContext:
    """调用估计器时框架提供的全部上下文。"""

    full_ops: AffineOperators       # 全阶仿射算子（残差/β 计算用）
    kind: str                       # "time"（抛物）| "steady"（椭圆）
    T0: np.ndarray | None = None    # 初始全维场（抛物必给）
    dt: float | None = None         # 时间步长（抛物必给）
    t_end: float | None = None      # 终止时刻（抛物必给）
    param_bounds: dict | None = None  # 快速参数盒下界；键为参数，值为 (lo, hi)


@dataclass
class BoundResult:
    """估计器返回值（A 的实现必须填全前四项）。"""

    delta: float                    # Δ(μ)，相对误差界（参考范数见模块 docstring）
    beta_lb: float                  # 稳定性常数下界 β_LB(μ)
    residual_norm: float            # 残差范数（抛物：max_t‖r_out‖；椭圆：‖r‖）
    certified: bool                 # True=严格上界；False=占位/启发式
    method: str                     # 实现标识（写进报告，如 "scm" / "placeholder"）
    per_step: np.ndarray | None = field(default=None, repr=False)  # 可选轨迹

    def to_dict(self) -> dict:
        return {
            "delta": self.delta, "beta_lb": self.beta_lb,
            "residual_norm": self.residual_norm,
            "certified": self.certified, "method": self.method,
            "n_steps": None if self.per_step is None else len(self.per_step),
        }


# 冻结签名：fn(model, params, ctx) -> BoundResult
CertifiedBoundFn = Callable[[ReducedModel, dict, BoundContext], BoundResult]


# ----------------------------------------------------------------------
# 框架侧工具（A 直接复用，不要重造）
# ----------------------------------------------------------------------
def residual_out_trajectory(model: ReducedModel, params: dict,
                            T0: np.ndarray, dt: float, t_end: float,
                            full_ops: AffineOperators,
                            free_dofs: np.ndarray | None = None,
                            ) -> tuple[np.ndarray, ROMResult]:
    """抛物型：每步基空间外残差范数 ‖(I-VVᵀ)r‖₂ 的轨迹（数学笔记 §4.3）。

    返回 (范数轨迹 (n_t-1,), ROM 结果)。末时刻场可取 rom.snapshots[:, -1]。
    给定 free_dofs 时，只在齐次 Dirichlet 约束后的自由节点上取范数。
    """
    norms: list[float] = []

    def collect(step, a, res_out):
        residual = res_out if free_dofs is None else res_out[free_dofs]
        norms.append(float(np.linalg.norm(residual)))
        return None

    rom = ROMSolver(dt=dt, t_end=t_end).solve(model, params, T0,
                                              monitor=collect,
                                              full_ops=full_ops)
    return np.array(norms), rom


def full_residual_trajectory(model: ReducedModel, params: dict,
                             T0: np.ndarray, dt: float, t_end: float,
                             full_ops: AffineOperators,
                             free_dofs: np.ndarray,
                             ) -> tuple[np.ndarray, ROMResult]:
    """抛物型完整残差在自由空间中的逐步 L2 范数，供认证递推使用。"""
    rom = ROMSolver(dt=dt, t_end=t_end).solve(model, params, T0)
    A_full, b_full = full_ops.assemble(params)
    current = rom.snapshots[:, 1:]
    residual = ((current - rom.snapshots[:, :-1]) / dt
                - A_full @ current - b_full[:, None])
    norms = np.linalg.norm(residual[free_dofs, :], axis=0)
    return norms, rom


def steady_residual(model: ReducedModel, params: dict,
                    full_ops: AffineOperators,
                    free_dofs: np.ndarray | None = None,
                    ) -> tuple[float, np.ndarray]:
    """椭圆型：稳态残差 ‖A u_r + b‖₂（方程 A u + b = 0，架构 §3.4 约定）。

    返回 (残差范数, 降阶解 u_r)。给定 free_dofs 时排除 Dirichlet 约束行。
    """
    u_rom = solve_steady(model, params)
    A_full, b_full = full_ops.assemble(params)
    res = A_full @ u_rom + b_full
    if free_dofs is not None:
        res = res[free_dofs]
    return float(np.linalg.norm(res)), u_rom


def spectral_beta_lb(ops: AffineOperators, params: dict) -> float:
    """数值谱下界 β = λ_min⁺(K_sym)，K_sym = (-A + (-A)ᵀ)/2（占位用）。

    细节（placeholder 够用；严格约束版见 constrained_spectral_beta_lb）：
    - 用**对称部分**——coercivity 常数的定义即 λ_min(对称部分)，
      且本框架算例因 Dirichlet 行清零而非对称，直接 eigvalsh 会读错三角
    - 取**最小正**特征值——Dirichlet 清零行与自由节点的耦合会给对称部分
      引入一个伪负特征值（数值实验：-0.031 vs 真 β≈1.8e-4），属边界
      约束的数学人造物，非物理不稳定性；严格处理应在约束空间上定义
      coercivity（scm_bound 按此处理）
    - 对**离散** FOM 系统是精确常数；对连续问题非严格（离散 β ≥ 连续 β）。
      因此 scm_bound 只声称离散 FOM 认证，连续 SCM 留作后续工作
    """
    A_full, _ = ops.assemble(params)
    K = (-A_full).tocsc()
    n = K.shape[0]
    Ksym = (K + K.T) * 0.5
    if n <= 1024:
        lam_all = np.linalg.eigvalsh(Ksym.toarray())
    else:
        # 两端各取若干，覆盖最小正特征值
        lam_all = np.concatenate([
            spla.eigsh(Ksym, k=4, sigma=0.0, which="LM",
                       return_eigenvectors=False),
            spla.eigsh(Ksym, k=1, which="LA", return_eigenvectors=False)])
    lam_max = float(lam_all.max())
    positive = lam_all[lam_all > lam_max * 1e-12]
    if positive.size == 0:
        raise ValueError("对称部分无正特征值——-A 不正定，谱占位下界不适用")
    return float(positive.min())


def _free_dofs(ops: AffineOperators, n: int) -> np.ndarray:
    if ops.free_dofs is None:
        return np.arange(n)
    free = np.asarray(ops.free_dofs, dtype=int)
    if free.ndim != 1 or free.size == 0:
        raise ValueError("free_dofs 必须是一维非空索引数组")
    if (np.any(free < 0) or np.any(free >= n)
            or np.unique(free).size != free.size):
        raise ValueError("free_dofs 含有越界或重复索引")
    return free


def constrained_spectral_beta_lb(ops: AffineOperators, params: dict) -> float:
    """返回约束自由空间上 K=-A 对称部分最小特征值的保守下界。

    这是相对离散 FOM（truth approximation）的稳定性常数。显式排除
    Dirichlet 行/列后，不再混入清零行产生的伪负特征值。特征值计算
    预留相对 1e-8 的数值余量，避免把舍入后的高估当成下界。
    """
    A_full, _ = ops.assemble(params)
    free = _free_dofs(ops, A_full.shape[0])
    K = (-A_full)[free, :][:, free].tocsc()
    Ksym = ((K + K.T) * 0.5).tocsc()
    if free.size <= 1024:
        beta = float(np.linalg.eigvalsh(Ksym.toarray())[0])
    else:
        beta = float(spla.eigsh(Ksym, k=1, sigma=0.0, which="LM",
                                return_eigenvectors=False)[0])
    beta *= 1.0 - 1e-8
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("约束空间上的 -A 对称部分非正定，无法构造认证界")
    return beta


def _metric_operator(A: sp.csr_matrix, mass: np.ndarray | None) -> sp.csc_matrix:
    K = (-A).tocsc()
    if mass is None:
        return ((K + K.T) * 0.5).tocsc()
    mass = np.asarray(mass, dtype=float)
    if mass.shape != (A.shape[0],) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("mass 必须是与自由空间同维的有限正对角权重")
    sqrt_m = sp.diags(np.sqrt(mass))
    inv_sqrt_m = sp.diags(1.0 / np.sqrt(mass))
    H = sqrt_m @ K @ inv_sqrt_m
    return ((H + H.T) * 0.5).tocsc()


def _smallest_spd_eigenvalue(H: sp.csc_matrix) -> float:
    if H.shape[0] <= 1024:
        return float(np.linalg.eigvalsh(H.toarray())[0])
    return float(spla.eigsh(H, k=1, sigma=0.0, which="LM",
                            return_eigenvectors=False)[0])


def _smallest_spd_eigenpair(H: sp.csc_matrix):
    if H.shape[0] <= 1024:
        values, vectors = np.linalg.eigh(H.toarray())
        return float(values[0]), vectors[:, 0]
    values, vectors = spla.eigsh(H, k=1, sigma=0.0, which="LM",
                                 return_eigenvectors=True)
    return float(values[0]), vectors[:, 0]


def metric_beta_lb(ops: AffineOperators, params: dict) -> float:
    """当前参数点在欧氏或质量内积下的精确离散稳定性下界。"""
    A_full, _ = ops.assemble(params)
    free = _free_dofs(ops, A_full.shape[0])
    mass = None if ops.mass is None else np.asarray(ops.mass)[free]
    H = _metric_operator(A_full[free, :][:, free].tocsr(), mass)
    beta = _smallest_spd_eigenvalue(H) * (1.0 - 1e-8)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("度量空间中的算子非正定，无法构造认证界")
    return beta


def _normalized_bounds(bounds: dict) -> tuple:
    normalized = []
    for key, values in bounds.items():
        if len(values) != 2:
            raise ValueError(f"参数 {key} 的上下界必须为 (lo, hi)")
        lo, hi = map(float, values)
        if not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError(f"参数 {key} 的上下界无效")
        normalized.append((key, lo, hi))
    return tuple(sorted(normalized))


def _theta_A_lower(ops: AffineOperators, params: dict,
                   bounds: tuple) -> np.ndarray:
    center = dict(params)
    for key, lo, hi in bounds:
        center[key] = (lo + hi) * 0.5
    theta0 = np.asarray(ops.theta_A(center), dtype=float)
    lower = theta0.copy()
    for key, lo, hi in bounds:
        at_lo = dict(center)
        at_hi = dict(center)
        at_lo[key] = lo
        at_hi[key] = hi
        theta_lo = np.asarray(ops.theta_A(at_lo), dtype=float)
        theta_hi = np.asarray(ops.theta_A(at_hi), dtype=float)
        lower += np.minimum(theta_lo - theta0, theta_hi - theta0)
    return lower


def box_metric_beta_lb(ops: AffineOperators, params: dict,
                       param_bounds: dict | None) -> float:
    """参数盒上的可复用严格下界；盒外或缺少PSD证明时退回单点精确值。"""
    if param_bounds is None or not ops.psd_terms:
        return metric_beta_lb(ops, params)
    bounds = _normalized_bounds(param_bounds)
    for key, lo, hi in bounds:
        if key in params and not lo <= params[key] <= hi:
            return metric_beta_lb(ops, params)
    A_full, _ = ops.assemble(params)
    free = _free_dofs(ops, A_full.shape[0])
    cache = getattr(ops, "_box_beta_cache", None)
    if cache is None:
        cache = {}
        ops._box_beta_cache = cache
    key = (bounds, free.tobytes())
    if key not in cache:
        theta_lower = _theta_A_lower(ops, params, bounds)
        if np.any(theta_lower < 0.0):
            return metric_beta_lb(ops, params)
        mass = None if ops.mass is None else np.asarray(ops.mass)[free]
        terms = []
        for theta, Aq in zip(theta_lower, ops.A_terms):
            A = Aq[free, :][:, free].tocsr()
            terms.append(theta * _metric_operator(A, mass))
        H_lower = sum(terms).tocsc()
        beta = _smallest_spd_eigenvalue(H_lower) * (1.0 - 1e-8)
        if not np.isfinite(beta) or beta <= 0.0:
            return metric_beta_lb(ops, params)
        cache[key] = (beta, H_lower)
    entry = cache[key]
    return entry[0] if isinstance(entry, tuple) else entry


def _scm_constraint_set(ops: AffineOperators, params: dict,
                        bounds: tuple, free: np.ndarray,
                        max_refs: int = 6, tolerance: float = 0.02):
    if max_refs < 1 or not 0.0 <= tolerance < 1.0:
        raise ValueError("SCM max_refs/tolerance 配置无效")
    cache = getattr(ops, "_scm_constraint_cache", None)
    if cache is None:
        cache = {}
        ops._scm_constraint_cache = cache
    key = (bounds, free.tobytes(), max_refs, tolerance)
    if key not in cache:
        center = dict(params)
        for name, lo, hi in bounds:
            center[name] = (lo + hi) * 0.5
        active = []
        for name, lo, hi in bounds:
            at_lo = dict(center)
            at_hi = dict(center)
            at_lo[name] = lo
            at_hi[name] = hi
            if not np.allclose(ops.theta_A(at_lo), ops.theta_A(at_hi),
                               rtol=1e-12, atol=1e-14):
                active.append((name, lo, hi))
        candidates = [center]
        if len(active) <= 4:
            grids = [(lo, (lo + hi) * 0.5, hi) for _, lo, hi in active]
            for values in product(*grids):
                candidate = dict(center)
                for (name, _, _), value in zip(active, values):
                    candidate[name] = value
                signature = {name: candidate[name] for name, _, _ in active}
                if all(signature != {name: reference[name] for name, _, _ in active}
                       for reference in candidates):
                    candidates.append(candidate)
        mass = None if ops.mass is None else np.asarray(ops.mass)[free]
        H_terms = [_metric_operator(Aq[free, :][:, free].tocsr(), mass)
                   for Aq in ops.A_terms]
        rho = np.array([
            float(np.asarray(abs(H).sum(axis=1)).ravel().max()) * (1.0 + 1e-12)
            for H in H_terms])
        theta_refs = []
        beta_refs = []
        quotient_refs = []
        selected = []

        def add_constraint(reference):
            theta_ref = np.asarray(ops.theta_A(reference), dtype=float)
            H_ref = sum(th * H for th, H in zip(theta_ref, H_terms)).tocsc()
            eigenvalue, eigenvector = _smallest_spd_eigenpair(H_ref)
            beta_ref = eigenvalue * (1.0 - 1e-8)
            if not np.isfinite(beta_ref) or beta_ref <= 0.0:
                raise ValueError("SCM 参考算子必须正定")
            theta_refs.append(theta_ref)
            beta_refs.append(beta_ref)
            quotient_refs.append(np.array([
                float(eigenvector @ (H @ eigenvector)) for H in H_terms]))
            selected.append({name: reference[name] for name, _, _ in active})

        def gap_state():
            best_gap = 0.0
            best_reference = None
            for candidate in candidates:
                signature = {name: candidate[name] for name, _, _ in active}
                if signature in selected:
                    continue
                theta_candidate = np.asarray(ops.theta_A(candidate), dtype=float)
                result = linprog(
                    theta_candidate, A_ub=-np.asarray(theta_refs),
                    b_ub=-np.asarray(beta_refs),
                    bounds=[(0.0, float(upper)) for upper in rho], method="highs")
                lower = max(0.0, float(result.fun)) if result.success else 0.0
                upper = min(float(theta_candidate @ quotient)
                            for quotient in quotient_refs)
                gap = max(0.0, upper - lower) / max(upper, 1e-14)
                if gap > best_gap or best_reference is None:
                    best_gap = gap
                    best_reference = candidate
            return best_gap, best_reference

        add_constraint(center)
        while len(theta_refs) < min(max_refs, len(candidates)):
            final_gap, best_reference = gap_state()
            if best_reference is None or final_gap <= tolerance:
                break
            add_constraint(best_reference)
        final_gap, _ = gap_state()
        cache[key] = {
            "theta": np.asarray(theta_refs), "beta": np.asarray(beta_refs),
            "rho": rho, "selected": selected, "max_gap": final_gap,
            "n_candidates": len(candidates),
        }
    return cache[key]


def scm_metric_beta_lb(ops: AffineOperators, params: dict,
                       param_bounds: dict | None) -> float:
    """多约束 SCM 下界：离线参考特征值，在线小线性规划。

    对归一化 x，令 y_q=xᵀH_qx≥0。真实最小化向量满足每个参考约束
    θ(μ_j)ᵀy≥β(μ_j)，且 y_q 不超过严格 Gershgorin 上界，故 LP
    最小值不会超过真实 β(μ)。离线按 UB-LB 间隙贪心选参考点；在线
    下界再与盒下界取最大值，保证相对已有快速版本只会收紧。
    """
    if param_bounds is None or not ops.psd_terms:
        return metric_beta_lb(ops, params)
    bounds = _normalized_bounds(param_bounds)
    for name, lo, hi in bounds:
        if name in params and not lo <= params[name] <= hi:
            return metric_beta_lb(ops, params)
    theta = np.asarray(ops.theta_A(params), dtype=float)
    if np.any(theta < 0.0):
        return metric_beta_lb(ops, params)
    A_full, _ = ops.assemble(params)
    free = _free_dofs(ops, A_full.shape[0])
    data = _scm_constraint_set(ops, params, bounds, free)
    theta_refs = data["theta"]
    beta_refs = data["beta"]
    result = linprog(theta, A_ub=-theta_refs, b_ub=-beta_refs,
                     bounds=[(0.0, float(upper)) for upper in data["rho"]],
                     method="highs")
    box = box_metric_beta_lb(ops, params, param_bounds)
    if not result.success or not np.isfinite(result.fun):
        return box
    lp_bound = float(result.fun) * (1.0 - 1e-8)
    return max(box, lp_bound)


def _residual_factor(model: ReducedModel, ops: AffineOperators,
                     free: np.ndarray) -> np.ndarray:
    """预计算加权残差列的 QR 上三角因子，避免 Gram 条件数平方。"""
    cache = getattr(model, "_residual_factor_cache", None)
    if cache is None:
        cache = {}
        model._residual_factor_cache = cache
    key = (id(ops), free.tobytes())
    if key not in cache:
        columns = [model.V]
        columns.extend(np.asarray(Aq @ model.V) for Aq in ops.A_terms)
        columns.extend(np.asarray(Aq @ model.mean)[:, None] for Aq in ops.A_terms)
        columns.extend(np.asarray(bq)[:, None] for bq in ops.b_terms)
        C = np.column_stack(columns)[free, :]
        weights = np.ones(free.size) if ops.mass is None else np.asarray(ops.mass)[free]
        _, R = np.linalg.qr(np.sqrt(weights)[:, None] * C, mode="reduced")
        cache[key] = R
    return cache[key]


def _box_reference(ops: AffineOperators, params: dict,
                   param_bounds: dict | None):
    if param_bounds is None or not ops.psd_terms:
        return None
    bounds = _normalized_bounds(param_bounds)
    for key, lo, hi in bounds:
        if key in params and not lo <= params[key] <= hi:
            return None
    box_metric_beta_lb(ops, params, param_bounds)
    A_full, _ = ops.assemble(params)
    free = _free_dofs(ops, A_full.shape[0])
    entry = ops._box_beta_cache.get((bounds, free.tobytes()))
    if not isinstance(entry, tuple):
        return None
    return entry[0], entry[1], free, bounds


def _elliptic_dual_factor(model: ReducedModel, ops: AffineOperators,
                          params: dict, param_bounds: dict | None):
    """固定 H₀ 的对偶残差因子；盒内查询无需再分解全阶算子。"""
    reference = _box_reference(ops, params, param_bounds)
    if reference is None:
        return None
    beta, H0, free, bounds = reference
    cache = getattr(model, "_elliptic_dual_cache", None)
    if cache is None:
        cache = {}
        model._elliptic_dual_cache = cache
    key = (id(ops), bounds, free.tobytes())
    if key not in cache:
        columns = [model.V]
        columns.extend(np.asarray(Aq @ model.V) for Aq in ops.A_terms)
        columns.extend(np.asarray(Aq @ model.mean)[:, None] for Aq in ops.A_terms)
        columns.extend(np.asarray(bq)[:, None] for bq in ops.b_terms)
        C = np.column_stack(columns)[free, :]
        weights = np.ones(free.size) if ops.mass is None else np.asarray(ops.mass)[free]
        B = np.sqrt(weights)[:, None] * C
        if free.size <= 1024:
            X = np.linalg.solve(H0.toarray(), B)
        else:
            solve = spla.factorized(H0)
            X = np.column_stack([solve(B[:, j]) for j in range(B.shape[1])])
        G = (B.T @ X)
        G = (G + G.T) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(G)
        tolerance = max(float(eigenvalues.max()), 1.0) * 1e-8
        if eigenvalues.min() < -tolerance:
            raise RuntimeError("固定 H₀ 对偶 Gram 出现显著负特征值")
        D = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))[None, :]
        cache[key] = (D, beta)
    return cache[key]


def prepare_fast_scm(model: ReducedModel, ops: AffineOperators,
                     params: dict, param_bounds: dict | None,
                     kind: str = "time") -> None:
    """离线准备盒/SCM 下界、残差 QR 及可选椭圆对偶因子。"""
    free = _free_dofs(ops, model.mean.size)
    _residual_factor(model, ops, free)
    box_metric_beta_lb(ops, params, param_bounds)
    if kind == "steady":
        _elliptic_dual_factor(model, ops, params, param_bounds)
    else:
        scm_metric_beta_lb(ops, params, param_bounds)


# ----------------------------------------------------------------------
# 占位实现（certified=False，仅验证管线通畅；严格实现见 scm_bound）
# ----------------------------------------------------------------------
def placeholder_bound(model: ReducedModel, params: dict,
                      ctx: BoundContext) -> BoundResult:
    """Δ̃ = ‖r‖/β_spectral——公式简化的占位界，**不是严格上界**。

    抛物：max_t‖r_out(t)‖/β（严格界需时间积分 + Gronwall，memo §1）。
    椭圆：‖r‖/β 只在约束空间 SPD 等特定条件下可构成上界；当前对
    非对称全阵取最小正特征值并不满足这些条件，因此始终标未认证。
    严格实现使用 scm_bound。
    """
    beta = spectral_beta_lb(ctx.full_ops, params)
    if ctx.kind == "steady":
        res_norm, u_rom = steady_residual(model, params, ctx.full_ops)
        per_step = None
    else:
        if ctx.T0 is None or ctx.dt is None or ctx.t_end is None:
            raise ValueError("抛物型 BoundContext 缺 T0/dt/t_end")
        norms, rom = residual_out_trajectory(model, params, ctx.T0,
                                             ctx.dt, ctx.t_end, ctx.full_ops)
        res_norm = float(norms.max())
        per_step = norms / beta
        u_rom = rom.snapshots[:, -1]
    ref = np.linalg.norm(u_rom - model.mean)
    delta = float(res_norm / beta / max(ref, 1e-14))
    return BoundResult(delta=delta, beta_lb=beta, residual_norm=res_norm,
                       certified=False, method="placeholder", per_step=per_step)


# ----------------------------------------------------------------------
# 认证实现（相对离散 FOM；任务 #14）
# ----------------------------------------------------------------------
def scm_bound(model: ReducedModel, params: dict,
              ctx: BoundContext) -> BoundResult:
    """计算线性椭圆/抛物 ROM 的认证后验误差上界。

    椭圆问题令 H=(K_ff+K_ffᵀ)/2、β=λ_min(H)，使用对偶范数
        ‖e‖₂ ≤ ‖r_f‖_(H⁻¹) / sqrt(β)。
    它比朴素的 ‖r_f‖₂/β 更紧，尤其适合残差含高频分量的泊松算例。

    抛物问题对向后欧拉误差方程
        (I + dt K)e^n = e^(n-1) + dt r^n
    逐步使用
        ‖e^n‖₂ ≤ (‖e^(n-1)‖₂ + dt‖r^n‖₂)/(1 + dt β_LB)。
    因而初始投影误差也被计入，而不是假设 ROM 初值与 FOM 初值完全相同。

    certified=True 的含义是相对同一离散 FOM 的严格上界（RB 文献中的
    truth approximation）；不额外声称覆盖空间离散与连续 PDE 之间的误差。
    当前 β 在每个查询点直接计算约束谱下界，是 SCM 的精确单点简化版，
    尚未做跨参数域的离线/在线 SCM 分解。
    """
    free = _free_dofs(ctx.full_ops, model.mean.size)
    beta = constrained_spectral_beta_lb(ctx.full_ops, params)

    if ctx.kind == "steady":
        res_norm, u_rom = steady_residual(model, params, ctx.full_ops, free)
        A_full, b_full = ctx.full_ops.assemble(params)
        K = (-A_full)[free, :][:, free].tocsc()
        H = ((K + K.T) * 0.5).tocsc()
        residual = (A_full @ u_rom + b_full)[free]
        if free.size <= 1024:
            riesz = np.linalg.solve(H.toarray(), residual)
        else:
            riesz = spla.factorized(H)(residual)
        dual_norm = float(np.sqrt(max(residual @ riesz, 0.0)))
        abs_bound = dual_norm / np.sqrt(beta) * (1.0 + 1e-8)
        per_step = None
    elif ctx.kind == "time":
        if ctx.T0 is None or ctx.dt is None or ctx.t_end is None:
            raise ValueError("抛物型 BoundContext 缺 T0/dt/t_end")
        norms, rom = full_residual_trajectory(
            model, params, ctx.T0, ctx.dt, ctx.t_end, ctx.full_ops, free)
        res_norm = float(norms.max()) if norms.size else 0.0
        initial_error = rom.snapshots[:, 0] - ctx.T0
        abs_bound = float(np.linalg.norm(initial_error[free]))
        bounds = np.empty(norms.size)
        for i, residual_norm in enumerate(norms):
            abs_bound = ((abs_bound + ctx.dt * residual_norm)
                         / (1.0 + ctx.dt * beta))
            bounds[i] = abs_bound
        per_step = bounds
        u_rom = rom.snapshots[:, -1]
    else:
        raise ValueError(f"未知 BoundContext.kind={ctx.kind!r}")

    ref = float(np.linalg.norm(u_rom - model.mean))
    delta = float(abs_bound / max(ref, 1e-14))
    return BoundResult(delta=delta, beta_lb=beta, residual_norm=res_norm,
                       certified=True, method="scm", per_step=per_step)


def fast_scm_bound(model: ReducedModel, params: dict,
                   ctx: BoundContext) -> BoundResult:
    """使用预计算残差 QR 和参数盒下界的快速认证版本。

    电池等 M⁻¹K 算子在质量内积中递推，最后转换回欧氏误差；其他算子
    使用欧氏内积。抛物盒内查询采用多约束 SCM LP，椭圆采用固定 H₀
    对偶界。盒外退回单点精确稳定性常数，不放松认证要求。
    """
    free = _free_dofs(ctx.full_ops, model.mean.size)
    beta = box_metric_beta_lb(ctx.full_ops, params, ctx.param_bounds) \
        if ctx.kind == "steady" else scm_metric_beta_lb(
            ctx.full_ops, params, ctx.param_bounds)
    R = _residual_factor(model, ctx.full_ops, free)
    theta_a = list(ctx.full_ops.theta_A(params))
    theta_b = list(ctx.full_ops.theta_b(params))
    r = model.r
    mass = None if ctx.full_ops.mass is None else np.asarray(ctx.full_ops.mass)[free]
    scale = 1.0 if mass is None else float(np.sqrt(mass.min()))

    def coordinates(a_current, a_previous, sign):
        z = np.zeros(R.shape[0])
        if a_previous is not None:
            z[:r] = (a_current - a_previous) / ctx.dt
        offset = r
        for theta in theta_a:
            z[offset:offset + r] = sign * theta * a_current
            offset += r
        for theta in theta_a:
            z[offset] = sign * theta
            offset += 1
        for theta in theta_b:
            z[offset] = sign * theta
            offset += 1
        return z

    if ctx.kind == "steady":
        A_r, f_r = model.assemble_reduced(params)
        a = -np.linalg.solve(A_r, f_r)
        z = coordinates(a, None, 1.0)
        res_norm = float(np.linalg.norm(R @ z))
        dual = _elliptic_dual_factor(model, ctx.full_ops, params, ctx.param_bounds)
        if dual is None:
            abs_bound = res_norm / beta / scale
        else:
            D, reference_beta = dual
            dual_norm = float(np.linalg.norm(D.T @ z))
            abs_bound = dual_norm / np.sqrt(reference_beta) / scale
        per_step = None
        u_rom = model.mean + model.V @ a
    elif ctx.kind == "time":
        if ctx.T0 is None or ctx.dt is None or ctx.t_end is None:
            raise ValueError("抛物型 BoundContext 缺 T0/dt/t_end")
        rom = ROMSolver(dt=ctx.dt, t_end=ctx.t_end).solve(model, params, ctx.T0)
        initial_error = rom.snapshots[:, 0] - ctx.T0
        if mass is None:
            abs_bound = float(np.linalg.norm(initial_error[free]))
        else:
            abs_bound = float(np.sqrt(np.sum(mass * initial_error[free] ** 2)))
        norms = np.empty(rom.a.shape[1] - 1)
        bounds = np.empty(norms.size)
        for i in range(norms.size):
            z = coordinates(rom.a[:, i + 1], rom.a[:, i], -1.0)
            residual_norm = float(np.linalg.norm(R @ z))
            norms[i] = residual_norm
            abs_bound = ((abs_bound + ctx.dt * residual_norm)
                         / (1.0 + ctx.dt * beta))
            bounds[i] = abs_bound / scale
        res_norm = float(norms.max()) if norms.size else 0.0
        per_step = bounds
        u_rom = rom.snapshots[:, -1]
    else:
        raise ValueError(f"未知 BoundContext.kind={ctx.kind!r}")

    ref = float(np.linalg.norm(u_rom - model.mean))
    delta = float(abs_bound / max(ref, 1e-14)) if ctx.kind == "steady" \
        else float(bounds[-1] / max(ref, 1e-14))
    return BoundResult(delta=delta, beta_lb=beta, residual_norm=res_norm,
                       certified=True, method="fast_scm", per_step=per_step)


ESTIMATOR_REGISTRY: dict[str, CertifiedBoundFn] = {
    "placeholder": placeholder_bound,
    "scm": scm_bound,
    "fast_scm": fast_scm_bound,
}
