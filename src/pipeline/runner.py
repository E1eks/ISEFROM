"""
端到端流水线编排器（任务 #22 雏形）
====================================
配置驱动：JSON 配置 → 快照采集（LHS/显式列表）→ POD → 仿射装配 →
在线求解 → 可选全阶验证 → 可选认证误差界（任务 #14 挂载点）→ 报告输出。

框架不认识具体 PDE：算例通过 CASE_REGISTRY 注册（架构文档 §2 目标 G1），
新增算例 = 实现 FOMSolver 协议 + 注册一行。
误差估计器通过 ESTIMATOR_REGISTRY 注册（src/rom/estimators.py，接口已冻结），
配置里写 "error_monitor": {"estimator": "scm"} 启用精确认证界，
"fast_scm" 启用 QR + 参数盒快速版，"placeholder" 仅保留为未认证基线。

用法:
    from src.pipeline.runner import run_pipeline
    report = run_pipeline(config: dict)
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc

from ..rom.adaptive import solve_certified_adaptive
from ..rom.estimators import (ESTIMATOR_REGISTRY, BoundContext,
                              prepare_fast_scm)
from ..rom.pod import PODDecomposer
from ..rom.reduced import ReducedModelBuilder, ROMSolver, solve_steady
from ..rom.snapshot import SnapshotManager
from ..rom.sampling import greedy_certified_sampling

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CaseSpec:
    """算例注册项（PDE 插件协议，架构文档 §3.1）。"""

    kind: str                       # "time"（抛物）| "steady"（椭圆）
    make_params: Callable[[dict], Any]      # fom_overrides → 参数对象
    operators: Callable[[Any], Any]         # 参数对象 → AffineOperators
    solve_fom: Callable[[Any], Any]         # 参数对象 → FOM 结果
    params_dict: Callable[[Any], dict]      # 参数对象 → 扫描参数 dict
    fom_snapshots: Callable[[Any], tuple]   # FOM 结果 → (t, snapshots)
    make_initial: Callable[[Any], np.ndarray]  # 参数对象 → 初始场（稳态不用）
    param_ranges: dict              # LHS 默认参数域


def _registry() -> dict[str, CaseSpec]:
    """延迟导入算例插件（避免循环依赖）。"""
    from ..fom.battery_2d import (BatteryParams, build_affine_operators as bat_ops,
                                  params_from_battery, solve_fom as bat_solve)
    from ..fom.heat_1d import Heat1DParams, solve_fom as h1_solve
    from ..fom.heat_1d_affine import affine_operators as h1_ops
    from ..fom.heat_1d_affine import params_from_heat1d
    from ..fom.poisson_2d import (PoissonParams, build_affine_operators as poi_ops,
                                  params_from_poisson, solve_fom as poi_solve)

    return {
        "heat_1d": CaseSpec(
            kind="time",
            make_params=lambda ov: Heat1DParams(**ov),
            operators=lambda p: h1_ops(p),
            solve_fom=h1_solve,
            params_dict=params_from_heat1d,
            fom_snapshots=lambda r: (r.t, r.snapshots),
            make_initial=lambda p: np.where(np.arange(p.n_x) == 0,
                                            p.t_left, p.t_init).astype(float),
            param_ranges={"k": (1.0, 3.0), "h_right": (500.0, 3000.0),
                          "q_gen": (3e4, 2.7e5)}),
        "poisson_2d": CaseSpec(
            kind="steady",
            make_params=lambda ov: PoissonParams(**ov),
            operators=poi_ops,
            solve_fom=poi_solve,
            params_dict=params_from_poisson,
            fom_snapshots=lambda r: (np.array([0.0]), r.solution[:, None]),
            make_initial=lambda p: None,
            param_ranges={"k1": (0.5, 5.0), "k2": (0.5, 5.0)}),
        "battery_2d": CaseSpec(
            kind="time",
            make_params=lambda ov: BatteryParams(**ov),
            operators=bat_ops,
            solve_fom=bat_solve,
            params_dict=params_from_battery,
            fom_snapshots=lambda r: (r.t, r.snapshots),
            make_initial=lambda p: np.full(p.n_nodes, p.t_init),
            param_ranges={"k_cell": (1.0, 3.0), "h": (500.0, 3000.0),
                          "q_gen": (7.5e3, 2.7e5)}),
    }


# ----------------------------------------------------------------------
# 采样
# ----------------------------------------------------------------------
def sample_params(spec: CaseSpec, offline_cfg: dict) -> list[dict]:
    """离线采样：explicit 列表 或 LHS。"""
    if "explicit" in offline_cfg:
        params = [dict(mu) for mu in offline_cfg["explicit"]]
        if not params:
            raise ValueError("offline.explicit 不能为空")
        return params
    sampling = offline_cfg.get("sampling", "lhs")
    if sampling != "lhs":
        raise ValueError(f"不支持的采样方法 {sampling!r}；当前仅支持 lhs 或 explicit")
    n = int(offline_cfg.get("n_samples", 10))
    if n < 1:
        raise ValueError("offline.n_samples 必须为正")
    seed = int(offline_cfg.get("seed", 42))
    ranges = offline_cfg.get("ranges", spec.param_ranges)
    keys = list(ranges.keys())
    u = qmc.LatinHypercube(d=len(keys), seed=seed).random(n)
    lo = np.array([ranges[k][0] for k in keys])
    hi = np.array([ranges[k][1] for k in keys])
    return [dict(zip(keys, pt)) for pt in lo + u * (hi - lo)]


# ----------------------------------------------------------------------
# 主流水线
# ----------------------------------------------------------------------
def run_pipeline(config: dict) -> dict:
    """执行端到端流水线，返回报告 dict（并写 outputs/ 下 JSON）。"""
    registry = _registry()
    case_name = config["case"]
    if case_name not in registry:
        raise ValueError(f"未知算例 {case_name!r}，已注册: {list(registry)}")
    spec = registry[case_name]
    fom_ov = config.get("fom_overrides", {})
    offline_cfg = config.get("offline", {})
    online_cfg = config.get("online", {})
    report: dict = {"case": case_name, "config": config}

    # ---------------- 误差界估计器（任务 #14 挂载点） ----------------
    est_cfg = config.get("error_monitor", {})
    est_name = est_cfg.get("estimator")
    param_bounds = est_cfg.get("param_bounds", spec.param_ranges)
    estimator = None
    if est_name is not None:
        if est_name not in ESTIMATOR_REGISTRY:
            raise ValueError(
                f"未知估计器 {est_name!r}，已注册: {list(ESTIMATOR_REGISTRY)}")
        estimator = ESTIMATOR_REGISTRY[est_name]
    adaptive_cfg = config.get("adaptive")
    if adaptive_cfg is not None and estimator is None:
        raise ValueError("自适应模式需要配置 error_monitor.estimator")
    greedy_cfg = offline_cfg.get("adaptive_sampling")
    if greedy_cfg is not None and est_name not in ("scm", "fast_scm"):
        raise ValueError("认证贪心采样需要 scm 或 fast_scm 估计器")

    # ---------------- 离线 ----------------
    t0 = time.perf_counter()
    base_params = spec.make_params(fom_ov)
    ops = spec.operators(base_params)
    mgr = SnapshotManager()
    offline_fom_time = 0.0
    for mu in sample_params(spec, offline_cfg):
        p = spec.make_params({**fom_ov, **mu})
        fom_t0 = time.perf_counter()
        fom = spec.solve_fom(p)
        offline_fom_time += time.perf_counter() - fom_t0
        t, S = spec.fom_snapshots(fom)
        mgr.add_run(spec.params_dict(p), t, S, tag=f"offline-{len(mgr.runs)}")
    report["offline"] = {"n_runs": len(mgr.runs),
                         "params": mgr.param_table(),
                         "fom_time_s": offline_fom_time}

    sub = int(offline_cfg.get("time_subsample", 1))
    if sub < 1:
        raise ValueError("offline.time_subsample 必须为正整数")
    if greedy_cfg is not None:
        candidate_cfg = {
            "sampling": "lhs",
            "n_samples": int(greedy_cfg.get("n_candidates", 12)),
            "seed": int(greedy_cfg.get("seed", int(offline_cfg.get("seed", 42)) + 1000)),
            "ranges": greedy_cfg.get("ranges", offline_cfg.get("ranges", spec.param_ranges)),
        }
        raw_candidates = sample_params(spec, candidate_cfg)
        candidates = [spec.params_dict(spec.make_params({**fom_ov, **mu}))
                      for mu in raw_candidates]

        def greedy_solve_fom(mu):
            nonlocal offline_fom_time
            p = spec.make_params({**fom_ov, **mu})
            fom_t0 = time.perf_counter()
            fom = spec.solve_fom(p)
            offline_fom_time += time.perf_counter() - fom_t0
            return spec.fom_snapshots(fom)

        def greedy_context(mu):
            p = spec.make_params({**fom_ov, **mu})
            T0 = spec.make_initial(p) if spec.kind == "time" else None
            return BoundContext(full_ops=ops, kind=spec.kind, T0=T0,
                                dt=getattr(p, "dt", None),
                                t_end=getattr(p, "t_end", None),
                                param_bounds=param_bounds)

        greedy_wall_t0 = time.perf_counter()
        greedy_fom_t0 = offline_fom_time
        greedy = greedy_certified_sampling(
            snapshot_mgr=mgr, ops=ops, candidates=candidates,
            solve_fom=greedy_solve_fom, context_factory=greedy_context,
            estimator=estimator,
            energy_threshold=float(offline_cfg.get("energy_threshold", 0.999)),
            time_subsample=sub,
            tolerance=float(greedy_cfg.get("tolerance", 0.01)),
            max_new_snapshots=int(greedy_cfg.get("max_new_snapshots", 4)),
            param_bounds=param_bounds)
        mgr = greedy.snapshot_mgr
        basis = greedy.basis
        model = greedy.model
        r = model.r
        report["offline"]["adaptive_sampling"] = {
            "selected_params": greedy.selected_params,
            "history": greedy.history,
            "converged": greedy.converged,
            "stop_reason": greedy.stop_reason,
            "fom_time_s": offline_fom_time - greedy_fom_t0,
            "wall_time_s": time.perf_counter() - greedy_wall_t0,
        }
    else:
        S_pod = np.concatenate([run.snapshots[:, ::sub] for run in mgr.runs], axis=1)
        basis = PODDecomposer().fit(S_pod)
        r = basis.rank_for_energy(float(offline_cfg.get("energy_threshold", 0.999)))
        model = ReducedModelBuilder().build(basis, ops, r)
    report["offline"].update({
        "n_runs": len(mgr.runs), "params": mgr.param_table(),
        "fom_time_s": offline_fom_time,
    })
    preparation_time = 0.0
    if est_name == "fast_scm":
        prep_t0 = time.perf_counter()
        prepare_fast_scm(model, ops, spec.params_dict(base_params), param_bounds,
                         kind=spec.kind)
        preparation_time = time.perf_counter() - prep_t0
    report["pod"] = {"r": r, "sigma_head": basis.sigma[:8].tolist(),
                     "energy_ratio_head": basis.energy_ratio[:8].tolist()}
    report["offline"]["certification_preparation_s"] = preparation_time
    if est_name == "fast_scm" and hasattr(ops, "_scm_constraint_cache"):
        scm_data = next(iter(ops._scm_constraint_cache.values()))
        report["offline"]["scm"] = {
            "n_references": len(scm_data["selected"]),
            "n_candidates": scm_data["n_candidates"],
            "max_gap": scm_data["max_gap"],
            "selected": scm_data["selected"],
        }
    report["offline"]["wall_time_s"] = time.perf_counter() - t0

    # ---------------- 在线 ----------------
    results = []
    for mu in online_cfg.get("params", []):
        p = spec.make_params({**fom_ov, **mu})
        mu_full = spec.params_dict(p)
        entry: dict = {"params": mu_full}
        T0 = spec.make_initial(p) if spec.kind == "time" else None
        ctx = BoundContext(full_ops=ops, kind=spec.kind, T0=T0,
                           dt=getattr(p, "dt", None),
                           t_end=getattr(p, "t_end", None),
                           param_bounds=param_bounds)
        S_fom = None
        fom_time = None
        fallback_time = 0.0
        bres = None
        used_fallback = False

        def solve_rom(candidate):
            if spec.kind == "time":
                return ROMSolver(dt=p.dt, t_end=p.t_end).solve(
                    candidate, mu_full, T0, full_ops=ops).snapshots
            return solve_steady(candidate, mu_full)[:, None]

        def solve_fom():
            fom = spec.solve_fom(p)
            return spec.fom_snapshots(fom)[1]

        if adaptive_cfg is not None:
            adaptive = solve_certified_adaptive(
                basis=basis, ops=ops, initial_r=r,
                max_r=int(adaptive_cfg.get("r_max", basis.V.shape[1])),
                tolerance=float(adaptive_cfg.get("tolerance", 0.01)),
                params=mu_full, solve_rom=solve_rom, solve_fom=solve_fom,
                estimator=estimator, ctx=ctx)
            u_rom = adaptive.rom_snapshots
            S_fom = adaptive.fom_snapshots
            bres = adaptive.bound
            used_fallback = adaptive.used_fom_fallback
            fallback_time = adaptive.fom_time_s
            fom_time = fallback_time if used_fallback else None
            entry["rom_time_s"] = adaptive.rom_time_s
            entry["certification_time_s"] = adaptive.certification_time_s
            entry["adaptive"] = {
                "tolerance": float(adaptive_cfg.get("tolerance", 0.01)),
                "accepted": adaptive.accepted,
                "used_fom_fallback": used_fallback,
                "rom_r": adaptive.rom_model.r,
                "attempts": adaptive.attempts,
            }
        else:
            t0 = time.perf_counter()
            u_rom = solve_rom(model)
            entry["rom_time_s"] = time.perf_counter() - t0
            entry["certification_time_s"] = 0.0
            if estimator is not None:
                t0 = time.perf_counter()
                bres = estimator(model, mu_full, ctx)
                entry["certification_time_s"] = time.perf_counter() - t0

        entry["fallback_time_s"] = fallback_time
        entry["online_time_s"] = (entry["rom_time_s"]
                                  + entry["certification_time_s"] + fallback_time)
        if bres is not None:
            entry["error_bound"] = bres.to_dict()

        if S_fom is None and online_cfg.get("validate_against_fom", False):
            t0 = time.perf_counter()
            S_fom = solve_fom()
            fom_time = time.perf_counter() - t0
        if S_fom is not None:
            u_final = u_rom[:, -1]
            fom_final = S_fom[:, -1]
            rom_error = float(np.linalg.norm(u_final - fom_final)
                              / max(np.linalg.norm(u_final - basis.mean), 1e-14))
            entry["rom_rel_error"] = rom_error
            entry["rel_error"] = 0.0 if used_fallback else rom_error
            entry["fom_time_s"] = fom_time
            if bres is not None and rom_error > 0:
                eta = bres.delta / rom_error
                entry["error_bound"]["effectivity"] = eta
                if bres.certified and eta < 1.0:
                    entry["error_bound"]["warning"] = (
                        "η<1：认证界被真实误差击穿，实现有 bug（memo §2）")
        if fom_time is not None:
            entry["speedup"] = fom_time / max(entry["online_time_s"], 1e-9)
            saved = fom_time - entry["online_time_s"]
            entry["break_even_queries"] = (
                report["offline"]["wall_time_s"] / saved if saved > 0 else None)
        results.append(entry)
    report["online"] = results

    # ---------------- 输出 ----------------
    prefix = config.get("output", {}).get("prefix", "pipeline_report")
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{prefix}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                   default=float), encoding="utf-8")
    report["report_path"] = str(out_path)
    return report
