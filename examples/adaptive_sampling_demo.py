"""相同 FOM 预算下的贪心采样与 LHS 初步对照（任务 #10）。

单种子示例用于验证流程，不作为 H1 已成立的证据。
运行: python examples/adaptive_sampling_demo.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.heat_1d import Heat1DParams, solve_fom
from src.fom.heat_1d_affine import affine_operators
from src.rom.estimators import (BoundContext, fast_scm_bound, prepare_fast_scm)
from src.rom.pod import PODDecomposer
from src.rom.reduced import ReducedModelBuilder, ROMSolver
from src.rom.sampling import greedy_certified_sampling
from src.rom.snapshot import SnapshotManager

N_X = 41
T_END = 60.0
BOUNDS = {"k": (1.0, 3.0), "h_right": (500.0, 3000.0),
          "q_gen": (3e4, 2.7e5)}
OPS = affine_operators(Heat1DParams(n_x=N_X, t_end=T_END))


def solve(mu):
    p = Heat1DParams(n_x=N_X, t_end=T_END, **mu)
    fom = solve_fom(p)
    return fom.t, fom.snapshots


def context(mu):
    p = Heat1DParams(n_x=N_X, t_end=T_END, **mu)
    T0 = np.full(p.n_x, p.t_init)
    T0[0] = p.t_left
    return BoundContext(full_ops=OPS, kind="time", T0=T0,
                        dt=p.dt, t_end=p.t_end, param_bounds=BOUNDS)


def lhs_params(n, seed):
    points = qmc.LatinHypercube(d=2, seed=seed).random(n)
    return [{"k": float(1.0 + 2.0 * point[0]),
             "h_right": float(500.0 + 2500.0 * point[1]),
             "q_gen": 5e4} for point in points]


def initial_manager():
    mgr = SnapshotManager()
    for mu in ({"k": 1.2, "h_right": 700.0, "q_gen": 5e4},
               {"k": 2.8, "h_right": 2500.0, "q_gen": 5e4}):
        t, snapshots = solve(mu)
        mgr.add_run(mu, t, snapshots, tag="initial")
    return mgr


def build_model(mgr):
    snapshots = np.concatenate([run.snapshots for run in mgr.runs], axis=1)
    basis = PODDecomposer().fit(snapshots)
    model = ReducedModelBuilder().build(
        basis, OPS, basis.rank_for_energy(0.999))
    prepare_fast_scm(model, OPS, mgr.runs[0].params, BOUNDS, kind="time")
    return basis, model


def main():
    candidates = lhs_params(8, seed=17)
    greedy = greedy_certified_sampling(
        initial_manager(), OPS, candidates, solve, context,
        tolerance=0.02, max_new_snapshots=3, param_bounds=BOUNDS)

    lhs_mgr = initial_manager()
    for i, mu in enumerate(lhs_params(3, seed=17)):
        t, snapshots = solve(mu)
        lhs_mgr.add_run(mu, t, snapshots, tag=f"lhs-extra-{i}")
    lhs_basis, lhs_model = build_model(lhs_mgr)
    assert len(greedy.snapshot_mgr.runs) == len(lhs_mgr.runs)

    rng = np.random.default_rng(2026)
    records = []
    for i in range(6):
        mu = {"k": float(rng.uniform(1.0, 3.0)),
              "h_right": float(rng.uniform(500.0, 3000.0)),
              "q_gen": float(rng.uniform(4e4, 1e5))}
        _, true_snapshots = solve(mu)
        record = {"params": mu}
        for name, basis, model in (("greedy", greedy.basis, greedy.model),
                                   ("lhs", lhs_basis, lhs_model)):
            p = Heat1DParams(n_x=N_X, t_end=T_END, **mu)
            T0 = np.full(p.n_x, p.t_init)
            T0[0] = p.t_left
            rom = ROMSolver(dt=p.dt, t_end=p.t_end).solve(model, mu, T0)
            true_error = (np.linalg.norm(rom.snapshots[:, -1] - true_snapshots[:, -1])
                          / np.linalg.norm(rom.snapshots[:, -1] - model.mean))
            bound = fast_scm_bound(model, mu, context(mu))
            record[name] = {"true_error": float(true_error), "delta": bound.delta,
                            "effectivity": bound.delta / true_error}
        records.append(record)

    summary = {}
    for name in ("greedy", "lhs"):
        errors = np.array([record[name]["true_error"] for record in records])
        etas = np.array([record[name]["effectivity"] for record in records])
        summary[name] = {"median_error": float(np.median(errors)),
                         "max_error": float(errors.max()),
                         "min_effectivity": float(etas.min())}
        assert np.all(etas >= 1.0 - 1e-8)

    output = {
        "note": "single-seed workflow check, not evidence for H1",
        "n_fom_per_method": len(greedy.snapshot_mgr.runs),
        "greedy_selected": greedy.selected_params,
        "greedy_stop_reason": greedy.stop_reason,
        "greedy_history": greedy.history,
        "summary": summary,
        "records": records,
    }
    report_path = ROOT / "outputs" / "adaptive_sampling_demo.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    history = greedy.history
    axes[0].plot([item["n_runs"] for item in history],
                 [item["max_delta"] for item in history], "o-", label="greedy max Δ")
    axes[0].axhline(0.02, color="tab:red", linestyle="--", label="tolerance")
    axes[0].set_xlabel("number of FOM runs")
    axes[0].set_ylabel("maximum candidate certificate")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    errors = [[record[name]["true_error"] for record in records]
              for name in ("greedy", "lhs")]
    axes[1].boxplot(errors, tick_labels=["greedy", "LHS"])
    for i, values in enumerate(errors, start=1):
        axes[1].scatter(np.full(len(values), i), values, alpha=0.7)
    axes[1].set_ylabel("held-out final relative error")
    axes[1].set_title(f"equal FOM budget = {len(greedy.snapshot_mgr.runs)}")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    figure_path = ROOT / "outputs" / "adaptive_sampling_demo.png"
    fig.savefig(figure_path, dpi=160)

    print(f"FOM budget per method: {len(greedy.snapshot_mgr.runs)}")
    print(f"Greedy stop: {greedy.stop_reason}; selected: {greedy.selected_params}")
    print(json.dumps(summary, indent=2))
    print(f"[输出] {report_path}\n[输出] {figure_path}")


if __name__ == "__main__":
    main()
