"""电池全尺寸模型的同预算采样验证与最坏工况归因（任务 #10）。

6 个配对种子仅作探索性统计；Spearman 相关性不代表因果关系。
运行: python examples/validate_battery_sampling.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.runner import run_pipeline

SEEDS = [101, 131, 151, 173, 191, 211]
INITIAL = [{"k_cell": 1.2, "h": 700.0, "q_gen": 5e4},
           {"k_cell": 2.8, "h": 2500.0, "q_gen": 1.2e5}]
UNIFORM_EXTRA = [{"k_cell": 1.0, "h": 500.0, "q_gen": 3e4},
                 {"k_cell": 2.0, "h": 1750.0, "q_gen": 1.5e5},
                 {"k_cell": 3.0, "h": 3000.0, "q_gen": 2.7e5}]
RANGES = {"k_cell": [1.0, 3.0], "h": [500.0, 3000.0],
          "q_gen": [3e4, 2.7e5]}
METHODS = ("greedy", "lhs", "uniform")


def lhs_extra(seed):
    points = qmc.LatinHypercube(d=3, seed=seed).random(3)
    return [{"k_cell": float(1.0 + 2.0 * point[0]),
             "h": float(500.0 + 2500.0 * point[1]),
             "q_gen": float(3e4 + 2.4e5 * point[2])}
            for point in points]


def execute(method, seed, test_params):
    if method == "greedy":
        offline = {
            "explicit": [dict(mu) for mu in INITIAL], "ranges": RANGES,
            "time_subsample": 10, "energy_threshold": 0.999,
            "adaptive_sampling": {
                "n_candidates": 8, "max_new_snapshots": 3,
                "tolerance": 1e-12, "seed": seed,
            },
        }
    else:
        extra = UNIFORM_EXTRA if method == "uniform" else lhs_extra(seed)
        offline = {"explicit": INITIAL + extra, "ranges": RANGES,
                   "time_subsample": 10, "energy_threshold": 0.999}
    report = run_pipeline({
        "case": "battery_2d", "offline": offline,
        "online": {"params": test_params, "validate_against_fom": True},
        "error_monitor": {"estimator": "fast_scm"},
        "output": {"prefix": f"validation_battery_{method}"},
    })
    entries = report["online"]
    errors = np.array([entry["rel_error"] for entry in entries])
    etas = np.array([entry["error_bound"]["effectivity"] for entry in entries])
    if not np.all(etas >= 1.0 - 1e-8):
        raise RuntimeError(f"认证击穿: {method=} {seed=}")
    if report["offline"]["n_runs"] != 5:
        raise RuntimeError(f"FOM 预算不一致: {method=} {seed=}")
    return {
        "seed": seed, "method": method,
        "n_fom": report["offline"]["n_runs"],
        "test_params": test_params,
        "errors": errors.tolist(), "etas": etas.tolist(),
        "deltas": [entry["error_bound"]["delta"] for entry in entries],
        "median_error": float(np.median(errors)),
        "mean_error": float(errors.mean()), "max_error": float(errors.max()),
        "offline_wall_time_s": report["offline"]["wall_time_s"],
        "offline_fom_time_s": report["offline"]["fom_time_s"],
    }


def bootstrap_interval(differences):
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(differences), size=(10000, len(differences)))
    means = np.asarray(differences)[indices].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def main():
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 10000)
        test_params = [{
            "k_cell": float(rng.uniform(1.0, 3.0)),
            "h": float(rng.uniform(500.0, 3000.0)),
            "q_gen": float(rng.uniform(3e4, 2.7e5)),
        } for _ in range(4)]
        for method in METHODS:
            records.append(execute(method, seed, test_params))
        print(f"seed={seed} 完成", flush=True)

    summary = {}
    for method in METHODS:
        subset = [r for r in records if r["method"] == method]
        errors = np.array([e for r in subset for e in r["errors"]])
        etas = np.array([e for r in subset for e in r["etas"]])
        correlations = {}
        for key in ("k_cell", "h", "q_gen"):
            values = [mu[key] for r in subset for mu in r["test_params"]]
            correlations[key] = float(spearmanr(values, errors).statistic)
        summary[method] = {
            "n_seeds": len(subset), "n_queries": len(errors),
            "median_error": float(np.median(errors)),
            "mean_error": float(errors.mean()), "max_error": float(errors.max()),
            "min_effectivity": float(etas.min()),
            "mean_offline_wall_time_s": float(np.mean([
                r["offline_wall_time_s"] for r in subset])),
            "mean_offline_fom_time_s": float(np.mean([
                r["offline_fom_time_s"] for r in subset])),
            "spearman_error_vs_param": correlations,
        }

    paired = {}
    for baseline in ("lhs", "uniform"):
        differences = []
        for seed in SEEDS:
            greedy = next(r for r in records if r["seed"] == seed and r["method"] == "greedy")
            other = next(r for r in records if r["seed"] == seed and r["method"] == baseline)
            differences.append(greedy["median_error"] - other["median_error"])
        ci = bootstrap_interval(differences)
        paired[baseline] = {
            "mean_difference": float(np.mean(differences)),
            "bootstrap_95ci": ci,
            "greedy_win_rate": float(np.mean(np.asarray(differences) < 0.0)),
            "exploratory_significance": bool(ci[1] < 0.0),
            "differences": differences,
        }

    greedy_records = [r for r in records if r["method"] == "greedy"]
    worst_record = max(greedy_records, key=lambda r: r["max_error"])
    worst_index = int(np.argmax(worst_record["errors"]))
    worst = {
        "seed": worst_record["seed"], "query_index": worst_index,
        "params": worst_record["test_params"][worst_index],
        "relative_parameter_position": {
            key: float((worst_record["test_params"][worst_index][key] - RANGES[key][0])
                       / (RANGES[key][1] - RANGES[key][0]))
            for key in RANGES},
    }
    for method in METHODS:
        record = next(r for r in records if r["seed"] == worst_record["seed"]
                      and r["method"] == method)
        worst[method] = {"error": record["errors"][worst_index],
                         "delta": record["deltas"][worst_index],
                         "effectivity": record["etas"][worst_index]}

    output = {
        "design": "6 paired seeds, 4 held-out points per seed, 5 FOM runs per method, full battery grid",
        "note": "exploratory only; Spearman correlation is not causation",
        "relative_error_note": "q_gen correlations use relative error; its denominator grows with heat amplitude, so absolute-K errors are needed before physical interpretation",
        "summary": summary, "paired_comparisons": paired,
        "worst_greedy_query": worst, "records": records,
    }
    report_path = ROOT / "outputs" / "battery_sampling_validation.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in METHODS:
        values = [next(r for r in records if r["seed"] == seed and r["method"] == method)["median_error"]
                  for seed in SEEDS]
        axes[0].plot(SEEDS, values, "o-", label=method)
    axes[0].set_xlabel("paired seed")
    axes[0].set_ylabel("median held-out error")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].boxplot([[e for r in records if r["method"] == method for e in r["errors"]]
                     for method in METHODS], tick_labels=["greedy", "LHS", "uniform"])
    axes[1].set_ylabel("held-out final relative error")
    axes[1].set_title("battery: 24 queries per method")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    figure_path = ROOT / "outputs" / "battery_sampling_validation.png"
    fig.savefig(figure_path, dpi=160)

    print(json.dumps({"summary": summary, "paired_comparisons": paired,
                      "worst_greedy_query": worst}, indent=2))
    print(f"[输出] {report_path}\n[输出] {figure_path}")


if __name__ == "__main__":
    main()
