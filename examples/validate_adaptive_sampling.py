"""任务 #10 多种子、同 FOM 预算配对验证。

比较 certified greedy、LHS 和简单均匀网格基线。置信区间是对“种子级
中位误差之差”的 bootstrap 区间，不把同种子内查询当作独立样本。
运行: python examples/validate_adaptive_sampling.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.runner import run_pipeline

SEEDS = [11, 23, 37, 43, 59, 71, 83, 97]
INITIAL = [{"k": 1.2, "h_right": 700.0},
           {"k": 2.8, "h_right": 2500.0}]
UNIFORM_EXTRA = [{"k": 1.0, "h_right": 500.0},
                 {"k": 2.0, "h_right": 1750.0},
                 {"k": 3.0, "h_right": 3000.0}]
RANGES = {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]}


def lhs_extra(seed):
    points = qmc.LatinHypercube(d=2, seed=seed).random(3)
    return [{"k": float(1.0 + 2.0 * point[0]),
             "h_right": float(500.0 + 2500.0 * point[1])}
            for point in points]


def execute(method, seed, test_params):
    if method == "greedy":
        offline = {
            "explicit": [dict(mu) for mu in INITIAL],
            "ranges": RANGES,
            "adaptive_sampling": {
                "n_candidates": 8, "max_new_snapshots": 3,
                "tolerance": 1e-12, "seed": seed,
            },
        }
    else:
        extra = UNIFORM_EXTRA if method == "uniform" else lhs_extra(seed)
        offline = {"explicit": INITIAL + extra, "ranges": RANGES}
    report = run_pipeline({
        "case": "heat_1d",
        "fom_overrides": {"n_x": 41, "t_end": 60.0},
        "offline": offline,
        "online": {"params": test_params, "validate_against_fom": True},
        "error_monitor": {"estimator": "fast_scm"},
        "output": {"prefix": f"validation_sampling_{method}"},
    })
    entries = report["online"]
    errors = np.array([entry["rel_error"] for entry in entries])
    etas = np.array([entry["error_bound"]["effectivity"] for entry in entries])
    if not np.all(etas >= 1.0 - 1e-8):
        raise RuntimeError(f"{method=} {seed=} 出现认证界击穿")
    return {
        "seed": seed,
        "method": method,
        "n_fom": report["offline"]["n_runs"],
        "errors": errors.tolist(),
        "etas": etas.tolist(),
        "median_error": float(np.median(errors)),
        "mean_error": float(errors.mean()),
        "max_error": float(errors.max()),
    }


def bootstrap_mean_interval(differences, seed=2026):
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(10000, len(differences)))
    means = np.asarray(differences)[indices].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def main():
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 10000)
        test_params = []
        for _ in range(6):
            test_params.append({
                "k": float(rng.uniform(1.0, 3.0)),
                "h_right": float(rng.uniform(500.0, 3000.0)),
                "q_gen": float(rng.uniform(4e4, 1e5)),
            })
        for method in ("greedy", "lhs", "uniform"):
            record = execute(method, seed, test_params)
            if record["n_fom"] != 5:
                raise RuntimeError(f"预算不一致: {record}")
            records.append(record)
        print(f"seed={seed} 完成", flush=True)

    summary = {}
    for method in ("greedy", "lhs", "uniform"):
        subset = [r for r in records if r["method"] == method]
        errors = np.array([e for r in subset for e in r["errors"]])
        etas = np.array([e for r in subset for e in r["etas"]])
        summary[method] = {
            "n_seeds": len(subset), "n_queries": len(errors),
            "median_error": float(np.median(errors)),
            "mean_error": float(errors.mean()), "max_error": float(errors.max()),
            "min_effectivity": float(etas.min()),
        }

    paired = {}
    for baseline in ("lhs", "uniform"):
        differences = []
        for seed in SEEDS:
            greedy = next(r for r in records if r["seed"] == seed and r["method"] == "greedy")
            other = next(r for r in records if r["seed"] == seed and r["method"] == baseline)
            differences.append(greedy["median_error"] - other["median_error"])
        ci = bootstrap_mean_interval(differences)
        paired[baseline] = {
            "definition": "greedy seed-median minus baseline seed-median",
            "mean_difference": float(np.mean(differences)),
            "bootstrap_95ci": ci,
            "greedy_win_rate": float(np.mean(np.asarray(differences) < 0.0)),
            "significant_at_5pct": bool(ci[1] < 0.0),
            "differences": differences,
        }

    output = {
        "design": "8 paired seeds, 6 held-out points per seed, 5 FOM runs per method",
        "seeds": SEEDS,
        "confidence_note": "bootstrap CI uses seed-level median differences, not individual queries",
        "summary": summary,
        "paired_comparisons": paired,
        "records": records,
    }
    report_path = ROOT / "outputs" / "adaptive_sampling_validation.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in ("greedy", "lhs", "uniform"):
        values = [next(r for r in records if r["seed"] == seed and r["method"] == method)["median_error"]
                  for seed in SEEDS]
        axes[0].plot(SEEDS, values, "o-", label=method)
    axes[0].set_xlabel("paired seed")
    axes[0].set_ylabel("median held-out error")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].boxplot(
        [[e for r in records if r["method"] == method for e in r["errors"]]
         for method in ("greedy", "lhs", "uniform")],
        tick_labels=["greedy", "LHS", "uniform"])
    axes[1].set_ylabel("held-out final relative error")
    axes[1].set_title("48 queries per method; paired by seed")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    figure_path = ROOT / "outputs" / "adaptive_sampling_validation.png"
    fig.savefig(figure_path, dpi=160)

    print(json.dumps({"summary": summary, "paired_comparisons": paired}, indent=2))
    print(f"[输出] {report_path}\n[输出] {figure_path}")


if __name__ == "__main__":
    main()
