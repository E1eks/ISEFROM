"""三算例认证误差界 effectivity 验证（任务 #14）。

运行: python examples/validate_certified_bound.py [点数] [scm|fast_scm]
默认在每个算例的参数域内均匀随机取 20 个未见点，输出 JSON 和直方图。
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.runner import run_pipeline

CASES = {
    "heat_1d": {
        "offline": {
            "n_samples": 4,
            "seed": 7,
            "ranges": {"k": [1.0, 3.0], "h_right": [500.0, 3000.0]},
            "energy_threshold": 0.999,
        },
        "query_ranges": {"k": (1.0, 3.0), "h_right": (500.0, 3000.0),
                         "q_gen": (3e4, 2.7e5)},
    },
    "poisson_2d": {
        "offline": {
            "n_samples": 4,
            "seed": 3,
            "ranges": {"k1": [0.5, 5.0], "k2": [0.5, 5.0]},
            "energy_threshold": 0.9999,
        },
        "query_ranges": {"k1": (0.5, 5.0), "k2": (0.5, 5.0)},
    },
    "battery_2d": {
        "offline": {
            "n_samples": 4,
            "seed": 7,
            "energy_threshold": 0.999,
            "time_subsample": 10,
        },
        "query_ranges": {"k_cell": (1.0, 3.0), "h": (500.0, 3000.0),
                         "q_gen": (7.5e3, 2.7e5)},
    },
}


def random_params(ranges: dict, n: int, rng: np.random.Generator) -> list[dict]:
    keys = list(ranges)
    points = rng.uniform(
        [ranges[k][0] for k in keys],
        [ranges[k][1] for k in keys],
        size=(n, len(keys)),
    )
    return [dict(zip(keys, map(float, point))) for point in points]


def main() -> None:
    n_points = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    estimator = sys.argv[2] if len(sys.argv) > 2 else "scm"
    suffix = "" if estimator == "scm" else f"_{estimator}"
    if n_points < 1:
        raise ValueError("随机点数必须为正")
    rng = np.random.default_rng(20261126)
    records = []

    for case, settings in CASES.items():
        print(f"\n[{case}] 离线训练 + {n_points} 个随机在线点", flush=True)
        config = {
            "case": case,
            "offline": settings["offline"],
            "online": {
                "params": random_params(settings["query_ranges"], n_points, rng),
                "validate_against_fom": True,
            },
            "error_monitor": {"estimator": estimator},
            "output": {"prefix": f"effectivity_{case}{suffix}"},
        }
        report = run_pipeline(config)
        for entry in report["online"]:
            bound = entry["error_bound"]
            eta = bound.get("effectivity")
            if eta is None or not np.isfinite(eta):
                raise RuntimeError(f"{case} 出现无效 effectivity: {entry}")
            if eta < 1.0 - 1e-8 or eta > 1e4:
                raise RuntimeError(f"{case} effectivity 超出 [1, 1e4]: η={eta}")
            records.append({
                "case": case,
                "params": entry["params"],
                "true_error": entry["rel_error"],
                "delta": bound["delta"],
                "effectivity": eta,
                "beta_lb": bound["beta_lb"],
                "residual_norm": bound["residual_norm"],
            })
        etas = [r["effectivity"] for r in records if r["case"] == case]
        print(f"  η: min={min(etas):.3g}, median={np.median(etas):.3g}, "
              f"max={max(etas):.3g}", flush=True)

    summary = {}
    for case in CASES:
        etas = np.array([r["effectivity"] for r in records if r["case"] == case])
        summary[case] = {
            "n": len(etas),
            "min": float(etas.min()),
            "median": float(np.median(etas)),
            "max": float(etas.max()),
            "median_target_met": bool(np.median(etas) < 50.0),
            "all_certified": bool(np.all((etas >= 1.0 - 1e-8) & (etas <= 1e4))),
        }

    output = {
        "estimator": estimator,
        "scope": "relative final-time error with respect to the discrete FOM",
        "seed": 20261126,
        "summary": summary,
        "records": records,
    }
    report_path = ROOT / "outputs" / f"effectivity_report{suffix}.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, case in zip(axes, CASES):
        etas = [r["effectivity"] for r in records if r["case"] == case]
        ax.hist(etas, bins=min(10, n_points), color="tab:blue", alpha=0.8)
        ax.axvline(1.0, color="tab:red", linestyle="--", label="certification limit")
        ax.axvline(np.median(etas), color="tab:green", linestyle=":", label="median")
        ax.set_title(f"{case} (median={np.median(etas):.2g})")
        ax.set_xlabel("effectivity η = Δ / true error")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    figure_path = ROOT / "outputs" / f"effectivity_histogram{suffix}.png"
    fig.savefig(figure_path, dpi=160)

    print(f"\n[输出] {report_path}")
    print(f"[输出] {figure_path}")
    for case, stats in summary.items():
        print(f"  {case}: {stats}")


if __name__ == "__main__":
    main()
