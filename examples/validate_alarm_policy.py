"""电池认证回退策略的容限扫描与告警统计（#15/#18）。

这是程序化工况的盲测预演，不是 A 人工封存题库的最终盲测。
运行: python examples/validate_alarm_policy.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.runner import run_pipeline
from src.rom.alarm import fallback_alarm_report

TOLERANCES = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


def load_cases():
    source = ROOT / "outputs" / "battery_sampling_validation.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    params = []
    for record in data["records"]:
        if record["method"] == "greedy":
            params.extend(record["test_params"])
    return params


def main():
    params = load_cases()
    summaries = []
    for policy, r_max in (("fixed_r3", 3), ("escalate_to_r6", 6)):
        for tolerance in TOLERANCES:
            report = run_pipeline({
                "case": "battery_2d",
                "offline": {
                    "n_samples": 4, "seed": 7, "time_subsample": 10,
                    "ranges": {"k_cell": [1.0, 3.0], "h": [500.0, 3000.0],
                               "q_gen": [3e4, 1.2e5]},
                    "energy_threshold": 0.999,
                },
                "online": {"params": params, "validate_against_fom": True},
                "error_monitor": {"estimator": "fast_scm"},
                "adaptive": {"tolerance": tolerance, "r_max": r_max},
                "output": {"prefix": "validation_alarm_policy"},
            })
            summary = fallback_alarm_report(report["online"], tolerance)
            if summary["counts"]["FN"]:
                raise RuntimeError(f"认证接受后仍出现真实超限: {policy=}, {tolerance=}")
            summary["mean_speedup"] = float(np.mean([
                entry["speedup"] for entry in report["online"]]))
            summary["policy"] = policy
            summary["r_max"] = r_max
            summaries.append(summary)
            counts = summary["counts"]
            print(f"{policy=} tol={tolerance:.2f} TP/FP/FN/TN="
                  f"{counts['TP']}/{counts['FP']}/{counts['FN']}/{counts['TN']} "
                  f"fallback={summary['fallback_rate']['value']:.2f}", flush=True)

    output = {
        "protocol": "programmatic blind-test dress rehearsal, not human-sealed",
        "human_blind_completed": False,
        "case_source": "outputs/battery_sampling_validation.json held-out greedy records",
        "n_cases": len(params),
        "note": "tolerance sweep is descriptive; no best tolerance is selected from these results",
        "policies": ["fixed_r3 (no-escalation ablation)", "escalate_to_r6"],
        "summaries": summaries,
    }
    report_path = ROOT / "outputs" / "alarm_policy_validation.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for policy, linestyle in (("fixed_r3", "-"), ("escalate_to_r6", "--")):
        subset = [s for s in summaries if s["policy"] == policy]
        for key, label in (("precision", "precision"), ("recall", "recall"),
                           ("fallback_rate", "fallback rate"),
                           ("false_alarm_rate", "false-alarm rate")):
            values = [s[key]["value"] for s in subset]
            valid = [i for i, value in enumerate(values) if value is not None]
            if valid:
                axes[0].plot([TOLERANCES[i] for i in valid],
                             [values[i] for i in valid], linestyle=linestyle,
                             marker="o", label=f"{policy}: {label}")
        axes[1].plot(TOLERANCES, [s["mean_online_time_s"] for s in subset],
                     linestyle=linestyle, marker="o", label=policy)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("certificate tolerance")
    axes[0].set_ylabel("rate")
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("certificate tolerance")
    axes[1].set_ylabel("mean online time [s]")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    figure_path = ROOT / "outputs" / "alarm_policy_validation.png"
    fig.savefig(figure_path, dpi=160)

    print(f"[输出] {report_path}\n[输出] {figure_path}")


if __name__ == "__main__":
    main()
