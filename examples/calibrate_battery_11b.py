"""任务 #11b：NCR-18650B 集总热参数标定与独立 3C 验证。

运行: python examples/calibrate_battery_11b.py
数据目录: data/calibration/ncr18650b/（下载清单含 DOI、文件ID和SHA-256）
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.battery_calibration import (evaluate_lumped, fit_lumped_parameters,
                                         load_mendeley_xlsx, simulate_lumped)

DATA = ROOT / "data" / "calibration" / "ncr18650b"
THERMAL_CAPACITANCE_J_K = 48.0


def main():
    curves = {rate: load_mendeley_xlsx(DATA / f"NCA_k1_{rate}_25degC.xlsx", rate)
              for rate in ("1C", "2C", "3C")}
    params, diagnostics = fit_lumped_parameters(
        [curves["1C"], curves["2C"]], THERMAL_CAPACITANCE_J_K)

    calibration = {rate: evaluate_lumped(params, curves[rate])
                   for rate in ("1C", "2C")}
    validation = evaluate_lumped(params, curves["3C"])

    sensitivity = []
    for fit_rates, held_out in ((("1C", "3C"), "2C"), (("2C", "3C"), "1C")):
        alternate, alternate_diagnostics = fit_lumped_parameters(
            [curves[rate] for rate in fit_rates], THERMAL_CAPACITANCE_J_K)
        sensitivity.append({
            "fit_rates": list(fit_rates), "held_out": held_out,
            "parameters": alternate.to_dict(),
            "validation": evaluate_lumped(alternate, curves[held_out]),
            "optimizer_success": alternate_diagnostics["optimizer_success"],
        })

    capacity_sensitivity = []
    for capacity in (36.0, 48.0, 60.0):
        alternate, alternate_diagnostics = fit_lumped_parameters(
            [curves["1C"], curves["2C"]], capacity)
        capacity_sensitivity.append({
            "thermal_capacitance_J_K": capacity,
            "parameters": alternate.to_dict(),
            "calibration_metrics": {
                rate: evaluate_lumped(alternate, curves[rate])
                for rate in ("1C", "2C")},
            "independent_validation_metrics": evaluate_lumped(alternate, curves["3C"]),
            "optimizer_success": alternate_diagnostics["optimizer_success"],
        })

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    output = {
        "task": "11b",
        "source": {
            "citation": "Catenaro & Onori, Experimental data of lithium-ion batteries under galvanostatic discharge tests, Data in Brief 35 (2021) 106894",
            "dataset_doi": "10.17632/kxsbr4x3j2.2",
            "article_doi": "10.1016/j.dib.2021.106894",
            "licence": "CC BY 4.0",
            "files": manifest["files"],
        },
        "model": "C_th dT/dt = q_1c * C_rate^2 - h A (T - T_amb), analytic constant-rate solution",
        "main_split": {"fit": ["1C", "2C"], "independent_validation": ["3C"]},
        "assumptions": [
            "single-cell lumped temperature, not the six-cell pack FOM",
            "thermal capacitance fixed provisionally at 48 J/K, with 36/48/60 J/K sensitivity analysis; not a direct measurement",
            "absolute q_1c and h are nominal only; only q_1c/C_th and hA/C_th are identifiable from temperature",
            "q_gen scales with the square of nominal C-rate; entropic/SOC-dependent heat is not separately identified",
            "25 degC chamber temperature; measured initial surface temperature is used",
        ],
        "parameters": params.to_dict(), "optimizer": diagnostics,
        "calibration_metrics": calibration,
        "independent_validation_metrics": validation,
        "sensitivity_other_splits": sensitivity,
        "thermal_capacitance_sensitivity": capacity_sensitivity,
        "limitations": "The 3C curve is validation only. Other splits are sensitivity checks, not model-selection evidence. Absolute errors are reported in K.",
    }
    report_path = ROOT / "outputs" / "battery_calibration_11b.json"
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, rate in zip(axes, ("1C", "2C", "3C")):
        curve = curves[rate]
        predicted = simulate_lumped(params, curve.rate, curve.time_s,
                                    curve.ambient_C, curve.temperature_C[0])
        ax.plot(curve.time_s, curve.temperature_C, "k-", lw=1.2, label="experiment")
        ax.plot(curve.time_s, predicted, "r--", label="lumped fit")
        ax.set_title(f"{rate} ({'validation' if rate == '3C' else 'calibration'})")
        ax.set_xlabel("discharge time [s]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("surface temperature [°C]")
    axes[0].legend()
    fig.tight_layout()
    figure_path = ROOT / "outputs" / "battery_calibration_11b.png"
    fig.savefig(figure_path, dpi=160)

    print("主拟合参数:", params.to_dict())
    print("标定误差:", calibration)
    print("独立3C验证:", validation)
    print("热容敏感性:")
    for item in capacity_sensitivity:
        print(f"  C_th={item['thermal_capacitance_J_K']:.0f} J/K -> "
              f"q1C={item['parameters']['q_1c_W']:.4f} W, "
              f"h={item['parameters']['h_W_m2K']:.3f}, "
              f"3C RMSE={item['independent_validation_metrics']['rmse_K']:.3f} K, "
              f"max={item['independent_validation_metrics']['max_abs_error_K']:.3f} K")
    print(f"[输出] {report_path}\n[输出] {figure_path}")


if __name__ == "__main__":
    main()
