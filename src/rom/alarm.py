"""认证回退策略的告警统计与 Wilson 置信区间。"""

import math

import numpy as np


def wilson_interval(successes: int, total: int,
                    z: float = 1.959963984540054) -> list[float | None]:
    """二项比例的 Wilson score 区间；分母为零时返回未知。"""
    if total == 0:
        return [None, None]
    p = successes / total
    z2 = z * z
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = (z * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2))
            / (1 + z2 / total))
    return [max(0.0, center - half), min(1.0, center + half)]


def fallback_alarm_report(entries: list[dict], true_tolerance: float) -> dict:
    """将是否回退 FOM 与回退前 ROM 是否真实超限组成混淆矩阵。"""
    if not 0.0 < true_tolerance < np.inf:
        raise ValueError("真实误差阈值必须是有限正数")
    if not entries:
        raise ValueError("告警统计需要至少一个查询点")

    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    cases = []
    for entry in entries:
        if "adaptive" not in entry or "rom_rel_error" not in entry:
            raise ValueError("条目缺少 adaptive 或 rom_rel_error")
        alarm = bool(entry["adaptive"]["used_fom_fallback"])
        exceeds = bool(entry["rom_rel_error"] > true_tolerance)
        if alarm and exceeds:
            label = "TP"
        elif alarm:
            label = "FP"
        elif exceeds:
            label = "FN"
        else:
            label = "TN"
        counts[label] += 1
        cases.append({
            "params": entry["params"],
            "rom_rel_error": entry["rom_rel_error"],
            "delta": entry.get("error_bound", {}).get("delta"),
            "fallback": alarm, "true_exceeds": exceeds, "class": label,
            "online_time_s": entry.get("online_time_s"),
        })

    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))

    def rate(numerator, denominator):
        value = numerator / denominator if denominator else None
        ci = wilson_interval(numerator, denominator)
        return {"value": value, "wilson_95ci": ci,
                "numerator": numerator, "denominator": denominator}

    return {
        "true_tolerance": true_tolerance, "n": len(entries), "counts": counts,
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn),
        "false_alarm_rate": rate(fp, fp + tn),
        "fallback_rate": rate(tp + fp, len(entries)),
        "accuracy": rate(tp + tn, len(entries)),
        "certified_acceptance_holds": bool(fn == 0),
        "mean_online_time_s": float(np.mean([
            c["online_time_s"] for c in cases if c["online_time_s"] is not None])),
        "cases": cases,
    }
