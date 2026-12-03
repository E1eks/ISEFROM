"""认证回退告警统计测试。"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rom.alarm import fallback_alarm_report, wilson_interval


def entry(fallback, error):
    return {"params": {}, "rom_rel_error": error,
            "error_bound": {"delta": 0.2},
            "adaptive": {"used_fom_fallback": fallback},
            "online_time_s": 1.0}


def test_confusion_matrix_and_rates():
    report = fallback_alarm_report([
        entry(True, 0.2), entry(True, 0.05),
        entry(False, 0.2), entry(False, 0.05)], true_tolerance=0.1)
    assert report["counts"] == {"TP": 1, "FP": 1, "FN": 1, "TN": 1}
    assert report["precision"]["value"] == 0.5
    assert report["recall"]["value"] == 0.5
    assert report["false_alarm_rate"]["value"] == 0.5
    assert report["fallback_rate"]["value"] == 0.5
    assert report["accuracy"]["value"] == 0.5
    assert report["certified_acceptance_holds"] is False
    assert [case["class"] for case in report["cases"]] == ["TP", "FP", "FN", "TN"]


def test_perfect_policy_and_intervals():
    report = fallback_alarm_report([
        entry(True, 0.2), entry(True, 0.3), entry(False, 0.05)],
        true_tolerance=0.1)
    assert report["precision"]["value"] == 1.0
    assert report["recall"]["value"] == 1.0
    assert report["certified_acceptance_holds"] is True
    lo, hi = wilson_interval(2, 2)
    assert 0.0 < lo < 1.0 and hi == 1.0
    assert wilson_interval(0, 0) == [None, None]


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        fallback_alarm_report([], 0.1)
