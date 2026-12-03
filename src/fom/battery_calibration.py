"""18650 实验数据读取与单电芯集总热模型标定（任务 #11b）。

原始数据来自 Catenaro & Onori 的 Mendeley 数据集，DOI: 10.17632/kxsbr4x3j2.2。
这里标定的是单电芯集总模型，不是六电芯电池包 FOM 的替代验证。
"""

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

CELL_RADIUS_M = 0.009
CELL_LENGTH_M = 0.065
CELL_SURFACE_AREA_M2 = (2.0 * np.pi * CELL_RADIUS_M * CELL_LENGTH_M
                        + 2.0 * np.pi * CELL_RADIUS_M**2)


@dataclass
class DischargeCurve:
    rate: float
    time_s: np.ndarray
    temperature_C: np.ndarray
    current_A: np.ndarray
    voltage_V: np.ndarray
    ambient_C: float
    source: str


@dataclass
class ThermalParameters:
    q_1c_W: float
    h_W_m2K: float
    thermal_capacitance_J_K: float
    surface_area_m2: float = CELL_SURFACE_AREA_M2

    def to_dict(self):
        return {
            "q_1c_W": self.q_1c_W, "h_W_m2K": self.h_W_m2K,
            "thermal_capacitance_J_K": self.thermal_capacitance_J_K,
            "surface_area_m2": self.surface_area_m2,
            "identifiable_q_1c_over_Cth_K_per_s": (
                self.q_1c_W / self.thermal_capacitance_J_K),
            "identifiable_hA_over_Cth_per_s": (
                self.h_W_m2K * self.surface_area_m2
                / self.thermal_capacitance_J_K),
            "identifiable_time_constant_s": (
                self.thermal_capacitance_J_K
                / (self.h_W_m2K * self.surface_area_m2)),
            "identifiable_steady_rise_at_1c_K": (
                self.q_1c_W / (self.h_W_m2K * self.surface_area_m2)),
        }


def _column_index(cell_ref: str) -> int:
    letters = "".join(c for c in cell_ref if c.isalpha())
    index = 0
    for char in letters:
        index = index * 26 + ord(char.upper()) - ord("A") + 1
    return index - 1


def load_mendeley_xlsx(path: str | Path, rate: float,
                       ambient_C: float = 25.0) -> DischargeCurve:
    """无第三方 Excel 依赖地读取 Step_Index=5 的恒流放电段。"""
    path = Path(path)
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns = {"m": main}
    with ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.iter(f"{{{main}}}t"))
                      for item in root.findall("m:si", ns)]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    def cell_value(cell):
        value = cell.find("m:v", ns)
        if value is None:
            if cell.attrib.get("t") == "inlineStr":
                return "".join(t.text or "" for t in cell.iter(f"{{{main}}}t"))
            return None
        if cell.attrib.get("t") == "s":
            return shared[int(value.text)]
        return float(value.text)

    parsed = []
    headers = None
    for row in sheet.findall(".//m:sheetData/m:row", ns):
        values = {_column_index(cell.attrib["r"]): cell_value(cell)
                  for cell in row.findall("m:c", ns)}
        if headers is None:
            headers = {index: value for index, value in values.items()}
            continue
        parsed.append(values)
    names = {value: index for index, value in headers.items()}
    required = ["Test_Time(s)", "Step_Index", "Voltage(V)",
                "Current(A)", "Surface_Temp(degC)"]
    if any(name not in names for name in required):
        raise ValueError("Excel 缺少必要的放电数据列")

    records = [row for row in parsed
               if row.get(names["Step_Index"]) == 5]
    if not records:
        raise ValueError("Excel 中没有 Step_Index=5 的放电段")
    test_time = np.array([row[names["Test_Time(s)"]] for row in records])
    time_s = test_time - test_time[0]
    temperature = np.array([row[names["Surface_Temp(degC)"]] for row in records])
    current = np.array([row[names["Current(A)"]] for row in records])
    voltage = np.array([row[names["Voltage(V)"]] for row in records])
    arrays = [time_s, temperature, current, voltage]
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("放电段含 NaN 或无穷值")
    numeric_rate = float(str(rate).rstrip("cC"))
    return DischargeCurve(rate=numeric_rate, time_s=time_s,
                          temperature_C=temperature, current_A=current,
                          voltage_V=voltage, ambient_C=float(ambient_C),
                          source=str(path))


def simulate_lumped(params: ThermalParameters, rate: float,
                    time_s: np.ndarray, ambient_C: float,
                    initial_C: float) -> np.ndarray:
    """恒定倍率下解析解，避免标定优化中反复数值积分。"""
    time_s = np.asarray(time_s, dtype=float)
    heat = params.q_1c_W * rate**2
    cooling = params.h_W_m2K * params.surface_area_m2
    theta_ss = heat / cooling
    tau = params.thermal_capacitance_J_K / cooling
    theta0 = initial_C - ambient_C
    return ambient_C + theta_ss + (theta0 - theta_ss) * np.exp(-time_s / tau)


def error_metrics(predicted_C: np.ndarray, observed_C: np.ndarray) -> dict:
    residual = np.asarray(predicted_C) - np.asarray(observed_C)
    return {
        "rmse_K": float(np.sqrt(np.mean(residual**2))),
        "max_abs_error_K": float(np.max(np.abs(residual))),
        "final_error_K": float(residual[-1]),
        "bias_K": float(np.mean(residual)),
    }


def fit_lumped_parameters(curves: list[DischargeCurve],
                          thermal_capacitance_J_K: float = 48.0,
                          ) -> tuple[ThermalParameters, dict]:
    """固定质量热容，拟合 q_1c 与 h；每条曲线对目标函数等权。

    纯温度曲线只识别 q_1c/C_th 与 hA/C_th。固定热容只是选择报告归一化，
    不能替代独立的产热量测量或换热系数辨识。
    """
    if thermal_capacitance_J_K <= 0:
        raise ValueError("固定热容必须为正")
    if not curves:
        raise ValueError("至少需要一条标定曲线")

    def residual(vector):
        q_1c, h = vector
        params = ThermalParameters(q_1c, h, thermal_capacitance_J_K)
        parts = []
        for curve in curves:
            predicted = simulate_lumped(params, curve.rate, curve.time_s,
                                        curve.ambient_C, curve.temperature_C[0])
            parts.append((predicted - curve.temperature_C)
                         / np.sqrt(curve.time_s.size))
        return np.concatenate(parts)

    starts = [(5.0, 10.0), (10.0, 20.0), (1.0, 5.0), (20.0, 50.0)]
    fits = [least_squares(residual, start,
                          bounds=([1e-6, 1e-6], [50.0, 200.0]),
                          x_scale="jac", max_nfev=300)
            for start in starts]
    best = min(fits, key=lambda result: result.cost)
    params = ThermalParameters(*map(float, best.x), thermal_capacitance_J_K)
    diagnostics = {
        "optimizer_success": bool(best.success),
        "optimizer_message": str(best.message),
        "cost": float(best.cost),
        "nfev": int(best.nfev),
        "bounds": {"q_1c_W": [1e-6, 50.0], "h_W_m2K": [1e-6, 200.0]},
        "fixed_thermal_capacitance_J_K": thermal_capacitance_J_K,
        "identifiability": "temperature alone identifies q_1c/C_th and hA/C_th; scaling C_th scales q_1c and h without changing predictions, so fixed C_th is only a reporting normalization",
        "curve_weighting": "each curve has equal total least-squares weight",
    }
    return params, diagnostics


def evaluate_lumped(params: ThermalParameters, curve: DischargeCurve) -> dict:
    predicted = simulate_lumped(params, curve.rate, curve.time_s,
                                curve.ambient_C, curve.temperature_C[0])
    metrics = error_metrics(predicted, curve.temperature_C)
    metrics.update({
        "rate": curve.rate, "n_samples": curve.time_s.size,
        "observed_final_C": float(curve.temperature_C[-1]),
        "predicted_final_C": float(predicted[-1]),
        "observed_rise_K": float(curve.temperature_C[-1] - curve.temperature_C[0]),
        "predicted_rise_K": float(predicted[-1] - predicted[0]),
    })
    return metrics
