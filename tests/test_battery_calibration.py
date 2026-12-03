"""电池集总热模型标定工具测试。"""

import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.battery_calibration import (DischargeCurve, ThermalParameters,
                                         fit_lumped_parameters, load_mendeley_xlsx,
                                         simulate_lumped)


def test_analytic_solution_reaches_correct_steady_state():
    params = ThermalParameters(q_1c_W=4.0, h_W_m2K=10.0,
                               thermal_capacitance_J_K=50.0)
    time_s = np.linspace(0.0, 50000.0, 20)
    result = simulate_lumped(params, 1.0, time_s, 25.0, 25.0)
    steady = 25.0 + 4.0 / (10.0 * params.surface_area_m2)
    assert result[-1] == pytest.approx(steady, abs=1e-6)
    assert result[0] == 25.0


def test_fit_recovers_synthetic_parameters():
    expected = ThermalParameters(q_1c_W=3.2, h_W_m2K=12.0,
                                 thermal_capacitance_J_K=55.0)
    curves = []
    for rate in (1.0, 2.0):
        time_s = np.linspace(0.0, 5000.0, 100)
        temperature = simulate_lumped(expected, rate, time_s, 25.0, 25.4)
        curves.append(DischargeCurve(
            rate=rate, time_s=time_s, temperature_C=temperature,
            current_A=np.full(time_s.size, -rate), voltage_V=np.zeros(time_s.size),
            ambient_C=25.0, source="synthetic"))
    fitted, diagnostics = fit_lumped_parameters(
        curves, thermal_capacitance_J_K=expected.thermal_capacitance_J_K)
    assert diagnostics["optimizer_success"]
    assert fitted.q_1c_W == pytest.approx(expected.q_1c_W, rel=1e-4)
    assert fitted.h_W_m2K == pytest.approx(expected.h_W_m2K, rel=1e-4)
    assert fitted.thermal_capacitance_J_K == pytest.approx(
        expected.thermal_capacitance_J_K, rel=1e-4)


def test_parameter_scaling_is_observationally_equivalent():
    first = ThermalParameters(q_1c_W=3.2, h_W_m2K=12.0,
                              thermal_capacitance_J_K=48.0)
    second = ThermalParameters(q_1c_W=6.4, h_W_m2K=24.0,
                               thermal_capacitance_J_K=96.0)
    time_s = np.linspace(0.0, 1000.0, 50)
    np.testing.assert_allclose(simulate_lumped(first, 2.0, time_s, 25.0, 25.4),
                               simulate_lumped(second, 2.0, time_s, 25.0, 25.4),
                               rtol=0.0, atol=1e-12)


def test_minimal_xlsx_step5_extraction(tmp_path):
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    headers = [("B1", "Test_Time(s)"), ("D1", "Step_Index"),
               ("E1", "Voltage(V)"), ("F1", "Current(A)"),
               ("G1", "Surface_Temp(degC)")]
    header_xml = "".join(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'
                         for ref, text in headers)
    rows = [f'<row r="1">{header_xml}</row>']
    for i, step in enumerate((1, 5, 5), start=2):
        cells = (f'<c r="B{i}"><v>{i - 1}.0</v></c>'
                 f'<c r="D{i}"><v>{step}</v></c>'
                 f'<c r="E{i}"><v>4.0</v></c>'
                 f'<c r="F{i}"><v>-3.2</v></c>'
                 f'<c r="G{i}"><v>{25.0 + i}</v></c>')
        rows.append(f'<row r="{i}">{cells}</row>')
    xml = f'<?xml version="1.0"?><worksheet xmlns="{main}"><sheetData>{"".join(rows)}</sheetData></worksheet>'
    path = tmp_path / "curve.xlsx"
    with ZipFile(path, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", xml)
    curve = load_mendeley_xlsx(path, 1.0)
    assert curve.time_s.tolist() == [0.0, 1.0]
    assert curve.temperature_C.tolist() == [28.0, 29.0]
    assert curve.current_A.tolist() == [-3.2, -3.2]
