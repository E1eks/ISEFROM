# 任务 #11b：18650 实验数据标定与独立验证（初版）

> 日期：2026-12-03 ｜ 状态：真实公开数据已跑通，**待同学 A 与指导老师物理复核**
> 本记录由 Kimi Code 辅助检索公开文献、编写读取/拟合脚本和整理结果；两名学生须核对原文、数据与结论。

## 1. 数据源选择

主数据源：

- Catenaro, E.; Onori, S. *Experimental data of lithium-ion batteries under galvanostatic discharge tests at different rates and temperatures of operation*. Data in Brief 35 (2021), 106894。
- 论文（开放获取）：https://pmc.ncbi.nlm.nih.gov/articles/PMC7941039/
- 数据集：Catenaro & Onori, DOI **10.17632/kxsbr4x3j2.2**，https://data.mendeley.com/datasets/kxsbr4x3j2/2
- 数据集许可证：**CC BY 4.0**。

选择理由：提供原始 Excel，而非图片数字化；包含1秒级电压、电流和表面温度；同一电芯多个倍率可拆分标定与验证。

当前使用同一 **Panasonic NCR-18650B、k1样本、25°C** 的三个文件：

| 用途 | 文件 | Mendeley 文件 ID | SHA-256 |
|---|---|---|---|
| 标定 | `NCA_k1_1C_25degC.xlsx` | `9ed734d2-2589-42e3-8311-95204e3a79c7` | `da00534236373f157b3a635c07d04ca3592d862d498a7bdb3b52b125d12f4178` |
| 标定 | `NCA_k1_2C_25degC.xlsx` | `ee70ffd8-1c8e-4255-918c-09bdd8ee9466` | `8722642e195961c0945bd18229b334833486f2069e6fe35c3c35cceac9476219` |
| 独立验证 | `NCA_k1_3C_25degC.xlsx` | `35e36e18-81d9-49de-a3ba-205af572a9c2` | `f405f5788dba59d4da28651ce2ac53066e5d0949766b9244b33ba4973dbfcdfd` |

原始文件位于 `data/calibration/ncr18650b/`（运行时数据，不要求提交大文件），同目录 `manifest.json` 保存元数据。固定 ID 下载与校验脚本为 `examples/download_battery_calibration_data.py`。

补充参考（未用于当前拟合）：

- Powar & Patil (2025), Samsung 18650、1C/2C/3C 表面温度与热生成实验：https://jjmie.hu.edu.jo/vol19/vol19-3/03-JJMIE-242-25.pdf
- Panasonic NCR-18650B 说明：https://www.imrbatteries.com/content/panasonic_ncr18650b-2.pdf

## 2. 数据读取检查

只提取 `Step_Index=5` 的恒流放电段，列包括 `Test_Time(s)`、`Voltage(V)`、`Current(A)`、`Surface_Temp(degC)`。

| 倍率 | 样本数 | 放电时长 [s] | 初始表面温度 [°C] | 最终表面温度 [°C] | 实测温升 [K] |
|---|---:|---:|---:|---:|---:|
| 1C | 3539 | 3537.4 | 25.68 | 32.71 | 7.03 |
| 2C | 1669 | 1667.4 | 25.22 | 42.41 | 17.19 |
| 3C（留出） | 826 | 824.7 | 24.61 | 53.42 | 28.81 |

原始数据不做平滑或人为删改。所有误差均使用 **K** 报告。

## 3. 标定模型与可识别性

使用单电芯集总热模型：

$$C_{th}\frac{dT}{dt}=q_{1C}\,\mathrm{Crate}^2-hA(T-T_{amb}).$$

恒定倍率下使用解析解，不在优化器中反复做数值积分。圆柱电芯几何近似取半径9 mm、长度65 mm，表面积包含侧面和上下端面。

**可识别性限制**：纯倍率平方产热的指数曲线不能同时唯一识别 $q_{1C}$、$h$、$C_{th}$。因此当前固定

$$C_{th}=48\ \mathrm{J/K},$$

这是质量/比热的工程近似，不是本次直接测量值，待 A 与导师用具体电芯参数复核。拟合仅优化 $q_{1C}$ 和 $h$。每条曲线按样本数归一化，使两条标定曲线对目标函数等权。

主拆分固定为：**1C+2C 拟合，3C 独立验证**。其他拆分仅作参数敏感性检查，不用于挑选最优结果。

### 3.1 代理决策与尺度不变性（2026-12-03）

在 A/导师离线期间，暂定 `C_th=48 J/K` 作为**报告归一化**，不是其物理审核结论。模型满足：若

$$q_{1C}\mapsto \lambda q_{1C},\quad h\mapsto\lambda h,\quad C_{th}\mapsto\lambda C_{th},$$

则 $q_{1C}/C_{th}$、$hA/C_{th}$ 和整条温度预测完全不变。因此温度数据本身不能独立辨识绝对 $q_{1C}$ 与 $h$。

36/48/60 J/K 的实测计算验证了这一点：

| 固定 C_th [J/K] | 名义 q_1C [W] | 名义 h [W/(m²K)] | 3C RMSE [K] | 3C最大误差 [K] |
|---:|---:|---:|---:|---:|
| 36 | 0.2036 | 10.407 | 1.685 | 2.555 |
| 48 | 0.2714 | 13.876 | 1.685 | 2.555 |
| 60 | 0.3393 | 17.345 | 1.685 | 2.555 |

当前真正可识别的量为：

- $q_{1C}/C_{th}\approx5.654\times10^{-3}$ K/s；
- $hA/C_{th}\approx1.210\times10^{-3}$ s⁻¹；
- 等效时间常数约827 s；
- 模型1C稳态温升约4.67 K。

**决定**：保留48 J/K用于可复现报告，但所有绝对 q_1C/h 数字标为“名义值”。若论文需要真实物理参数，必须增加独立量热、可信换热关联式或其他实验信息。

## 4. 主结果

拟合参数：

- $q_{1C}=0.2714\ \mathrm{W}$；
- $h=13.8759\ \mathrm{W/(m^2K)}$；
- 固定 $C_{th}=48\ \mathrm{J/K}$。

| 工况 | 角色 | RMSE [K] | 最大绝对误差 [K] | 末温度误差 [K] |
|---|---|---:|---:|---:|
| 1C | 标定 | 0.592 | 3.087 | -3.087 |
| 2C | 标定 | 0.592 | 1.174 | -1.170 |
| 3C | **独立验证** | **1.685** | **2.555** | **-2.006** |

3C 末温度：实验 53.418°C，模型 51.412°C；实测温升 28.808 K，模型 26.802 K。

其他拆分敏感性：

- 1C+3C 拟合：$q_{1C}=0.3215$ W、$h=17.93$；留出2C的 RMSE 0.675 K；
- 2C+3C 拟合：$q_{1C}=0.3316$ W、$h=19.67$；留出1C的 RMSE 0.824 K。

$h$ 随拆分变化明显，说明固定热容和恒定倍率产热假设存在模型不确定性，不能只报告单一参数估计。

## 5. 结论与禁止外推

当前结果证明：**公开实验数据读取、集总参数标定、独立倍率验证和绝对误差报告已经打通。** 但模型存在系统性末端低估，且1C末段有加速升温膝点，纯指数模型无法重现。

禁止宣称：

- 已完成六电芯电池包 FOM 的实验验证；
- 已完成自行电芯实验；
- 当前模型可无条件用于真实安全设计；
- 拟合参数对电芯化学、SOC、温度均通用。

下一步优先研究 SOC/电压相关产热或分段模型，并继续做电池包网格/时间步收敛与标定参数传递审查。

## 6. 复现

```bash
python examples/download_battery_calibration_data.py
python examples/calibrate_battery_11b.py
python -m pytest tests/test_battery_calibration.py -q
```

输出：`outputs/battery_calibration_11b.json`、`outputs/battery_calibration_11b.png`。
