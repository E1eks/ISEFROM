# 认证误差界插件接口（已冻结 2026-10-20）

> 给同学 A：这是你的任务 #14（认证后验误差估计）插入框架的**唯一入口**。
> 代码：`src/rom/estimators.py` ｜ 测试：`tests/test_estimators.py`
> 数学背景：`docs/memo_A_certified_error_bound.md` §1-2（先读这个）

## 插件签名与接入方式

核心 `scm_bound` 已实现；若开发新的认证估计器，保持同一冻结签名：

1. **实现函数**：

```python
from src.rom.estimators import (BoundContext, BoundResult,
                                full_residual_trajectory, steady_residual)
from src.rom.reduced import ReducedModel

def scm_bound(model: ReducedModel, params: dict, ctx: BoundContext) -> BoundResult:
    # 残差轨迹不要自己算，用现成工具：
    #   抛物严格版: norms, rom = full_residual_trajectory(model, params, ctx.T0, ctx.dt, ctx.t_end, ctx.full_ops, ctx.full_ops.free_dofs)
    #   椭圆: res_norm, u_rom = steady_residual(model, params, ctx.full_ops, ctx.full_ops.free_dofs)
    # β_LB 用 SCM 或解析下界（占位 spectral_beta_lb 的坑见下文）
    ...
    return BoundResult(delta=delta, beta_lb=beta, residual_norm=res_norm,
                       certified=True, method="scm", per_step=delta_traj)
```

2. **注册一行**：`ESTIMATOR_REGISTRY["scm"] = scm_bound`

之后全自动生效：流水线配置 `"error_monitor": {"estimator": "scm"}`、
误差预算证书（#26 `budget_certificate(certified_bound_fn=scm_bound)`）、
贪心采样（你的 #10 直接调同一函数）。

## 契约细则（违反任一条 = bug）

| 项 | 约定 |
|----|------|
| `delta` | **相对**误差界 Δ(μ)，参考范数 = 在线末时刻场的涨落范数 ‖u_r(·,t_end) − mean‖₂（pipeline 的 `rel_error`、budget 的 `true_error` 使用同一分母，保证 η 可比） |
| `certified` | 严格上界才 `True`。`total_bound` 只等于该离散 FOM 认证界；无认证时为 `None`。`E_proj/E_time` 仅诊断，不重复相加 |
| η 自检 | η = Δ/真实误差 **必须恒 ≥ 1**；pipeline 在全阶验证时自动算 effectivity，certified=True 且 η<1 会在报告里打 warning |
| 抛物 ctx | `ctx.T0/dt/t_end` 必有值；椭圆 `kind="steady"` 时三者是 None；`t_end` 必须是 `dt` 的正整数倍 |
| lifting | T0 的 Dirichlet 边界必须与 `model.mean` 一致；改变边界条件需重新构建 lifting/快照库，求解器会拒绝不兼容查询 |
| `beta_lb` | 你用的稳定性常数下界原值填进来（调试可追溯） |

## 占位实现留给你的坑（`spectral_beta_lb` 踩过的，别重踩）

- **算子非对称**：Dirichlet 边界行被清零（边界值由 `mean` 携带），A 整体非对称。
  `eigvalsh` 直接吃 A 会读错三角——必须先取对称部分 (K+Kᵀ)/2。
- **伪负特征值**：清零行与自由节点的耦合使对称部分混进一个假负特征值
  （实测 -0.031，而真 β≈1.8e-4）。这是边界约束的数学人造物，不是物理不稳定。
  严格做法：coercivity 定义在**约束空间**（满足齐次 Dirichlet 的自由节点空间）上——
  你推导时从 weak form 出发自然会得到这个，memo §1 的 X 范数就是这件事。
- **离散 vs 连续**：当前实现的 `certified=True` 指相对离散 FOM（RB 文献的 truth approximation）严格成立，不覆盖空间离散误差。若要把结论扩展到连续 PDE，离散谱常数不能直接当作连续 coercivity 下界，需要另做连续层面的 SCM 与残差分析。
- 抛物型的严格 Δ 不是 max_t‖r‖/β——需要时间积分 + Gronwall 结构
  （Rozza/Huynh 2008 §2-3，PDF 在 `docs/literature/Huynh2018_reduced_basis_tutorial.pdf`）。

## 交付验收（#14 的 DoD）

1. `ESTIMATOR_REGISTRY` 里出现你的实现，`certified=True`
2. effectivity 报告：三算例 × 各自参数域内随机 20 点，η 直方图全部 ∈ [1, 10⁴]，中位数目标 < 50
3. 任何点 η<1 → 先查自己的实现，再怀疑框架（框架侧残差计算有单测覆盖）
4. 跑 `python -m pytest tests/ -q` 全绿 + 你的新测试

## 当前实现与验证（2026-11-26）

- `scm_bound` 已注册为 `"scm"`。`AffineOperators.free_dofs` 显式描述齐次 Dirichlet 后的自由空间，β 取该空间上 `(-A + (-A)ᵀ)/2` 的最小特征值并留数值余量。
- 椭圆型使用 `‖e‖₂ ≤ ‖r‖_(H⁻¹)/sqrt(λ_min(H))`，其中 H 是约束刚度矩阵的对称部分；抛物型用完整残差（不只是基空间外分量）逐步递推 `B_n ≤ (B_(n-1)+dt‖r_n‖)/(1+dtβ)`，并包含初始投影误差。
- 这里的 `"scm"` 是精确单点谱下界版本，尚未实现跨参数域的离线/在线 SCM 加速分解；认证范围是离散 FOM，不外推为连续 PDE 误差证书。
- 复现命令：`python examples/validate_certified_bound.py`（固定 seed=20261126，每算例 20 个随机点）。
- 结果：1D 热传导 η 中位数 28.99（范围 10.47–66.15）；2D 泊松 7.80（7.20–9.20）；2D 电池 19.28（9.39–41.57）。全部 η≥1，且中位数均 <50。
- 交付文件：`outputs/effectivity_report.json`、`outputs/effectivity_histogram.png`。

## 证书驱动自适应（2026-11-26）

在 `error_monitor.estimator` 之外增加：

```json
"adaptive": {"tolerance": 0.01, "r_max": 8}
```

控制器从初始 POD 维度逐步升维；只有 `certified=True` 且 `delta <= tolerance`
才接受 ROM，否则最终回退 FOM。`placeholder` 等未认证估计器永远不会放行。
报告中的 `rom_rel_error` 是最后一个 ROM 的误差；发生回退时，输出的
`rel_error=0`，两者不得混淆。`online_time_s` 包含 ROM、认证和回退，
不包含仅用于科研验证的额外 FOM 对照求解。

## 快速认证 `fast_scm`（2026-12-03）

配置：

```json
"error_monitor": {
  "estimator": "fast_scm",
  "param_bounds": {"k_cell": [1.0, 3.0], "h": [500.0, 3000.0]}
}
```

`param_bounds` 缺省使用算例注册参数域。实现包括以下组件：

1. **残差在线小型化**：离线组合 `V、A_qV、A_qmean、b_q` 等残差列，在欧氏或质量内积下做 QR；在线每步只算 `‖Rz‖₂`。这里使用 QR 而不是直接 `zᵀGz`，避免 Gram 矩阵条件数平方导致小残差相消误差。
2. **参数盒稳定性下界**：当 `psd_terms=True` 且各仿射系数非负时，构造系数逐项取下界的 `H_lower`。由 `H(μ)⪰H_lower` 得 `λ_min(H(μ))≥λ_min(H_lower)`，结果可跨盒内查询缓存。盒外或缺少 PSD 元数据时自动退回单点精确值。
3. **固定 H₀ 椭圆对偶界**：盒内稳态查询以 `H₀=H_lower` 为固定能量参考，离线求解一次 `H₀⁻¹B` 并形成小型对偶因子。由 `eᵀH₀e ≤ eᵀH(μ)e = -eᵀr` 得 `‖e‖ ≤ ‖r‖_(H₀⁻¹)/sqrt(λ_min(H₀))`，在线不再分解全阶矩阵。小对偶 Gram 可能秩亏，因此使用特征分解，仅裁剪舍入级负值。
4. **贪心多约束 SCM 抛物下界**：对归一化误差方向令 `y_q=xᵀH_qx≥0`，并以严格 Gershgorin 行和作为 `y_q≤ρ_q` 的 Y_box 上界。候选集取各活跃参数的下/中/上点网格；从中心开始，参考特征向量给出候选 β 上界，小 LP 给出下界，每轮加入 UB-LB 相对间隙最大的点，直至间隙≤2%或达到6个参考点。真实最小化方向满足全部约束，因此 LP 下界严格；在线再与盒下界取最大值。当前候选网格、2%容差和6点上限固定，尚未做成用户配置。

电池的 `M⁻¹K` 在欧氏对称部分下逐项不定，因此必须使用 `AffineOperators.mass` 指定质量内积；递推在该度量中进行，最终误差再转换回欧氏范数。`fast_scm` 仍是**离散 FOM 认证界**。

首次 QR、参数盒/贪心 SCM 参考特征对和椭圆固定 H₀ 对偶因子由 `prepare_fast_scm` 放入离线阶段，并计入 `offline.certification_preparation_s/wall_time_s`。自适应升到未准备的高阶模型时，其 QR 成本仍计入在线。`offline.scm` 记录参考点、候选数和最终候选间隙：热传导自动选4点并达到2%停止准则；电池达到6点上限，示例最终间隙约4.37%，不能声称已达到2%。

验证命令：`python examples/validate_certified_bound.py 20 fast_scm`。
60 点全部 `η≥1`：热传导中位数 28.99（10.47–66.16）、泊松 43.04（16.78–66.94）、电池 17.90（8.57–37.71），三类中位数均 `<50`。泊松紧致性仍低于精确版（中位数7.80），但固定 H₀ 已将快速版从原先中位数629显著收紧。

报告：`outputs/effectivity_report_fast_scm.json`、`outputs/effectivity_histogram_fast_scm.png`。电池自适应 Demo 本轮完整加速约 13–16×（计时随机器变化），精确版约 4–5×；二者使用同一末时刻误差口径。泊松示例认证耗时由约6.56ms降至0.716ms，离线准备约8.85ms，effectivity由7.35变为23.85；详见 `outputs/benchmark_poisson_scm.json` 和 `outputs/benchmark_poisson_fast_scm.json`。


## 认证贪心快照采样（任务 #10，2026-12-03）

流水线离线配置：

```json
"offline": {
  "adaptive_sampling": {
    "n_candidates": 12,
    "max_new_snapshots": 4,
    "tolerance": 0.02,
    "seed": 17
  }
},
"error_monitor": {"estimator": "fast_scm"}
```

`max_new_snapshots` 以“一个参数点的整条 FOM 时间轨迹”为一次新 run。默认通过 A 的 `GreedySampler.suggest()` 完成候选池过滤、归一化去重、打分排序和选点；执行器负责认证检查、FOM、入库与 POD 重建。可用 `sampler=` 注入其他符合 `AdaptiveSampler` 协议的策略。只有 `certified=True` 才能驱动生产采样。停止原因分为 `tolerance_met`、`snapshot_budget`、`candidate_exhausted`。

报告 `offline.adaptive_sampling` 包含逐轮候选 Δ、实际新增参数、收敛状态、停止原因、新增 FOM 时间和阶段总时间。相对 Δ 的 POD 均值和参考范数会随库变化，因此**界不保证单调下降**。

复现同预算示例：`python examples/adaptive_sampling_demo.py`。两种方法均使用5次 FOM，6个留出点上贪心中位/最大误差为2.83%/4.07%，LHS为2.97%/4.81%。这是单种子流程检查。

多种子验证：`python examples/validate_adaptive_sampling.py`。8个配对种子、每种48个查询、每种子5次FOM。贪心/LHS/均匀的总体中位误差分别为0.605%/1.843%/1.820%；贪心减LHS的种子中位差均值为-0.00788，95% bootstrap CI [-0.01589,-0.00085]，对均匀为-0.00800、CI [-0.01532,-0.00136]。这初步支持热传导算例上的 H1 中位数改善，但置信区间基于仅8个种子，且贪心最大误差10.66%高于LHS 9.90%和均匀9.19%，**不成立最坏工况优势**。电池验证已完成：`python examples/validate_battery_sampling.py`。全尺寸模型6个配对种子、每种24个查询，贪心/LHS/均匀中位误差3.18%/3.51%/9.28%，平均误差6.52%/10.81%/13.55%，对两基线的配对CI均排除0（仅探索性）。最坏贪心点44.6%，同点LHS 75.1%，认证仍有效且需要告警回退。误差与q_gen的负相关受相对分母影响，需补充绝对K误差后再作物理解释。报告：`outputs/battery_sampling_validation.json`。贪心平均离线总耗时3.22s、LHS 2.70s，FOM时间均约1.96s；认证/采样开销已单独量化。


## 回退告警统计与盲测预演（#15/#18，2026-12-03）

`src/rom/alarm.py` 将 `used_fom_fallback` 与回退前 ROM 的 `rom_rel_error` 组成 TP/FP/FN/TN，报告精确率、召回率、误报率、回退率、准确率及 Wilson 95%区间。回退后的 FOM 零误差不参与 ROM 告警判断；接受 ROM 后仍真实超限即 FN/认证失败。

复现：`python examples/validate_alarm_policy.py`，报告 `outputs/alarm_policy_validation.json` 和 PNG。24个电池留出工况上：

- 固定 r=3、容限0.02：TP/FP/FN/TN=15/9/0/0，精确率62.5%、召回率100%；
- 固定 r=3、容限0.05：3/21/0/0，精确率12.5%、召回率100%；
- 升到 r=6：留出点真实误差均被控制在阈值内，没有TP；容限0.05时回退率79%，平均完整加速约1.48×。

结论：当前策略**零漏报但误报较高**，尚未达到“告警准确率>90%”；升维更像误差纠正机制，而不是单纯告警分类器。容限扫描只作描述，未从中挑选“最佳容限”。

该实验是程序化工况预演，`human_blind_completed=False`。最终必须由 A 人工出题并封存，B 在不知 FOM 答案时运行，随后解封统计；不能将本次自动实验冒充人工盲测。
