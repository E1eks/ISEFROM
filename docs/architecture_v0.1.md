# 通用 POD-Galerkin ROM 框架 · 架构设计文档

> 任务 #8 ｜ 负责人：同学 B ｜ 版本 v0.1（2026-09-11）
> 依据：任务 #3/#4 最小 Demo 的实践经验 + 电池热管理技术方案
> 评审：需同学 A 确认数学接口（投影算子、残差定义）

---

## 1. 设计目标

| 目标 | 验收标准 |
|------|----------|
| **G1 解耦**：快照/POD/求解器三层独立 | 更换 PDE 算例不改核心框架代码 |
| **G2 可插拔**：误差监控、自适应采样作为可选模块 | 不挂监控模块时流水线照常运行 |
| **G3 端到端**：配置文件 → 结果输出一条流水线 | 任务 #22 的 v1.0 能直接复用本架构 |
| **G4 可开源**：接口清晰、有单元测试、有三套示例 | 任务 #23 的 GitHub 仓库标准 |

**非目标（明确边界）**：不做强非线性/激波/双曲系统；不发明新数学（数学创新在 A 的采样与误差估计算法，框架只提供挂载点）。

---

## 2. 分层架构

```mermaid
flowchart TD
    CFG[配置文件 YAML/JSON] --> ORCH[流水线编排器 Pipeline]
    subgraph OFFLINE[离线阶段]
        FOM[全阶求解器接口 FOMSolver] --> SNAP[快照管理器 SnapshotManager]
        ADAPT[自适应采样 AdaptiveSampler<br/>同学A · 任务#10] -.-> FOM
        SNAP --> POD[POD 分解器 PODDecomposer]
        POD --> RED[降阶模型装配 ReducedModelBuilder]
    end
    subgraph ONLINE[在线阶段]
        RED --> ROM[降阶求解器 ROMSolver]
        MON[误差监控 ErrorMonitor<br/>同学A · 任务#14] -.-> ROM
        MON -->|超阈值| DEG[自动降级/告警<br/>任务#15]
    end
    ORCH --> OFFLINE --> ONLINE --> OUT[结果输出 + 权衡曲线<br/>任务#26]
```

### 三层解耦的核心规则

1. **层间只传数据，不传实现**：快照矩阵 `S (n_x, n_t)`、基矩阵 `V (n_x, r)`、参数对象
2. **物理细节下沉到"算例插件"**：每个 PDE 算例实现 `FOMSolver` 协议即可接入，框架不认识"热传导"
3. **数学创新是插件，不是地基**：自适应采样和误差监控通过协议挂载，缺失时框架退化为传统固定快照 ROM（这也是任务 #24 对比实验所需的"对照组"模式）

---

## 3. 核心抽象与接口

### 3.1 `FOMSolver`（全阶求解器协议）

```python
class FOMSolver(Protocol):
    def solve(self, params: ParamSet) -> FOMResult:
        """给定参数，返回 (x, t, snapshots)。"""
    def operators(self, params: ParamSet) -> Operators:
        """返回连续/离散算子 (A, b)，供 Galerkin 投影用。"""
```

- 已有实现：[heat_1d.py](../src/fom/heat_1d.py)（任务 #3）
- 已有实现：`battery_2d.py`（#11）、`poisson_2d.py`（#12）；待实现：`ReactionDiffusionSolver`（#17）
- **决议**：`operators()` 暴露连续形式 `dT/dt = AT + b`；积分格式由 ROMSolver 决定（任务 #4 已验证该形式与隐式 FOM 一致）
- **约束与度量元数据**：`AffineOperators.free_dofs` 显式列出非 Dirichlet 自由节点；`mass` 给出 M⁻¹K 算子的质量内积权重，`psd_terms=True` 声明各仿射项在该度量下半正定，供参数盒下界使用。未提供证明元数据时快速版退回单点精确值
- **lifting 限制**：查询初始场的 Dirichlet 值必须与 `model.mean` 一致；改变边界值需要重建 lifting/快照库，不能用同一个均值模型静默外推

### 3.2 `SnapshotManager`（快照管理器）

职责：快照的采集、存储、标注、增量更新。

```python
class SnapshotManager:
    def add_run(self, params: ParamSet, result: FOMResult) -> None: ...
    def basis_input(self) -> np.ndarray: ...      # 拼接全部快照 (n_x, Σn_t)
    def param_table(self) -> pd.DataFrame: ...    # 每组参数 ↔ 快照索引
    def save(self, path) / load(path): ...        # HDF5 或 npz + JSON 元数据
```

关键设计：
- **参数标注是头等公民**：每条快照必须可回溯到参数点，否则自适应采样（A 的模块）无法工作
- **支持增量追加**：自适应采样跑出新快照后直接 `add_run`，基可以重算
- 存储格式：`.npz`（快照 + 参数表 JSON），快照量大后迁移 HDF5

### 3.3 `PODDecomposer`（POD 分解器）

```python
class PODDecomposer:
    def fit(self, S: np.ndarray, center: bool = True) -> PODBasis: ...
    def energy_spectrum(self) -> np.ndarray: ...
    def rank_for_energy(self, threshold: float) -> int: ...
```

- 已有原型：[pod_galerkin_1d.py](../src/rom/pod_galerkin_1d.py) 中的 `PODBasis`
- 归属说明：分解本身 B 实现；**rank 选取策略后续可接入 A 的自适应准则**
- 待定项：多参数快照的加权（长时间 vs 短时间 run 的快照数不均，是否按参数点等权）→ 与 A 讨论

### 3.4 `ReducedModelBuilder` + `ROMSolver`

```python
class ReducedModelBuilder:
    def build(self, basis: PODBasis, ops: Operators) -> ReducedModel:
        """A_r = VᵀAV, f_r = Vᵀ(AT̄+b)（线性情形）。"""

class ROMSolver(Protocol):
    def solve(self, model: ReducedModel, params: ParamSet,
              monitor: ErrorMonitor | None = None) -> ROMResult: ...
```

- 线性抛物/椭圆：投影即得小稠密矩阵，直接装配（任务 #4 已验证）
- 弱非线性（#16）：`ReducedModel` 需额外携带投影后的非线性项求值器；该 `nonlinear` 接口尚未实现，不能按已预留使用
- `monitor` 参数即任务 #14/#15 的挂载点：每步回调，返回告警标志

### 3.5 `ErrorMonitor` / `AdaptiveSampler`（A 的插件协议）

```python
class ErrorMonitor(Protocol):
    def check(self, a: np.ndarray, residual: np.ndarray) -> Alert: ...
    """残差阈值判定（A 出算法），B 负责在求解循环中埋点调用。"""

class AdaptiveSampler(Protocol):
    def suggest(self, snapshot_mgr: SnapshotManager,
                basis: PODBasis) -> list[ParamSet]:
        """根据现有快照与基，建议下一批全阶采样参数点。"""
```

> 📌 2026-10-20：认证误差界（#14）的挂载接口已冻结为
> `CertifiedBoundFn = fn(model, params, ctx) -> BoundResult`
> （`src/rom/estimators.py`），细则见 `docs/interface_certified_bound.md`。
> ErrorMonitor 逐步告警（#15）仍用上面的回调协议，两者互补：一个是
> 查询点级严格上界，一个是时间逐步的运行时告警。
>
> 2026-11-26：新增 `solve_certified_adaptive` 闭环。配置
> `"adaptive": {"tolerance": 0.01, "r_max": 8}` 后，只有认证界满足容限
> 才接受 ROM，否则逐步升维，最终回退 FOM。流水线的 `online_time_s`
> 包含所有 ROM 尝试、认证和回退成本；`speedup` 以此计算，
> `break_even_queries` 记录摊销离线成本所需查询数。
> 2026-12-03：`fast_scm` 增加离线残差 QR、参数盒/Y_box/贪心 SCM 和固定 H₀ 椭圆对偶因子，
> `certification_preparation_s` 计入 `offline.wall_time_s`；自适应新增的
> 更高阶模型若尚未准备，其 QR 成本仍计入对应在线尝试。
>
> `greedy_certified_sampling` 已实现 #10 离线闭环：每轮评估剩余候选的
> 认证 Δ，选择最大者运行 FOM 并重建 POD，直到容限、预算或候选耗尽。
> `offline.adaptive_sampling` 配置候选数、新 FOM 上限、容限和种子；
> 报告保存全部候选 Δ、选点、FOM/总耗时和停止原因。POD 均值、rank 和
> 相对参考范数随快照库变化，因此不假设 Δ 随快照数单调下降。
> 2026-12-03 统一完成：`greedy_certified_sampling` 默认通过 A 的
> `GreedySampler.suggest()` 选点；执行器只负责认证适配、FOM、POD 重建和
> 历史/成本。支持注入任意符合 AdaptiveSampler 协议的自定义策略，生产路径
> 仍强制 certified=True，不再有第二套独立候选池/去重/排序逻辑。
> `src/rom/alarm.py` 进一步统计回退策略的 TP/FP/FN/TN、精确率、召回率、
> 误报率及 Wilson 区间；程序化预演不等于 A 人工封存题库的最终盲测。

---

## 4. 数据流与目录结构

```
isef-rom/
├── src/
│   ├── fom/            # 算例插件：heat_1d ✅ / battery_2d / poisson_2d / rd_2d
│   ├── rom/            # 核心框架：pod / builder / solver / monitor / sampler
│   ├── pipeline/       # 编排器 + 配置解析 + 输出模块
│   └── utils/          # 日志、参数集、IO
├── examples/           # 三套示例（任务 #23）
├── tests/              # 单元测试
├── logs/               # 失败案例数据库（failure_log_01.md ✅）
└── docs/               # 本文档、数学推导（A）
```

配置驱动示例（任务 #22 的雏形）：

```yaml
case: heat_1d
params: {k: 1.5, h: 1000, q_gen: 5.0e4}
offline: {energy_threshold: 0.999}
online:  {monitor: residual, dt: 1.0}
```

---

## 5. 里程碑挂钩

| 时间点 | 架构验证方式 |
|--------|--------------|
| 2027-03 末 | A 的采样器经 `AdaptiveSampler` 协议接入，在电池快照库上联调（ROM 误差 <5%） |
| 2027-07 末 | A 的误差监控经 `ErrorMonitor` 协议嵌入 500 组扫描（告警准确率 >80%） |
| 2027-10 末 | 配置驱动流水线 v1.0，三套示例跑通，冻结 |

## 6. 已识别的风险

1. **非线性项接口可能返工**（#16 是数值震荡重灾区）→ 第 5-8 月前只做线性装配，接口留 `nonlinear` 钩子不深入
2. **多参数快照拼接的基质量问题** → 与 A 讨论加权方案，必要时分参数簇建多基
3. **过早抽象**：目前已有 1D 热传导、2D 电池和 2D 泊松三算例；新增弱非线性前仍需复核接口，不根据单一算例推断通用性

---

## 7. 同学 A 的架构评审意见（A2）

> 评审准备于 2026-09（要点见 `docs/A2_架构文档评审摘要.md`），2026-11-29 正式入库。
> 评审对象：§3.1 算子暴露形式、§3.4 投影装配约定、§3.5 两个插件协议签名；
> 并已纳入 2026-10-20 冻结的认证界接口（`docs/interface_certified_bound.md`）。

### 7.1 总体结论

**同意**整体分层与"数学创新是插件、不是地基"的原则：三层解耦（快照/POD/求解器独立）与我的 #10/#14 工作方式一致；三个挂载点（`AdaptiveSampler.suggest`、`ErrorMonitor.check`、`CertifiedBoundFn`）职责边界基本清楚。以下 4 条为修改意见，按优先级排列。

### 7.2 §3.1 算子暴露形式 —— 有条件同意，需补方程类型标记

- **抛物型**：同意 `operators()` 暴露连续形式 `dT/dt = AT + b`、时间积分交给 `ROMSolver`，这样离线投影不绑时间步长，与任务 #4 的验证一致。
- **椭圆型（#12 泊松）**：稳态方程是 `Au = b`，**没有时间导数项**；当前协议无法区分"抛物/稳态"。建议在 `Operators`/`AffineOperators` 增加 `kind: "parabolic" | "steady" | "weakly_nonlinear"` 字段（默认 `parabolic`，兼容现有实现），由 `ReducedModelBuilder` 据此选择装配路径。
- **弱非线性（#17）**：同意先只在 `ReducedModel` 留 `nonlinear` 钩子；但非线性项的求值器（或其仿射结构 / θ(μ) 调用形式）也应能在 `operators()` 侧拿到，否则在线阶段做不到零成本装配。
- **lifting 约定**：`T = T̄ + Va` 与 `AffineOperators` 的 `A_q`/`b_q` 分解在 `reduced.py` 中一致，数学上无异议。

### 7.3 §3.4 投影约定 —— 同意，但补一条结构保持警告

- 确认 `A_{r,q} = Vᵀ A_q V`、`f_r = Vᵀ(A_q T̄) + Vᵀ b_q` 与 Galerkin 投影 + lifting 完全一致；我的 #12 推导以此为准。
- **结构保持**：若 `K_q` 在齐次 Dirichlet 约束空间上 SPD 且 `V` 列满秩，则 `Vᵀ K_q V` 仍 SPD，ROM 的 coercivity 自动继承（证明见 `docs/math_notes_A.md` §4.3）。
- ⚠️ **反例警告**：现有离散算子把 Dirichlet 边界行清零，`A` 整体**非对称**；此时**禁止**直接用 `eigvalsh(A)` 或 ‖A‖₂ 当稳定性下界——会出现接口文档记录的伪负特征值 −0.031（真 β ≈ 1.8e−4）。β_LB 必须在约束空间 / 对称部分上算，或走 SCM。请在 §3.4 加一句交叉引用指向 `docs/interface_certified_bound.md` 的"占位实现留给你的坑"。

### 7.4 §3.5 两个插件协议 —— 建议两处小改

1. `ErrorMonitor.check(a, residual) -> Alert`：作为 #15 时间逐步阈值告警够用；但 #14 的严格点级上界走已冻结的 `CertifiedBoundFn`，两条途径不能混用。建议 `Alert` 增加可选字段 `delta: float | None`，让 #14 算出的 Δ(μ) 随告警一起传给 #26 误差预算，避免重复计算。
2. `AdaptiveSampler.suggest(snapshot_mgr, basis) -> list[ParamSet]`：贪心选点需要"候选参数域 + 误差指示器"，当前签名只有快照和基，采样器不知道去哪里找下一个点。建议增加**可选**参数 `domain`（候选点集/采样域）与 `estimator: CertifiedBoundFn | None`（默认 None 时退化为残差指标），保持向后兼容。
3. §3.3 待定项（多参数快照加权）：建议**按参数点等权**（每个参数点只取末时刻场或一个时间平均场进基），避免长时间 run 因快照数多而主导 POD；长时间动力学信息由残差轨迹单独保留。2027-03 联调时用收敛曲线验证，效果不佳再改能量加权。

### 7.5 其他与下一步

- §4 目录树中 `logs/` 现应有 `failure_log_01.md` 与 `failure_log_02.md`（后者为"未认证证书撒谎"案例）。
- 验证环境见 `logs/verification_log_A5.md`（40/40 测试通过；demo 在线 4.4 ms、相对误差 1.161%）。
- 我的下一个动作：2026-12 起按 `AdaptiveSampler` 协议实现 #10（A6），接口按上述建议 2 **兼容实现**（原签名不变、可选参数后置）。
- 周日互讲议程建议增加：§7.2 的 `kind` 字段与 §7.4 的 `estimator` 可选参数是否纳入框架 v0.2。

**签名：同学 A（s1cdudhu）｜ 2026-11-29**
