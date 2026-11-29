# A6 起步指南：AdaptiveSampler 自适应采样器（同学 A 专用）

> 整理：2026-11-29 ｜ 面向 2026-12 开始的 A6（任务 #10 自适应快照采样）
> 定位：**学习材料 / 开工地图**，不是实现。核心贪心逻辑请自己写、自己能逐行讲（代码主权计划 + AI 披露声明）。

---

## 1. 先说清楚代码现状（我逐个文件查过）

| 东西 | 状态 | 在哪 |
|------|------|------|
| `AdaptiveSampler` 的**协议签名**（长什么样） | ✅ 只有文档里的 7 行 | `docs/architecture_v0.1.md` §3.5 |
| `AdaptiveSampler` 的**实现**（能跑的代码） | ❌ **不存在**——`src/rom/` 里没有 `sampler.py`，全仓库搜不到任何 `suggest` 实现 | — |
| 误差估计器的接口（#14，给采样打分用） | ✅ **真的写了**，且已冻结 | `src/rom/estimators.py` |
| 快照库、POD 基、参数表 | ✅ 都写好了，采样器可直接调用 | `src/rom/snapshot.py`、`src/rom/pod.py` |
| 现有的"撒点"方法 | ✅ 只有 **LHS 拉丁超立方（一次性均匀撒点）**，不是自适应的 | `src/pipeline/runner.py` 的 `sample_params()`（第 95 行） |

**一句话**：#14 的插座是真焊好的，#10 的插座只有图纸。你要写的 `AdaptiveSampler` 是全新模块，但给打分用的"误差证书"工具现成。

---

## 2. 协议签名逐行拆（这 7 行你必须能背）

```python
class AdaptiveSampler(Protocol):          # ①
    def suggest(self,                      # ②
                snapshot_mgr: SnapshotManager,   # ③
                basis: PODBasis) -> list[ParamSet]:  # ④⑤
        """根据现有快照与基，建议下一批全阶采样参数点。"""  # ⑥
```

| 标记 | 大白话 |
|------|--------|
| ① `Protocol` | "协议"= 一份**接口约定**，只规定"你必须长这样"，不含实现。Python 里叫结构化类型——只要你的类有 `suggest` 这个方法、参数和返回对得上，就自动算合格，不需要继承它 |
| ② `self` | 对象自己，所有 Python 类方法的第一个参数，写就完了 |
| ③ `snapshot_mgr: SnapshotManager` | 输入一：**快照库**——已经跑过哪些参数点、对应的全阶解。`param_table()` / `param_vector()` 可以查 |
| ④ `basis: PODBasis` | 输入二：**当前 POD 基**（典型图案 + 重要性排序） |
| ④ `-> list[ParamSet]` | 输出：**一批建议参数点**的列表，如 `[{"k_cell": 2.1, "h": 1800}, ...]`。注意是"一批"，不是"一个" |
| ⑤ `ParamSet` | 就是参数字典的别名，如 `{"k_cell": 2.1, "h": 1800, "c_rate": 1.2}` |
| ⑥ docstring | 职责一句话：**根据已有信息，说下一步该在哪算全阶** |

**关键矛盾（这正是你 A2 review §7.4 提的那条）**：签名里**没有** `model`、`full_ops`、`ctx`——可要算 Δ(μ) 打分，估计器 `estimator(model, params, ctx)` 偏偏要这三样（见 runner.py 第 186 行）。所以第一个真正的设计决定是：

> **采样器怎么拿到估误差所需的东西？** 三条路任选，写进你的推导文档：
> (a) `suggest` 加可选参数 `estimator` + `domain`（我 review 里建议的，向后兼容）；
> (b) 采样器 `__init__` 时把 model/ops/ctx 存成自己的属性；
> (c) 传入一个回调 `score_fn(mu) -> delta`，把"怎么打分"注入进来（最解耦，推荐先想清楚）。

---

## 3. 贪心循环五步（对应对话里的流程图）

```
候选池 → 逐个快速算 Δ(μ) → 选 Δ 最大的 μ* → 跑全阶/入库/重建基 → 收敛？→ 否就回到第 2 步
```

- **只有第 4 步贵**（全阶仿真几小时/次）；第 2、3 步靠 #14 的误差证书，毫秒级，所以能扫几百个候选点
- 这是文献里的**标准贪心算法**（Rozza/Huynh/Patera；Binev 2011 证明最优性差距只是常数/多项式因子）——**引用，不要自己证新定理**
- 你的贡献是"把它接到我们的电池模型上 + 收敛曲线 vs 均匀/LHS 基线的数值验证图"

---

## 4. 你能直接拿来用的现成工具（别重造）

| 工具 | 路径 | 用途 |
|------|------|------|
| `SnapshotManager.param_table()` | `src/rom/snapshot.py:59` | 查已采过哪些参数点，避免重复采样 |
| `SnapshotManager.param_vector(keys)` | `src/rom/snapshot.py:63` | 把已采点排成矩阵，做参数空间距离分析 |
| `SnapshotManager.add_run(...)` | `src/rom/snapshot.py:35` | 新快照入库（带 `tag="greedy-iter-3"` 可追溯） |
| `PODDecomposer().fit(S)` | `src/rom/pod.py:58` | 从新快照库重建基 |
| `basis.rank_for_energy(0.999)` | `src/rom/pod.py:33` | 能量阈值定秩 |
| `qmc.LatinHypercube(d, seed).random(n)` | `scipy.stats` | 生成候选池（第 1 步用） |
| `ESTIMATOR_REGISTRY` + `BoundContext` | `src/rom/estimators.py:163`、`:35` | **给候选点打分的误差证书**（第 2 步用） |
| `example build_battery_snapshot_library.py` | `examples/` | 现成的"生成候选点 → 跑全阶 → 入库 → 诊断"范例，照着改 |

**注意**：`ESTIMATOR_REGISTRY` 现在只有 `placeholder`（`certified=False`，不是严格上界）。你的贪心采样在 #14 完成前可以先用 placeholder 跑通管线，但可以如实标注"non-certified greedy"，别宣称严格认证。

---

## 5. 第一步的骨架（填空式，核心逻辑自己写）

```python
# src/rom/sampler.py（你来新建）
from scipy.stats import qmc
import numpy as np

class GreedySampler:
    def __init__(self, ranges: dict, score_fn, n_candidates: int = 50,
                 tol: float = 0.05, max_budget: int = 20, seed: int = 42):
        # TODO 自己填：存参数范围、打分函数、候选数、容差、预算
        ...

    def suggest(self, snapshot_mgr, basis) -> list[dict]:
        # 第 1 步：生成候选池（LHS 在 ranges 内撒 n_candidates 个点）
        # 第 2 步：滤掉已采过的点（用 snapshot_mgr.param_table()）
        # 第 3 步：对每个候选点算 delta = score_fn(mu)  ← 核心打分
        # 第 4 步：返回 delta 最大的 1~k 个点
        # TODO 自己填
        ...
```

**先回答这三个问题再动笔**（这就是"第一步"）：
1. `score_fn` 从哪来？（第 2 节末尾的三条路）
2. 一轮建议几个点？（1 个 = 纯贪心，方便对比；k 个 = 批量，快但险）
3. 停止条件怎么写？（`max Δ < tol` 或 `len(runs) >= max_budget`）

---

## 6. 验收标准（A6 / A6b，来自 task_list_A.md）

- **A6**：`AdaptiveSampler` 协议实现 + 单元测试 + **与均匀/LHS 采样的收敛曲线对比图**；里程碑①（2027-03 末）端到端 ROM 误差 < 5%
- **A6b**（18650 数据标定）：查已发表温升曲线，拟合 q_1C 与等效 h，标定记录 + 文献综述进 `docs/literature/`

---

## 7. 代码主权提醒

这份指南给的是**地图**：现状、术语、工具清单、填空骨架。**贪心逻辑、停止准则、打分接入方式必须由你自己写并能逐行讲清**——周日互讲和 SIAM 评委都会问"你的采样器为什么这样设计"。看不懂的地方先来问，不要直接抄。
