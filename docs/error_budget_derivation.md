# ROM 误差分解与认证后验界推导（审查稿）

> 日期：2026-12-03 ｜ 对应任务：#14/#26、方向②/A10
> 状态：Kimi Code 辅助起草，**同学 A 必须逐行数学审核后签字**；未审核前不作为正式定理或论文最终稿。
> 实现：`src/rom/estimators.py`、`src/rom/budget.py`

## 1. 对象与范数必须先说清

记：

- $u^N$：FOM 在向后欧拉、步长 $\Delta t$ 下第 $N$ 步的离散解；
- $u_r^N=\bar u+Va^N$：相同 $\Delta t$ 下的 ROM 解；
- $e^N=u_r^N-u^N$：ROM 相对离散 FOM 的误差；
- $K=-A$，$R^N=(u_r^N-u_r^{N-1})/\Delta t-Au_r^N-b$：完整离散残差。

所有推导在 `free_dofs` 指定的约束自由空间进行。$X$ 取欧氏内积，或电池模型中正质量对角阵 $M$ 给出的内积。若使用质量内积，定义

$$\|x\|_M^2=x^TMx,\qquad H=M^{1/2}KM^{-1/2},$$

并令 $\beta_{LB}$ 满足 $x^TMKx\ge\beta_{LB}\|x\|_M^2$。无质量矩阵时令 $X=I$、$H=(K+K^T)/2$。

## 2. 抛物型向后欧拉递推界

FOM 与 ROM 相减得

$$\frac{e^n-e^{n-1}}{\Delta t}+Ke^n=R^n.$$

乘以 $Xe^n$，利用 $\langle e^{n-1},e^n\rangle_X\le\|e^{n-1}\|_X\|e^n\|_X$、coercivity 和 Cauchy–Schwarz，得

$$(1+\Delta t\,\beta_{LB})B_n\le B_{n-1}+\Delta t\|R^n\|_X,$$

其中 $B_n=\|e^n\|_X$，且

$$B_0=\|V a^0+\bar u-u^0\|_X$$

显式包含初始投影误差。因此递推

$$B_n\le\frac{B_{n-1}+\Delta t\|R^n\|_X}{1+\Delta t\,\beta_{LB}}$$

给出每步认证界。质量内积下还需转换为欧氏误差：

$$\|e^N\|_2\le\frac{B_N}{\sqrt{m_{\min}}}.$$

无质量矩阵时转换因子为1。代码中的相对界使用同一 ROM 参考范数：

$$\Delta_{RB}=\frac{\|e^N\|_2\ \text{的上述上界}}{\max(\|u_r^N-\bar u\|_2,10^{-14})}.$$

**结论**：$\Delta_{RB}$ 是相对同一离散 FOM、同一时间步的后验界；不是连续 PDE 或时间离散误差界。

## 3. 椭圆型对偶残差界

稳态误差满足 $Ke+R=0$。令 $H$ 为相应度量下 SPD 的刚度表示，则

$$e^THe=-e^TR\le\|e\|_H\|R\|_{H^{-1}}.$$

所以

$$\|e\|_H\le\|R\|_{H^{-1}},\qquad
\|e\|_2\le\frac{\|R\|_{H^{-1}}}{\sqrt{\lambda_{\min}(H)}}.$$

质量内积情形先在 $M^{1/2}$ 坐标中使用该式，再按 $1/\sqrt{m_{\min}}$ 转回欧氏范数。

固定参考版本取参数盒下界算子 $H_0$，满足 $H(\mu)\succeq H_0$。于是

$$e^TH_0e\le e^TH(\mu)e=-e^TR\le\|e\|_{H_0}\|R\|_{H_0^{-1}},$$

从而

$$\|e\|_2\le\frac{\|R\|_{H_0^{-1}}}{\sqrt{\lambda_{\min}(H_0)}}.$$

这允许离线分解一次 $H_0$，盒内在线查询不再分解全阶矩阵。

## 4. 为什么不能加 `E_proj`

Eckart–Young 给出的是训练快照矩阵 $S_c$ 的最优秩-$r$ 重构误差：

$$\|S_c-S_{c,r}\|_F=\sqrt{\sum_{i>r}\sigma_i^2}.$$

它只描述**训练快照集**，不直接是未见参数点的 ROM-FOM 误差。更重要的是，后验残差界已经控制了由 ROM 子空间投影、参数近似和初始投影共同造成的 $e^N$。

因此

$$\boxed{\text{禁止把训练集 E_proj 再加到 }\Delta_{RB}\text{ 上。}}$$

`E_proj` 可以作训练质量诊断，但不能冒充独立、互不重叠的在线误差组分。

## 5. 为什么当前 `E_time` 不能相加

当前 Richardson 数值比较的是 ROM($\Delta t$) 与 ROM($\Delta t/2$)，不是 FOM($\Delta t$) 与半离散 FOM，也不是 FOM 的时间细化对照。

所以当前 `E_time`：

- 不是 FOM 时间离散误差；
- 不是严格上界；
- 不能加入 $\Delta_{RB}$ 后称为认证总量。

它仅保留为 ROM 时间收敛的启发式诊断。若要认证时间误差，需另行推导向后欧拉局部/全局误差常数或进行严格的时间残差分析。

## 6. 连续 PDE 总误差的正确分层

令 $u$ 为连续解，$u^h$ 为空间离散半离散解，$u^N$ 为再经时间离散的 FOM。则

$$\boxed{
\|u(t_N)-u_r^N\|
\le \underbrace{\|u-u^h\|}_{E_{space}}
+\underbrace{\|u^h-u^N\|}_{E_{time,FOM}}
+\underbrace{\|u^N-u_r^N\|}_{\le\Delta_{RB}}
}$$

当前只认证第三项。$E_{space}$ 与 $E_{time,FOM}$ 未完成认证，因此代码中的 `total_bound`：

- 有认证后验界时，等于 $\Delta_{RB}$；
- 没有认证后验界时，为 `None`；
- 不表示连续 PDE 总误差。

仿射恒等式验证只说明离散装配 $A(\mu)=\sum\theta_qA_q$ 在实现中一致，不证明连续建模误差为零。

## 7. Effectivity 与验收

真实相对误差必须使用相同 ROM 参考分母：

$$\eta=\frac{\Delta_{RB}}
{\|u_r^N-u^N\|_2/\max(\|u_r^N-\bar u\|_2,10^{-14})}\ge1.$$

验收至少包括：

1. 三算例随机点全部 $\eta\ge1$；
2. 残差与直接全阶公式逐点对照；
3. 盒外/非 PSD/未认证路径不会伪造认证结论；
4. 认证、回退和离线准备均计入成本报告；
5. 失败工况保留，不能用平均 effectivity 掩盖。

## 8. A 的审核清单

- [ ] 确认自由空间、质量坐标变换和 $\beta$ 的定义一致；
- [ ] 手推抛物递推与初始投影项；
- [ ] 手推椭圆 $H$ 与固定 $H_0$ 对偶界；
- [ ] 检查参数盒/SCM 中 $H(\mu)\succeq H_0$ 和 LP 下界方向；
- [ ] 检查相对误差分母与 effectivity；
- [ ] 明确当前不覆盖连续空间和时间离散误差；
- [ ] 审核通过后在本文记录姓名、日期和任何修改。
