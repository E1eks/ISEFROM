"""
A6 收敛曲线对比：误差驱动贪心采样 vs 均匀网格 vs LHS
=====================================================
任务 #10 验收证据：同样的全阶快照预算下，贪心（由误差界驱动）应比
不看误差的基线（均匀/LHS）更快降低 ROM 在盲测点上的误差。

算例：heat_1d（一维热传导，快，秒级跑完），参数域 k × h_right × q_gen。
盲测点：固定 6 个（与训练候选独立），每种策略在相同盲测点上评估。
打分器：placeholder_bound（#14 接口冻结的占位实现，certified=False）——
    因此本图证明的是 "non-certified greedy 的收敛优势"，
    #14 的 SCM 严格界完成后替换 score_fn 即为 certified greedy 版。

运行:
    python examples/compare_sampling_strategies.py
输出:
    outputs/sampling_convergence.png   （收敛曲线图）
    outputs/sampling_convergence.json  （数据，供报告引用）
"""

import json
import sys
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fom.heat_1d import Heat1DParams, solve_fom
from src.fom.heat_1d_affine import affine_operators, params_from_heat1d
from src.rom.estimators import BoundContext, placeholder_bound
from src.rom.pod import PODDecomposer
from src.rom.reduced import ReducedModelBuilder, ROMSolver
from src.rom.sampler import GreedySampler
from src.rom.snapshot import SnapshotManager

RANGES = {"k": (1.0, 3.0), "h_right": (500.0, 3000.0), "q_gen": (3e4, 2.7e5)}
KEYS = list(RANGES)
N_CANDIDATES = 12        # 每轮贪心打分的候选点数
BUDGET = 8               # 最大快照数（全阶预算）
TEST_N = 6               # 盲测点数
SEED = 42


def _key(mu):
    return tuple(round(float(mu[k]), 9) for k in KEYS)


def _fom(mu, base):
    """跑全阶一次（带缓存，避免重复计算）。"""
    p = Heat1DParams(**{**base, **mu})
    r = solve_fom(p)
    return p, r.t, r.snapshots


def _lhs(n, seed):
    u = qmc.LatinHypercube(d=len(KEYS), seed=seed).random(n)
    lo = np.array([RANGES[k][0] for k in KEYS])
    hi = np.array([RANGES[k][1] for k in KEYS])
    pts = lo + u * (hi - lo)
    return [dict(zip(KEYS, pt)) for pt in pts]


def _uniform_grid(n):
    """均匀网格基线：在 [0.1,0.9]^3 的规则网格上取前 n 个点（固定顺序）。"""
    grid = np.linspace(0.1, 0.9, 3)
    lo = np.array([RANGES[k][0] for k in KEYS])
    hi = np.array([RANGES[k][1] for k in KEYS])
    pts = [dict(zip(KEYS, lo + np.array(u) * (hi - lo)))
           for u in product(grid, repeat=3)]
    return pts[:n]


def _build_basis(points, base, cache):
    """用给定参数点集跑全阶、入库、建 POD 基。"""
    mgr = SnapshotManager()
    for mu in points:
        k = _key(mu)
        if k not in cache:
            cache[k] = _fom(mu, base)
        _, t, S = cache[k]
        mgr.add_run(mu, t, S, tag="train")
    basis = PODDecomposer().fit(mgr.basis_input())
    r = basis.rank_for_energy(0.999)
    return basis, r


def _rom_error(basis, r, ops, mu_test, base, cache):
    """在单个盲测点上：ROM 解 vs 全阶真解的相对误差（与 pipeline rel_error 同定义）。"""
    k = _key(mu_test)
    if k not in cache:
        cache[k] = _fom(mu_test, base)
    p, _, S_fom = cache[k]
    model = ReducedModelBuilder().build(basis, ops, r)
    T0 = np.where(np.arange(p.n_x) == 0, p.t_left, p.t_init).astype(float)
    rom = ROMSolver(dt=p.dt, t_end=p.t_end).solve(model, mu_test, T0, full_ops=ops)
    den = np.linalg.norm(S_fom - basis.mean[:, None])
    return float(np.linalg.norm(rom.snapshots - S_fom) / max(den, 1e-14))


def _evaluate(points_by_n, base, cache, ops, test_points):
    """对每个预算 n，建基并在盲测点上评估最大/平均相对误差。"""
    out = []
    for n, pts in points_by_n.items():
        basis, r = _build_basis(pts, base, cache)
        errs = [_rom_error(basis, r, ops, mu, base, cache) for mu in test_points]
        out.append({"n": n, "r": r, "max_err": max(errs), "mean_err": float(np.mean(errs))})
    return out


def greedy_sequence(base, ops, cache, test_points):
    """贪心策略：前 2 点用 LHS 种子，之后每轮用 placeholder Δ 打分选 1 点。"""
    points = _lhs(2, SEED)
    seq = {}
    for n in range(2, BUDGET + 1):
        if n > 2:
            basis, r = _build_basis(points, base, cache)
            model = ReducedModelBuilder().build(basis, ops, r)
            p0 = Heat1DParams(**base)
            T0 = np.where(np.arange(p0.n_x) == 0, p0.t_left, p0.t_init).astype(float)

            def score_fn(mu, model=model, T0=T0):
                ctx = BoundContext(full_ops=ops, kind="time",
                                   T0=T0, dt=p0.dt, t_end=p0.t_end)
                return placeholder_bound(model, mu, ctx).delta

            s = GreedySampler(RANGES, score_fn=score_fn,
                              n_candidates=N_CANDIDATES, batch_size=1,
                              budget=BUDGET, seed=SEED)
            mgr = SnapshotManager()
            for mu in points:
                k = _key(mu)
                if k not in cache:
                    cache[k] = _fom(mu, base)
                _, t, S = cache[k]
                mgr.add_run(mu, t, S)
            picked = s.suggest(mgr, basis)
            if not picked:
                break
            points = points + picked
        seq[n] = list(points)
    return seq


def uniform_sequence():
    all_pts = _uniform_grid(BUDGET + 1)  # 3^3=27 个网格点够用
    return {n: all_pts[:n] for n in range(2, BUDGET + 1)}


def lhs_sequence():
    all_pts = _lhs(BUDGET, SEED)
    return {n: all_pts[:n] for n in range(2, BUDGET + 1)}


def main():
    base = {"n_x": 101, "dt": 1.0, "t_end": 600.0}  # 固定网格/时间，只扫物理参数
    ops = affine_operators()
    cache = {}
    test_points = _lhs(TEST_N, SEED + 100)

    seqs = {
        "Greedy (Δ-driven)": greedy_sequence(base, ops, cache, test_points),
        "LHS": lhs_sequence(),
        "Uniform grid": uniform_sequence(),
    }
    results = {name: _evaluate(seq, base, cache, ops, test_points)
               for name, seq in seqs.items()}

    # 保存数据
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "sampling_convergence.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 画图
    fig, ax = plt.subplots(figsize=(8, 5.2))
    styles = {"Greedy (Δ-driven)": ("o-", "#c0392b"),
              "LHS": ("s--", "#2980b9"), "Uniform grid": ("^:", "#7f8c8d")}
    for name, rows in results.items():
        ns = [row["n"] for row in rows]
        errs = [row["max_err"] for row in rows]
        style, color = styles[name]
        ax.plot(ns, errs, style, color=color, lw=2, ms=7, label=name)
    ax.set_xlabel("Offline snapshots (full-order budget)", fontsize=12)
    ax.set_ylabel("Max relative error on held-out parameters", fontsize=12)
    ax.set_title("A6: error-driven greedy vs uniform / LHS sampling", fontsize=13)
    ax.set_xticks(range(2, BUDGET + 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "sampling_convergence.png", dpi=160)
    plt.close(fig)

    # 归档到 docs/figures/（.gitignore 忽略 outputs/ 与 *.png，
    # 但仓库约定"论文用图另行归档"——只有归档版进 Git，B 与评委可见）
    archive = ROOT / "docs" / "figures"
    archive.mkdir(exist_ok=True)
    for name in ("sampling_convergence.png", "sampling_convergence.json"):
        src = out_dir / name
        dst = archive / name.replace("sampling_convergence", "A6_sampling_convergence")
        dst.write_bytes(src.read_bytes())

    # 控制台报告
    print("=== A6 收敛对比（盲测最大相对误差）===")
    for name, rows in results.items():
        s = "  ".join(f"n={r['n']}:{r['max_err']:.4f}" for r in rows)
        print(f"{name:20s} {s}")
    greedy = results["Greedy (Δ-driven)"][-1]["max_err"]
    lhs = results["LHS"][-1]["max_err"]
    uni = results["Uniform grid"][-1]["max_err"]
    print(f"\n最终预算 n={BUDGET}：贪心 {greedy:.4%} | LHS {lhs:.4%} | 均匀 {uni:.4%}")
    print(f"输出：{out_dir / 'sampling_convergence.png'}")


if __name__ == "__main__":
    main()
