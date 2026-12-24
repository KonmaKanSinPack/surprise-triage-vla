"""
实验统计与 RSI 协议评估指标工具（对应 docs/docs_human/rsi_protocol.md 第 8 节）。

包含：
1. 自助法（bootstrap）95% 置信区间；
2. 配对差值显著性检验与 Holm 逐步校正（控制多组主比较的整体假阳性率）；
3. 遗忘指标（FGT）、反向迁移（BWT）、适应速度（Adaptation Speed）与单位增益成本（CPG）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 20270114,
) -> Dict[str, float]:
    """计算样本均值、标准差与自助法 (1 - alpha) 置信区间。"""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1 or float(np.max(arr) - np.min(arr)) <= 1e-15:
        return {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "ci_low": round(mean, 4),
            "ci_high": round(mean, 4),
            "n": n,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n": n,
    }


def paired_sign_flip_pvalue(a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = 2027) -> float:
    """
    配对精确符号翻转置换检验（双侧 p 值）：
    - 当样本数 n <= 20 时枚举全部 2^n 种符号翻转（向量化分块执行，无需正态分布假设）；
    - 当 n > 20 时采用随机符号置换近似。
    """
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if len(xa) != len(xb) or len(xa) == 0:
        return 1.0
    diff = xa - xb
    obs = abs(float(np.mean(diff)))
    if obs <= 1e-15:
        return 1.0
    n = len(diff)
    if n <= 20:
        total = 1 << n
        threshold = (obs - 1e-12) * n
        chunk_bits = min(n, 16)
        chunk_size = 1 << chunk_bits
        bits = np.arange(chunk_size, dtype=np.uint32)[:, None]
        low_signs = np.where(((bits >> np.arange(chunk_bits, dtype=np.uint32)) & 1) == 0, 1.0, -1.0)
        low_sums = low_signs @ diff[:chunk_bits]
        if n <= chunk_bits:
            ge = int(np.sum(np.abs(low_sums) >= threshold))
            return float(ge / total)
        hi_bits = n - chunk_bits
        hi_total = 1 << hi_bits
        hi_idx = np.arange(hi_total, dtype=np.uint32)[:, None]
        hi_signs = np.where(((hi_idx >> np.arange(hi_bits, dtype=np.uint32)) & 1) == 0, 1.0, -1.0)
        hi_sums = hi_signs @ diff[chunk_bits:]
        ge = 0
        for hs in hi_sums:
            ge += int(np.sum(np.abs(low_sums + hs) >= threshold))
        return float(ge / total)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = np.abs(np.mean(signs * diff[None, :], axis=1))
    return float((1 + np.sum(perm_means >= obs - 1e-12)) / (n_perm + 1))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm 逐步多重比较校正，返回与输入顺序一致的校正后 p 值。"""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def compute_forgetting_and_bwt(task_perf_curve: Sequence[float]) -> Tuple[float, float]:
    """
    给定同一任务在首次学完及后续重返时的表现序列 [J_{1,1}, J_{1,2}, ...]，
    按协议第 8.2 节计算历史峰值遗忘（FGT）与反向迁移（BWT）。
    """
    if len(task_perf_curve) < 2:
        return 0.0, 0.0
    initial = float(task_perf_curve[0])
    peak_before_last = max(float(x) for x in task_perf_curve[:-1])
    final = float(task_perf_curve[-1])
    fgt = max(0.0, peak_before_last - final)
    bwt = final - initial
    return round(fgt, 4), round(bwt, 4)


def compute_adaptation_speed(episode_successes: Sequence[bool], consecutive_target: int = 2) -> Optional[int]:
    """
    计算漂移或新阶段开始后，首次连续达成 consecutive_target 局成功所需的局数（1-based）；
    若到该阶段结束仍未达成，返回 None（由汇总层统计未适应比例与截断上界）。
    """
    streak = 0
    for idx, ok in enumerate(episode_successes, start=1):
        if ok:
            streak += 1
            if streak >= consecutive_target:
                return idx
        else:
            streak = 0
    return None


def compute_cost_per_gain(cost: float, perf: float, baseline_perf: float, eps: float = 1e-6) -> Dict[str, Any]:
    """按协议第 8.4.1 节计算单位性能增益成本；当增益 <= 0 时明确标注无提升或下降。"""
    gain = float(perf - baseline_perf)
    if gain <= 1e-9:
        return {
            "gain": round(gain, 4),
            "cpg": None,
            "verdict": "no_gain" if abs(gain) <= 1e-9 else "degraded",
        }
    return {
        "gain": round(gain, 4),
        "cpg": round(float(cost) / (gain + eps), 4),
        "verdict": "positive_gain",
    }


def interpolate_at_budget(
    points: Sequence[Tuple[float, float]], target_rate: float
) -> Tuple[float, str]:
    """
    给定按成本-表现扫出的一组点 [(call_rate, metric), ...]，在 target_rate 处做分段线性插值：
    - 若同一 call_rate 有多个点，先对该处的 metric 取平均；
    - 若 target_rate 落在最小/最大调用率区间外，取最近端点值并标注 'clamped_low' / 'clamped_high'。
    """
    if not points:
        return 0.0, "empty"
    grouped: Dict[float, List[float]] = {}
    for r, m in points:
        grouped.setdefault(round(float(r), 6), []).append(float(m))
    xs = sorted(grouped.keys())
    ys = [float(np.mean(grouped[x])) for x in xs]
    if len(xs) == 1:
        return ys[0], "single_point"
    if target_rate <= xs[0]:
        return ys[0], ("exact" if abs(target_rate - xs[0]) <= 1e-6 else "clamped_low")
    if target_rate >= xs[-1]:
        return ys[-1], ("exact" if abs(target_rate - xs[-1]) <= 1e-6 else "clamped_high")
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x0 <= target_rate <= x1:
            if abs(x1 - x0) <= 1e-12:
                return ys[i], "exact"
            w = (target_rate - x0) / (x1 - x0)
            return ys[i] + w * (ys[i + 1] - ys[i]), "interpolated"
    return ys[-1], "clamped_high"

