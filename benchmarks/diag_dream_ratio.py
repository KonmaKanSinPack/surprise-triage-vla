"""
梦境/真机步数比（Dream-to-Real Ratio）专项机理实验（纯 CPU，独立于已冻结的 50 种子基准）。

职责：严格回答第 1 步 50 种子消融中暴露的核心机理问题——
  当每采集一局真实交互后，系统在隐空间世界模型里执行 D 次梦境策略微调
  （D in {10, 20, 60, 140}，对应从低比率到模拟 VLA 离线多轮梦境的高比率）时：
    1) 不停梦（Abl-No-Pause-Dream）与盲目做梦（Naive-Dream）在 P4a 物理突变初期是否出现更严重的毒害与掉分？
    2) 及时停梦并快速恢复（Ours-PromptPause，残差回落到安全区立即解禁，不再过度空等）
       相对不停梦（Abl-No-Pause-Dream）在早期回报、最终恢复率与 P5a 保持率上的精确边界在哪里？
调用方：命令行运行 `py -3 benchmarks/diag_dream_ratio.py --seeds 1..16 --workers 10`。
不负责：修改 benchmarks/bench_2d_cpu.py 的冻结配置或覆盖 50 种子正式结果。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_2d_cpu import BenchConfig, MethodAgent, build_predrift_checkpoint, run_phase
from envs.push2d_drift import PhysicsParams
from src.stats_utils import bootstrap_mean_ci, paired_sign_flip_pvalue


DREAM_LEVELS: Tuple[int, ...] = (10, 20, 60, 140)
COMPARE_METHODS: Tuple[str, ...] = (
    "Ours-Frozen",       # 与 50 种子冻结版完全一致的停梦恢复阈值（tau_dyn_recover=0.095, min_calib=16）
    "Ours-PromptPause",  # 较紧凑的短时停梦恢复（tau_dyn_recover=0.115, min_calib=15, recover_window=5）
    "Abl-No-Pause-Dream",
    "Naive-Dream",
)


def _run_one_seed_ratio_scan(seed: int) -> List[Dict[str, Any]]:
    """在同一份 P3 检查点上扫描全部梦境步数档位与 4 种停梦对照策略。"""
    base_cfg = BenchConfig()
    env_ckpt, ag_ckpt, pre = build_predrift_checkpoint("Ours", seed=seed, bcfg=base_cfg)
    rows: List[Dict[str, Any]] = []

    for d_steps in DREAM_LEVELS:
        # 仅改变每局梦境更新步数（模拟低比率到高比率的离线梦境刷题强度），其余物理与世界模型预算完全不变
        ratio_cfg = replace(base_cfg, dream_updates_per_ep=d_steps)
        for m_name in COMPARE_METHODS:
            env_a = copy.deepcopy(env_ckpt)
            ag_a = ag_ckpt.clone()
            ag_a.bcfg = ratio_cfg

            if m_name == "Ours-Frozen":
                ag_a.configure_method("Ours")
            elif m_name == "Ours-PromptPause":
                ag_a.configure_method("Ours")
                # 仅微调停梦恢复门槛，测试是否因过严恢复条件白白拖慢 P4a
                ag_a.triage.cfg = replace(
                    ag_a.triage.cfg,
                    tau_dyn_recover=0.115,
                    min_calib_steps=15,
                    recover_window=5,
                )
            else:
                ag_a.configure_method(m_name)

            ag_a.rng = np.random.default_rng(seed * 7919 + d_steps * 31 + 7)
            ag_a.freeze_reference_and_optional_ewc()

            env_a.apply_physics_drift(
                "task_A",
                PhysicsParams(mass=1.7, friction=0.35, gain=2.4, act_angle_deg=135.0, process_noise=0.008),
            )
            p4a = run_phase(env_a, ag_a, "task_A", ratio_cfg.ep_p4a, enable_triage=True)
            env_ev = copy.deepcopy(env_a)
            ag_ev = ag_a.clone()
            p4a_greedy = run_phase(env_ev, ag_ev, "task_A", 8, enable_triage=False, eval_only=True)
            p5a = run_phase(env_a, ag_a, "task_B", ratio_cfg.ep_p5a, enable_triage=False, eval_only=True)

            rows.append(
                {
                    "seed": seed,
                    "dream_updates_per_ep": d_steps,
                    "dream_to_real_ratio": round(d_steps / float(ratio_cfg.max_steps_per_ep), 2),
                    "method": m_name,
                    "pre_p4_eval_b": pre["pre_p4_eval_b"],
                    "p4a_early_return": p4a["early_return"],
                    "p4a_late_sr": p4a_greedy["overall_sr"],
                    "p4a_late_return": p4a_greedy["mean_return"],
                    "p4a_paused_steps": p4a["dream_paused_steps"],
                    "p5a_sr": p5a["overall_sr"],
                    "p5a_return": p5a["mean_return"],
                    "p5a_epi_triggers": p5a["epi_triggers"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="梦境/真机步数比（Dream-to-Real Ratio）停梦边界机理实验")
    parser.add_argument("--seeds", type=str, default="1..16", help="正式种子范围，默认 1..16")
    parser.add_argument("--workers", type=int, default=8, help="并行进程数")
    parser.add_argument("--out", type=str, default="", help="输出 JSON 路径")
    args = parser.parse_args()

    if ".." in args.seeds:
        lo_s, hi_s = args.seeds.split("..", 1)
        seeds = list(range(int(lo_s), int(hi_s) + 1))
    else:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    out_path = Path(args.out) if args.out else (REPO_ROOT / "results" / f"diag_dream_ratio_{seeds[0]}to{seeds[-1]}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []
    workers = max(1, min(int(args.workers), len(seeds)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one_seed_ratio_scan, sd) for sd in seeds]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())

    elapsed = time.perf_counter() - t0
    all_rows.sort(key=lambda r: (r["dream_updates_per_ep"], COMPARE_METHODS.index(r["method"]), r["seed"]))

    # 按梦境档位汇总均值与关键配对检验（Ours-PromptPause / Ours-Frozen vs Abl-No-Pause-Dream）
    summary: Dict[str, Any] = {}
    print(f"\n[完成] 梦境/真机步数比实验 ({len(seeds)} 种子 x {len(DREAM_LEVELS)} 档 x {len(COMPARE_METHODS)} 方法)，耗时 {elapsed:.1f}s")
    print(f"{'D_steps':>7} {'Ratio':>5} | {'Method':<18} | {'EarlyRet':>8} | {'P4a_SR':>6} {'P4a_Ret':>7} | {'Pause':>5} | {'P5a_SR':>6}")
    print("-" * 80)

    for d_steps in DREAM_LEVELS:
        d_key = f"D_{d_steps}"
        summary[d_key] = {"methods": {}, "paired_vs_no_pause": {}}
        by_m: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in COMPARE_METHODS}
        for r in all_rows:
            if r["dream_updates_per_ep"] == d_steps:
                by_m[r["method"]][r["seed"]] = r

        for m in COMPARE_METHODS:
            rs = [by_m[m][sd] for sd in seeds]
            m_stats = {
                "p4a_early_return": bootstrap_mean_ci([x["p4a_early_return"] for x in rs]),
                "p4a_late_sr": bootstrap_mean_ci([x["p4a_late_sr"] for x in rs]),
                "p4a_late_return": bootstrap_mean_ci([x["p4a_late_return"] for x in rs]),
                "p4a_paused_steps": bootstrap_mean_ci([x["p4a_paused_steps"] for x in rs]),
                "p5a_sr": bootstrap_mean_ci([x["p5a_sr"] for x in rs]),
            }
            summary[d_key]["methods"][m] = m_stats
            print(
                f"{d_steps:>7d} {d_steps/15.0:>5.1f} | {m:<18} | {m_stats['p4a_early_return']['mean']:>8.2f} | "
                f"{m_stats['p4a_late_sr']['mean']:>6.2f} {m_stats['p4a_late_return']['mean']:>7.2f} | "
                f"{m_stats['p4a_paused_steps']['mean']:>5.1f} | {m_stats['p5a_sr']['mean']:>6.2f}"
            )
        print("-" * 80)

        for cand in ("Ours-Frozen", "Ours-PromptPause"):
            for metric in ("p4a_early_return", "p4a_late_sr", "p4a_late_return"):
                va = [by_m[cand][sd][metric] for sd in seeds]
                vb = [by_m["Abl-No-Pause-Dream"][sd][metric] for sd in seeds]
                p = paired_sign_flip_pvalue(va, vb)
                summary[d_key]["paired_vs_no_pause"][f"{cand}__{metric}"] = {
                    "mean_cand": round(float(np.mean(va)), 4),
                    "mean_no_pause": round(float(np.mean(vb)), 4),
                    "diff": round(float(np.mean(va) - np.mean(vb)), 4),
                    "p_value": round(float(p), 6),
                }

    print("\n=== 关键配对检验：Ours-PromptPause vs Abl-No-Pause-Dream ===")
    for d_steps in DREAM_LEVELS:
        d_key = f"D_{d_steps}"
        p_early = summary[d_key]["paired_vs_no_pause"]["Ours-PromptPause__p4a_early_return"]
        p_sr = summary[d_key]["paired_vs_no_pause"]["Ours-PromptPause__p4a_late_sr"]
        print(
            f"  D={d_steps:>3d} ({d_steps/15.0:4.1f}x) | EarlyRet diff={p_early['diff']:+6.2f} (p={p_early['p_value']:.4f}) | "
            f"P4a_SR: {p_sr['mean_cand']:.3f} vs {p_sr['mean_no_pause']:.3f} (diff={p_sr['diff']:+.3f}, p={p_sr['p_value']:.4f})"
        )

    payload = {
        "seeds": seeds,
        "dream_levels": list(DREAM_LEVELS),
        "methods": list(COMPARE_METHODS),
        "elapsed_sec": round(elapsed, 2),
        "summary": summary,
        "records": all_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存至 {out_path}")


if __name__ == "__main__":
    main()
