"""
隐空间意外分诊核心与 2D 物理双漂移环境的理论核验与单元测试。

职责：在跑大规模基准之前，验证定理 1 双上界 0 违反、全局重置算子反单调性下界、
正交零连带与累积重叠条件、双通道分诊与缓变 CUSUM 正确性、以及非法输入防错与零向量保护。
调用方：开发者或 CI 通过 `py -3 -m pytest tests/test_latent_triage.py` 运行。
不负责：多种子完整基准评测与画图。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from envs.push2d_drift import PhysicsParams, Push2DDriftEnv
from src.latent_triage import LatentSurpriseTriage, TriageConfig, WeightedReplayBuffer
from src.tiny_world_model import LatentWorldModelAndPolicy


def test_theorem1_dual_bounds_zero_violation_and_spd() -> None:
    """在多种参数、维度与高频定向重置下，验证定理 1 双上界严格 0 违反且 P 保持严格对称正定。"""
    rng = np.random.default_rng(2027)
    configs = [
        dict(latent_dim=8, lam=0.05, tau_epi=0.8, gamma_reset=1.0, gamma_tr=0.8, trace_len=3),
        dict(latent_dim=16, lam=0.02, tau_epi=0.5, gamma_reset=0.9, gamma_tr=1.0, trace_len=4),
        dict(latent_dim=12, lam=0.10, tau_epi=1.5, gamma_reset=0.7, gamma_tr=0.5, trace_len=5),
    ]
    for cfg_kwargs in configs:
        cfg = TriageConfig(**cfg_kwargs)
        ctrl = LatentSurpriseTriage(cfg)
        d = cfg.latent_dim
        for step in range(250):
            # 构造单位球内随机向量（交替采样稀疏和稠密方向）
            z = rng.normal(size=d)
            z = z / (np.linalg.norm(z) + 1e-12) * rng.uniform(0.35, 1.0)
            ctrl.sherman_morrison_update(z)
            if (step + 1) % 35 == 0:
                ctrl.directional_rank1_inflate()
            # 每 50 步核查对称正定与双上界
            if (step + 1) % 50 == 0:
                assert np.allclose(ctrl.P, ctrl.P.T, atol=1e-12)
                eigvals = np.linalg.eigvalsh(ctrl.P)
                assert float(np.min(eigvals)) > 0.0
                bounds = ctrl.theoretical_dual_bounds()
                assert bounds["satisfied"] == 1.0, f"双上界被违反: {bounds}"
                assert bounds["n_epi"] <= bounds["log_det_bound"] + 1e-9
                assert bounds["n_epi"] <= bounds["trace_bound"] + 1e-9


def test_theorem1_global_reset_lower_bound_vs_rank1_zero_collateral() -> None:
    """
    验证定理 1 的全局重置 Omega(Md) 下界与定向秩一零连带：
      - 先学熟全部 d 个标准正交方向（满足 e_i^T P^- e_i <= tau_epi^2），
        再对任意非对角耦合先验 P^- 施加 M 次漂移（漂移仅发生在 e_0）；
      - 全局均匀重置每次重置后回访 e_1..e_{d-1} 必触发 M(d-1) 次额外唤醒；
      - 定向秩一重置对 e_1..e_{d-1} 触发严格 0 次额外唤醒。
    """
    d = 6
    lam = 0.05
    tau_epi = 0.6  # tau_epi^2 = 0.36
    gamma = 0.5    # c = gamma / lam = 10.0 > 0.36
    m_resets = 4
    cfg = TriageConfig(latent_dim=d, lam=lam, tau_epi=tau_epi, gamma_reset=1.0, gamma_tr=1.0, trace_len=1)

    ctrl_global = LatentSurpriseTriage(cfg)
    ctrl_rank1 = LatentSurpriseTriage(cfg)

    # 先注入非对角耦合更新 + 充分学习全部 d 个正交老方向，确保 P^- 非对角且各正交方向已熟习
    rng = np.random.default_rng(7)
    for _ in range(15):
        mix = rng.normal(size=d)
        mix /= np.linalg.norm(mix)
        ctrl_global.sherman_morrison_update(mix)
        ctrl_rank1.sherman_morrison_update(mix)
    basis = np.eye(d, dtype=np.float64)
    for i in range(d):
        for _ in range(8):
            ctrl_global.sherman_morrison_update(basis[i])
            ctrl_rank1.sherman_morrison_update(basis[i])

    # 确认重置前全部老方向均已学熟（二次型 <= tau_epi^2）
    for i in range(1, d):
        assert ctrl_global.quadratic_form(basis[i]) <= tau_epi**2
        assert ctrl_rank1.quadratic_form(basis[i]) <= tau_epi**2

    global_collateral = 0
    rank1_collateral = 0
    c_val = gamma / lam

    for _ in range(m_resets):
        ctrl_global.global_uniform_reset(gamma=gamma)
        ctrl_rank1.directional_rank1_inflate(recent_zs=[basis[0]])

        # 先在漂移方向 e_0 上做若干次校准更新
        for _ in range(5):
            ctrl_global.sherman_morrison_update(basis[0])
            ctrl_rank1.sherman_morrison_update(basis[0])

        # 依次回访未变化的正交老方向 e_1..e_{d-1}
        for i in range(1, d):
            # 算子反单调性保证：在首次回访 e_i 前，即便前面在正交方向做过更新，q(e_i) 仍 >= c
            assert ctrl_global.quadratic_form(basis[i]) >= c_val - 1e-10
            _, trig_g = ctrl_global.sherman_morrison_update(basis[i])
            _, trig_r = ctrl_rank1.sherman_morrison_update(basis[i])
            global_collateral += int(trig_g)
            rank1_collateral += int(trig_r)
            # 再额外多做几次更新确保下次重置前老方向重新学熟
            for _ in range(4):
                ctrl_global.sherman_morrison_update(basis[i])
                ctrl_rank1.sherman_morrison_update(basis[i])

    assert global_collateral >= m_resets * (d - 1)
    assert rank1_collateral == 0


def test_non_orthogonal_cumulative_overlap_condition_and_subspace_replay() -> None:
    """验证定理 1 的非正交累积重叠充分条件，以及回放池对正交老任务零扰动。"""
    d = 8
    cfg = TriageConfig(latent_dim=d, lam=0.1, tau_epi=1.0, gamma_reset=0.8, gamma_tr=0.8, gamma_rep=0.1, trace_len=2)
    ctrl = LatentSurpriseTriage(cfg)
    e0 = np.zeros(d); e0[0] = 1.0
    e1 = np.zeros(d); e1[1] = 1.0

    # 构造与 e0 余弦重叠 rho = 0.2 的老方向 z_old，先学熟
    rho = 0.2
    z_old = rho * e0 + math.sqrt(1.0 - rho * rho) * e1
    for _ in range(10):
        ctrl.sherman_morrison_update(z_old)
    q_init = ctrl.quadratic_form(z_old)
    assert q_init < cfg.tau_epi**2

    # 沿 e0 执行一次定向膨胀并夹杂若干 SM 更新
    dirs = ctrl.directional_rank1_inflate(recent_zs=[e0])
    cum_overlap = sum(item.alpha * float(np.dot(z_old, item.u)) ** 2 for item in dirs)
    assert cum_overlap <= cfg.tau_epi**2 - q_init
    # 理论保证此时 z_old 绝不超过阈值
    assert ctrl.quadratic_form(z_old) <= cfg.tau_epi**2 + 1e-12

    # 验证回放池子空间衰减：正交样本 e1 权重完全不变，完全重合样本 e0 衰减至 gamma_rep
    buf = WeightedReplayBuffer(latent_dim=d, action_dim=2, capacity=100)
    buf.add(e0, np.zeros(2), e0, 0.0, task_tag="A")
    buf.add(e1, np.zeros(2), e1, 0.0, task_tag="B")
    buf.apply_subspace_decay(dirs, gamma_rep=cfg.gamma_rep, target="dyn_only")
    assert math.isclose(buf.w_dyn[0], cfg.gamma_rep, rel_tol=1e-6)
    assert math.isclose(buf.w_dyn[1], 1.0, rel_tol=1e-12)
    # dyn_only 绝不改动 w_task
    assert math.isclose(buf.w_task[0], 1.0, rel_tol=1e-12)
    assert math.isclose(buf.w_task[1], 1.0, rel_tol=1e-12)


def test_triage_channels_gradual_cusum_and_asymmetric_task_residual() -> None:
    """验证双通道分诊（物理停梦与恢复、任务漂移不停梦、意外好运不误报、缓变磨损 CUSUM）。"""
    cfg = TriageConfig(
        latent_dim=8,
        tau_dyn=0.15,
        tau_dyn_recover=0.07,
        tau_task=0.30,
        dyn_confirm_steps=2,
        task_confirm_steps=2,
        cusum_baseline=0.04,
        cusum_slack=0.02,
        cusum_threshold=0.25,
        min_calib_steps=3,
        recover_window=3,
        reset_cooldown_steps=5,
    )
    ctrl = LatentSurpriseTriage(cfg)

    # 1. 意外好运（预测回报 - 实际回报 < 0）不得触发任何异常
    for _ in range(5):
        dec = ctrl.triage_step(e_dyn=0.03, e_task=-0.8)
        assert dec.mode == "NONE"
        assert dec.e_task == 0.0
        assert not dec.dreaming_paused

    # 2. 通道 B（任务欠收超标但物理平稳）：触发 TASK_DRIFT，但不暂停梦境
    d1 = ctrl.triage_step(e_dyn=0.03, e_task=0.50)
    assert d1.mode == "NONE"  # 第 1 步尚未满 confirm_steps=2
    d2 = ctrl.triage_step(e_dyn=0.03, e_task=0.55)
    assert d2.mode == "TASK_DRIFT"
    assert d2.triggered_reset is True
    assert d2.dreaming_paused is False

    # 3. 通道 A（物理残差超标）：立刻暂停梦境，经过足够低残差校准步后恢复
    p1 = ctrl.triage_step(e_dyn=0.30, e_task=0.50)  # 超过 strong_dyn_mult * tau_dyn 立刻触发
    assert p1.mode == "PHYSICS_DRIFT"
    assert p1.dreaming_paused is True
    assert p1.triggered_reset is True

    # 校准期间残差回落到 0.04 <= tau_dyn_recover，满足 min_calib_steps=3 后自动恢复做梦
    for _ in range(2):
        rec = ctrl.triage_step(e_dyn=0.04, e_task=0.05)
        assert rec.dreaming_paused is True
    rec_final = ctrl.triage_step(e_dyn=0.04, e_task=0.05)
    assert rec_final.dreaming_paused is False
    assert rec_final.reason == "physics_recalibrated_resume_dream"

    # 4. 缓变磨损 CUSUM：单步 e_dyn 一直低于 tau_dyn=0.15，但固定参考预测器残差持续 0.11 > 0.04+0.02
    hit_cusum = False
    for _ in range(10):
        dec = ctrl.triage_step(e_dyn=0.05, e_task=0.05, e_dyn_ref=0.12)
        if dec.mode == "PHYSICS_DRIFT":
            hit_cusum = True
            assert dec.reason == "physics_drift_via_cusum"
            assert dec.dreaming_paused is True
            break
    assert hit_cusum


def test_env_subspace_overlap_and_delta_proprio_sensitivity() -> None:
    """验证 2D 物理环境的精确重叠构造，以及拼入 delta_proprio 对隐蔽物理漂移的高信噪比。"""
    for overlap in (0.0, 0.35, 0.75):
        env = Push2DDriftEnv(latent_dim=16, task_overlap=overlap, use_delta_proprio=True, seed=11)
        ba = env._bases["task_A"]
        bb = env._bases["task_B"]
        assert np.allclose(ba.T @ ba, np.eye(env.RAW_FEAT_DIM), atol=1e-12)
        assert np.allclose(bb.T @ bb, np.eye(env.RAW_FEAT_DIM), atol=1e-12)
        assert np.allclose(ba.T @ bb, overlap * np.eye(env.RAW_FEAT_DIM), atol=1e-12)

    # 比较开启 vs 关闭 delta_proprio 在相同初始状态与动作下，对隐蔽物理突变（质量暴增+执行器偏转）的敏感度
    def measure_one_step_shift(use_dp: bool) -> float:
        e_base = Push2DDriftEnv(latent_dim=16, task_overlap=0.0, use_delta_proprio=use_dp, seed=3)
        e_drift = Push2DDriftEnv(latent_dim=16, task_overlap=0.0, use_delta_proprio=use_dp, seed=3)
        e_base._tasks["task_A"].physics.process_noise = 0.0
        e_drift._tasks["task_A"].physics.process_noise = 0.0
        e_drift.apply_physics_drift(
            "task_A",
            PhysicsParams(mass=3.0, friction=0.3, gain=1.0, act_angle_deg=110.0, process_noise=0.0),
        )
        e_base.reset("task_A", init_jitter=0.0)
        e_drift.reset("task_A", init_jitter=0.0)
        act = np.array([0.9, 0.4], dtype=np.float64)
        z1_base, _, _, _ = e_base.step(act)
        z1_drift, _, _, _ = e_drift.step(act)
        assert float(np.linalg.norm(z1_base)) <= 1.0 + 1e-12
        assert float(np.linalg.norm(z1_drift)) <= 1.0 + 1e-12
        return float(np.linalg.norm(z1_drift - z1_base))

    shift_with_dp = measure_one_step_shift(True)
    shift_without_dp = measure_one_step_shift(False)
    assert shift_with_dp > 3.0 * shift_without_dp


def test_validation_errors_and_zero_vector_safety() -> None:
    """验证越界超参数、超长向量与零向量防除零，确保报错可读且不产生副作用。"""
    with pytest.raises(ValueError, match="gamma_reset"):
        TriageConfig(latent_dim=8, gamma_reset=1.5).validate()
    with pytest.raises(ValueError, match="lam"):
        TriageConfig(latent_dim=8, lam=1e-5).validate()
    with pytest.raises(ValueError, match="tau_dyn_recover"):
        TriageConfig(latent_dim=8, tau_dyn=0.1, tau_dyn_recover=0.15).validate()

    cfg = TriageConfig(latent_dim=4, lam=0.1, tau_epi=1.0)
    ctrl = LatentSurpriseTriage(cfg)
    p_snapshot = ctrl.P.copy()
    with pytest.raises(ValueError, match=r"\|\|z\|\|_2"):
        ctrl.sherman_morrison_update(np.array([2.0, 0.0, 0.0, 0.0]))
    # 报错后绝不污染内部矩阵
    assert np.array_equal(ctrl.P, p_snapshot)

    # 零向量膨胀安全跳过，不产生 NaN 且不误增 n_resets
    applied = ctrl.directional_rank1_inflate(recent_zs=[np.zeros(4)])
    assert applied == []
    assert ctrl.n_resets == 0
    assert np.all(np.isfinite(ctrl.P))


def test_dream_bptt_gradient_matches_finite_difference() -> None:
    """用中心有限差分验证梦境多步展开（Analytic BPTT）策略梯度精确无误。"""
    rng = np.random.default_rng(123)
    model = LatentWorldModelAndPolicy(latent_dim=6, action_dim=2, wm_hidden=10, rew_hidden=8, pol_hidden=8, seed=123)
    z0 = rng.normal(size=(4, 6)) * 0.3
    horizon = 4
    gamma = 0.9

    def eval_dream_loss(m: LatentWorldModelAndPolicy) -> float:
        zc = z0.copy()
        ret = np.zeros((z0.shape[0], 1), dtype=np.float64)
        for k in range(horizon):
            ak = m.pol_net.forward(zc)
            zak = np.concatenate([zc, ak], axis=1)
            z_next = zc + m.dyn_net.forward(zak)
            rk = m.rew_net.forward(z_next)
            ret += (gamma ** k) * (rk - 0.06 * np.sum(ak * ak, axis=1, keepdims=True))
            zc = z_next
        return -float(np.mean(ret))

    # 截获 dream_policy_step 内部的解析梯度（通过临时替换 apply_grads）
    captured: dict = {}

    def capture_grads(grads: dict, grad_clip: float = 5.0) -> None:
        captured.update({k: v.copy() for k, v in grads.items()})

    orig_apply = model.pol_net.apply_grads
    model.pol_net.apply_grads = capture_grads  # type: ignore[assignment]
    model.dream_policy_step(z0, horizon=horizon, gamma=gamma)
    model.pol_net.apply_grads = orig_apply  # type: ignore[assignment]

    eps = 1e-6
    for pname in ("W1", "b1", "W2", "b2", "W3", "b3"):
        param = model.pol_net.params[pname]
        analytic = captured[pname]
        num = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = float(param[idx])
            param[idx] = old + eps
            lp = eval_dream_loss(model)
            param[idx] = old - eps
            lm = eval_dream_loss(model)
            param[idx] = old
            num[idx] = (lp - lm) / (2.0 * eps)
            it.iternext()
        assert np.allclose(analytic, num, rtol=1e-4, atol=1e-5), f"BPTT 梯度不匹配: {pname}"


def test_benchmark_fingerprint_mismatch_refuses_overwrite(tmp_path) -> None:
    """验证基准脚本遇到配置指纹不匹配的已有结果文件时，拒绝静默覆盖并保全现场。"""
    import json
    import subprocess
    import sys

    fake_out = tmp_path / "existing_result.json"
    original_content = json.dumps({"config_fingerprint": "0000deadbeef0000", "records": [{"keep": True}]})
    fake_out.write_text(original_content, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "benchmarks/bench_2d_cpu.py", "--seeds", "0", "--out", str(fake_out)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "指纹不匹配" in (proc.stderr + proc.stdout)
    # 确认原始文件未被修改
    assert fake_out.read_text(encoding="utf-8") == original_content


def test_benchmark_rejects_mixing_pilot_and_formal_seeds() -> None:
    """验证基准脚本严禁将试跑种子 0 与正式种子混跑。"""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "benchmarks/bench_2d_cpu.py", "--seeds", "0,1"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "禁止混跑" in (proc.stderr + proc.stdout)


def test_orthonormal_subspace_basis_flushes_full_task_manifold_without_touching_orthogonal_task() -> None:
    """验证轨迹 SVD 正交基 Q 能同时衰减同任务不同象限的陈旧样本，且对正交老任务严格 0 扰动。"""
    env = Push2DDriftEnv(latent_dim=16, task_overlap=0.0, use_delta_proprio=True, seed=19)
    cfg = TriageConfig(latent_dim=16, lam=0.05, tau_epi=0.42, gamma_rep=0.05, subspace_window=20, subspace_max_rank=8)
    ctrl = LatentSurpriseTriage(cfg)
    buf = WeightedReplayBuffer(latent_dim=16, action_dim=2, capacity=200)

    # 采集任务 A 与任务 B 的多象限样本
    rng = np.random.default_rng(19)
    for tid in ("task_A", "task_B"):
        for _ in range(3):
            z, _ = env.reset(tid)
            for _ in range(8):
                a = rng.uniform(-1.0, 1.0, size=2)
                zn, r, _, _ = env.step(a)
                buf.add(z, a, zn, r, task_tag=tid, init_weight=1.0)
                if tid == "task_A":
                    ctrl.sherman_morrison_update(z)
                z = zn

    q_basis = ctrl.extract_recent_subspace_basis()
    assert 1 <= q_basis.shape[1] <= cfg.subspace_max_rank
    # Q 的各列应彼此标准正交
    assert np.allclose(q_basis.T @ q_basis, np.eye(q_basis.shape[1]), atol=1e-10)

    buf.apply_subspace_decay([], gamma_rep=cfg.gamma_rep, target="both", subspace_basis=q_basis)
    w_a = [buf.w_dyn[i] for i in range(buf.size) if buf.task_tags[i] == "task_A"]
    w_b = [buf.w_dyn[i] for i in range(buf.size) if buf.task_tags[i] == "task_B"]
    # 同任务 A 全部象限均被有效压低
    assert float(np.mean(w_a)) < 0.25
    # 正交老任务 B 的每一条样本权重均严格保持 1.000000
    assert all(math.isclose(w, 1.0, rel_tol=0.0, abs_tol=1e-12) for w in w_b)



