"""
LIBERO / MuJoCo 隐蔽物理漂移包装器与特征重叠度工具的纯本地单元测试（不依赖安装 MuJoCo/LIBERO）。

职责：使用轻量模拟 MuJoCo sim 对象验证：
  1) 穿透多层包装定位 sim、幂等施加摩擦/质量漂移、跳过机械臂本体质量、一键恢复名义物理；
  2) 动作增益缩放、xy 平面偏转且严格保护第 7 维夹爪指令不变；
  3) 本体感觉变化量提取、融合特征严格满足 ||z||_2 <= 1；
  4) 公共静态背景中心化能把高原始重叠度 rho_raw 准确剥离还原到真实任务重叠度。
调用方：`py -3 -B -m pytest tests/test_libero_drift.py -v`。
不负责：在真实 GPU 上运行 SimVLA / LIBERO 仿真。
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from envs.libero_drift import (
    LiberoDriftWrapper,
    LiberoPhysicsDriftSpec,
    ProprioDeltaExtractor,
    build_fused_latent,
    make_frozen_projection,
    measure_task_subspace_overlap,
)


class _FakeMujocoEnv:
    """模拟 LIBERO OffScreenRenderEnv 的多层嵌套 sim 接口。"""

    def __init__(self) -> None:
        self.forward_calls = 0
        self.last_action: np.ndarray | None = None
        self.model = SimpleNamespace(
            geom_friction=np.array(
                [
                    [1.0, 0.005, 0.0001],  # table
                    [0.8, 0.005, 0.0001],  # mug
                    [0.0, 0.0, 0.0],       # visual-only geom (zero friction)
                ],
                dtype=np.float64,
            ),
            geom_names=["table_top", "mug_collision", "mug_visual"],
            body_mass=np.array([0.0, 5.0, 1.2, 0.3, 0.4], dtype=np.float64),
            body_names=["world", "robot0_base", "gripper0_left", "mug_main", "bowl_main"],
        )
        self.data = SimpleNamespace()
        self.sim = SimpleNamespace(model=self.model, data=self.data, forward=self._forward)
        # 模拟外层套了一层 .env
        self.env = SimpleNamespace(sim=self.sim)

    def _forward(self) -> None:
        self.forward_calls += 1

    def reset(self):
        # 模拟 reset 重建回名义参数
        self.model.geom_friction[:] = np.array(
            [[1.0, 0.005, 0.0001], [0.8, 0.005, 0.0001], [0.0, 0.0, 0.0]], dtype=np.float64
        )
        self.model.body_mass[:] = np.array([0.0, 5.0, 1.2, 0.3, 0.4], dtype=np.float64)
        return {"robot0_eef_pos": np.zeros(3)}

    def set_init_state(self, state):
        return {"state": state}

    def step(self, action):
        self.last_action = np.array(action, copy=True)
        return {"robot0_eef_pos": np.array([0.1, 0.2, 0.3])}, 0.0, False, {}


def test_libero_drift_idempotent_physics_and_robot_body_protection() -> None:
    """验证摩擦/质量漂移严格幂等、跳过机械臂自身连杆、reset 后自动维持并可一键复原。"""
    base = _FakeMujocoEnv()
    wrapper = LiberoDriftWrapper(base)

    spec = LiberoPhysicsDriftSpec(friction_scale=0.25, mass_scale=3.0)
    rep1 = wrapper.set_physics_drift(spec)
    rep2 = wrapper.set_physics_drift(spec)  # 重复调用绝不能累乘成 0.0625 / 9.0

    assert rep1["modified_geoms"] == 2
    assert rep1["modified_bodies"] == 2
    assert rep2["modified_bodies"] == 2
    assert math.isclose(base.model.geom_friction[0, 0], 0.25, rel_tol=1e-9)
    assert math.isclose(base.model.geom_friction[1, 0], 0.20, rel_tol=1e-9)
    assert math.isclose(base.model.geom_friction[2, 0], 0.0, abs_tol=1e-12)
    # 机械臂本体与夹爪质量必须纹丝不动，只有 mug 和 bowl 变重 3 倍
    assert math.isclose(base.model.body_mass[1], 5.0, rel_tol=1e-12)
    assert math.isclose(base.model.body_mass[2], 1.2, rel_tol=1e-12)
    assert math.isclose(base.model.body_mass[3], 0.9, rel_tol=1e-9)
    assert math.isclose(base.model.body_mass[4], 1.2, rel_tol=1e-9)

    # reset 重建后仍自动重新施加当前漂移
    wrapper.reset()
    assert math.isclose(base.model.body_mass[3], 0.9, rel_tol=1e-9)

    # 恢复名义物理
    wrapper.restore_nominal_physics()
    assert math.isclose(base.model.geom_friction[0, 0], 1.0, rel_tol=1e-12)
    assert math.isclose(base.model.body_mass[3], 0.3, rel_tol=1e-12)


def test_libero_action_transform_preserves_gripper_channel() -> None:
    """验证动作缩放与 xy 平面偏转绝不篡改第 7 维夹爪控制指令。"""
    base = _FakeMujocoEnv()
    wrapper = LiberoDriftWrapper(
        base,
        drift_spec=LiberoPhysicsDriftSpec(action_gain=0.5, action_xy_rot_deg=90.0, action_bias=(0.0, 0.0, 0.1)),
    )
    act = np.array([0.8, 0.0, 0.2, 0.4, -0.2, 0.0, -1.0], dtype=np.float64)
    wrapper.step(act)
    eff = base.last_action
    assert eff is not None
    # [0.8, 0.0] * 0.5 -> [0.4, 0.0] 逆时针转 90 度 -> [0.0, 0.4]
    assert np.allclose(eff[:3], [0.0, 0.4, 0.2], atol=1e-9)
    # 旋转通道缩放 0.5
    assert np.allclose(eff[3:6], [0.2, -0.1, 0.0], atol=1e-9)
    # 夹爪通道严格保持 -1.0 不受 action_gain 影响
    assert math.isclose(eff[6], -1.0, abs_tol=1e-12)


def test_proprio_delta_and_fused_latent_unit_ball() -> None:
    """验证本体感觉提取、步间差值计算及融合特征严格落在单位球 ||z||_2 <= 1 内。"""
    ext = ProprioDeltaExtractor()
    obs0 = {"robot0_eef_pos": np.array([0.0, 0.0, 0.5]), "robot0_gripper_qpos": np.array([0.04, -0.04])}
    obs1 = {"robot0_eef_pos": np.array([0.1, -0.05, 0.5]), "robot0_gripper_qpos": np.array([0.04, -0.04])}

    p0, d0, n0 = ext.step(obs0)
    assert n0 == 0.0 and np.allclose(d0, 0.0)
    p1, d1, n1 = ext.step(obs1)
    assert n1 > 0.1 and np.allclose(d1[:3], [0.1, -0.05, 0.0])

    proj = make_frozen_projection(in_dim=64, out_dim=16, seed=7)
    vlm = np.random.default_rng(7).normal(size=64)
    z_with = build_fused_latent(vlm, p1, d1, use_delta_proprio=True, vlm_proj=proj)
    z_without = build_fused_latent(vlm, p1, d1, use_delta_proprio=False, vlm_proj=proj)
    assert z_with.shape == z_without.shape == (16 + 2 * p1.size,)
    assert float(np.linalg.norm(z_with)) <= 1.0 + 1e-12
    assert float(np.linalg.norm(z_without)) <= 1.0 + 1e-12


def test_measure_task_subspace_overlap_detects_shared_background_bias() -> None:
    """模拟 3D 共同桌面静态背景叠加正交任务差异，验证中心化后准确还原低重叠度。"""
    rng = np.random.default_rng(42)
    d = 64
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    bg = 5.0 * q[:, 0]  # 强公共桌面/机械臂背景均值向量
    ba = q[:, 1:5]
    bb = q[:, 5:9]
    feats_a = bg[None, :] + rng.normal(size=(40, 4)) @ ba.T
    feats_b = bg[None, :] + rng.normal(size=(40, 4)) @ bb.T

    stats = measure_task_subspace_overlap(feats_a, feats_b, subspace_rank=4)
    # 原始特征被公共背景主导，投影重叠接近 1
    assert stats["raw_mean_sq_proj_b_on_a"] > 0.80
    # 减去公共背景均值后，真实正交任务子空间重叠显著回落到极低值
    assert stats["centered_mean_sq_proj_b_on_a"] < 0.15


def test_libero_drift_validation_errors_are_clear() -> None:
    """验证非法物理漂移参数与缺失 sim 时报错信息清晰可定位。"""
    with pytest.raises(ValueError, match="friction_scale"):
        LiberoPhysicsDriftSpec(friction_scale=-0.1).validate()
    with pytest.raises(RuntimeError, match="MuJoCo sim"):
        LiberoDriftWrapper(SimpleNamespace(foo=1))
