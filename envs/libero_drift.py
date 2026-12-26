"""
LIBERO / MuJoCo 隐蔽物理漂移包装器、跨任务不变本体感觉残差与无监督截断白化子空间工具。

职责：
  1) 在不改变任何视觉渲染外观（纹理、光照、物体颜色）的前提下，运行时动态修改底层 MuJoCo
     物理参数（接触摩擦、动态物体质量、关节阻尼、重力负载）及动作执行器映射（缩放、xy 平面偏转、零点偏置），
     支持突变漂移、缓变磨损与一键恢复名义物理；
  2) 提供跨任务不变的纯本体感觉运动学物理残差检测器（ProprioKinematicsResidual），
     把“物理规律是否漂移”与“视觉/语言任务是否切换”解耦，消除换任务误报；
  3) 提供无监督主成分截断正则白化投影器（WhitenedSubspaceProjector）与重叠度测量函数，
     压平同桌面/同机械臂的公共背景方差并输出满足 ||z_t||_2 <= 1 的紧凑隐状态，直接衔接定理 1 定向重置。
调用方：5080/4090 上的 LIBERO 信号探针与第 3 步全基线评测脚本、tests/test_libero_drift.py。
不负责：加载特定 VLA 权重、世界模型神经网络训练或统计显著性检验。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# 默认在修改物体质量时排除的机械臂本体/固定结构名称前缀，避免误改机械臂自重导致仿真爆炸
DEFAULT_MASS_EXCLUDE_PREFIXES: Tuple[str, ...] = (
    "world",
    "robot",
    "gripper",
    "mount",
    "table",
    "floor",
    "wall",
    "cabinet_base",
    "main_table",
)

# LIBERO / robosuite 观测字典中常见的本体感觉键名及默认提取顺序
DEFAULT_PROPRIO_KEYS: Tuple[str, ...] = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
    "robot0_joint_vel",
)


@dataclass
class LiberoPhysicsDriftSpec:
    """
    LIBERO 运行时隐蔽物理漂移配置（全部零视觉外观修改）。

    字段说明：
      - friction_scale: 接触摩擦缩放倍率（< 1.0 表示桌面/接触面变滑，如 0.15~0.35）
      - mass_scale: 动态被操控物体质量缩放倍率（> 1.0 表示物体变重，如 3.0~20.0）
      - dof_damping_scale: 正阻尼机械关节/抽屉阻尼缩放倍率（> 1.0 模拟关节老化阻力/抽屉卡滞，如 4.0~12.0）
      - gravity_z_scale: 重力竖直分量缩放倍率（> 1.0 模拟等效重载/下压力增大，如 2.0~4.0）
      - action_gain: 机械臂前 6 维位姿动作缩放倍率（不含第 7 维夹爪开合指令）
      - action_xy_rot_deg: 末端水平 x-y 平移指令偏转角（度，模拟执行器标定偏移/磨损）
      - action_bias: 末端 (x, y, z) 平移零点漂移偏置
      - target_body_keywords: 若非空，则仅修改名称包含任一关键词的动态物体质量
      - target_geom_keywords: 若非空，则仅修改名称包含任一关键词的几何体摩擦（空则缩放全部有效接触几何体）
    """

    friction_scale: float = 1.0
    mass_scale: float = 1.0
    dof_damping_scale: float = 1.0
    gravity_z_scale: float = 1.0
    action_gain: float = 1.0
    action_xy_rot_deg: float = 0.0
    action_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_body_keywords: Tuple[str, ...] = ()
    target_geom_keywords: Tuple[str, ...] = ()

    def validate(self) -> None:
        if not math.isfinite(self.friction_scale) or self.friction_scale <= 0.0:
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：friction_scale={self.friction_scale!r}，"
                "预期有限正数 (> 0)；未修改 MuJoCo 模型。"
            )
        if not math.isfinite(self.mass_scale) or self.mass_scale <= 0.0:
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：mass_scale={self.mass_scale!r}，"
                "预期有限正数 (> 0)；未修改 MuJoCo 模型。"
            )
        if not math.isfinite(self.dof_damping_scale) or self.dof_damping_scale <= 0.0:
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：dof_damping_scale={self.dof_damping_scale!r}，"
                "预期有限正数 (> 0)；未修改 MuJoCo 模型。"
            )
        if not math.isfinite(self.gravity_z_scale) or self.gravity_z_scale <= 0.0:
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：gravity_z_scale={self.gravity_z_scale!r}，"
                "预期有限正数 (> 0)；未修改 MuJoCo 模型。"
            )
        if not math.isfinite(self.action_gain) or self.action_gain <= 0.0:
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：action_gain={self.action_gain!r}，"
                "预期有限正数 (> 0)；未修改 MuJoCo 模型。"
            )
        if not math.isfinite(self.action_xy_rot_deg):
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：action_xy_rot_deg={self.action_xy_rot_deg!r}，"
                "预期有限实数角度；未修改 MuJoCo 模型。"
            )
        if len(self.action_bias) != 3 or not all(math.isfinite(x) for x in self.action_bias):
            raise ValueError(
                f"LiberoPhysicsDriftSpec.validate 失败：action_bias={self.action_bias!r}，"
                "预期长度为 3 的有限浮点元组 (bx, by, bz)；未修改 MuJoCo 模型。"
            )


def _resolve_mujoco_sim(env: Any, max_depth: int = 6) -> Any:
    """
    沿常见 LIBERO / robosuite / Gym 包装层向下定位底层 MuJoCo sim 对象。
    找不到时给出已检查链路，便于快速排错。
    """
    visited: List[str] = []
    curr = env
    for _ in range(max_depth):
        if curr is None:
            break
        visited.append(type(curr).__name__)
        sim = getattr(curr, "sim", None)
        if sim is not None and hasattr(sim, "model") and hasattr(sim, "data"):
            model = sim.model
            if hasattr(model, "geom_friction") and hasattr(model, "body_mass"):
                return sim
        next_env = getattr(curr, "env", None)
        if next_env is None or next_env is curr:
            next_env = getattr(curr, "unwrapped", None)
        if next_env is None or next_env is curr:
            break
        curr = next_env

    raise RuntimeError(
        "LiberoDriftWrapper 定位底层 MuJoCo sim 失败："
        f"已依次穿透包装层 {visited}，未找到同时包含 model.geom_friction 与 model.body_mass 的 sim 对象；"
        "请确认传入的是 LIBERO / robosuite 环境实例（或显式提供 sim_getter）；未产生环境副作用。"
    )


def _get_model_names(model: Any, kind: str, count: int) -> List[str]:
    """兼容 mujoco-py（body_names / geom_names）与新版 mujoco（id2name）提取名称列表。"""
    plural = f"{kind}_names"
    if hasattr(model, plural):
        raw = getattr(model, plural)
        return [str(x) for x in raw]
    fn = getattr(model, f"{kind}_id2name", None)
    if callable(fn):
        return [str(fn(i) or "") for i in range(count)]
    return [f"{kind}_{i}" for i in range(count)]


class LiberoDriftWrapper:
    """
    LIBERO / robosuite 通用隐蔽物理漂移包装器（零视觉外观修改）。

    使用方式：
      wrapper = LiberoDriftWrapper(base_env)
      obs = wrapper.reset()
      wrapper.set_physics_drift(LiberoPhysicsDriftSpec(friction_scale=0.25, mass_scale=3.0))
      obs, reward, done, info = wrapper.step(action)
      wrapper.restore_nominal_physics()
    """

    def __init__(
        self,
        env: Any,
        drift_spec: Optional[LiberoPhysicsDriftSpec] = None,
        mass_exclude_prefixes: Sequence[str] = DEFAULT_MASS_EXCLUDE_PREFIXES,
    ) -> None:
        self.env = env
        self.mass_exclude_prefixes = tuple(p.lower() for p in mass_exclude_prefixes)
        self.sim = _resolve_mujoco_sim(env)

        # 保存初始名义物理快照（reset 重建底层模型时自动刷新）
        self._nominal_geom_friction: np.ndarray = np.array(self.sim.model.geom_friction, dtype=np.float64, copy=True)
        self._nominal_body_mass: np.ndarray = np.array(self.sim.model.body_mass, dtype=np.float64, copy=True)
        self._nominal_dof_damping: Optional[np.ndarray] = (
            np.array(self.sim.model.dof_damping, dtype=np.float64, copy=True)
            if hasattr(self.sim.model, "dof_damping")
            else None
        )
        opt = getattr(self.sim.model, "opt", None)
        self._nominal_gravity: Optional[np.ndarray] = (
            np.array(opt.gravity, dtype=np.float64, copy=True)
            if (opt is not None and hasattr(opt, "gravity"))
            else None
        )
        self._active_spec: LiberoPhysicsDriftSpec = LiberoPhysicsDriftSpec()
        self._last_applied_report: Dict[str, Any] = {
            "modified_geoms": 0,
            "modified_bodies": 0,
            "modified_dofs": 0,
        }

        if drift_spec is not None:
            self.set_physics_drift(drift_spec)

    def _refresh_nominal_snapshot(self) -> None:
        """在 reset 后重新捕获底层 sim 引用与名义物理快照。"""
        self.sim = _resolve_mujoco_sim(self.env)
        self._nominal_geom_friction = np.array(self.sim.model.geom_friction, dtype=np.float64, copy=True)
        self._nominal_body_mass = np.array(self.sim.model.body_mass, dtype=np.float64, copy=True)
        self._nominal_dof_damping = (
            np.array(self.sim.model.dof_damping, dtype=np.float64, copy=True)
            if hasattr(self.sim.model, "dof_damping")
            else None
        )
        opt = getattr(self.sim.model, "opt", None)
        self._nominal_gravity = (
            np.array(opt.gravity, dtype=np.float64, copy=True)
            if (opt is not None and hasattr(opt, "gravity"))
            else None
        )

    def _apply_mujoco_params(self, spec: LiberoPhysicsDriftSpec) -> Dict[str, Any]:
        """在名义物理快照基础上幂等施加当前物理漂移规格，避免重复累乘。"""
        model = self.sim.model
        # 先校验可选字段存在性，避免部分写入副作用
        if abs(spec.dof_damping_scale - 1.0) > 1e-9 and self._nominal_dof_damping is None:
            raise RuntimeError(
                f"LiberoDriftWrapper._apply_mujoco_params 失败：请求 dof_damping_scale={spec.dof_damping_scale}，"
                "但底层 sim.model 不存在 dof_damping 字段；未产生部分修改。"
            )
        if abs(spec.gravity_z_scale - 1.0) > 1e-9 and self._nominal_gravity is None:
            raise RuntimeError(
                f"LiberoDriftWrapper._apply_mujoco_params 失败：请求 gravity_z_scale={spec.gravity_z_scale}，"
                "但底层 sim.model.opt 不存在 gravity 字段；未产生部分修改。"
            )

        # 先从名义快照恢复，保证多次调用 set_physics_drift 严格幂等
        model.geom_friction[:] = self._nominal_geom_friction
        model.body_mass[:] = self._nominal_body_mass
        if self._nominal_dof_damping is not None:
            model.dof_damping[:] = self._nominal_dof_damping
        if self._nominal_gravity is not None:
            model.opt.gravity[:] = self._nominal_gravity

        n_geoms = int(self._nominal_geom_friction.shape[0])
        n_bodies = int(self._nominal_body_mass.shape[0])
        geom_names = _get_model_names(model, "geom", n_geoms)
        body_names = _get_model_names(model, "body", n_bodies)

        # 1. 修改接触摩擦（不触碰任何颜色/纹理/视觉属性）
        modified_geoms: List[str] = []
        if abs(spec.friction_scale - 1.0) > 1e-9:
            kws = tuple(k.lower() for k in spec.target_geom_keywords)
            for gid in range(n_geoms):
                gname = geom_names[gid].lower()
                if kws and not any(k in gname for k in kws):
                    continue
                # 仅对原本具有正滑动摩擦的接触几何体缩放
                if self._nominal_geom_friction[gid, 0] > 0.0:
                    model.geom_friction[gid, :] = np.maximum(
                        1e-4, self._nominal_geom_friction[gid, :] * spec.friction_scale
                    )
                    modified_geoms.append(geom_names[gid])

        # 2. 修改动态可操控物体质量（跳过 world=0 与机械臂/桌子静态结构）
        modified_bodies: List[str] = []
        if abs(spec.mass_scale - 1.0) > 1e-9:
            kws = tuple(k.lower() for k in spec.target_body_keywords)
            for bid in range(1, n_bodies):
                bname = body_names[bid].lower()
                if any(bname.startswith(pref) or pref in bname for pref in self.mass_exclude_prefixes):
                    continue
                if kws and not any(k in bname for k in kws):
                    continue
                if self._nominal_body_mass[bid] > 1e-6:
                    model.body_mass[bid] = self._nominal_body_mass[bid] * spec.mass_scale
                    modified_bodies.append(body_names[bid])

        # 3. 修改正阻尼机械关节/铰链阻尼（自然跳过自由浮动物体的 0 阻尼自由度）
        modified_dofs = 0
        if abs(spec.dof_damping_scale - 1.0) > 1e-9 and self._nominal_dof_damping is not None:
            pos_mask = self._nominal_dof_damping > 1e-6
            model.dof_damping[pos_mask] = self._nominal_dof_damping[pos_mask] * spec.dof_damping_scale
            modified_dofs = int(np.sum(pos_mask))

        # 4. 修改重力竖直分量（模拟整体等效重载/下压力变化，零视觉变化）
        gravity_z_val: Optional[float] = None
        if self._nominal_gravity is not None:
            if abs(spec.gravity_z_scale - 1.0) > 1e-9:
                model.opt.gravity[2] = self._nominal_gravity[2] * spec.gravity_z_scale
            gravity_z_val = float(model.opt.gravity[2])

        # 刷新 MuJoCo 派生动力学量（兼容不同版本 bindings）
        if hasattr(self.sim, "forward") and callable(self.sim.forward):
            self.sim.forward()

        report = {
            "friction_scale": spec.friction_scale,
            "mass_scale": spec.mass_scale,
            "dof_damping_scale": spec.dof_damping_scale,
            "gravity_z_scale": spec.gravity_z_scale,
            "action_gain": spec.action_gain,
            "action_xy_rot_deg": spec.action_xy_rot_deg,
            "action_bias": list(spec.action_bias),
            "modified_geoms": len(modified_geoms),
            "modified_bodies": len(modified_bodies),
            "modified_dofs": modified_dofs,
            "gravity_z": gravity_z_val,
            "sample_modified_bodies": modified_bodies[:8],
        }
        self._last_applied_report = report
        return report

    def set_physics_drift(self, spec: LiberoPhysicsDriftSpec) -> Dict[str, Any]:
        """运行时施加新的隐蔽物理漂移规格，返回受影响几何体与刚体审计报告。"""
        spec.validate()
        self._active_spec = copy.deepcopy(spec)
        return self._apply_mujoco_params(self._active_spec)

    def restore_nominal_physics(self) -> Dict[str, Any]:
        """一键恢复初始名义物理参数。"""
        return self.set_physics_drift(LiberoPhysicsDriftSpec())

    def step_gradual_wear(
        self,
        friction_mult: float = 1.0,
        mass_mult: float = 1.0,
        gain_mult: float = 1.0,
        delta_rot_deg: float = 0.0,
        damping_mult: float = 1.0,
        gravity_mult: float = 1.0,
    ) -> Dict[str, Any]:
        """在当前生效漂移基础上叠加一步缓变磨损（例如每局摩擦乘 0.90、关节阻尼乘 1.5、偏转角加 5 度）。"""
        nxt = LiberoPhysicsDriftSpec(
            friction_scale=max(0.05, self._active_spec.friction_scale * friction_mult),
            mass_scale=min(50.0, max(0.1, self._active_spec.mass_scale * mass_mult)),
            dof_damping_scale=min(100.0, max(0.1, self._active_spec.dof_damping_scale * damping_mult)),
            gravity_z_scale=min(10.0, max(0.1, self._active_spec.gravity_z_scale * gravity_mult)),
            action_gain=min(5.0, max(0.2, self._active_spec.action_gain * gain_mult)),
            action_xy_rot_deg=self._active_spec.action_xy_rot_deg + delta_rot_deg,
            action_bias=self._active_spec.action_bias,
            target_body_keywords=self._active_spec.target_body_keywords,
            target_geom_keywords=self._active_spec.target_geom_keywords,
        )
        return self.set_physics_drift(nxt)

    def transform_action(self, action: np.ndarray) -> np.ndarray:
        """
        施加隐蔽执行器漂移（仅作用于末端平移/姿态通道，严格保持最后一维夹爪开合指令不变）。
        LIBERO 默认 7 维动作：[dx, dy, dz, dax, day, daz, gripper]。
        """
        act = np.asarray(action, dtype=np.float64).copy()
        if act.ndim != 1 or act.shape[0] < 3 or not np.all(np.isfinite(act)):
            raise ValueError(
                f"LiberoDriftWrapper.transform_action 失败：action 收到形状 {act.shape}（或含非有限值），"
                "预期至少 3 维的一维有限浮点向量；未推进仿真。"
            )
        spec = self._active_spec
        # 若动作维度 >= 7，默认最后一维是夹爪开合控制，不参与增益缩放
        arm_end = act.shape[0] - 1 if act.shape[0] >= 7 else act.shape[0]
        if abs(spec.action_gain - 1.0) > 1e-9:
            act[:arm_end] = act[:arm_end] * spec.action_gain

        if abs(spec.action_xy_rot_deg) > 1e-9:
            theta = math.radians(spec.action_xy_rot_deg)
            c, s = math.cos(theta), math.sin(theta)
            x_old, y_old = float(act[0]), float(act[1])
            act[0] = c * x_old - s * y_old
            act[1] = s * x_old + c * y_old

        if any(abs(b) > 1e-9 for b in spec.action_bias):
            act[0] += spec.action_bias[0]
            act[1] += spec.action_bias[1]
            act[2] += spec.action_bias[2]

        return np.clip(act, -1.0, 1.0)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        """重置底层环境并重新施加当前生效的隐蔽物理漂移。"""
        out = self.env.reset(*args, **kwargs)
        self._refresh_nominal_snapshot()
        self._apply_mujoco_params(self._active_spec)
        return out

    def set_init_state(self, init_state: Any) -> Any:
        """兼容 LIBERO 评测标准流程 env.set_init_state(state)，设置初态后确保物理漂移持续生效。"""
        out = self.env.set_init_state(init_state)
        self._apply_mujoco_params(self._active_spec)
        return out

    def step(self, action: np.ndarray) -> Any:
        """转换动作后推进底层环境一步，透传原始返回元组。"""
        eff_action = self.transform_action(action)
        return self.env.step(eff_action)

    def __getattr__(self, name: str) -> Any:
        """透传底层 LIBERO 环境的其他辅助属性（如 check_success、seed 等）。"""
        return getattr(self.env, name)


class ProprioDeltaExtractor:
    """
    通用本体感觉与步间物理响应变化量提取器（支持 LIBERO obs 字典或直接传入状态向量）。
    """

    def __init__(self, keys: Sequence[str] = DEFAULT_PROPRIO_KEYS) -> None:
        self.keys = tuple(keys)
        self.matched_keys: List[str] = []
        self._prev_proprio: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_proprio = None

    def extract_raw(self, obs_or_vec: Any) -> np.ndarray:
        """从 obs 字典或一维数组提取平铺本体感觉向量。"""
        if isinstance(obs_or_vec, dict):
            parts: List[np.ndarray] = []
            matched: List[str] = []
            for k in self.keys:
                if k in obs_or_vec and obs_or_vec[k] is not None:
                    arr = np.asarray(obs_or_vec[k], dtype=np.float64).reshape(-1)
                    parts.append(arr)
                    matched.append(k)
            if not parts:
                raise KeyError(
                    f"ProprioDeltaExtractor.extract_raw 失败：在 obs 字典中未命中任何预期本体感觉键 "
                    f"{list(self.keys)}；实际收到的键为 {sorted(obs_or_vec.keys())}；"
                    "请在构造 ProprioDeltaExtractor(keys=...) 时指定实际状态字段名。"
                )
            self.matched_keys = matched
            return np.concatenate(parts, axis=0)

        vec = np.asarray(obs_or_vec, dtype=np.float64).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            raise ValueError(
                f"ProprioDeltaExtractor.extract_raw 失败：收到无效状态向量（size={vec.size} 或含非有限值）。"
            )
        return vec

    def step(self, obs_or_vec: Any) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        返回 (当前本体感觉 proprio_now, 步间变化量 delta_proprio, 变化量 L2 范数)。
        每局首步由于尚无上一步，delta_proprio 返回同维度零向量。
        """
        now = self.extract_raw(obs_or_vec)
        if self._prev_proprio is None or self._prev_proprio.shape != now.shape:
            delta = np.zeros_like(now)
        else:
            delta = now - self._prev_proprio
        self._prev_proprio = now.copy()
        return now, delta, float(np.linalg.norm(delta))


def make_frozen_projection(in_dim: int, out_dim: int, seed: int = 2027) -> np.ndarray:
    """
    生成冻结的正交随机保距投影矩阵 W（形状 in_dim x out_dim），用于将高维 VLA 视觉特征
    无训练压缩至紧凑隐空间，保持任务间夹角结构且全程不漂移。
    """
    if in_dim < 1 or out_dim < 1:
        raise ValueError(f"make_frozen_projection 失败：in_dim={in_dim}, out_dim={out_dim} 须为正整数。")
    rng = np.random.default_rng(seed)
    if out_dim <= in_dim:
        q, _ = np.linalg.qr(rng.normal(size=(in_dim, out_dim)))
        return q.astype(np.float64)
    # 罕见升维情形做列归一化
    mat = rng.normal(size=(in_dim, out_dim))
    mat /= np.linalg.norm(mat, axis=0, keepdims=True) + 1e-12
    return mat.astype(np.float64)


def build_fused_latent(
    vlm_feat: np.ndarray,
    proprio_now: np.ndarray,
    delta_proprio: np.ndarray,
    use_delta_proprio: bool = True,
    vlm_proj: Optional[np.ndarray] = None,
    vlm_mean: Optional[np.ndarray] = None,
    proprio_scale: float = 0.35,
    delta_scale: float = 2.50,
    vis_weight: float = 0.70,
) -> np.ndarray:
    """
    将冻结 VLA 视觉-语言特征与本体感觉/步间变化量融合为严格满足 ||z_t||_2 <= 1 的隐状态 z_t。

    设计说明：
      1. 可选先减去稳态背景均值 vlm_mean，剥离 LIBERO 同桌面同机械臂带来的公共静态偏移；
      2. 可选经冻结正交矩阵 vlm_proj 降维，先单位化再乘 vis_weight，确保视觉与本体感觉量级均衡；
      3. 当 use_delta_proprio=False（纯视觉消融）时，本体感觉变化量块置零，保持总维度一致方便公平对照；
      4. 最后严格归一到单位球 ||z_t||_2 <= 1，满足定理 1 全部前提。
    """
    v = np.asarray(vlm_feat, dtype=np.float64).reshape(-1)
    if vlm_mean is not None:
        v = v - np.asarray(vlm_mean, dtype=np.float64).reshape(-1)
    if vlm_proj is not None:
        v = v @ vlm_proj
    v_norm = float(np.linalg.norm(v))
    v_unit = (v / v_norm) if v_norm > 1e-12 else np.zeros_like(v)
    vis_part = vis_weight * v_unit

    p_now = np.asarray(proprio_now, dtype=np.float64).reshape(-1)
    d_prop = np.asarray(delta_proprio, dtype=np.float64).reshape(-1)
    if use_delta_proprio:
        prop_part = np.concatenate(
            [
                proprio_scale * np.tanh(p_now),
                delta_scale * np.tanh(d_prop),
            ],
            axis=0,
        )
    else:
        prop_part = np.zeros(p_now.size + d_prop.size, dtype=np.float64)

    z = np.concatenate([vis_part, prop_part], axis=0)
    z_norm = float(np.linalg.norm(z))
    if z_norm > 1.0:
        z = z / z_norm
    return z


def measure_task_subspace_overlap(
    feats_a: np.ndarray,
    feats_b: np.ndarray,
    subspace_rank: int = 8,
) -> Dict[str, float]:
    """
    测量两个真实 LIBERO 任务在冻结 VLA 隐空间中的特征重叠度 rho（原始 vs 去公共背景均值中心化后）。

    返回指标（直接对照定理 1 的非正交重叠边界）：
      - raw_mean_abs_cos / centered_mean_abs_cos: 两任务样本两两绝对余弦相似度均值
      - raw_mean_sq_proj / centered_mean_sq_proj: 任务 B 样本在任务 A 主子空间 Q_A 上的平均投影能量 ||Q_A^T bar_z_B||_2^2
        （正交时为 0.0，完全重合时为 1.0，直接决定子空间衰减对老任务 B 的连带扰动大小！）
      - raw_top1_principal_cos / centered_top1_principal_cos: 两任务主子空间最大主夹角余弦
    """
    xa = np.atleast_2d(np.asarray(feats_a, dtype=np.float64))
    xb = np.atleast_2d(np.asarray(feats_b, dtype=np.float64))
    if xa.shape[1] != xb.shape[1] or xa.shape[0] < 2 or xb.shape[0] < 2:
        raise ValueError(
            f"measure_task_subspace_overlap 失败：收到形状 feats_a={xa.shape}, feats_b={xb.shape}，"
            "预期列数相同且样本数均 >= 2。"
        )

    def _stats(a_mat: np.ndarray, b_mat: np.ndarray) -> Dict[str, float]:
        an = a_mat / (np.linalg.norm(a_mat, axis=1, keepdims=True) + 1e-12)
        bn = b_mat / (np.linalg.norm(b_mat, axis=1, keepdims=True) + 1e-12)
        cos_mat = an @ bn.T
        mean_abs_cos = float(np.mean(np.abs(cos_mat)))

        # 提取两任务各自的前 subspace_rank 维正交主子空间（SVD）
        _, sa, vta = np.linalg.svd(an, full_matrices=False)
        _, sb, vtb = np.linalg.svd(bn, full_matrices=False)
        ra = min(subspace_rank, int(np.sum(sa > 1e-6 * sa[0])))
        rb = min(subspace_rank, int(np.sum(sb > 1e-6 * sb[0])))
        qa = vta[:ra].T  # (D, ra)
        qb = vtb[:rb].T  # (D, rb)

        # 任务 B 样本在任务 A 主子空间 Q_A 上的平均投影能量（即回放衰减里的平均 s_i！）
        proj_b_on_a = bn @ qa
        mean_sq_proj = float(np.mean(np.sum(proj_b_on_a * proj_b_on_a, axis=1)))
        # 主子空间最大主夹角余弦（svd(Q_A^T Q_B) 最大奇异值）
        top1_pcos = float(np.linalg.svd(qa.T @ qb, compute_uv=False)[0]) if (ra > 0 and rb > 0) else 0.0
        return {
            "mean_abs_cos": round(mean_abs_cos, 4),
            "mean_sq_proj_b_on_a": round(mean_sq_proj, 4),
            "top1_principal_cos": round(top1_pcos, 4),
        }

    raw_s = _stats(xa, xb)
    joint_mean = np.mean(np.concatenate([xa, xb], axis=0), axis=0, keepdims=True)
    cen_s = _stats(xa - joint_mean, xb - joint_mean)
    return {
        "raw_mean_abs_cos": raw_s["mean_abs_cos"],
        "raw_mean_sq_proj_b_on_a": raw_s["mean_sq_proj_b_on_a"],
        "raw_top1_principal_cos": raw_s["top1_principal_cos"],
        "centered_mean_abs_cos": cen_s["mean_abs_cos"],
        "centered_mean_sq_proj_b_on_a": cen_s["mean_sq_proj_b_on_a"],
        "centered_top1_principal_cos": cen_s["top1_principal_cos"],
    }


def compute_roc_auc(pos_scores: Sequence[float] | np.ndarray, neg_scores: Sequence[float] | np.ndarray) -> float:
    """
    计算精确 Mann-Whitney U 形式 ROC-AUC（区分正样本得分是否高于负样本得分）。
    用于物理漂移检测与任务子空间区分度评估，避免各脚本重复手写。
    """
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        raise ValueError(
            f"compute_roc_auc 失败：收到样本数 pos={pos.size}, neg={neg.size}，预期均 >= 1。"
        )
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("compute_roc_auc 失败：输入分数包含 NaN 或 Inf。")
    # 排序法计算精确 Mann-Whitney U，避免大数据量时 N_pos x N_neg 内存膨胀
    combined = np.concatenate([pos, neg], axis=0)
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n_total = combined.size
    ranks = np.empty(n_total, dtype=np.float64)
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = pos.size
    n_neg = neg.size
    rank_sum_pos = float(np.sum(ranks[:n_pos]))
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


class ProprioKinematicsResidual:
    """
    跨任务不变的纯本体感觉运动学物理残差检测器（与 VLM 视觉-语言特征严格解耦）。

    设计意图与物理原理：
      在真实 3D VLA（如 LIBERO + SimVLA）中，若把 VLM 视觉特征混入动力学预测器，切换目标物体
      会引起视觉预测误差暴涨，把“任务切换 (P4b)”误报成“物理规律漂移 (P4a)”。
      本模块仅在机械臂本体感觉空间拟合标准化岭回归一步转移 (proprio_t, action_t) -> delta_proprio：
        1. 无论抓取何种物体，只要底层物理未变，机器人关节/末端运动学规律跨任务保持不变；
        2. 对输入与目标均按名义预热期均值/标准差做标准化，避免末端位移（毫米级）与关节角速度（弧度/秒级）
           因量纲相差两个数量级而互相淹没；
        3. 仅依赖名义历史轨迹拟合，无需任务标签，零 GPU 开销。
    """

    def __init__(self, ridge_lambda: float = 5.0, min_std: float = 1e-6) -> None:
        if not math.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
            raise ValueError(
                f"ProprioKinematicsResidual.__init__ 失败：ridge_lambda={ridge_lambda!r}，预期有限正数 (> 0)。"
            )
        if not math.isfinite(min_std) or min_std <= 0.0:
            raise ValueError(
                f"ProprioKinematicsResidual.__init__ 失败：min_std={min_std!r}，预期有限正数 (> 0)。"
            )
        self.ridge_lambda = float(ridge_lambda)
        self.min_std = float(min_std)
        self._fitted = False
        self.proprio_dim: int = 0
        self.action_dim: int = 0
        self._x_mean: Optional[np.ndarray] = None
        self._x_std: Optional[np.ndarray] = None
        self._y_mean: Optional[np.ndarray] = None
        self._y_std: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None
        self.nominal_stats: Dict[str, float] = {}

    def _validate_pairs(
        self,
        proprio_t: np.ndarray,
        action_t: np.ndarray,
        proprio_next: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        p_t = np.atleast_2d(np.asarray(proprio_t, dtype=np.float64))
        a_t = np.atleast_2d(np.asarray(action_t, dtype=np.float64))
        if p_t.shape[0] != a_t.shape[0] or p_t.shape[0] < 1:
            raise ValueError(
                f"ProprioKinematicsResidual 输入条数不匹配：proprio_t={p_t.shape}, action_t={a_t.shape}。"
            )
        if not (np.all(np.isfinite(p_t)) and np.all(np.isfinite(a_t))):
            raise ValueError("ProprioKinematicsResidual 失败：proprio_t 或 action_t 包含 NaN/Inf。")
        p_next: Optional[np.ndarray] = None
        if proprio_next is not None:
            p_next = np.atleast_2d(np.asarray(proprio_next, dtype=np.float64))
            if p_next.shape != p_t.shape:
                raise ValueError(
                    f"ProprioKinematicsResidual 失败：proprio_next={p_next.shape} 与 proprio_t={p_t.shape} 形状不一致。"
                )
            if not np.all(np.isfinite(p_next)):
                raise ValueError("ProprioKinematicsResidual 失败：proprio_next 包含 NaN/Inf。")
        return p_t, a_t, p_next

    def fit(self, proprio_t: np.ndarray, action_t: np.ndarray, proprio_next: np.ndarray) -> Dict[str, float]:
        """在名义物理轨迹上拟合标准化一步运动学岭回归，并返回名义残差校准统计量。"""
        p_t, a_t, p_next = self._validate_pairs(proprio_t, action_t, proprio_next)
        assert p_next is not None
        if p_t.shape[0] < 5:
            raise ValueError(
                f"ProprioKinematicsResidual.fit 失败：收到仅 {p_t.shape[0]} 条样本，至少需要 5 条名义转移。"
            )
        x_raw = np.concatenate([p_t, a_t], axis=1)
        y_raw = p_next - p_t

        x_mean = np.mean(x_raw, axis=0)
        x_std = np.maximum(np.std(x_raw, axis=0), self.min_std)
        y_mean = np.mean(y_raw, axis=0)
        y_std = np.maximum(np.std(y_raw, axis=0), self.min_std)

        x_norm = (x_raw - x_mean) / x_std
        y_norm = (y_raw - y_mean) / y_std
        xb = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=np.float64)], axis=1)
        reg = np.eye(xb.shape[1], dtype=np.float64) * self.ridge_lambda
        reg[-1, -1] = 0.0  # 偏置项不做 L2 惩罚
        weights = np.linalg.solve(xb.T @ xb + reg, xb.T @ y_norm)

        self.proprio_dim = int(p_t.shape[1])
        self.action_dim = int(a_t.shape[1])
        self._x_mean = x_mean
        self._x_std = x_std
        self._y_mean = y_mean
        self._y_std = y_std
        self._weights = weights
        self._fitted = True

        tr_res = self.residuals(p_t, a_t, p_next)
        med = float(np.median(tr_res))
        mad = float(np.median(np.abs(tr_res - med)))
        self.nominal_stats = {
            "n_samples": float(p_t.shape[0]),
            "proprio_dim": float(self.proprio_dim),
            "action_dim": float(self.action_dim),
            "train_residual_mean": float(np.mean(tr_res)),
            "train_residual_median": med,
            "train_residual_mad": mad,
            "train_residual_p95": float(np.percentile(tr_res, 95)),
        }
        return dict(self.nominal_stats)

    def _require_fitted(self, p_dim: int, a_dim: int) -> None:
        if not self._fitted or self._weights is None:
            raise RuntimeError("ProprioKinematicsResidual 尚未拟合：请先调用 fit(proprio_t, action_t, proprio_next)。")
        if p_dim != self.proprio_dim or a_dim != self.action_dim:
            raise ValueError(
                f"ProprioKinematicsResidual 维度不匹配：收到 proprio_dim={p_dim}, action_dim={a_dim}，"
                f"预期拟合维度 proprio_dim={self.proprio_dim}, action_dim={self.action_dim}。"
            )

    def predict_delta(self, proprio_t: np.ndarray, action_t: np.ndarray) -> np.ndarray:
        """预测物理原尺度下的下一步本体感觉变化量 delta_proprio_hat。"""
        p_t, a_t, _ = self._validate_pairs(proprio_t, action_t)
        self._require_fitted(p_t.shape[1], a_t.shape[1])
        assert self._x_mean is not None and self._x_std is not None
        assert self._y_mean is not None and self._y_std is not None and self._weights is not None
        x_raw = np.concatenate([p_t, a_t], axis=1)
        x_norm = (x_raw - self._x_mean) / self._x_std
        xb = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=np.float64)], axis=1)
        y_pred_norm = xb @ self._weights
        return y_pred_norm * self._y_std + self._y_mean

    def residuals(self, proprio_t: np.ndarray, action_t: np.ndarray, proprio_next: np.ndarray) -> np.ndarray:
        """计算标准化本体感觉空间的一步 L2 物理残差序列 e_kin_t。"""
        p_t, a_t, p_next = self._validate_pairs(proprio_t, action_t, proprio_next)
        assert p_next is not None
        self._require_fitted(p_t.shape[1], a_t.shape[1])
        assert self._y_mean is not None and self._y_std is not None
        pred_delta = self.predict_delta(p_t, a_t)
        true_delta = p_next - p_t
        diff_norm = (pred_delta - true_delta) / self._y_std
        return np.linalg.norm(diff_norm, axis=1)

    @staticmethod
    def windowed_residuals(
        residuals: Sequence[float] | np.ndarray,
        ep_ids: Optional[Sequence[int] | np.ndarray] = None,
        window: int = 10,
    ) -> np.ndarray:
        """按回合边界做滑窗均值（绝不跨回合混算），用于降低单步测量抖动、贴合在线滞回/CUSUM 分诊。"""
        res = np.asarray(residuals, dtype=np.float64).reshape(-1)
        if window < 1:
            raise ValueError(f"windowed_residuals 失败：window={window} 须为正整数。")
        if res.size == 0:
            raise ValueError("windowed_residuals 失败：residuals 为空。")
        if ep_ids is None:
            ids = np.zeros(res.size, dtype=np.int64)
        else:
            ids = np.asarray(ep_ids, dtype=np.int64).reshape(-1)
            if ids.size != res.size:
                raise ValueError(f"windowed_residuals 失败：ep_ids 长度 {ids.size} 与 residuals 长度 {res.size} 不一致。")
        out: List[float] = []
        uniq_ids = list(dict.fromkeys(ids.tolist()))
        for eid in uniq_ids:
            seg = res[ids == eid]
            if seg.size < window:
                out.append(float(np.mean(seg)))
            else:
                cs = np.cumsum(np.insert(seg, 0, 0.0))
                rm = (cs[window:] - cs[:-window]) / float(window)
                out.extend(rm.tolist())
        return np.asarray(out, dtype=np.float64)


class WhitenedSubspaceProjector:
    """
    无监督主成分截断正则白化投影器（零任务标签，输出严格满足 ||z||_2 <= 1）。

    设计意图与 3D 实证来源：
      在真实 3D 操作基准（如 LIBERO-Object）中，多个任务共享同一张桌子、相同物体和相似机械臂抬放轨迹，
      前几个公共背景/动作主成分往往占据 >70% 的原始特征方差；仅减掉全局均值（只去 1 维）仍会导致
      不同任务的子空间投影重叠偏高。
      本投影器仅利用名义预热期未标注特征 X_bg 拟合协方差主成分：
        1. 截断保留前 n_components 维信号主方向（避免把几百维零方差噪声放大）；
        2. 沿保留主方向除以 sqrt(eig_k + eps) 做正则白化，把公共桌面/机械臂主方差压平到同一尺度；
        3. 逐样本做单位球归一化，严格满足定理 1 所有前提，可直接输入 LatentSurpriseTriage 与子空间回放池。
    """

    def __init__(self, n_components: int = 24, eps: float = 0.1) -> None:
        if n_components < 1:
            raise ValueError(f"WhitenedSubspaceProjector.__init__ 失败：n_components={n_components} 须 >= 1。")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"WhitenedSubspaceProjector.__init__ 失败：eps={eps!r} 须为有限正数 (> 0)。")
        self.n_components = int(n_components)
        self.eps = float(eps)
        self._fitted = False
        self.in_dim: int = 0
        self.out_dim: int = 0
        self._mean: Optional[np.ndarray] = None
        self._v_top: Optional[np.ndarray] = None
        self._inv_sqrt_eig: Optional[np.ndarray] = None

    def fit(self, bg_feats: np.ndarray) -> Dict[str, float]:
        """用未标注的名义背景特征矩阵拟合截断白化基（严禁传入测试集特征以防泄漏）。"""
        x = np.atleast_2d(np.asarray(bg_feats, dtype=np.float64))
        if x.shape[0] < 3 or x.shape[1] < 2:
            raise ValueError(
                f"WhitenedSubspaceProjector.fit 失败：收到形状 {x.shape}，预期样本数 >= 3 且特征维 >= 2。"
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("WhitenedSubspaceProjector.fit 失败：输入特征包含 NaN/Inf。")

        mu = np.mean(x, axis=0)
        xc = x - mu[None, :]
        _, s_vals, vt = np.linalg.svd(xc, full_matrices=False)
        eig_vals = (s_vals * s_vals) / float(x.shape[0])
        total_var = float(np.sum(eig_vals)) + 1e-12

        # 有效主成分数不超过样本自由度 (N - 1) 与特征维度
        d_eff = min(self.n_components, max(1, x.shape[0] - 1), x.shape[1], vt.shape[0])
        self._mean = mu
        self._v_top = vt[:d_eff].T  # (in_dim, d_eff)
        self._inv_sqrt_eig = 1.0 / np.sqrt(eig_vals[:d_eff] + self.eps)
        self.in_dim = int(x.shape[1])
        self.out_dim = int(d_eff)
        self._fitted = True

        return {
            "n_samples": float(x.shape[0]),
            "in_dim": float(self.in_dim),
            "out_dim": float(self.out_dim),
            "eps": float(self.eps),
            "explained_var_ratio": float(np.sum(eig_vals[:d_eff]) / total_var),
        }

    def transform(self, feats: np.ndarray) -> np.ndarray:
        """将原始特征映射至截断白化单位球隐空间（严格满足 ||z||_2 <= 1）。"""
        if not self._fitted or self._mean is None or self._v_top is None or self._inv_sqrt_eig is None:
            raise RuntimeError("WhitenedSubspaceProjector 尚未拟合：请先调用 fit(bg_feats)。")
        arr = np.asarray(feats, dtype=np.float64)
        single = arr.ndim == 1
        x = np.atleast_2d(arr)
        if x.shape[1] != self.in_dim:
            raise ValueError(
                f"WhitenedSubspaceProjector.transform 维度不匹配：收到 {x.shape[1]}，预期 {self.in_dim}。"
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("WhitenedSubspaceProjector.transform 失败：输入特征包含 NaN/Inf。")

        z = ((x - self._mean[None, :]) @ self._v_top) * self._inv_sqrt_eig[None, :]
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        # 零向量保持零向量，其余严格单位化落于单位球内
        z_unit = np.where(norms > 1e-12, z / np.maximum(norms, 1e-12), 0.0)
        return z_unit[0] if single else z_unit

    def extract_subspace_basis(self, feats: np.ndarray, rank: int = 8) -> np.ndarray:
        """在截断白化空间内对触发窗口特征做 SVD，返回前 rank 维标准正交基 Q (out_dim, r_eff)。"""
        if rank < 1:
            raise ValueError(f"extract_subspace_basis 失败：rank={rank} 须 >= 1。")
        z = np.atleast_2d(self.transform(feats))
        if z.shape[0] < 1:
            raise ValueError("extract_subspace_basis 失败：输入特征为空。")
        _, s_vals, vt = np.linalg.svd(z, full_matrices=False)
        if s_vals.size == 0 or s_vals[0] <= 1e-12:
            return np.zeros((self.out_dim, 0), dtype=np.float64)
        r_eff = min(rank, int(np.sum(s_vals > 1e-6 * s_vals[0])))
        return vt[:r_eff].T

    def evaluate_heldout_selectivity(
        self,
        target_basis_feats: np.ndarray,
        target_eval_feats: np.ndarray,
        other_eval_feats: np.ndarray,
        rank: int = 8,
    ) -> Dict[str, float]:
        """
        严格在留出样本上评估“目标任务子空间覆盖率 s_target”与“其他未变任务误伤率 s_other”。
        理想局部定向遗忘要求：s_target 高、s_other 低、selectivity_ratio 大、roc_auc 接近 1。
        """
        q_target = self.extract_subspace_basis(target_basis_feats, rank=rank)
        z_target = np.atleast_2d(self.transform(target_eval_feats))
        z_other = np.atleast_2d(self.transform(other_eval_feats))
        s_target = np.sum((z_target @ q_target) ** 2, axis=1)
        s_other = np.sum((z_other @ q_target) ** 2, axis=1)
        mean_t = float(np.mean(s_target))
        mean_o = float(np.mean(s_other))
        return {
            "rank_effective": float(q_target.shape[1]),
            "s_target_eval": round(mean_t, 4),
            "s_other_eval": round(mean_o, 4),
            "selectivity_ratio": round(mean_t / (mean_o + 1e-9), 4),
            "gap": round(mean_t - mean_o, 4),
            "roc_auc": round(compute_roc_auc(s_target, s_other), 4),
        }
