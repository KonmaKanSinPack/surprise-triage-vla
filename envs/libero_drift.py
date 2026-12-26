"""
LIBERO / MuJoCo 隐蔽物理漂移包装器、本体感觉变化量提取与特征重叠度测量工具。

职责：
  1) 在不改变任何视觉渲染外观（纹理、光照、物体颜色）的前提下，运行时动态修改底层 MuJoCo
     物理参数（摩擦系数、动态物体质量）及动作执行器映射（缩放、xy 平面偏转、零点偏置），
     支持突变漂移、缓变磨损与一键恢复名义物理；
  2) 从 LIBERO 观测字典或状态向量中提取本体感觉及步间变化量 delta_proprio，
     并与冻结 VLA 视觉-语言特征融合为满足 ||z_t||_2 <= 1 的紧凑隐状态；
  3) 提供两任务冻结特征的原始/中心化余弦重叠度 rho 测量函数，供第 2 步探针直接核验定理 1 边界。
调用方：5080/4090 上的 LIBERO 信号探针与第 3 步全基线评测脚本、tests/test_libero_drift.py。
不负责：加载特定 VLA 权重、世界模型训练或统计检验。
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
    LIBERO 运行时隐蔽物理漂移配置。

    字段说明：
      - friction_scale: 接触摩擦缩放倍率（< 1.0 表示桌面/接触面变滑，如 0.15~0.35）
      - mass_scale: 动态被操控物体质量缩放倍率（> 1.0 表示物体变重，如 2.5~5.0）
      - action_gain: 机械臂前 6 维位姿动作缩放倍率（不含第 7 维夹爪开合指令）
      - action_xy_rot_deg: 末端水平 x-y 平移指令偏转角（度，模拟执行器标定偏移/磨损）
      - action_bias: 末端 (x, y, z) 平移零点漂移偏置
      - target_body_keywords: 若非空，则仅修改名称包含任一关键词的动态物体质量
      - target_geom_keywords: 若非空，则仅修改名称包含任一关键词的几何体摩擦（空则缩放全部有效接触几何体）
    """

    friction_scale: float = 1.0
    mass_scale: float = 1.0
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
        self._active_spec: LiberoPhysicsDriftSpec = LiberoPhysicsDriftSpec()
        self._last_applied_report: Dict[str, Any] = {"modified_geoms": 0, "modified_bodies": 0}

        if drift_spec is not None:
            self.set_physics_drift(drift_spec)

    def _refresh_nominal_snapshot(self) -> None:
        """在 reset 后重新捕获底层 sim 引用与名义物理快照。"""
        self.sim = _resolve_mujoco_sim(self.env)
        self._nominal_geom_friction = np.array(self.sim.model.geom_friction, dtype=np.float64, copy=True)
        self._nominal_body_mass = np.array(self.sim.model.body_mass, dtype=np.float64, copy=True)

    def _apply_mujoco_params(self, spec: LiberoPhysicsDriftSpec) -> Dict[str, Any]:
        """在名义物理快照基础上幂等施加当前物理漂移规格，避免重复累乘。"""
        model = self.sim.model
        # 先从名义快照恢复，保证多次调用 set_physics_drift 严格幂等
        model.geom_friction[:] = self._nominal_geom_friction
        model.body_mass[:] = self._nominal_body_mass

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

        # 刷新 MuJoCo 派生动力学量（兼容不同版本 bindings）
        if hasattr(self.sim, "forward") and callable(self.sim.forward):
            self.sim.forward()

        report = {
            "friction_scale": spec.friction_scale,
            "mass_scale": spec.mass_scale,
            "action_gain": spec.action_gain,
            "action_xy_rot_deg": spec.action_xy_rot_deg,
            "action_bias": list(spec.action_bias),
            "modified_geoms": len(modified_geoms),
            "modified_bodies": len(modified_bodies),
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
    ) -> Dict[str, Any]:
        """在当前生效漂移基础上叠加一步缓变磨损（例如每局摩擦乘 0.90、偏转角加 5 度）。"""
        nxt = LiberoPhysicsDriftSpec(
            friction_scale=max(0.05, self._active_spec.friction_scale * friction_mult),
            mass_scale=min(20.0, max(0.1, self._active_spec.mass_scale * mass_mult)),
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
