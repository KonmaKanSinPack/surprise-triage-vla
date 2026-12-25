"""
2D 连续物理双漂移推物环境（纯 CPU，用于快速证伪与机理验证）。

职责：提供一个物理清晰、可运行时暗改摩擦/质量/执行器增益或目标位置的 2D 连续控制环境，
并模拟“冻结视觉-语言骨干 + 可选本体感觉变化量”的归一化隐空间输出 z_t（||z_t||_2 <= 1）。
调用方：benchmarks/bench_2d_cpu.py、tests/test_latent_triage.py。
不负责：世界模型训练、策略学习、分诊决策或统计检验。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PhysicsParams:
    """单个任务工位的底层物理参数，运行时暗中修改不会改变冻结视觉上下文。"""

    mass: float = 1.0
    friction: float = 2.2
    gain: float = 1.0
    act_angle_deg: float = 0.0
    process_noise: float = 0.008

    def validate(self) -> None:
        """校验物理参数合法性，出错时给出字段、实收值与预期范围。"""
        if self.mass <= 0.0 or not math.isfinite(self.mass):
            raise ValueError(
                f"PhysicsParams.validate 失败：字段 mass 收到 {self.mass!r}，"
                "预期有限正数 (> 0)；请检查质量漂移配置；未产生环境状态副作用。"
            )
        if self.friction < 0.0 or not math.isfinite(self.friction):
            raise ValueError(
                f"PhysicsParams.validate 失败：字段 friction 收到 {self.friction!r}，"
                "预期有限非负数 (>= 0)；请检查摩擦阻尼配置；未产生环境状态副作用。"
            )
        if self.gain <= 0.0 or not math.isfinite(self.gain):
            raise ValueError(
                f"PhysicsParams.validate 失败：字段 gain 收到 {self.gain!r}，"
                "预期有限正数 (> 0)；请检查执行器增益配置；未产生环境状态副作用。"
            )
        if not math.isfinite(self.act_angle_deg):
            raise ValueError(
                f"PhysicsParams.validate 失败：字段 act_angle_deg 收到 {self.act_angle_deg!r}，"
                "预期有限实数角度；未产生环境状态副作用。"
            )
        if self.process_noise < 0.0 or not math.isfinite(self.process_noise):
            raise ValueError(
                f"PhysicsParams.validate 失败：字段 process_noise 收到 {self.process_noise!r}，"
                "预期有限非负数 (>= 0)；未产生环境状态副作用。"
            )


@dataclass
class TaskSpec:
    """单个操控任务工位的初始设定（视觉子空间、目标位置与物理参数）。"""

    task_id: str
    goal: np.ndarray
    init_center: np.ndarray
    physics: PhysicsParams


def _build_correlated_subspaces(
    latent_dim: int,
    feat_dim: int,
    overlap: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造任务 A 与任务 B 两个维度为 (latent_dim, feat_dim) 的正交列基矩阵 (B_A, B_B)，
    满足：
      1) B_A^T B_A = I, B_B^T B_B = I（各自保距，避免单任务内信号变形）；
      2) B_A^T B_B = overlap * I（精确控制两任务特征空间的余弦重叠度 rho，便于对照定理 1 边界）。

    注意：要同时容纳两套正交子空间，需要 latent_dim >= 2 * feat_dim。
    """
    if not (0.0 <= overlap <= 1.0):
        raise ValueError(
            f"_build_correlated_subspaces 失败：字段 task_overlap 收到 {overlap!r}，"
            "预期位于 [0.0, 1.0]；未产生副作用。"
        )
    if latent_dim < 2 * feat_dim:
        raise ValueError(
            f"_build_correlated_subspaces 失败：latent_dim={latent_dim} 小于 2 * feat_dim={2 * feat_dim}，"
            "无法在隐空间中构造可精确控制重叠度的两套无失真子空间；"
            "请将 latent_dim 调大至至少 2 * feat_dim；未产生副作用。"
        )
    # 采样一组随机标准正交基 Q（d x d），取前 feat_dim 列为 U_A，紧接着 feat_dim 列为正交补 U_perp
    mat = rng.normal(size=(latent_dim, latent_dim))
    q_mat, _ = np.linalg.qr(mat)
    u_a = q_mat[:, :feat_dim]
    u_perp = q_mat[:, feat_dim : 2 * feat_dim]
    # 线性组合使 B_B 的每一列与 B_A 对应列的内积精确等于 overlap，且列间保持正交单位长
    ortho_weight = math.sqrt(max(0.0, 1.0 - overlap * overlap))
    b_a = u_a.copy()
    b_b = overlap * u_a + ortho_weight * u_perp
    return b_a, b_b


class Push2DDriftEnv:
    """
    支持多任务、暗中物理漂移（突变与缓变磨损）和暗中任务目标漂移的 2D 连续推物环境。

    物理步骤说明（每步步长 dt = 0.20）：
      1. 将动作 a in [-1, 1]^2 按执行器偏转角 act_angle_deg 旋转并乘增益 gain 得到有效推力 a_eff；
      2. 速度按半隐式欧拉更新：v_{t+1} = clip((1 - friction * dt) * v_t + (dt / mass) * a_eff + noise)；
      3. 位置更新：p_{t+1} = clip(p_t + dt * v_{t+1})；
      4. 将冻结视觉上下文 + 物体当前位置 + （可选）本体感觉变化量编码进归一化隐状态 z_{t+1}（||z||_2 <= 1）。

    隐蔽漂移设计原则：
      - P4a 物理漂移只改 mass/friction/gain/act_angle_deg，绝不改动任务编码基 B_k 或目标提示；
      - P4b 任务漂移只改真实目标位置 goal，物理参数和编码基 B_k 均保持不变。
    """

    # 编码输入固定为 8 维特征：[上下文锚点(1), 位置(2), 速度(2), 位移差(2), 速度差(1标量或拆分)]
    # 为了让视觉观测与本体感觉变化量完全解耦，这里采用 8 维物理特征：
    # [ctx_bias(1), pos_x, pos_y, vel_x, vel_y, dpos_x, dpos_y, dvel_norm]
    RAW_FEAT_DIM = 8

    def __init__(
        self,
        latent_dim: int = 16,
        task_overlap: float = 0.0,
        use_delta_proprio: bool = True,
        dt: float = 0.20,
        max_steps: int = 15,
        goal_radius: float = 0.26,
        seed: int = 0,
    ) -> None:
        if latent_dim < 2 * self.RAW_FEAT_DIM:
            raise ValueError(
                f"Push2DDriftEnv.__init__ 失败：latent_dim={latent_dim}，"
                f"预期 >= {2 * self.RAW_FEAT_DIM} 以容纳双任务特征子空间；未创建环境。"
            )
        if dt <= 0.0 or max_steps <= 0 or goal_radius <= 0.0:
            raise ValueError(
                f"Push2DDriftEnv.__init__ 失败：收到 dt={dt!r}, max_steps={max_steps!r}, "
                f"goal_radius={goal_radius!r}，预期均为正数；未创建环境。"
            )

        self.latent_dim = int(latent_dim)
        self.task_overlap = float(task_overlap)
        self.use_delta_proprio = bool(use_delta_proprio)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.goal_radius = float(goal_radius)
        self.rng = np.random.default_rng(seed)

        # 冻结骨干编码子空间在环境初始化时固定，整个生命周期绝不漂移（对应论文冻结 VLA 骨干前提）
        basis_a, basis_b = _build_correlated_subspaces(
            latent_dim=self.latent_dim,
            feat_dim=self.RAW_FEAT_DIM,
            overlap=self.task_overlap,
            rng=np.random.default_rng(seed + 10007),
        )
        self._bases: Dict[str, np.ndarray] = {"task_A": basis_a, "task_B": basis_b}

        # 任务 A 与任务 B 的初始配置：目标对称分布在工作区内部，避免单侧边界采样偏置
        self._tasks: Dict[str, TaskSpec] = {
            "task_A": TaskSpec(
                task_id="task_A",
                goal=np.array([0.35, 0.25], dtype=np.float64),
                init_center=np.array([-0.35, -0.25], dtype=np.float64),
                physics=PhysicsParams(mass=1.0, friction=2.2, gain=2.4, act_angle_deg=0.0, process_noise=0.008),
            ),
            "task_B": TaskSpec(
                task_id="task_B",
                goal=np.array([-0.35, -0.25], dtype=np.float64),
                init_center=np.array([0.35, 0.25], dtype=np.float64),
                physics=PhysicsParams(mass=1.05, friction=2.3, gain=2.3, act_angle_deg=0.0, process_noise=0.008),
            ),
        }
        # 保留初始配置快照，便于外部排查或重置对比
        self._initial_tasks = copy.deepcopy(self._tasks)

        # 运行时状态变量
        self.current_task_id: str = "task_A"
        self.pos: np.ndarray = np.zeros(2, dtype=np.float64)
        self.vel: np.ndarray = np.zeros(2, dtype=np.float64)
        self.last_dpos: np.ndarray = np.zeros(2, dtype=np.float64)
        self.last_dvel_norm: float = 0.0
        self.step_count: int = 0

    def _check_task_id(self, task_id: str) -> TaskSpec:
        if task_id not in self._tasks:
            raise KeyError(
                f"Push2DDriftEnv 任务查找失败：收到未知 task_id={task_id!r}，"
                f"可用任务为 {sorted(self._tasks.keys())}；未产生状态副作用。"
            )
        return self._tasks[task_id]

    def get_task_spec(self, task_id: str) -> TaskSpec:
        """返回任务配置的深拷贝，避免外部误改内部状态。"""
        return copy.deepcopy(self._check_task_id(task_id))

    def apply_physics_drift(self, task_id: str, new_physics: PhysicsParams) -> None:
        """
        P4a 突变物理漂移：仅替换底层物理参数，不改变冻结视觉编码基与目标位置。
        """
        spec = self._check_task_id(task_id)
        new_physics.validate()
        spec.physics = copy.deepcopy(new_physics)

    def apply_gradual_wear(
        self,
        task_id: str,
        delta_mass: float = 0.0,
        delta_friction: float = 0.0,
        delta_gain: float = 0.0,
        delta_angle_deg: float = 0.0,
    ) -> PhysicsParams:
        """
        P4a 缓变磨损漂移：在当前物理参数基础上施加小幅增量，用于检验累积残差监测。
        """
        spec = self._check_task_id(task_id)
        candidate = PhysicsParams(
            mass=max(0.2, spec.physics.mass + delta_mass),
            friction=max(0.05, spec.physics.friction + delta_friction),
            gain=max(0.2, spec.physics.gain + delta_gain),
            act_angle_deg=spec.physics.act_angle_deg + delta_angle_deg,
            process_noise=spec.physics.process_noise,
        )
        candidate.validate()
        spec.physics = candidate
        return copy.deepcopy(candidate)

    def apply_task_drift(self, task_id: str, new_goal: np.ndarray) -> None:
        """
        P4b 隐蔽任务/目标漂移：底层物理参数完全不动，仅暗中修改目标位置。
        """
        spec = self._check_task_id(task_id)
        goal_arr = np.asarray(new_goal, dtype=np.float64)
        if goal_arr.shape != (2,) or not np.all(np.isfinite(goal_arr)):
            raise ValueError(
                f"Push2DDriftEnv.apply_task_drift 失败：new_goal 收到形状 {goal_arr.shape}、值 {goal_arr!r}，"
                "预期形状为 (2,) 的有限浮点向量；未修改环境。"
            )
        spec.goal = goal_arr.copy()

    def encode_state(
        self,
        task_id: str,
        pos: np.ndarray,
        vel: np.ndarray,
        dpos: np.ndarray,
        dvel_norm: float,
    ) -> np.ndarray:
        """
        将原始物理观测编码进归一化隐状态 z_t in R^d（严格满足 ||z_t||_2 <= 1）。

        设计要点：
          - 静态视觉分量包含上下文常数偏置与物体当前位置 pos（桌面变滑或物体变重时，单帧静态位置看不出差异）；
          - 本体感觉变化量分量包含速度 vel、上一步实际位移 dpos 以及速度变化幅值 dvel_norm；
          - 当 use_delta_proprio=False（消融模式）时，仅屏蔽本体感觉瞬态变化分量，只留静态位置与视觉上下文。
        """
        basis = self._bases[task_id]
        if self.use_delta_proprio:
            # 缩放系数保证位置表征占主导（便于准确学出目标凹峰），同时步间速度/位移变化量对物理漂移保持高信噪比
            raw = np.array(
                [
                    0.35,                # 冻结视觉-语言场景上下文锚点
                    0.45 * pos[0],       # 视觉可见：物体 x 位置
                    0.45 * pos[1],       # 视觉可见：物体 y 位置
                    0.20 * vel[0],       # 本体感觉：速度 x
                    0.20 * vel[1],       # 本体感觉：速度 y
                    0.75 * dpos[0],      # 本体感觉变化量：上一步实际位移 x
                    0.75 * dpos[1],      # 本体感觉变化量：上一步实际位移 y
                    0.20 * dvel_norm,    # 本体感觉变化量：速度突变幅值
                ],
                dtype=np.float64,
            )
        else:
            # 纯视觉静态消融：屏蔽速度与步间本体感觉变化量，只保留场景锚点与静态位置
            raw = np.array(
                [
                    0.35,
                    0.45 * pos[0],
                    0.45 * pos[1],
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
        z = basis @ raw
        norm = float(np.linalg.norm(z))
        # 严格归一化到单位球内 ||z||_2 <= 1，满足定理 1 的特征有界前提
        if norm > 1.0:
            z = z / norm
        return z

    def reset(self, task_id: str = "task_A", init_jitter: float = 0.85) -> Tuple[np.ndarray, Dict[str, object]]:
        """
        开始新一局操控，返回初始隐状态 z_0 与状态信息。
        当 init_jitter > 0 时，在工作桌面 [-init_jitter, init_jitter]^2 上采样初始位置，
        且确保开局距目标至少 0.42（不白送分），迫使策略真正学会四面八方的闭环推进与刹车。
        """
        spec = self._check_task_id(task_id)
        self.current_task_id = task_id
        if init_jitter <= 0.0:
            self.pos = spec.init_center.copy()
        else:
            pos = spec.init_center.copy()
            for _ in range(30):
                cand = self.rng.uniform(-init_jitter, init_jitter, size=2)
                if float(np.linalg.norm(cand - spec.goal)) >= 0.42:
                    pos = cand
                    break
            self.pos = np.clip(pos, -1.0, 1.0)
        self.vel = np.zeros(2, dtype=np.float64)
        self.last_dpos = np.zeros(2, dtype=np.float64)
        self.last_dvel_norm = 0.0
        self.step_count = 0
        z0 = self.encode_state(task_id, self.pos, self.vel, self.last_dpos, self.last_dvel_norm)
        dist = float(np.linalg.norm(self.pos - spec.goal))
        return z0, {
            "task_id": task_id,
            "pos": self.pos.copy(),
            "vel": self.vel.copy(),
            "goal": spec.goal.copy(),
            "dist_to_goal": dist,
            "success": dist <= self.goal_radius,
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        """
        在当前任务工位执行一步连续动作 a in [-1, 1]^2，返回 (z_next, reward, done, info)。
        """
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (2,) or not np.all(np.isfinite(act)):
            raise ValueError(
                f"Push2DDriftEnv.step 失败：action 收到形状 {act.shape}、值 {act!r}，"
                "预期形状为 (2,) 的有限向量；未推进环境状态。"
            )
        act_clipped = np.clip(act, -1.0, 1.0)
        spec = self._tasks[self.current_task_id]
        phys = spec.physics

        # 1. 执行器偏转与增益映射
        theta = math.radians(phys.act_angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
        a_eff = phys.gain * (rot @ act_clipped)

        # 2. 半隐式欧拉物理更新（含阻尼、质量与过程噪声）
        prev_pos = self.pos.copy()
        prev_vel = self.vel.copy()
        damping = max(0.0, 1.0 - phys.friction * self.dt)
        noise = self.rng.normal(0.0, phys.process_noise, size=2) if phys.process_noise > 0.0 else np.zeros(2)
        next_vel = np.clip(damping * prev_vel + (self.dt / phys.mass) * a_eff + noise, -2.5, 2.5)
        raw_next_pos = prev_pos + self.dt * next_vel
        next_pos = np.clip(raw_next_pos, -1.2, 1.2)
        # 碰壁时对应轴速度清零，符合真实刚体边界碰撞物理
        hit_wall = np.abs(raw_next_pos) > 1.2
        next_vel = np.where(hit_wall, 0.0, next_vel)

        dpos = next_pos - prev_pos
        dvel_norm = float(np.linalg.norm(next_vel - prev_vel))

        self.pos = next_pos
        self.vel = next_vel
        self.last_dpos = dpos
        self.last_dvel_norm = dvel_norm
        self.step_count += 1

        # 3. 光滑凹峰密集奖励：较强二次距离势能 + 高斯中心峰 + 动作能耗
        # 超过目标继续推进时二次势能迅速拉低奖励，迫使策略在目标中心精准刹车停稳
        dist_now = float(np.linalg.norm(next_pos - spec.goal))
        reached = dist_now <= self.goal_radius
        reward = float(
            1.00 * math.exp(-3.5 * dist_now * dist_now)
            - 1.35 * (dist_now * dist_now)
            - 0.06 * float(np.dot(act_clipped, act_clipped))
        )

        done = self.step_count >= self.max_steps
        z_next = self.encode_state(self.current_task_id, next_pos, next_vel, dpos, dvel_norm)
        info: Dict[str, object] = {
            "task_id": self.current_task_id,
            "pos": next_pos.copy(),
            "vel": next_vel.copy(),
            "dpos": dpos.copy(),
            "dvel_norm": dvel_norm,
            "goal": spec.goal.copy(),
            "dist_to_goal": dist_now,
            "success": reached,
            "step": self.step_count,
        }
        return z_next, reward, done, info

    def oracle_slow_action(self, task_id: Optional[str] = None, pos: Optional[np.ndarray] = None, vel: Optional[np.ndarray] = None) -> np.ndarray:
        """
        模拟“慢规划器 / 保守真机探索控制器”在物理未知时的探测动作（仅在未知物理/高陌生度时按需调用，不偷看隐藏物理参数！）。

        说明：慢规划器只知道当前位置、速度和目标大致方向（或者在无目标信息时采用保守比例阻尼控制），
        绝不读取隐藏的 mass/friction/act_angle_deg；当遭遇执行器偏转或任务漂移时，靠在线试探和世界模型学习适应。
        """
        tid = self.current_task_id if task_id is None else task_id
        spec = self._check_task_id(tid)
        p = self.pos if pos is None else np.asarray(pos, dtype=np.float64)
        v = self.vel if vel is None else np.asarray(vel, dtype=np.float64)
        # 仅使用初始已知目标位置作为名义引导（P4b 目标暗变后名义引导也会失灵，必须靠真实奖励反馈适应！）
        nominal_goal = self._initial_tasks[tid].goal
        err = nominal_goal - p
        # 保守 PD 动作，防止陌生工况下猛冲
        raw_act = 0.8 * err - 0.35 * v
        norm = float(np.linalg.norm(raw_act))
        if norm > 0.7:
            raw_act = raw_act * (0.7 / norm)
        return np.clip(raw_act, -1.0, 1.0)
