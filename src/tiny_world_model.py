"""
轻量纯 NumPy 可微隐空间世界模型、策略头与 Dreamer 风格梦境微调器。

职责：在纯 CPU 上实现零黑箱、毫秒级的在线连续控制学习部件：
  1) 隐空间动力学头 f_dyn(z, a) -> delta_z_hat（2 隐层 SiLU MLP，对齐 DreamerV3/TD-MPC2 风格）；
  2) 状态奖励预测头 f_rew(z_next) -> r_hat（与动力学头分离，确保任务漂移时可保持动力学不动）；
  3) 连续动作策略头 pi_theta(z) -> a in [-1, 1]^da；
  4) 沿想象轨迹反向传播的梦境策略微调（Analytic BPTT）与无模型真机加权回归（AWR）；
  5) 对照组 EWC 所需的对角 Fisher 信息矩阵估计与权重正则惩罚。
调用方：benchmarks/bench_2d_cpu.py、tests/test_latent_triage.py。
不负责：环境仿真、分诊触发判断或统计检验。
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import numpy as np


def _silu_forward(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """SiLU 激活（x * sigmoid(x)）：在原点具非零二阶曲率，避免 tanh 零偏置鞍点导致二次奖励拟合缓慢。"""
    xc = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return x * sig, sig


def _silu_deriv(x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """SiLU 精确导数：d/dx [x * sig(x)] = sig(x) * (1 + x * (1 - sig(x)))。"""
    return sig * (1.0 + x * (1.0 - sig))


class TinyAdamMLP:
    """
    两隐层 SiLU MLP（支持 Adam 优化、输入梯度反传与可选 EWC 二次惩罚）。

    前向：
      h1 = SiLU(x @ W1 + b1)
      h2 = SiLU(h1 @ W2 + b2)
      y_raw = h2 @ W3 + b3
      y = tanh(y_raw) if out_tanh else y_raw
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        out_tanh: bool = False,
        lr: float = 4e-3,
        weight_decay: float = 1e-4,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.out_tanh = bool(out_tanh)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

        gen = np.random.default_rng(0) if rng is None else rng
        self.params: Dict[str, np.ndarray] = self._init_params(gen)
        self._m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t: int = 0

        # EWC 锚点与对角 Fisher 信息（默认关闭，仅 EWC 对照组激活）
        self.ewc_anchor: Optional[Dict[str, np.ndarray]] = None
        self.ewc_fisher: Optional[Dict[str, np.ndarray]] = None
        self.ewc_lambda: float = 0.0

    def _init_params(self, gen: np.random.Generator) -> Dict[str, np.ndarray]:
        """He/Kaiming 尺度初始化，适合 SiLU 激活并保持输出层初期温和。"""
        s1 = np.sqrt(2.0 / self.in_dim)
        s2 = np.sqrt(2.0 / self.hidden_dim)
        s3 = np.sqrt(1.0 / self.hidden_dim) * 0.5
        return {
            "W1": gen.normal(0.0, s1, size=(self.in_dim, self.hidden_dim)),
            "b1": gen.uniform(-0.15, 0.15, size=self.hidden_dim),
            "W2": gen.normal(0.0, s2, size=(self.hidden_dim, self.hidden_dim)),
            "b2": gen.uniform(-0.15, 0.15, size=self.hidden_dim),
            "W3": gen.normal(0.0, s3, size=(self.hidden_dim, self.out_dim)),
            "b3": np.zeros(self.out_dim, dtype=np.float64),
        }

    def clone(self) -> "TinyAdamMLP":
        """深拷贝整个网络参数与优化器状态（用于共享检查点分叉和固定参考预测器）。"""
        return copy.deepcopy(self)

    def reset_weights(self, rng: np.random.Generator) -> None:
        """重新随机初始化权重并清空优化器动量（供 Always-Reset-WM 等对照组使用）。"""
        self.params = self._init_params(rng)
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def forward_with_cache(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """前向计算并缓存各层中间量，供精确反向传播使用。"""
        x_2d = np.atleast_2d(np.asarray(x, dtype=np.float64))
        pre1 = x_2d @ self.params["W1"] + self.params["b1"]
        h1, sig1 = _silu_forward(pre1)
        pre2 = h1 @ self.params["W2"] + self.params["b2"]
        h2, sig2 = _silu_forward(pre2)
        y_raw = h2 @ self.params["W3"] + self.params["b3"]
        y = np.tanh(y_raw) if self.out_tanh else y_raw
        return y, (x_2d, pre1, h1, sig1, pre2, h2, sig2, y)

    def forward(self, x: np.ndarray) -> np.ndarray:
        y, _ = self.forward_with_cache(x)
        return y

    def backward(
        self,
        grad_y: np.ndarray,
        cache: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        compute_param_grads: bool = True,
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """
        根据上游梯度 dL/dy 反传计算：
          - grad_x = dL/dx（供梦境轨迹跨时间步链式反传）；
          - 可选 param_grads = {W1, b1, W2, b2, W3, b3} 的梯度。
        """
        x_2d, pre1, h1, sig1, pre2, h2, sig2, y = cache
        gy = np.atleast_2d(np.asarray(grad_y, dtype=np.float64))
        if self.out_tanh:
            gy = gy * (1.0 - y * y)

        dh2 = gy @ self.params["W3"].T
        dpre2 = dh2 * _silu_deriv(pre2, sig2)
        dh1 = dpre2 @ self.params["W2"].T
        dpre1 = dh1 * _silu_deriv(pre1, sig1)
        grad_x = dpre1 @ self.params["W1"].T

        if not compute_param_grads:
            return grad_x, None

        grads = {
            "W3": h2.T @ gy,
            "b3": np.sum(gy, axis=0),
            "W2": h1.T @ dpre2,
            "b2": np.sum(dpre2, axis=0),
            "W1": x_2d.T @ dpre1,
            "b1": np.sum(dpre1, axis=0),
        }
        return grad_x, grads

    def apply_grads(self, grads: Dict[str, np.ndarray], grad_clip: float = 5.0) -> None:
        """执行带梯度裁剪、权重衰减与可选 EWC 正则的 Adam 参数更新。"""
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        eff_grads: Dict[str, np.ndarray] = {}
        total_sq = 0.0
        for k, p in self.params.items():
            g = grads[k] + self.weight_decay * p
            if self.ewc_lambda > 0.0 and self.ewc_anchor is not None and self.ewc_fisher is not None:
                g = g + self.ewc_lambda * self.ewc_fisher[k] * (p - self.ewc_anchor[k])
            eff_grads[k] = g
            total_sq += float(np.sum(g * g))

        norm = float(np.sqrt(total_sq))
        scale = min(1.0, grad_clip / (norm + 1e-12))

        for k, p in self.params.items():
            g = eff_grads[k] * scale
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g * g)
            m_hat = self._m[k] / (1.0 - beta1 ** self._t)
            v_hat = self._v[k] / (1.0 - beta2 ** self._t)
            self.params[k] = p - self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit_mse_step(
        self,
        x: np.ndarray,
        target: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> float:
        """单步加权均方误差拟合，返回标量损失值。"""
        y, cache = self.forward_with_cache(x)
        tgt = np.atleast_2d(np.asarray(target, dtype=np.float64))
        diff = y - tgt
        n = diff.shape[0]
        if sample_weights is None:
            w = np.ones((n, 1), dtype=np.float64) / float(n)
        else:
            w_arr = np.asarray(sample_weights, dtype=np.float64).reshape(-1, 1)
            w = w_arr / (float(np.sum(w_arr)) + 1e-12)
        loss = float(np.sum(w * np.sum(diff * diff, axis=1, keepdims=True)))
        grad_y = 2.0 * w * diff
        _, grads = self.backward(grad_y, cache, compute_param_grads=True)
        assert grads is not None
        self.apply_grads(grads)
        return loss

    def consolidate_ewc(
        self,
        x_samples: np.ndarray,
        target_samples: np.ndarray,
        ewc_lambda: float,
    ) -> None:
        """基于经验平方梯度估计对角 Fisher 信息矩阵并锁定当前权重锚点（供 EWC 对照组使用）。"""
        x_2d = np.atleast_2d(np.asarray(x_samples, dtype=np.float64))
        tgt = np.atleast_2d(np.asarray(target_samples, dtype=np.float64))
        n = x_2d.shape[0]
        fisher = {k: np.zeros_like(v) for k, v in self.params.items()}
        for i in range(n):
            y, cache = self.forward_with_cache(x_2d[i : i + 1])
            diff = y - tgt[i : i + 1]
            _, grads = self.backward(2.0 * diff, cache, compute_param_grads=True)
            assert grads is not None
            for k in fisher:
                fisher[k] += grads[k] * grads[k]
        for k in fisher:
            fisher[k] /= max(1, n)
        self.ewc_anchor = {k: v.copy() for k, v in self.params.items()}
        self.ewc_fisher = fisher
        self.ewc_lambda = float(ewc_lambda)


class LatentWorldModelAndPolicy:
    """
    组合隐空间动力学头、状态奖励预测头与连续策略头，支持：
      - predict_next(z, a) -> (z_next_hat, r_hat)
      - update_dynamics / update_reward（分离权重更新，确保 P4b 可不动动力学头）
      - dream_policy_step（Dreamer 风格沿想象轨迹精确 BPTT 更新策略）
      - awr_policy_step（无模型真实交互加权回归，用于 No-Dream 及停梦期间）
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int = 2,
        wm_hidden: int = 64,
        rew_hidden: int = 48,
        pol_hidden: int = 48,
        lr_wm: float = 4e-3,
        lr_rew: float = 5e-3,
        lr_pol: float = 3e-3,
        seed: int = 0,
    ) -> None:
        self.d = int(latent_dim)
        self.da = int(action_dim)
        rng = np.random.default_rng(seed)

        self.dyn_net = TinyAdamMLP(
            in_dim=self.d + self.da,
            hidden_dim=wm_hidden,
            out_dim=self.d,
            out_tanh=False,
            lr=lr_wm,
            weight_decay=1e-4,
            rng=rng,
        )
        self.rew_net = TinyAdamMLP(
            in_dim=self.d,
            hidden_dim=rew_hidden,
            out_dim=1,
            out_tanh=False,
            lr=lr_rew,
            weight_decay=1e-4,
            rng=rng,
        )
        self.pol_net = TinyAdamMLP(
            in_dim=self.d,
            hidden_dim=pol_hidden,
            out_dim=self.da,
            out_tanh=True,
            lr=lr_pol,
            weight_decay=5e-4,
            rng=rng,
        )

    def clone(self) -> "LatentWorldModelAndPolicy":
        return copy.deepcopy(self)

    def predict_next(self, z: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, float]:
        """预测一步后的隐状态 z_next_hat 与单步回报 r_hat。"""
        z_1d = np.asarray(z, dtype=np.float64).reshape(1, self.d)
        a_1d = np.asarray(a, dtype=np.float64).reshape(1, self.da)
        za = np.concatenate([z_1d, a_1d], axis=1)
        dz = self.dyn_net.forward(za)[0]
        z_next_hat = z_1d[0] + dz
        r_hat = float(self.rew_net.forward(z_next_hat.reshape(1, self.d))[0, 0]) - 0.06 * float(np.sum(a_1d * a_1d))
        return z_next_hat, r_hat

    def act(self, z: np.ndarray) -> np.ndarray:
        """策略前向输出连续动作 a in [-1, 1]^da。"""
        z_2d = np.asarray(z, dtype=np.float64).reshape(1, self.d)
        return self.pol_net.forward(z_2d)[0]

    def update_dynamics(
        self,
        z: np.ndarray,
        a: np.ndarray,
        z_next: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        """拟合一步隐空间位移 delta_z = z_next - z。"""
        za = np.concatenate([z, a], axis=1)
        return self.dyn_net.fit_mse_step(za, z_next - z, sample_weights=weights)

    def update_reward(
        self,
        z_next: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        """拟合状态奖励头 r_state(z_next)（剥离已知动作二次能耗项）。"""
        r_state_target = r.reshape(-1, 1) + 0.06 * np.sum(a * a, axis=1, keepdims=True)
        return self.rew_net.fit_mse_step(z_next, r_state_target, sample_weights=weights)

    def dream_policy_step(
        self,
        z_init: np.ndarray,
        horizon: int = 4,
        gamma: float = 0.92,
        sample_weights: Optional[np.ndarray] = None,
    ) -> float:
        """
        Dreamer 风格沿隐空间世界模型展开 H 步并精确反向传播（Analytic BPTT），
        最大化想象折扣回报 J_dream(theta) = E[sum_{k=0}^{H-1} gamma^k * (r_hat(z_{k+1}) - 0.06 ||a_k||^2)]。
        """
        z_curr = np.atleast_2d(np.asarray(z_init, dtype=np.float64))
        batch = z_curr.shape[0]
        if sample_weights is None:
            w = np.ones((batch, 1), dtype=np.float64) / float(batch)
        else:
            w_arr = np.asarray(sample_weights, dtype=np.float64).reshape(-1, 1)
            w = w_arr / (float(np.sum(w_arr)) + 1e-12)

        act_cost = 0.06
        caches = []
        total_dream_return = np.zeros((batch, 1), dtype=np.float64)
        for k in range(horizon):
            a_k, pol_cache = self.pol_net.forward_with_cache(z_curr)
            za_k = np.concatenate([z_curr, a_k], axis=1)
            dz_k, dyn_cache = self.dyn_net.forward_with_cache(za_k)
            z_next = z_curr + dz_k
            r_k, rew_cache = self.rew_net.forward_with_cache(z_next)
            total_dream_return += (gamma ** k) * (r_k - act_cost * np.sum(a_k * a_k, axis=1, keepdims=True))
            caches.append((pol_cache, dyn_cache, rew_cache, a_k))
            z_curr = z_next

        pol_grad_accum = {k: np.zeros_like(v) for k, v in self.pol_net.params.items()}
        grad_z_next = np.zeros((batch, self.d), dtype=np.float64)

        for k in range(horizon - 1, -1, -1):
            pol_cache, dyn_cache, rew_cache, a_k = caches[k]
            grad_r = -w * (gamma ** k)
            grad_z_from_rew, _ = self.rew_net.backward(grad_r, rew_cache, compute_param_grads=False)
            total_grad_z_next = grad_z_next + grad_z_from_rew

            grad_za_dyn, _ = self.dyn_net.backward(total_grad_z_next, dyn_cache, compute_param_grads=False)
            grad_z = total_grad_z_next + grad_za_dyn[:, : self.d]
            grad_a = grad_za_dyn[:, self.d :] + 2.0 * act_cost * w * (gamma ** k) * a_k

            grad_z_from_pol, step_pol_grads = self.pol_net.backward(grad_a, pol_cache, compute_param_grads=True)
            assert step_pol_grads is not None
            for pname in pol_grad_accum:
                pol_grad_accum[pname] += step_pol_grads[pname]
            grad_z_next = grad_z + grad_z_from_pol

        self.pol_net.apply_grads(pol_grad_accum)
        return float(np.sum(w * total_dream_return))

    def awr_policy_step(
        self,
        z: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        weights: Optional[np.ndarray] = None,
        beta: float = 2.5,
    ) -> float:
        """无模型真实交互策略更新（AWR），用于 No-Dream 及停梦期间。"""
        r_arr = np.asarray(r, dtype=np.float64).reshape(-1)
        base_w = np.ones_like(r_arr) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
        mean_r = float(np.sum(base_w * r_arr) / (np.sum(base_w) + 1e-12))
        std_r = float(np.sqrt(np.sum(base_w * (r_arr - mean_r) ** 2) / (np.sum(base_w) + 1e-12)) + 1e-4)
        adv = np.clip((r_arr - mean_r) / std_r, -3.0, 3.0)
        awr_w = base_w * np.exp(beta * adv)
        return self.pol_net.fit_mse_step(z, a, sample_weights=awr_w)
