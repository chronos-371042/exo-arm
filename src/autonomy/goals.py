"""Goal inference for shared autonomy.

The user only signals coarse directions (left/right/extend...). Given candidate
goals (object positions from perception — in this repository the simulator's
ground-truth object poses stand in for a perception system), we keep a Bayesian
posterior over which object the user is heading for:

    P(g | u_1..t) ∝ P(g) · Π exp(β · cos∠(u_k, g − x_k))

where u_k is the commanded Cartesian direction and x_k the end-effector position.
"""
from __future__ import annotations

import numpy as np


class GoalInference:
    def __init__(self, beta: float = 3.0, decay: float = 0.9):
        self.beta, self.decay = beta, decay
        self.goals: dict[str, np.ndarray] = {}
        self.log_post: dict[str, float] = {}

    def set_goals(self, goals: dict[str, np.ndarray]) -> None:
        for k in list(self.log_post):
            if k not in goals:
                self.log_post.pop(k)
        for k in goals:
            self.log_post.setdefault(k, 0.0)
        self.goals = {k: np.asarray(v, float) for k, v in goals.items()}

    def observe(self, ee: np.ndarray, direction: np.ndarray) -> None:
        d = np.asarray(direction, float)
        if np.linalg.norm(d) < 1e-9 or not self.goals:
            return
        d = d / np.linalg.norm(d)
        for k, g in self.goals.items():
            v = g - ee
            n = np.linalg.norm(v)
            cos = float(d @ v / n) if n > 1e-6 else 1.0
            # decay = forgetting, lets the user change their mind
            self.log_post[k] = self.decay * self.log_post[k] + self.beta * cos

    def posterior(self) -> dict[str, float]:
        if not self.log_post:
            return {}
        k = list(self.log_post)
        x = np.array([self.log_post[i] for i in k])
        p = np.exp(x - x.max())
        p /= p.sum()
        return dict(zip(k, p.tolist()))

    def best(self) -> tuple[str | None, float]:
        p = self.posterior()
        if not p:
            return None, 0.0
        k = max(p, key=p.get)
        return k, p[k]

    def reset(self) -> None:
        self.log_post = {k: 0.0 for k in self.goals}
