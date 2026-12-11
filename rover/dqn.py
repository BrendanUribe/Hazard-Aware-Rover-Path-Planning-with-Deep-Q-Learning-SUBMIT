"""Double DQN agent (van Hasselt et al., 2016): online net selects a*, target net evaluates it."""
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = 4, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Ring buffer. Every observation entry is 0/1 except the last (battery), so the rest is stored as uint8."""
    def __init__(self, capacity: int):
        self.cap, self.n, self.head = capacity, 0, 0
        self.s = None

    def push(self, s, a, r, s2, done):
        if self.s is None:
            k = len(s) - 1
            self.s, self.s2 = (np.zeros((self.cap, k), np.uint8) for _ in range(2))
            self.b, self.b2, self.r, self.d = (np.zeros(self.cap, np.float32) for _ in range(4))
            self.a = np.zeros(self.cap, np.int64)
        i = self.head
        self.s[i], self.b[i], self.s2[i], self.b2[i] = s[:-1], s[-1], s2[:-1], s2[-1]
        self.a[i], self.r[i], self.d[i] = a, r, done
        self.head = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch_size: int):
        oldest = self.head if self.n == self.cap else 0
        idx = (np.array(random.sample(range(self.n), batch_size)) + oldest) % self.cap

        def obs(x, b):
            o = np.empty((batch_size, x.shape[1] + 1), np.float32)
            o[:, :-1] = x[idx]; o[:, -1] = b[idx]
            return torch.from_numpy(o)
        return (obs(self.s, self.b), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                obs(self.s2, self.b2), torch.from_numpy(self.d[idx]))

    def __len__(self):
        return self.n


@dataclass
class DQNConfig:
    double: bool = True  # False -> vanilla DQN for ablation
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    warmup: int = 1_000
    target_sync: int = 500  # hard-update period (gradient steps)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 5_000
    grad_clip: float = 10.0
    hidden: int = 256


class DQNAgent:
    def __init__(self, obs_dim: int, cfg: DQNConfig, n_actions: int = 4, device: str = "cpu"):
        self.cfg, self.n_actions, self.device = cfg, n_actions, torch.device(device)
        self.q = QNet(obs_dim, n_actions, cfg.hidden).to(self.device)
        self.target = QNet(obs_dim, n_actions, cfg.hidden).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self._w = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in self.q.net if isinstance(m, nn.Linear)]
        self._tw = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in self.target.net if isinstance(m, nn.Linear)]
        for p in self.q.parameters():
            p.grad = torch.zeros_like(p)
        self._g = [(m.weight.grad.numpy(), m.bias.grad.numpy()) for m in self.q.net if isinstance(m, nn.Linear)]
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr, fused=True)
        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.updates = 0

    def epsilon(self, episode: int) -> float:
        c = self.cfg
        return max(c.eps_end, c.eps_start - (c.eps_start - c.eps_end) * episode / c.eps_decay_episodes)

    @torch.no_grad()
    def act(self, obs: np.ndarray, eps: float) -> int:
        if random.random() < eps:
            return random.randrange(self.n_actions)
        (w1, b1), (w2, b2), (w3, b3) = self._w  # numpy views of the live weights: same result, less overhead
        h = np.maximum(w1 @ obs + b1, 0)
        return int((w3 @ np.maximum(w2 @ h + b2, 0) + b3).argmax())

    @staticmethod
    def _fwd(w, x):
        h1 = np.maximum(x @ w[0][0].T + w[0][1], 0)
        h2 = np.maximum(h1 @ w[1][0].T + w[1][1], 0)
        return h1, h2, h2 @ w[2][0].T + w[2][1]

    def update(self):
        c = self.cfg
        if len(self.buffer) < max(c.warmup, c.batch_size):
            return None
        s, a, r, s2, d = (t.to(self.device) for t in self.buffer.sample(c.batch_size))
        s, a, r, s2, d = (t.numpy() for t in (s, a, r, s2, d))
        n, rows = len(a), np.arange(len(a))
        tgt = self._fwd(self._tw, s2)[-1]
        if c.double:
            q_next = tgt[rows, self._fwd(self._w, s2)[-1].argmax(1)]  # select with online net, evaluate with target net
        else:
            q_next = tgt.max(1)
        y = r + np.float32(c.gamma) * (1 - d) * q_next
        h1, h2, q = self._fwd(self._w, s)
        err = q[rows, a] - y
        # hand-written backprop of the mean Huber loss (checked against autograd in tests/test_dqn.py)
        g3 = np.zeros_like(q); g3[rows, a] = np.clip(err, -1, 1) / n
        g2 = (g3 @ self._w[2][0]) * (h2 > 0)
        g1 = (g2 @ self._w[1][0]) * (h1 > 0)
        sq = 0.0
        for (gw, gb), g, x in zip(self._g, (g1, g2, g3), (s, h1, h2)):
            np.matmul(g.T, x, out=gw); g.sum(0, out=gb)
            sq += float(np.vdot(gw, gw)) + float(np.vdot(gb, gb))
        scale = c.grad_clip / (sq ** 0.5 + 1e-6)  # same rule as clip_grad_norm_
        if scale < 1:
            for gw, gb in self._g:
                gw *= np.float32(scale); gb *= np.float32(scale)
        self.opt.step()
        ab = np.abs(err)
        loss = np.where(ab < 1, 0.5 * err * err, ab - 0.5).mean()
        self.updates += 1
        if self.updates % c.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss)
