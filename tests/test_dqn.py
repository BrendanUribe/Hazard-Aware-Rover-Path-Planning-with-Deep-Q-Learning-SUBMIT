import pytest

torch = pytest.importorskip("torch")
from rover.dqn import DQNAgent, DQNConfig
from rover.env import RoverEnv


def test_double_vs_vanilla_update_runs():
    env = RoverEnv()
    for double in (True, False):
        agent = DQNAgent(env.obs_dim, DQNConfig(double=double, warmup=64, batch_size=32))
        obs, _ = env.reset(seed=0)
        for _ in range(100):
            a = agent.act(obs, 1.0)
            o2, r, term, trunc, _ = env.step(a)
            agent.buffer.push(obs, a, r, o2, float(term))
            loss = agent.update()
            obs = env.reset()[0] if term or trunc else o2
        assert loss is not None


def test_hand_written_gradient_matches_autograd():
    """First clipped gradient of DQNAgent.update() vs PyTorch autograd on the same batch."""
    import random
    import torch.nn.functional as F
    for double in (True, False):
        for clip in (1.0, 1e9):
            random.seed(1); torch.manual_seed(1)
            env = RoverEnv(size=6)
            ag = DQNAgent(env.obs_dim, DQNConfig(double=double, warmup=10**9, batch_size=64, grad_clip=clip))
            torch.manual_seed(2)
            for p in ag.target.parameters():
                p.data += 0.05 * torch.randn_like(p)  # make target differ from online
            obs, _ = env.reset(seed=0)
            for _ in range(500):
                a = ag.act(obs, 1.0)
                o2, r, term, trunc, _ = env.step(a)
                ag.buffer.push(obs, a, r, o2, float(term))
                obs = env.reset()[0] if term or trunc else o2
            st = random.getstate()
            s, a, r, s2, d = ag.buffer.sample(64)
            q = ag.q(s).gather(1, a[:, None]).squeeze(1)
            with torch.no_grad():
                nxt = ag.target(s2).gather(1, ag.q(s2).argmax(1, keepdim=True)).squeeze(1) if double else ag.target(s2).max(1).values
                y = r + ag.cfg.gamma * (1 - d) * nxt
            loss = F.smooth_l1_loss(q, y)
            want = list(torch.autograd.grad(loss, list(ag.q.parameters())))
            norm = sum(float((g ** 2).sum()) for g in want) ** 0.5
            want = [g * min(1.0, clip / (norm + 1e-6)) for g in want]
            ag.cfg.warmup = 0
            random.setstate(st)
            got_loss = ag.update()
            assert got_loss == pytest.approx(float(loss.detach()), rel=1e-4)
            for p, w in zip(ag.q.parameters(), want):
                assert torch.allclose(p.grad, w, rtol=1e-3, atol=1e-6)
