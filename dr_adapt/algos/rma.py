"""RMA (Kumar et al., RSS 2021): phase-2 adaptation-module training and the sample-budget split.

Phase 1 is ordinary PPO (ppo.train) with an RMAAgent whose z_source = "true" (z = mu(e)).
Phase 2 (this module) freezes the policy and mu and trains the adaptation module phi to regress
z from the history window, on ON-POLICY, DAgger-style data: while collecting, the policy acts with
z_hat = phi(history) -- never with z -- so phi is trained on the states its own estimates lead to.
Each round: collect a batch with the current phi, then update phi on that batch (MSE to mu(e)).
The first round uses the randomly initialised phi.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class RMAConfig:
    mu_hidden: list = field(default_factory=lambda: [64, 64])
    phase2_steps: int = 500_000       # requested env steps for phase 2 (see split_budget)
    phase2_batch_steps: int = 2048    # env steps collected per round (summed over envs)
    phase2_epochs: int = 5            # passes over each round's batch
    phase2_minibatch: int = 256
    phase2_lr: float = 1e-3
    phase2_action: str = "mean"       # "mean" (as in evaluation) or "sample" (Gaussian policy)
    phase2_buffer_rounds: int = 8     # train phi on the last K rounds (1 = current round only);
                                      # K > 1 = DAgger-style aggregation, all data still collected with z_hat

    @classmethod
    def from_dict(cls, d: dict | None) -> "RMAConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def split_budget(total_steps: int, batch_size: int, phase2_steps: int) -> tuple[int, int]:
    """Env steps for (phase 1, phase 2) such that their SUM equals what every other method uses.

    Other methods run total_steps // batch_size full PPO iterations, i.e.
    (total_steps // batch_size) * batch_size env steps. Phase 1 gets whole PPO iterations of the
    remaining budget; phase 2 gets exactly the rest (so it can differ slightly from phase2_steps).
    """
    budget = (total_steps // batch_size) * batch_size
    p1 = ((total_steps - phase2_steps) // batch_size) * batch_size
    if p1 < batch_size:
        raise ValueError(f"phase 1 would get {p1} steps (< one PPO batch of {batch_size}); lower phase2_steps")
    p2 = budget - p1
    if p2 <= 0:
        raise ValueError("phase 2 would get no steps; raise phase2_steps")
    return p1, p2


def update_buffer(buffer: list, new, max_rounds: int) -> list:
    """Append this round's (X, Z) and keep only the most recent `max_rounds` rounds (FIFO)."""
    return (buffer + [new])[-max(1, max_rounds):]


def train_adaptation(envs, agent, obs_normalizer, cfg: RMAConfig, steps: int, seed: int,
                     start_step: int = 0, log_fn=None):
    """Phase 2. Uses exactly `steps` env steps (must be a multiple of envs.num_envs).

    Observation statistics are FROZEN (update=False): the frozen policy was trained with them.
    Returns the agent with z_source = "hat".
    """
    N = envs.num_envs
    if steps % N:
        raise ValueError(f"phase-2 steps {steps} must be a multiple of num_envs {N}")
    agent.freeze_policy()
    agent.z_source = "hat"
    optimizer = torch.optim.Adam(agent.adapt.parameters(), lr=cfg.phase2_lr)
    rng = np.random.default_rng(seed)
    raw, _ = envs.reset(seed=seed)
    ep_ret, ep_len = np.zeros(N), np.zeros(N, dtype=int)
    done_steps, rnd, t0 = 0, 0, time.time()
    buffer: list[tuple[torch.Tensor, torch.Tensor]] = []
    while done_steps < steps:
        T = min(cfg.phase2_batch_steps, steps - done_steps) // N
        xs, zs, finished = [], [], []
        for _ in range(T):
            x = torch.as_tensor(obs_normalizer(raw, update=False))
            with torch.no_grad():
                if cfg.phase2_action == "mean":
                    action = agent.act_deterministic(x)          # policy input uses z_hat
                else:
                    action, _, _, _ = agent.get_action_and_value(x)
                z_target = agent.z_true(x)                       # label only, never fed to the policy
            xs.append(x)
            zs.append(z_target)
            raw, reward, term, trunc, _ = envs.step(action.numpy())
            ep_ret += reward
            ep_len += 1
            for i in np.flatnonzero(np.logical_or(term, trunc)):
                finished.append((float(ep_ret[i]), int(ep_len[i])))
                ep_ret[i], ep_len[i] = 0.0, 0
        X_new, Z_new = torch.cat(xs), torch.cat(zs)
        with torch.no_grad():
            # error on the NEW round before training on it: an on-policy generalization estimate
            mse_before = F.mse_loss(agent.adapt(X_new), Z_new).item()
        buffer = update_buffer(buffer, (X_new, Z_new), cfg.phase2_buffer_rounds)
        X, Z = torch.cat([b[0] for b in buffer]), torch.cat([b[1] for b in buffer])
        idx = np.arange(len(X))
        for _ in range(cfg.phase2_epochs):
            rng.shuffle(idx)
            for s in range(0, len(idx), cfg.phase2_minibatch):
                mb = idx[s:s + cfg.phase2_minibatch]
                loss = F.mse_loss(agent.adapt(X[mb]), Z[mb])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            mse_after = F.mse_loss(agent.adapt(X_new), Z_new).item()
        done_steps += T * N
        rnd += 1
        if log_fn is not None:
            log_fn({
                "phase2_round": rnd, "phase2_steps": done_steps, "global_step": start_step + done_steps,
                "mse_before_update": mse_before, "mse_after_update": mse_after, "buffer_samples": len(X),
                "episodes": len(finished),
                "episodic_return_mean": float(np.mean([r for r, _ in finished])) if finished else float("nan"),
                "episodic_length_mean": float(np.mean([l for _, l in finished])) if finished else float("nan"),
                "sps": int(done_steps / (time.time() - t0)),
            })
    return agent
