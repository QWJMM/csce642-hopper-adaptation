# Adapted from CleanRL's ppo_continuous_action.py
#   https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py
#
# Original license:
#   MIT License
#
#   Copyright (c) 2019 CleanRL developers
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
# Our changes relative to CleanRL (all explained in README):
#   * split into testable pieces: Agent, RolloutCollector, compute_gae, ppo_update, train
#   * vector env runs in SAME_STEP autoreset mode; truncated episodes are bootstrapped with
#     V(final_obs) instead of being treated as terminal (CleanRL's original treats both as done)
#   * observation normalization / reward scaling moved into the loop (shared stats, savable)
#   * CSV logging instead of TensorBoard/W&B; no video/HF-hub code
"""PPO for continuous actions (Gaussian policy, GAE)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

from dr_adapt.algos.normalization import ObsNormalizer, RewardScaler


# ----------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------
@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    num_steps: int = 2048
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None  # CleanRL default; the PROJECT default (0.02) is set in ppo_mujoco.yaml
    hidden_sizes: list = field(default_factory=lambda: [64, 64])
    normalize_obs: bool = True
    normalize_reward: bool = True
    obs_clip: float = 10.0
    reward_clip: float = 10.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "PPOConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ----------------------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------------------
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def mlp(in_dim: int, hidden: list, out_dim: int, out_std: float) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [layer_init(nn.Linear(d, h)), nn.Tanh()]
        d = h
    layers.append(layer_init(nn.Linear(d, out_dim), std=out_std))
    return nn.Sequential(*layers)


class Agent(nn.Module):
    """Separate actor and critic MLPs; state-independent log-std (as in CleanRL)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(64, 64)):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden_sizes = obs_dim, act_dim, list(hidden_sizes)
        self.critic = mlp(obs_dim, self.hidden_sizes, 1, out_std=1.0)
        self.actor_mean = mlp(obs_dim, self.hidden_sizes, act_dim, out_std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.critic(x)

    @torch.no_grad()
    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluation action = mean of the Gaussian."""
        return self.actor_mean(x)


# ----------------------------------------------------------------------------------------
# GAE
# ----------------------------------------------------------------------------------------
def compute_gae(rewards, values, next_values, terminated, ended, gamma: float, lam: float):
    """Generalized Advantage Estimation over a rollout of shape (T, N).

    Args:
        rewards[t]:     reward received after acting at step t
        values[t]:      V(s_t)
        next_values[t]: V(s_{t+1}) where s_{t+1} is the TRUE next state of the transition.
                        For a step that ended the episode this is V(final_obs), not the value
                        of the reset observation of the next episode.
        terminated[t]:  1 if s_{t+1} is terminal (no future reward; do not bootstrap)
        ended[t]:       1 if the episode ended at t for ANY reason (terminated or truncated);
                        stops the advantage recursion from leaking into the next episode.

    delta_t = r_t + gamma * (1 - terminated_t) * V(s_{t+1}) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - ended_t) * A_{t+1}

    For a truncation (time limit): terminated=0, ended=1 -> bootstrap from V(final_obs) but do
    not chain into the next episode's advantages.
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        lastgaelam = delta + gamma * lam * (1.0 - ended[t]) * lastgaelam
        advantages[t] = lastgaelam
    return advantages, advantages + values


# ----------------------------------------------------------------------------------------
# Rollout collection
# ----------------------------------------------------------------------------------------
@dataclass
class Rollout:
    obs: torch.Tensor          # (T, N, obs_dim) normalized observations fed to the policy
    actions: torch.Tensor      # (T, N, act_dim) unclipped sampled actions
    logprobs: torch.Tensor     # (T, N)
    values: torch.Tensor       # (T, N)
    rewards: torch.Tensor      # (T, N) scaled rewards
    terminated: torch.Tensor   # (T, N)
    ended: torch.Tensor        # (T, N) terminated OR truncated
    next_values: torch.Tensor  # (T, N) V(true next state), see compute_gae


class RolloutCollector:
    """Steps a SAME_STEP-autoreset vector env and records aligned transitions.

    Also tracks raw (unscaled) episodic returns/lengths for logging.
    """

    def __init__(self, envs, agent: Agent, obs_normalizer: ObsNormalizer, reward_scaler: RewardScaler):
        self.envs, self.agent = envs, agent
        self.obs_norm, self.reward_scaler = obs_normalizer, reward_scaler
        self.num_envs = envs.num_envs
        self.completed_episodes: list[tuple[float, int]] = []  # (raw return, length)
        self._ep_ret = np.zeros(self.num_envs)
        self._ep_len = np.zeros(self.num_envs, dtype=int)
        self._next_obs = None  # normalized obs of the current state of each env

    def reset(self, seed: int) -> None:
        raw, _ = self.envs.reset(seed=seed)
        self._next_obs = self.obs_norm(raw, update=True)

    def _value(self, obs_np: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return self.agent.get_value(torch.as_tensor(obs_np)).flatten()

    def collect(self, num_steps: int) -> Rollout:
        N, obs_dim = self.num_envs, self._next_obs.shape[-1]
        act_dim = self.envs.single_action_space.shape[0]
        obs = torch.zeros((num_steps, N, obs_dim))
        actions = torch.zeros((num_steps, N, act_dim))
        logprobs, values, rewards = (torch.zeros((num_steps, N)) for _ in range(3))
        terminated, ended, final_values = (torch.zeros((num_steps, N)) for _ in range(3))

        for t in range(num_steps):
            obs[t] = torch.as_tensor(self._next_obs)
            with torch.no_grad():
                action, logprob, _, value = self.agent.get_action_and_value(obs[t])
            actions[t], logprobs[t], values[t] = action, logprob, value.flatten()

            raw_next, reward, term, trunc, infos = self.envs.step(action.numpy())
            done = np.logical_or(term, trunc)

            # Episode bookkeeping on RAW rewards (what we report as "return").
            self._ep_ret += reward
            self._ep_len += 1
            for i in np.flatnonzero(done):
                self.completed_episodes.append((float(self._ep_ret[i]), int(self._ep_len[i])))
                self._ep_ret[i], self._ep_len[i] = 0.0, 0

            rewards[t] = torch.as_tensor(self.reward_scaler(reward, done))
            terminated[t] = torch.as_tensor(term, dtype=torch.float32)
            ended[t] = torch.as_tensor(done, dtype=torch.float32)

            # SAME_STEP mode: for ended envs, raw_next[i] is already the NEXT episode's first obs;
            # the true last obs is infos["final_obs"][i]. Value it with frozen stats (update=False).
            if done.any():
                for i in np.flatnonzero(done):
                    final_obs = self.obs_norm(infos["final_obs"][i][None], update=False)
                    final_values[t, i] = self._value(final_obs)[0]

            self._next_obs = self.obs_norm(raw_next, update=True)

        # V(s_{t+1}): next step's value inside the rollout, bootstrap value at the end,
        # replaced by V(final_obs) wherever the episode ended at t.
        last_value = self._value(self._next_obs)
        next_values = torch.cat([values[1:], last_value[None]], dim=0)
        next_values = torch.where(ended.bool(), final_values, next_values)
        return Rollout(obs, actions, logprobs, values, rewards, terminated, ended, next_values)


# ----------------------------------------------------------------------------------------
# PPO update
# ----------------------------------------------------------------------------------------
def ppo_update(agent: Agent, optimizer, cfg: PPOConfig, rollout: Rollout, advantages, returns,
               rng: np.random.Generator) -> dict:
    """Clipped-surrogate PPO update (identical math to CleanRL)."""
    b_obs = rollout.obs.reshape(-1, rollout.obs.shape[-1])
    b_actions = rollout.actions.reshape(-1, rollout.actions.shape[-1])
    b_logprobs, b_values = rollout.logprobs.reshape(-1), rollout.values.reshape(-1)
    b_adv, b_ret = advantages.reshape(-1), returns.reshape(-1)
    batch_size = b_obs.shape[0]
    minibatch_size = max(1, batch_size // cfg.num_minibatches)

    b_inds = np.arange(batch_size)
    clipfracs, stats = [], {}
    epochs_done = 0
    for _ in range(cfg.update_epochs):
        rng.shuffle(b_inds)
        for start in range(0, batch_size, minibatch_size):
            mb = b_inds[start:start + minibatch_size]
            _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb], b_actions[mb])
            logratio = newlogprob - b_logprobs[mb]
            ratio = logratio.exp()
            with torch.no_grad():
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

            mb_adv = b_adv[mb]
            if cfg.norm_adv and len(mb) > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            pg_loss = torch.max(-mb_adv * ratio,
                                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()

            newvalue = newvalue.view(-1)
            if cfg.clip_vloss:
                v_unclipped = (newvalue - b_ret[mb]) ** 2
                v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -cfg.clip_coef, cfg.clip_coef)
                v_loss = 0.5 * torch.max(v_unclipped, (v_clipped - b_ret[mb]) ** 2).mean()
            else:
                v_loss = 0.5 * ((newvalue - b_ret[mb]) ** 2).mean()

            entropy_loss = entropy.mean()
            loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
            optimizer.step()

        epochs_done += 1
        if cfg.target_kl is not None and approx_kl > cfg.target_kl:
            break

    y_pred, y_true = b_values.numpy(), b_ret.numpy()
    var_y = np.var(y_true)
    stats.update(
        value_loss=v_loss.item(), policy_loss=pg_loss.item(), entropy=entropy_loss.item(),
        old_approx_kl=old_approx_kl.item(), approx_kl=approx_kl.item(), clipfrac=float(np.mean(clipfracs)),
        explained_variance=float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y),
        epochs_done=epochs_done,  # < update_epochs  <=>  target_kl early stopping happened
    )
    return stats


# ----------------------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------------------
def train(envs, cfg: PPOConfig, total_steps: int, seed: int, log_fn=None, agent_factory=None,
          normalizer_factory=None):
    """Train PPO on a SAME_STEP vector env. Returns (agent, obs_normalizer).

    log_fn(row: dict) is called once per iteration (used to write progress.csv).
    agent_factory() / normalizer_factory() build Phase-2 agents and layout normalizers. They are
    called at exactly the point where the default Agent / ObsNormalizer are built (right after
    torch.manual_seed), so the default path (M0/M1/M5) is unchanged.
    """
    num_envs = envs.num_envs
    batch_size = num_envs * cfg.num_steps
    num_iterations = total_steps // batch_size
    if num_iterations < 1:
        raise ValueError(f"total_steps={total_steps} < one batch ({batch_size}); lower num_steps")

    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]
    torch.manual_seed(seed)  # network init + action sampling; env randomness is seeded via reset(seed)
    agent = agent_factory() if agent_factory else Agent(obs_dim, act_dim, cfg.hidden_sizes)
    # Agents may request separate parameter groups (e.g. a smaller learning rate for a history
    # encoder); otherwise a single group, exactly as before.
    groups = agent.optimizer_param_groups(cfg.learning_rate) if hasattr(agent, "optimizer_param_groups") else None
    optimizer = optim.Adam(groups if groups else agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    obs_normalizer = (normalizer_factory() if normalizer_factory
                      else ObsNormalizer(obs_dim, clip=cfg.obs_clip, enabled=cfg.normalize_obs))
    reward_scaler = RewardScaler(num_envs, cfg.gamma, clip=cfg.reward_clip, enabled=cfg.normalize_reward)
    collector = RolloutCollector(envs, agent, obs_normalizer, reward_scaler)
    collector.reset(seed=seed)
    rng = np.random.default_rng(seed)  # minibatch shuffling

    global_step, start = 0, time.time()
    for iteration in range(1, num_iterations + 1):
        if cfg.anneal_lr:  # every group decays linearly from its own initial learning rate
            for g, base in zip(optimizer.param_groups, base_lrs):
                g["lr"] = (1.0 - (iteration - 1.0) / num_iterations) * base

        n_before = len(collector.completed_episodes)
        rollout = collector.collect(cfg.num_steps)
        global_step += batch_size
        with torch.no_grad():
            advantages, returns = compute_gae(rollout.rewards, rollout.values, rollout.next_values,
                                              rollout.terminated, rollout.ended, cfg.gamma, cfg.gae_lambda)
        stats = ppo_update(agent, optimizer, cfg, rollout, advantages, returns, rng)

        new_eps = collector.completed_episodes[n_before:]
        row = {
            "iteration": iteration,
            "global_step": global_step,
            "episodes": len(new_eps),
            "episodic_return_mean": float(np.mean([r for r, _ in new_eps])) if new_eps else float("nan"),
            "episodic_length_mean": float(np.mean([l for _, l in new_eps])) if new_eps else float("nan"),
            "learning_rate": optimizer.param_groups[0]["lr"],
            **({"learning_rate_group1": optimizer.param_groups[1]["lr"]} if len(optimizer.param_groups) > 1 else {}),
            "sps": int(global_step / (time.time() - start)),
            **stats,
        }
        if log_fn is not None:
            log_fn(row)
    return agent, obs_normalizer


# ----------------------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------------------
def save_checkpoint(path, agent, obs_normalizer: ObsNormalizer, meta: dict) -> None:
    """Phase-1 agents keep the original format; Phase-2 agents add an `agent_spec` (see
    models.build_agent) and the normalizer's `layout`."""
    ckpt = {
        "agent_state": agent.state_dict(),
        "obs_norm": {**obs_normalizer.rms.state_dict(), "clip": obs_normalizer.clip,
                     "epsilon": obs_normalizer.epsilon, "enabled": obs_normalizer.enabled},
        "meta": meta,
    }
    if isinstance(agent, Agent):
        ckpt.update(obs_dim=agent.obs_dim, act_dim=agent.act_dim, hidden_sizes=agent.hidden_sizes)
    else:
        ckpt["agent_spec"] = agent.spec()
    if hasattr(agent, "z_source"):
        ckpt["z_source"] = agent.z_source  # RMA: not part of state_dict; "hat" after phase 2
    layout = getattr(obs_normalizer, "layout", None)
    if layout is not None:
        ckpt["obs_norm"]["layout"] = layout.to_dict()
    torch.save(ckpt, path)


def load_checkpoint(path):
    """Returns (agent, obs_normalizer, meta); works for Phase-1 and Phase-2 checkpoints."""
    from dr_adapt.algos.models import build_agent  # local import: models imports this module
    from dr_adapt.algos.normalization import LayoutObsNormalizer
    from dr_adapt.envs.wrappers import ObsLayout

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "agent_spec" in ckpt:
        agent = build_agent(ckpt["agent_spec"])
    else:
        agent = Agent(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden_sizes"])
    agent.load_state_dict(ckpt["agent_state"])
    agent.eval()
    if hasattr(agent, "z_source"):
        # RMA: default to deployment mode (z_hat from history); never silently use privileged e
        agent.z_source = ckpt.get("z_source", "hat")
    on = ckpt["obs_norm"]
    if "layout" in on:
        obs_normalizer = LayoutObsNormalizer(ObsLayout.from_dict(on["layout"]), clip=on["clip"],
                                             epsilon=on["epsilon"], enabled=on["enabled"])
    else:
        obs_normalizer = ObsNormalizer(ckpt["obs_dim"], clip=on["clip"], epsilon=on["epsilon"],
                                       enabled=on["enabled"])
    obs_normalizer.rms.load_state_dict(on)
    return agent, obs_normalizer, ckpt["meta"]
