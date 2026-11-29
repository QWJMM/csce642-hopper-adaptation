"""Build single and vectorized environments for each method."""

from __future__ import annotations

import gymnasium as gym

from dr_adapt.envs.randomization import (DynamicsRandomizationWrapper, DynParams, RandomizationConfig,
                                         normalize_params)
from dr_adapt.envs.wrappers import HistoryObsWrapper, ObsLayout, OracleObsWrapper

DEFAULT_HISTORY_LEN = 50

# method -> (randomization mode during training, history window?, what e to append)
#   e: None    -> nothing
#      "true"  -> the true normalized e (Oracle; RMA needs it for mu(e) in phase 1 / diagnostics)
#      "const" -> the normalized NOMINAL e, constant (same input dim as Oracle, no information)
METHODS = {
    "nominal": ("nominal", False, None),        # M0
    "dr": ("train", False, None),               # M1
    "oracle": ("train", False, "true"),         # M5
    "oracle_const": ("train", False, "const"),  # control for M5
    "history_mlp": ("train", True, None),       # M2: history window, no privileged information
    "history_mlp_frozen": ("train", True, None),  # control: M2 with a frozen random history encoder
    "rma": ("train", True, "true"),             # M4: e for phase 1 (mu), history for phase 2 (phi)
}
HISTORY_METHODS = {m for m, (_, hist, _) in METHODS.items() if hist}


def make_env(env_id: str, method: str, rand_cfg: RandomizationConfig, mode: str | None = None,
             fixed_params: DynParams | None = None, history_len: int = DEFAULT_HISTORY_LEN,
             render_mode: str | None = None, render_size: tuple[int, int] | None = None,
             **change_kwargs) -> gym.Env:
    """Single env. `mode` defaults to the method's training mode; evaluation passes mode='fixed'.

    Wrapper order (inside -> outside): TimeLimit, DynamicsRandomization, [History], [Oracle e],
    ClipAction. History wraps the randomization wrapper directly, so the recorded history never
    contains e; the Oracle wrapper then appends e at the very end (see ObsLayout).

    render_mode / render_size (width, height): only for videos (scripts/report/render_rollouts.py).
    With the default None, gym.make is called exactly as before; "rgb_array" only draws frames when
    env.render() is called and does not change the simulation (tests/test_render_rollouts.py).
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    train_mode, use_history, e_mode = METHODS[method]
    make_kwargs = {}
    if render_mode is not None:
        make_kwargs["render_mode"] = render_mode
        if render_size is not None:
            make_kwargs["width"], make_kwargs["height"] = render_size
    env = gym.make(env_id, **make_kwargs)  # includes TimeLimit(1000) for v5 locomotion tasks
    env = DynamicsRandomizationWrapper(env, rand_cfg, mode=mode or train_mode,
                                       fixed_params=fixed_params, **change_kwargs)
    nu = env.nu
    if use_history:
        env = HistoryObsWrapper(env, history_len)
    if e_mode == "true":
        env = OracleObsWrapper(env)
    elif e_mode == "const":
        env = OracleObsWrapper(env, const_e=normalize_params(DynParams.nominal(nu).to_vector(), rand_cfg))
    # The Gaussian policy can sample actions outside [-1, 1]; the env receives clipped actions
    # while PPO keeps the unclipped sample for log-probabilities (same as CleanRL).
    env = gym.wrappers.ClipAction(env)
    return env


def obs_layout(env_id: str, method: str, history_len: int = DEFAULT_HISTORY_LEN) -> ObsLayout | None:
    """ObsLayout for history-based methods (None for Phase-1 methods, which use a plain vector)."""
    _, use_history, e_mode = METHODS[method]
    if not use_history:
        return None
    base = gym.make(env_id)
    nu = base.unwrapped.model.nu
    return ObsLayout(base_dim=base.observation_space.shape[0], act_dim=base.action_space.shape[0],
                     history_len=history_len, e_dim=(nu + 2) if e_mode else 0)


def make_vec_env(env_id: str, method: str, rand_cfg: RandomizationConfig, num_envs: int,
                 history_len: int = DEFAULT_HISTORY_LEN) -> gym.vector.VectorEnv:
    """Vectorized env in SAME_STEP autoreset mode (see README, pitfall 1).

    In SAME_STEP mode, when a sub-env ends, step() already returns the first observation of the
    NEXT episode, and the true last observation is in infos["final_obs"][i]. Our rollout code
    uses final_obs to bootstrap truncated episodes. For history methods the autoreset calls the
    history wrapper's reset(), so the new episode starts with an empty history, while final_obs
    still carries the old episode's history.
    """
    fns = [lambda: make_env(env_id, method, rand_cfg, history_len=history_len) for _ in range(num_envs)]
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
