"""Linear probes: can the true dynamics parameters e be decoded from a history representation?

Collection (evaluation only; trained models are never modified):
  Each trained model is run deterministically on the evaluation parameter sets with the SAME episode
  seeds as scripts/evaluate.py. At every step we record the normalized e (info["dyn_params"]), the
  step t, parameter-set index and episode index, and these features:

    <label>_actor   history_mlp: output of the ACTOR history encoder, captured with a forward hook
                    during the policy's own forward pass (act_deterministic)
    <label>_critic  history_mlp: output of the CRITIC history encoder, captured during get_value(x)
                    (the value is not used for acting; the call only exposes the critic's encoding)
    rma_zhat        rma: output of the adaptation module phi (z_hat), captured during the policy's
                    forward pass with z_source = "hat" (deployment mode)
    rma_raw_history control (rma runs): phi's ACTUAL input on RMA's own rollouts -- the tensor entering
                    phi's first layer (normalized window with padding zeroed + mask channel), flattened
    random_enc      control (history_mlp runs): an untrained HistoryEncoder with the same architecture,
                    randomly initialised (seed = 1000 + run seed), applied to the same normalized x
    raw_history     control (history_mlp runs): the encoder's input -- HistoryEncoder.history_input(x),
                    i.e. the normalized (obs, action) window with padding zeroed plus the mask channel --
                    flattened
  At every step the captured encoder output is checked to be exactly the slice of the policy (or
  value) MLP input that the network consumed; a mismatch raises.

Probing:
  ridge regression; features standardized with training-set statistics; the ridge penalty is chosen
  from a small grid by an inner cross-validation over TRAINING parameter sets. Outer evaluation is a
  5-fold cross-validation over the 50 parameter sets (10 sets held out per fold), so no parameter set
  is ever in both training and test data. Main results use samples with t >= t_min (history window
  full); the same probes are also scored on time bins.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from dr_adapt.algos.models import HistoryEncoder
from dr_adapt.envs.factory import make_env

ALPHAS = tuple(np.logspace(-2, 5, 8))
TIME_BINS = ((50, 100), (100, 200), (200, None))


# --------------------------------------------------------------------------------------- collection
def module_hash(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def make_random_encoder(agent, seed: int) -> HistoryEncoder:
    """Untrained encoder with exactly the architecture of the agent's actor encoder."""
    kw = agent.spec()["kwargs"]
    torch.manual_seed(seed)
    enc = HistoryEncoder(agent.layout, out_dim=kw["latent_dim"], embed_dim=kw["embed_dim"],
                         channels=kw["channels"], conv_impl=kw.get("conv_impl", "im2col"))
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.eval()


class _Capture:
    """Forward hooks recording (a) encoder outputs and (b) the input slice the policy/value MLP used."""

    def __init__(self):
        self.out, self.handles = {}, []

    def output(self, name, module):
        self.handles.append(module.register_forward_hook(
            lambda m, i, o: self.out.__setitem__(name, o.detach().clone())))

    def input(self, name, module):
        self.handles.append(module.register_forward_hook(
            lambda m, i, o: self.out.__setitem__(name, i[0].detach().clone())))

    def mlp_input(self, name, first_layer, start):
        self.handles.append(first_layer.register_forward_hook(
            lambda m, i, o: self.out.__setitem__(name, i[0][:, start:].detach().clone())))

    def remove(self):
        for h in self.handles:
            h.remove()


def collect_run(agent, norm, meta: dict, params: list, episodes: int, eval_seed: int, rand_cfg,
                label: str, controls: bool = True, max_steps_per_episode: int | None = None):
    """Run one trained model; return (arrays dict, episode returns list, random-encoder hashes).

    arrays: param_idx, episode, t (int arrays), e (N x d float) and one (N x k) array per feature.
    """
    method = meta["method"]
    H = int(meta.get("history_len", 50))
    base = norm.layout.base_dim
    cap = _Capture()
    if method == "rma":
        agent.z_source = "hat"
        cap.output(f"{label}_zhat", agent.adapt)
        cap.mlp_input("policy_in", agent.actor_mean[0], base)
        feats = [f"{label}_zhat"]
        if controls:
            cap.input(f"{label}_raw_history", agent.adapt.embed)  # phi's input: (B, H, step_dim + 1)
            feats.append(f"{label}_raw_history")
        rand = None
    elif method.startswith("history_mlp"):
        cap.output(f"{label}_actor", agent.actor_encoder)
        cap.output(f"{label}_critic", agent.critic_encoder)
        cap.mlp_input("policy_in", agent.actor_mean[0], base)
        cap.mlp_input("value_in", agent.critic[0], base)
        feats = [f"{label}_actor", f"{label}_critic"]
        rand = make_random_encoder(agent, 1000 + int(meta["seed"])) if controls else None
        if controls:
            feats += ["random_enc", "raw_history"]
    else:
        raise ValueError(f"no history representation to probe for method {method!r}")
    hash_before = module_hash(rand) if rand is not None else None

    cols = {k: [] for k in ["param_idx", "episode", "t", "e", *feats]}
    returns = []
    try:
        for i, p in enumerate(params):
            env = make_env(meta["env_id"], method, rand_cfg, mode="fixed", fixed_params=p, history_len=H)
            for ep in range(episodes):
                obs, info = env.reset(seed=eval_seed + 1000 * i + ep)  # identical to scripts/evaluate.py
                e = np.asarray(info["dyn_params"], dtype=np.float64)
                total, t, done = 0.0, 0, False
                while not done:
                    x = torch.as_tensor(norm(obs[None], update=False))
                    cap.out.clear()
                    action = agent.act_deterministic(x)[0].numpy()
                    if method == "rma":
                        if not torch.equal(cap.out["policy_in"], cap.out[f"{label}_zhat"]):
                            raise AssertionError("recorded z_hat differs from the policy input")
                    else:
                        with torch.no_grad():
                            agent.get_value(x)  # exposes the critic encoding; the value is unused
                        if not torch.equal(cap.out["policy_in"], cap.out[f"{label}_actor"]):
                            raise AssertionError("recorded actor encoding differs from the policy input")
                        if not torch.equal(cap.out["value_in"], cap.out[f"{label}_critic"]):
                            raise AssertionError("recorded critic encoding differs from the value input")
                    for f in feats:
                        if f == "random_enc":
                            with torch.no_grad():
                                v = rand(x)
                        elif f == "raw_history":
                            v = rand.history_input(x).flatten(1)
                        elif f.endswith("_raw_history"):
                            v = cap.out[f].flatten(1)
                        else:
                            v = cap.out[f]
                        cols[f].append(v[0].numpy().astype(np.float32))
                    cols["param_idx"].append(i)
                    cols["episode"].append(ep)
                    cols["t"].append(t)
                    cols["e"].append(e)
                    obs, reward, terminated, truncated, info = env.step(action)
                    if not np.allclose(info["dyn_params"], e):
                        raise AssertionError("e changed within an evaluation episode")
                    total += float(reward)
                    t += 1
                    done = terminated or truncated or (max_steps_per_episode is not None and t >= max_steps_per_episode)
                returns.append({"param_idx": i, "episode": ep, "return": total, "length": t})
            env.close()
    finally:
        cap.remove()
    arrays = {"param_idx": np.asarray(cols["param_idx"]), "episode": np.asarray(cols["episode"]),
              "t": np.asarray(cols["t"]), "e": np.asarray(cols["e"])}
    for f in feats:
        arrays[f] = np.stack(cols[f])
    hashes = (hash_before, module_hash(rand)) if rand is not None else None
    return arrays, returns, hashes


# --------------------------------------------------------------------------------------- probing
def group_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """K folds over the UNIQUE groups (parameter sets): returns (train_mask, test_mask) per fold."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq)
    chunks = np.array_split(order, n_splits)
    out = []
    for c in chunks:
        test = np.isin(groups, c)
        out.append((~test, test))
    return out


def _standardize(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-12] = 1.0  # constant features (e.g. always-padded history entries) -> 0 after centering
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_fit_predict(Xtr, Ytr, Xte, alpha: float):
    """Ridge with intercept; X standardized with training statistics only."""
    Ztr, Zte = _standardize(Xtr, Xte)
    ym = Ytr.mean(0)
    A = Ztr.T @ Ztr
    A[np.diag_indices_from(A)] += alpha
    W = np.linalg.solve(A, Ztr.T @ (Ytr - ym))
    return Zte @ W + ym


def select_alpha(X, Y, groups, alphas=ALPHAS, inner_splits: int = 4, seed: int = 1) -> float:
    """Inner group-CV over the training parameter sets; minimizes mean squared error over all dims."""
    folds = group_folds(groups, inner_splits, seed)
    errs = []
    for a in alphas:
        se, n = 0.0, 0
        for tr, te in folds:
            if tr.sum() == 0 or te.sum() == 0:
                continue
            pred = ridge_fit_predict(X[tr], Y[tr], X[te], a)
            se += float(((pred - Y[te]) ** 2).sum())
            n += te.sum()
        errs.append(se / max(n, 1))
    return float(alphas[int(np.argmin(errs))])


def r2_per_dim(y, pred) -> np.ndarray:
    ss_res = ((y - pred) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, np.nan)


def probe_feature(X, E, groups, t, t_min: int = 50, n_splits: int = 5, seed: int = 0,
                  alphas=ALPHAS, time_bins=TIME_BINS) -> dict:
    """Out-of-fold (group-CV) predictions of E from X, trained and scored on t >= t_min.

    Returns r2 per dim, mean r2, mean mse, per-time-bin versions, chosen alphas, sample counts.
    """
    keep = t >= t_min
    X, E, groups, t = X[keep].astype(np.float64), E[keep], groups[keep], t[keep]
    pred = np.full_like(E, np.nan)
    chosen = []
    for tr, te in group_folds(groups, n_splits, seed):
        if te.sum() == 0:
            continue
        a = select_alpha(X[tr], E[tr], groups[tr], alphas)
        chosen.append(a)
        pred[te] = ridge_fit_predict(X[tr], E[tr], X[te], a)
    r2 = r2_per_dim(E, pred)
    out = {"r2": r2, "r2_mean": float(np.nanmean(r2)), "mse_mean": float(((pred - E) ** 2).mean()),
           "n_samples": int(len(E)), "n_param_sets": int(len(np.unique(groups))), "alphas": chosen, "bins": {}}
    for lo, hi in time_bins:
        m = (t >= lo) & (t < hi) if hi is not None else (t >= lo)
        if m.sum() >= 2:
            rb = r2_per_dim(E[m], pred[m])
            out["bins"][f"[{lo},{'inf' if hi is None else hi})"] = {
                "r2": rb, "r2_mean": float(np.nanmean(rb)), "mse_mean": float(((pred[m] - E[m]) ** 2).mean()),
                "n_samples": int(m.sum())}
    return out
