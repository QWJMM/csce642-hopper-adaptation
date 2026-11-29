"""RMA z-estimation diagnostics, per dimension.

z = mu(e) is an 8-d LATENT; its dimensions do not correspond one-to-one to the physical parameters
(3 actuator gains, mass, friction). We therefore report two kinds of per-dimension errors:

  latent:   (z_hat_j - z_j)^2 for each of the 8 latent dimensions;
  physical: a linear probe  e ~= A z + b  is fitted on the trained mu (e sampled uniformly over the
            normalized training range [-1, 1]^d, z = mu(e)); then e_hat = A z_hat + b and we report
            (e_hat_k - e_k)^2 for each physical parameter k, plus the probe's own floor
            (A z + b - e_k)^2 and R^2. A low R^2 for parameter k means mu itself does not encode k
            (linearly), so z_hat cannot be expected to recover it through this probe.
All errors are in normalized e units (training range mapped to [-1, 1]).
"""

from __future__ import annotations

import numpy as np
import torch


def fit_linear_probe(agent, n: int = 20000, seed: int = 0) -> dict:
    """Least-squares e ~= A mu(e) + b on e ~ U[-1, 1]^d. Returns A, b and held-out R^2 per dimension."""
    d = agent.layout.e_dim
    g = torch.Generator().manual_seed(seed)
    e = torch.rand(2 * n, d, generator=g) * 2 - 1
    with torch.no_grad():
        z = agent.mu(e)
    Z1 = torch.cat([z, torch.ones(len(z), 1)], dim=1).double()
    tr, te = slice(0, n), slice(n, 2 * n)
    sol = torch.linalg.lstsq(Z1[tr], e[tr].double()).solution          # (latent+1, d)
    pred = Z1[te] @ sol
    resid = ((pred - e[te].double()) ** 2).sum(0)
    total = ((e[te].double() - e[te].double().mean(0)) ** 2).sum(0)
    return {"A": sol[:-1].float(), "b": sol[-1].float(), "r2": (1 - resid / total).float().numpy()}


class ZErrorRecorder:
    """Called once per evaluation step with the normalized observation x (batch of 1)."""

    def __init__(self, agent, e_names: list[str], probe: dict):
        self.agent, self.e_names, self.probe = agent, e_names, probe
        self.latent_dim = agent.mu[-1].out_features

    def __call__(self, x: torch.Tensor) -> dict:
        z_hat, z = self.agent.z_pair(x)
        e = x[:, self.agent.layout.e]
        A, b = self.probe["A"], self.probe["b"]
        e_hat, e_floor = z_hat @ A + b, z @ A + b
        row = {"z_mse": float(((z_hat - z) ** 2).mean())}
        lat = ((z_hat - z) ** 2)[0]
        row.update({f"z{j}_sq": float(lat[j]) for j in range(self.latent_dim)})
        err, floor = ((e_hat - e) ** 2)[0], ((e_floor - e) ** 2)[0]
        for k, name in enumerate(self.e_names):
            row[f"{name}_sq"] = float(err[k])
            row[f"{name}_probe_floor_sq"] = float(floor[k])
        return row
