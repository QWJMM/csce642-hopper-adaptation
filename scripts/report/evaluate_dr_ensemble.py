"""Compare action averaging with the corresponding individual DR policies."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from dr_adapt.algos.ppo import load_checkpoint
from evaluate_motor_drop_grid import evaluate


class Ensemble:
    def __init__(self, members):
        self.members = members

    def act_deterministic(self, observation):
        raw = observation.numpy()
        actions = [
            agent.act_deterministic(torch.as_tensor(norm(raw, update=False))).clamp(-1, 1)
            for agent, norm, _ in self.members
        ]
        return torch.stack(actions).mean(dim=0)


def identity_norm(observation, update=False):
    return observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    roots = {"baseline": args.repo / "runs/headroom_2m/wide_gain_mass/dr",
             "motor_drop": args.trained}
    rows = []
    with torch.inference_mode():
        for method, root in roots.items():
            members = [load_checkpoint(root / f"seed_{seed}" / "model.pt")
                       for seed in range(1, 11)]
            policy = Ensemble(members), identity_norm, members[0][2]
            rows.extend(evaluate(None, "ensemble", method, policy=policy))
            print(f"Evaluated {method} ensemble", flush=True)
    raw = pd.DataFrame(rows)
    if len(raw) != 80:
        raise ValueError("Expected 40 paired episodes per ensemble")
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "episodes.csv", index=False)
    metrics = ["reached", "drop_return", "control_return", "drop_survival", "return_effect"]
    summary = raw.groupby("method")[metrics].mean()
    summary["drop_return_p10"] = raw.groupby("method").drop_return.quantile(0.1)
    summary.to_csv(args.out / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
