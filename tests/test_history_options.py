"""history_mlp options: separate encoder learning rate (parameter groups) and frozen random encoder."""

import importlib.util
from pathlib import Path

import pytest
import torch

from dr_adapt.algos.models import HistoryAgent
from dr_adapt.algos.normalization import LayoutObsNormalizer
from dr_adapt.algos.ppo import PPOConfig, train
from dr_adapt.envs.factory import make_vec_env, obs_layout
from dr_adapt.envs.randomization import RandomizationConfig

ROOT = Path(__file__).resolve().parents[1]
LAY = obs_layout("Hopper-v5", "history_mlp")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_param_groups_partition():
    assert HistoryAgent(LAY.to_dict(), 3).optimizer_param_groups(3e-4) is None  # default: one group
    a = HistoryAgent(LAY.to_dict(), 3, encoder_lr=1e-4)
    g_main, g_enc = a.optimizer_param_groups(3e-4)
    assert g_main["lr"] == 3e-4 and g_enc["lr"] == 1e-4
    ids_main, ids_enc = {id(p) for p in g_main["params"]}, {id(p) for p in g_enc["params"]}
    assert not ids_main & ids_enc and ids_main | ids_enc == {id(p) for p in a.parameters()}
    assert ids_enc == {id(p) for p in [*a.actor_encoder.parameters(), *a.critic_encoder.parameters()]}
    with pytest.raises(ValueError):
        HistoryAgent(LAY.to_dict(), 3, encoder_lr=1e-4, freeze_encoder=True)


def _train(**agent_kw):
    torch.manual_seed(0)
    envs = make_vec_env("Hopper-v5", "history_mlp", RandomizationConfig(), 1)
    rows, init = [], {}

    def factory():
        a = HistoryAgent(LAY.to_dict(), 3, **agent_kw)
        init.update({k: v.clone() for k, v in a.state_dict().items()})
        return a

    agent, _ = train(envs, PPOConfig(num_steps=128, num_minibatches=4, update_epochs=2), total_steps=512, seed=0,
                     log_fn=rows.append, agent_factory=factory, normalizer_factory=lambda: LayoutObsNormalizer(LAY))
    return agent, init, rows


def test_encoder_lr_is_annealed_and_used():
    _, _, rows = _train(encoder_lr=1e-4)
    # 4 iterations: lr_k = (1 - (k-1)/4) * base for BOTH groups
    assert [r["learning_rate"] for r in rows] == pytest.approx([3e-4 * f for f in (1, .75, .5, .25)])
    assert [r["learning_rate_group1"] for r in rows] == pytest.approx([1e-4 * f for f in (1, .75, .5, .25)])
    # a negligible encoder learning rate barely moves the encoders while the MLPs do move
    agent, init, _ = _train(encoder_lr=1e-12)
    enc_change = max((agent.state_dict()[k] - init[k]).abs().max().item() for k in init if "encoder" in k)
    mlp_change = max((agent.state_dict()[k] - init[k]).abs().max().item() for k in init if k.startswith("actor_mean"))
    assert enc_change < 1e-8 < mlp_change


def test_frozen_encoder_never_changes():
    agent, init, rows = _train(freeze_encoder=True)
    for k, v in agent.state_dict().items():
        changed = not torch.equal(v, init[k])
        assert changed == ("encoder" not in k), k   # encoders frozen, everything else trained
    assert all(not p.requires_grad for p in agent.encoder_parameters())


def test_cli_and_config_checks(tmp_path):
    train_mod = _load("train")
    cfg = train_mod.build_config(train_mod.parse_args(["--method", "history_mlp", "--encoder-lr", "1e-4"]))
    assert cfg["history"]["encoder_lr"] == 1e-4
    with pytest.raises(SystemExit):
        train_mod.build_config(train_mod.parse_args(["--method", "rma", "--encoder-lr", "1e-4"]))
    # frozen method end to end through train.py
    out = train_mod.main(["--method", "history_mlp_frozen", "--env-id", "Hopper-v5", "--total-steps", "256",
                          "--num-steps", "128", "--out-dir", str(tmp_path)])
    from dr_adapt.algos.ppo import load_checkpoint
    agent, _, meta = load_checkpoint(out / "model.pt")
    assert meta["method"] == "history_mlp_frozen" and agent.freeze_encoder
    # old runs have no history.encoder_lr key: reusable when requesting the default, refused otherwise
    chk = _load("check_run_config")
    import yaml
    old = yaml.safe_load((out / "config.yaml").read_text())
    old["run"]["method"] = "history_mlp"
    old["history"].pop("encoder_lr")
    req = train_mod.build_config(train_mod.parse_args(["--method", "history_mlp", "--env-id", "Hopper-v5",
                                                       "--total-steps", "256", "--num-steps", "128"]))
    assert chk.mismatches(old, req) == []
    req_lr = train_mod.build_config(train_mod.parse_args(["--method", "history_mlp", "--env-id", "Hopper-v5",
                                                          "--total-steps", "256", "--num-steps", "128",
                                                          "--encoder-lr", "1e-4"]))
    assert any("encoder_lr" in m for m in chk.mismatches(old, req_lr))
