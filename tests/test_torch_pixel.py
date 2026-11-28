"""Unit tests for PyTorch Apple-AMX Pixel ConvNet & 84x84x4 Atari Nature-CNN trainers."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch

try:
    import pytest
except ImportError:
    from _minipytest import pytest

from src.rl.torch_pixel_ppo import (
    MinAtarConvActorCritic,
    NatureCNNActorCritic,
    TorchPixelConfig,
    nn_diff_scale_torch,
    train_atari_torch_single_seed,
    train_minatar_torch_single_seed,
)


def test_network_shapes_and_init():
    m_net = MinAtarConvActorCritic(num_actions=9)
    logits, val = m_net(torch.zeros(4, 4, 10, 10))
    assert logits.shape == (4, 9) and val.shape == (4,)

    n_net = NatureCNNActorCritic(num_actions=18)
    logits_a, val_a = n_net(torch.zeros(4, 4, 84, 84))
    assert logits_a.shape == (4, 18) and val_a.shape == (4,)


def test_nn_diff_torch_masks_duplicates():
    rng = np.random.default_rng(0)
    obs0 = torch.zeros(8, 4, 10, 10)
    obs1 = torch.ones(8, 4, 10, 10)
    obs = torch.cat([obs0, obs1], dim=0)
    adv0 = torch.tensor(10.0 + 0.05 * rng.normal(size=(8,)), dtype=torch.float32)
    adv1 = torch.tensor(-10.0 + 0.05 * rng.normal(size=(8,)), dtype=torch.float32)
    adv = torch.cat([adv0, adv1], dim=0)
    _, tau_nn = nn_diff_scale_torch(obs, adv)
    assert float(tau_nn) > 10.0


@pytest.mark.parametrize("env_name,k,loss,norm,tkl,adap", [
    ("breakout", 9, "ppo_clip", "batch_norm", 0.0, False),
    ("breakout", 9, "ppo_clip", "batch_norm", 0.015, False),
    ("breakout", 9, "spo", "batch_norm", 0.0, False),
    ("breakout", 9, "kl_ppo", "batch_norm", 0.0, False),
    ("asterix", 15, "bipo_chi2_rb", "nn_diff", 0.0, False),
    ("asterix", 15, "bipo_chi2_rb", "none", 0.0, True),
    ("asterix", 15, "bipo_kl_rb", "nn_diff", 0.0, False),
    ("asterix", 15, "bipo_kl_rb", "none", 0.0, True),
])
def test_minatar_torch_all_methods_smoke(env_name, k, loss, norm, tkl, adap):
    cfg = TorchPixelConfig(
        env_name=env_name,
        num_actions=k,
        loss_type=loss,
        adv_norm_mode=norm,
        target_kl=tkl,
        adaptive_tau=adap,
        num_envs=4,
        rollout_len=16,
        num_updates=2,
    )
    h = train_minatar_torch_single_seed(cfg, seed=0)
    assert len(h["mean_true_episode_return"]) == 2
    for key in ("mean_true_episode_return", "exact_kl", "max_ratio", "policy_entropy", "critic_mse", "mean_tau"):
        assert np.all(np.isfinite(h[key])), f"Non-finite {key}"


def test_atari_pixel84_smoke():
    cfg = TorchPixelConfig(
        env_name="ALE/Boxing-v5",
        num_actions=18,
        loss_type="bipo_kl_rb",
        adv_norm_mode="none",
        adaptive_tau=True,
        num_envs=2,
        rollout_len=16,
        num_updates=2,
        lr=2.5e-4,
    )
    h = train_atari_torch_single_seed(cfg, seed=0)
    assert len(h["mean_true_episode_return"]) == 2
    assert np.all(np.isfinite(h["exact_kl"]))
    assert np.all(np.isfinite(h["mean_tau"]))


if __name__ == "__main__":
    from _minipytest import run_all
    run_all(globals())
