"""ResNet Actor-Critic 网络、Action Mask、对称增强与多进程向量化环境单测。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from minesweeper.env import NUM_CHANNELS
from minesweeper.ppo import (
    PPO_MODEL_TYPE,
    MinesweeperResNetAC,
    augment_ppo_minibatch,
    detect_checkpoint_type,
    load_ppo_checkpoint,
    masked_categorical,
    save_ppo_checkpoint,
    select_ppo_action,
    select_ppo_actions_batch,
)
from minesweeper.vec_env import SubprocMinesweeperEnv


@pytest.mark.parametrize("shape", [(9, 9), (16, 16), (16, 30)])
def test_resnet_ac_size_agnostic_forward(shape: tuple[int, int]) -> None:
    rows, cols = shape
    model = MinesweeperResNetAC(
        in_channels=NUM_CHANNELS,
        channels=32,
        num_blocks=2,
        use_global_context=True,
    )
    x = torch.randn(3, NUM_CHANNELS, rows, cols)
    logits, values = model(x)
    assert logits.shape == (3, rows * cols)
    assert values.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


def test_masked_categorical_zero_prob_on_illegal() -> None:
    logits = torch.tensor([[10.0, 5.0, -2.0, 0.0]])
    mask = torch.tensor([[False, True, True, False]])
    dist = masked_categorical(logits, mask)
    probs = dist.probs
    assert probs[0, 0].item() == pytest.approx(0.0, abs=1e-7)
    assert probs[0, 3].item() == pytest.approx(0.0, abs=1e-7)
    assert probs[0, 1].item() + probs[0, 2].item() == pytest.approx(1.0, abs=1e-6)
    for _ in range(20):
        a = int(dist.sample().item())
        assert a in (1, 2)


def test_augment_ppo_minibatch_preserves_alignment() -> None:
    rng = np.random.default_rng(7)
    # 4x4 正方形：在每个样本里只把 action 位置在通道 0 标为 1，验证增强后仍精准对齐
    for rows, cols in [(5, 5), (4, 6)]:
        b = 16
        obs = np.zeros((b, NUM_CHANNELS, rows, cols), dtype=np.float32)
        actions = rng.integers(0, rows * cols, size=b)
        masks = np.zeros((b, rows * cols), dtype=bool)
        for i, a in enumerate(actions):
            r, c = divmod(int(a), cols)
            obs[i, 0, r, c] = 1.0
            masks[i, a] = True

        for _ in range(10):
            obs_aug, act_aug, mask_aug = augment_ppo_minibatch(
                obs.copy(), actions.copy(), masks.copy(), rng
            )
            for i, a in enumerate(act_aug):
                r, c = divmod(int(a), cols)
                assert obs_aug[i, 0, r, c] == 1.0
                assert mask_aug[i, a]
                assert mask_aug[i].sum() == 1


def test_ppo_checkpoint_roundtrip_and_selection(tmp_path: Path) -> None:
    model = MinesweeperResNetAC(
        in_channels=NUM_CHANNELS,
        channels=32,
        num_blocks=2,
        use_global_context=True,
    )
    ckpt = tmp_path / "ppo_test.pt"
    save_ppo_checkpoint(ckpt, model, meta={"step": 12000, "board": "9x9/10"})
    assert detect_checkpoint_type(ckpt) == PPO_MODEL_TYPE

    loaded, meta = load_ppo_checkpoint(ckpt, device="cpu")
    assert meta["step"] == 12000

    obs = np.zeros((NUM_CHANNELS, 9, 9), dtype=np.float32)
    obs[0] = 1.0
    obs[10] = 1.0
    mask = np.ones((81,), dtype=bool)
    mask[:10] = False

    a_single = select_ppo_action(loaded, obs, mask, device=torch.device("cpu"))
    a_batch = select_ppo_actions_batch(
        loaded, obs[None], mask[None], device=torch.device("cpu")
    )
    assert a_single == int(a_batch[0])
    assert mask[a_single]


@pytest.mark.parametrize("num_workers", [1, 2])
def test_subproc_minesweeper_env_reset_and_step(num_workers: int) -> None:
    with SubprocMinesweeperEnv(
        num_envs=4,
        rows=5,
        cols=5,
        mines=3,
        reward_mode="area",
        random_first_step=True,
        num_workers=num_workers,
        seed=99,
    ) as vec_env:
        obs, masks = vec_env.reset()
        assert obs.shape == (4, NUM_CHANNELS, 5, 5)
        assert masks.shape == (4, 25)
        assert masks.any(axis=1).all()

        # 选合法动作步进 5 次
        for _ in range(5):
            actions = np.array(
                [int(np.flatnonzero(m)[0]) for m in masks], dtype=np.int64
            )
            obs, masks, rewards, dones, stats = vec_env.step(actions)
            assert obs.shape == (4, NUM_CHANNELS, 5, 5)
            assert masks.shape == (4, 25)
            assert rewards.shape == (4,)
            assert dones.shape == (4,)
            assert masks.any(axis=1).all()
            assert "ep_done" in stats
