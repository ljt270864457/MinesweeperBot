"""MinesweeperEnv 单元测试：覆盖编码、掩码、奖励、复现性与 Gymnasium 校验。"""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from minesweeper.env import MinesweeperEnv, encode_board


def test_encode_board_one_hot_semantics() -> None:
    cells = [
        -1, 1, 0,
        -1, 1, 0,
        -1, 2, 1,
    ]
    obs = encode_board(cells, 3, 3, mines=2)
    assert obs.shape == (13, 3, 3)
    assert obs.dtype == np.float32
    # 前 10 个通道每个格子恰好有一个 1
    assert np.allclose(obs[:10].sum(axis=0), 1.0)
    # 第 11 通道（index 10）为有效棋盘掩码，全为 1
    assert np.allclose(obs[10], 1.0)
    # 第 12/13 通道（index 11/12）为全局剩余平均雷率（2/3）与剩余安全格比例（1/3）
    assert np.allclose(obs[11], 2.0 / 3.0)
    assert np.allclose(obs[12], 1.0 / 3.0)
    # 通道 0 = 未揭开
    assert obs[0, 0, 0] == 1.0
    assert obs[0, 0, 1] == 0.0
    # 通道 1 = 数字 0，通道 2 = 数字 1，通道 3 = 数字 2
    assert obs[1, 0, 2] == 1.0
    assert obs[2, 0, 1] == 1.0
    assert obs[3, 2, 1] == 1.0


def test_gymnasium_check_env() -> None:
    # check_env 会随机采样动作，需使用 noop 模式避免采到已揭开格抛异常
    env = MinesweeperEnv(rows=5, cols=5, mines=3, invalid_action="noop")
    check_env(env, skip_render_check=True)


def test_reset_deterministic_with_seed() -> None:
    env1 = MinesweeperEnv(rows=9, cols=9, mines=10)
    env2 = MinesweeperEnv(rows=9, cols=9, mines=10)

    obs1, info1 = env1.reset(seed=42)
    obs2, info2 = env2.reset(seed=42)
    assert np.array_equal(obs1, obs2)
    assert info1["seed"] == info2["seed"] == 42

    s1, r1, t1, tr1, _ = env1.step(40)
    s2, r2, t2, tr2, _ = env2.step(40)
    assert np.array_equal(s1, s2)
    assert (r1, t1, tr1) == (r2, t2, tr2)
    # 首步必安全且奖励为 0
    assert r1 == 0.0
    assert not t1


def test_action_mask_matches_channel_zero() -> None:
    env = MinesweeperEnv(rows=5, cols=5, mines=3)
    obs, info = env.reset(seed=7)
    assert info["action_mask"].all()
    assert np.array_equal(obs[0].reshape(-1).astype(bool), env.action_masks())

    obs, _, _, _, info = env.step(12)
    mask = env.action_masks()
    assert not mask[12]
    assert np.array_equal(obs[0].reshape(-1).astype(bool), mask)
    assert np.array_equal(info["action_mask"], mask)


def test_invalid_action_modes() -> None:
    env_raise = MinesweeperEnv(rows=5, cols=5, mines=3, invalid_action="raise")
    env_raise.reset(seed=1)
    env_raise.step(12)
    with pytest.raises(ValueError):
        env_raise.step(12)

    env_pen = MinesweeperEnv(
        rows=5, cols=5, mines=3, invalid_action="penalize", invalid_penalty=-0.5
    )
    env_pen.reset(seed=1)
    env_pen.step(12)
    _, reward, term, _, _ = env_pen.step(12)
    assert reward == -0.5
    assert not term


def test_shaped_rewards_frontier_vs_guess_vs_win_lose() -> None:
    # 5x5 棋盘，手动固定 1 颗雷在右下角 index=24
    # 揭开 index=23（雷旁边数字 1）后：
    # - index=18 与 index=23 相邻 -> 边界安全格 (+0.3)
    # - index=0 与 index=23 不相邻 -> 纯盲猜安全格 (-0.3)
    # - index=24 -> 踩雷 (-1.0)
    env = MinesweeperEnv(
        rows=5,
        cols=5,
        mines=1,
        reward_mode="shaped",
        progress_reward=0.3,
        guess_penalty=-0.3,
        lose_reward=-1.0,
    )
    env.reset(seed=0, options={"mines": [24]})
    # 第 1 步点 index=23（数字 1，不级联）-> 首步给 0.0
    _, r_first, term, _, _ = env.step(23)
    assert r_first == 0.0
    assert not term

    # 第 2 步点 index=18（紧邻已揭开的 23，数字 1）-> 边界安全推进 +0.3
    _, r_frontier, term, _, _ = env.step(18)
    assert r_frontier == pytest.approx(0.3)
    assert not term

    # 第 3 步点 index=24（雷）-> -1.0 且结束
    _, r_lose, term, _, info = env.step(24)
    assert r_lose == pytest.approx(-1.0)
    assert term
    assert not info["win"]

    # 重新开一盘测试纯盲猜：先点 23（数字 1），再点远角 19（紧邻 23，不算盲猜），
    # 改点左上角 0（周围全隐藏，但 0 是数字 0 会触发级联直接赢！）
    # 用两颗雷放在 (2,2)=12 和 (4,4)=24，先点 23(数字1)，再点 11(与23不相邻，数字1，不级联)
    env2 = MinesweeperEnv(
        rows=5, cols=5, mines=2, reward_mode="shaped", guess_penalty=-0.3
    )
    env2.reset(seed=0, options={"mines": [12, 24]})
    env2.step(23)  # 首步 0.0，只揭开 23（数字 1）
    _, r_guess, term, _, _ = env2.step(11)  # 11 周围全未揭开，且是数字 1，不级联
    assert r_guess == pytest.approx(-0.3)
    assert not term


def test_sparse_reward_mode() -> None:
    env = MinesweeperEnv(rows=5, cols=5, mines=1, reward_mode="sparse")
    env.reset(seed=0, options={"mines": [24]})
    _, r1, _, _, _ = env.step(23)
    _, r2, _, _, _ = env.step(18)
    assert r1 == 0.0
    assert r2 == 0.0
    # 点 0 触发级联全清 -> 胜利 +1.0
    _, r_win, term, _, info = env.step(0)
    assert r_win == pytest.approx(1.0)
    assert term
    assert info["win"]
    assert info["progress"] == pytest.approx(1.0)


def test_ansi_render() -> None:
    env = MinesweeperEnv(rows=5, cols=5, mines=3, render_mode="ansi")
    env.reset(seed=3)
    text = env.render()
    assert text is not None
    assert len(text.splitlines()) == 5


def test_encode_board_flag_fallback() -> None:
    # 盘面存在人类插旗 (-2) 时，通道 0 视同未揭开，避免全零黑洞
    cells = [
        -2, 1, 0,
        -1, 1, 0,
        -1, 2, 1,
    ]
    obs = encode_board(cells, 3, 3, mines=2)
    assert obs[0, 0, 0] == 1.0
    assert np.allclose(obs[:10].sum(axis=0), 1.0)
    # hidden_count 含旗格共 3 个，全局雷率仍为 2/3
    assert np.allclose(obs[11], 2.0 / 3.0)


def test_area_reward_mode_and_no_first_step_bonus() -> None:
    # 5x5 棋盘，2 颗雷在 12 和 24，共 23 个安全格
    env = MinesweeperEnv(
        rows=5, cols=5, mines=2, reward_mode="area", area_reward_scale=1.0
    )
    env.reset(seed=0, options={"mines": [12, 24]})
    # 第 1 步固定给 0.0
    _, r1, term, _, _ = env.step(23)
    assert r1 == 0.0
    assert not term

    # 第 2 步单点揭开 1 个非紧邻数字的安全格（index=11，数字 1，不级联）
    # area 模式下不施加 guess_penalty，严格按揭开比例 1/23 计分
    _, r2, term, _, _ = env.step(11)
    assert r2 == pytest.approx(1.0 / 23.0)
    assert not term

    # 第 3 步踩雷 -> -1.0
    _, r3, term, _, info = env.step(24)
    assert r3 == pytest.approx(-1.0)
    assert term
    assert not info["win"]


def test_random_first_step_reset() -> None:
    env = MinesweeperEnv(
        rows=9, cols=9, mines=10, reward_mode="area", random_first_step=True
    )
    obs, info = env.reset(seed=123)
    assert info["revealed"] >= 1
    assert not env.game.is_over()
    assert obs[0].sum() < 81
