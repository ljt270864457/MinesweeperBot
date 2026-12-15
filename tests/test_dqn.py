"""全卷积 Double DQN、PER、对称增强、存取与评估工具单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agents.train_dqn import (  # noqa: E402
    ReplayBuffer,
    augment_transition_batch,
    main as train_dqn_main,
    soft_update_target,
    train_step,
)
from minesweeper.dqn import (  # noqa: E402
    MinesweeperDQN,
    MinesweeperResNetDQN,
    load_checkpoint,
    save_checkpoint,
    select_action,
    select_actions_batch,
)
from minesweeper.engine import Config, Game  # noqa: E402
from minesweeper.env import NUM_CHANNELS  # noqa: E402
from scripts.eval_agent import find_definite_safe_cells  # noqa: E402


def test_fcn_size_generalization() -> None:
    for use_gc in (False, True):
        model = MinesweeperDQN(
            in_channels=NUM_CHANNELS,
            channels=32,
            num_layers=4,
            use_global_context=use_gc,
        )
        model.eval()
        for rows, cols in [(5, 5), (9, 9), (16, 16), (16, 30)]:
            x = torch.zeros((2, NUM_CHANNELS, rows, cols), dtype=torch.float32)
            out = model(x)
            assert out.shape == (2, rows * cols)


def test_global_context_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = MinesweeperDQN(
        in_channels=NUM_CHANNELS,
        channels=32,
        num_layers=4,
        use_global_context=True,
    )
    ckpt = tmp_path / "gc.pt"
    save_checkpoint(ckpt, model, {"step": 5000, "global_context": True})

    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert loaded.use_global_context is True
    assert meta["global_context"] is True
    x = torch.randn((2, NUM_CHANNELS, 16, 16))
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), loaded(x))


def test_select_action_respects_mask_and_channel_slice() -> None:
    # 兼容旧版 10 通道模型接收 11 通道观测
    model = MinesweeperDQN(in_channels=10, channels=16, num_layers=2)
    obs = np.zeros((NUM_CHANNELS, 5, 5), dtype=np.float32)
    mask = np.zeros(25, dtype=bool)
    mask[17] = True
    obs[0, 3, 2] = 1.0  # index 17

    action_greedy = select_action(
        model, obs, mask, device=torch.device("cpu"), eps=0.0
    )
    assert action_greedy == 17

    action_explore = select_action(
        model,
        obs,
        mask,
        device=torch.device("cpu"),
        eps=1.0,
        rng=np.random.default_rng(0),
    )
    assert action_explore == 17


def test_select_actions_batch_matches_single_and_masks() -> None:
    model = MinesweeperDQN(in_channels=NUM_CHANNELS, channels=16, num_layers=2)
    model.eval()
    rng = np.random.default_rng(7)
    obs_batch = np.zeros((4, NUM_CHANNELS, 5, 5), dtype=np.float32)
    mask_batch = np.zeros((4, 25), dtype=bool)
    for i in range(4):
        obs_batch[i, 0] = 1.0
        obs_batch[i, 10] = 1.0
        mask_batch[i, [i * 3, i * 3 + 1, 24 - i]] = True

    batch_actions = select_actions_batch(
        model, obs_batch, mask_batch, device=torch.device("cpu"), eps=0.0
    )
    for i in range(4):
        single = select_action(
            model, obs_batch[i], mask_batch[i], device=torch.device("cpu"), eps=0.0
        )
        assert int(batch_actions[i]) == single

    # eps=1.0 时全部落入合法 mask 内
    explore_actions = select_actions_batch(
        model, obs_batch, mask_batch, device=torch.device("cpu"), eps=1.0, rng=rng
    )
    for i, a in enumerate(explore_actions):
        assert mask_batch[i, int(a)]


def test_replay_buffer_push_batch_wraparound() -> None:
    buf = ReplayBuffer(
        capacity=6, rows=5, cols=5, in_channels=NUM_CHANNELS, use_per=False
    )
    s = np.zeros((4, NUM_CHANNELS, 5, 5), dtype=np.float32)
    a1 = np.array([1, 2, 3, 4], dtype=np.int64)
    r1 = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    d1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    buf.push_batch(s, a1, r1, s, d1)
    assert len(buf) == 4

    # 再写入 4 条触发环形回绕（ptr: 4 -> 2, size 封顶 6）
    a2 = np.array([5, 6, 7, 8], dtype=np.int64)
    r2 = np.array([0.5, 0.6, 0.7, 0.8], dtype=np.float32)
    d2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    buf.push_batch(s, a2, r2, s, d2)
    assert len(buf) == 6
    assert buf.a.tolist() == [7, 8, 3, 4, 5, 6]


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = MinesweeperDQN(in_channels=NUM_CHANNELS, channels=16, num_layers=2)
    ckpt = tmp_path / "test.pt"
    save_checkpoint(ckpt, model, {"step": 123, "board": "5x5/3"})

    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert meta["step"] == 123
    x = torch.randn((1, NUM_CHANNELS, 9, 9))
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), loaded(x))


def test_augment_transition_batch_alignment() -> None:
    # 验证正方形 5×5 和长方形 4×6 下，动作索引变换与张量像素变换完全对齐
    rng = np.random.default_rng(123)
    for rows, cols in [(5, 5), (4, 6)]:
        for _ in range(30):
            s = np.zeros((2, NUM_CHANNELS, rows, cols), dtype=np.float32)
            s_next = np.zeros_like(s)
            actions = np.array([1 * cols + 2, 2 * cols + 0], dtype=np.int64)
            for b, a in enumerate(actions):
                r, c = divmod(int(a), cols)
                s[b, 0, r, c] = 1.0
                s_next[b, 2, r, c] = 1.0

            s_aug, a_aug, sn_aug = augment_transition_batch(s, actions, s_next, rng)
            for b, a_new in enumerate(a_aug):
                r_new, c_new = divmod(int(a_new), cols)
                assert s_aug[b, 0, r_new, c_new] == 1.0
                assert sn_aug[b, 2, r_new, c_new] == 1.0


def test_replay_buffer_per_and_double_dqn_step() -> None:
    buf = ReplayBuffer(
        capacity=16, rows=5, cols=5, in_channels=NUM_CHANNELS, use_per=True
    )
    s = np.zeros((NUM_CHANNELS, 5, 5), dtype=np.float32)
    s[0] = 1.0
    s[10] = 1.0
    s_next = s.copy()
    s_next[0, 0, 0] = 0.0
    s_next[2, 0, 0] = 1.0
    for i in range(8):
        buf.push(s, i, 0.3, s_next, i == 7)
    assert len(buf) == 8

    q_net = MinesweeperDQN(in_channels=NUM_CHANNELS, channels=16, num_layers=2)
    target_net = MinesweeperDQN(in_channels=NUM_CHANNELS, channels=16, num_layers=2)
    opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)
    batch = buf.sample(
        4, np.random.default_rng(0), torch.device("cpu"), beta=0.5, augment=True
    )
    loss, td_errors = train_step(
        q_net, target_net, opt, batch, gamma=0.1, double_dqn=True
    )
    assert np.isfinite(loss) and loss >= 0.0
    assert td_errors.shape == (4,)
    buf.update_priorities(batch[6], td_errors)


def test_find_definite_safe_cells_without_flags() -> None:
    game = Game(Config(5, 5, 1), mines=[0])
    game.cells = [
        -1, 1, 0, 0, 0,
        -1, 1, 0, 0, 0,
        0,  0, 0, 0, 0,
        0,  0, 0, 0, 0,
        0,  0, 0, 0, 0,
    ]
    assert find_definite_safe_cells(game) == set()

    # 若把 5 揭开为 1，再留 10 为隐藏：
    # index=1(数字1) 唯一隐藏邻格是 0 -> 0 必雷；
    # index=5(数字1) 隐藏邻格是 {0, 10}，因为 0 已确定是雷 -> 10 必安全！
    game.cells[5] = 1
    game.cells[10] = -1
    assert find_definite_safe_cells(game) == {10}


def test_server_autoplay_auto_uses_dqn_and_falls_back_to_rule(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient

    from minesweeper.server import create_app

    # 1. 模型存在且可用：auto 走 dqn
    ckpt = tmp_path / "best.pt"
    model = MinesweeperDQN(in_channels=NUM_CHANNELS, channels=16, num_layers=2)
    save_checkpoint(ckpt, model, {"step": 180000, "win_rate": 85.8})

    app_with_model = create_app(dqn_model_path=ckpt)
    with TestClient(app_with_model) as client:
        gid = client.post(
            "/api/games", json={"rows": 5, "cols": 5, "mines": 3, "seed": 1}
        ).json()["game"]["id"]
        resp = client.post(
            f"/api/games/{gid}/autoplay",
            json={"strategy": "auto", "speedMs": 50},
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["strategy"] == "dqn"
        assert "DQN" in body["label"]
        assert "fallbackReason" not in body
        client.delete(f"/api/games/{gid}/autoplay")

    # 2. 模型不存在：auto 自动回退 rule，并携带 fallbackReason
    missing = tmp_path / "missing.pt"
    app_no_model = create_app(dqn_model_path=missing)
    with TestClient(app_no_model) as client:
        gid = client.post(
            "/api/games", json={"rows": 5, "cols": 5, "mines": 3, "seed": 1}
        ).json()["game"]["id"]
        resp = client.post(
            f"/api/games/{gid}/autoplay",
            json={"strategy": "auto", "speedMs": 50},
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["strategy"] == "rule"
        assert body["fallbackReason"] is not None
        client.delete(f"/api/games/{gid}/autoplay")


def test_dueling_resnet_size_generalization_and_valid_centering() -> None:
    model = MinesweeperResNetDQN(
        in_channels=NUM_CHANNELS,
        channels=32,
        num_blocks=2,
        use_global_context=True,
        dueling=True,
    )
    model.eval()
    for rows, cols in [(5, 5), (9, 9), (16, 16), (16, 30)]:
        # 包含全零样本和正常部分隐藏样本
        x = torch.zeros((2, NUM_CHANNELS, rows, cols), dtype=torch.float32)
        x[1, 0, :2, :2] = 1.0  # 4 个合法隐藏格
        x[1, 10] = 1.0
        with torch.no_grad():
            q = model(x)
            assert q.shape == (2, rows * cols)
            assert torch.isfinite(q).all()

            # 校验样本 1 在合法隐藏格上的 Q 均值严格等于 val_head 输出 V(s)
            feat = model.backbone(model.stem(x[1:2]))
            ctx = torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)
            val = model.val_head(ctx).item()  # type: ignore[misc]
            valid_mask = x[1, 0].flatten() > 0.5
            assert np.isclose(q[1, valid_mask].mean().item(), val, atol=1e-5)


def test_dueling_resnet_checkpoint_roundtrip(tmp_path: Path) -> None:
    from minesweeper.ppo import detect_checkpoint_type

    model = MinesweeperResNetDQN(
        in_channels=NUM_CHANNELS,
        channels=32,
        num_blocks=2,
        use_global_context=True,
        dueling=True,
    )
    ckpt = tmp_path / "dueling_resnet.pt"
    save_checkpoint(ckpt, model, {"step": 1000, "arch": "dueling_resnet"})

    assert detect_checkpoint_type(ckpt) == "dqn"
    loaded, meta = load_checkpoint(ckpt, device="cpu")
    assert isinstance(loaded, MinesweeperResNetDQN)
    assert loaded.dueling is True
    assert loaded.num_blocks == 2
    assert meta["arch"] == "dueling_resnet"

    x = torch.randn((2, NUM_CHANNELS, 16, 16))
    x[:, 0] = (x[:, 0] > 0).float()
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), loaded(x))


def test_soft_update_target() -> None:
    online = MinesweeperResNetDQN(in_channels=NUM_CHANNELS, channels=16, num_blocks=1)
    target = MinesweeperResNetDQN(in_channels=NUM_CHANNELS, channels=16, num_blocks=1)
    with torch.no_grad():
        for p in online.parameters():
            p.fill_(2.0)
        for p in target.parameters():
            p.fill_(0.0)
    soft_update_target(target, online, tau=0.25)
    for p in target.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.5))


def test_train_dqn_dueling_resnet_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "dqn_v6_smoke"
    rc = train_dqn_main(
        [
            "--rows",
            "5",
            "--cols",
            "5",
            "--mines",
            "3",
            "--arch",
            "dueling_resnet",
            "--channels",
            "16",
            "--blocks",
            "1",
            "--steps",
            "64",
            "--num-envs",
            "4",
            "--num-workers",
            "1",
            "--batch-size",
            "8",
            "--buffer-size",
            "128",
            "--warmup",
            "16",
            "--train-every",
            "8",
            "--eval-every",
            "32",
            "--eval-games",
            "4",
            "--log-every",
            "32",
            "--no-tb",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    best_ckpt = out_dir / "best.pt"
    assert best_ckpt.exists()
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()

    loaded, meta = load_checkpoint(best_ckpt, device="cpu")
    assert isinstance(loaded, MinesweeperResNetDQN)
    assert meta["arch"] == "dueling_resnet"
    assert "fatal_blunder_rate" in meta
    assert "guess_survival_rate" in meta
