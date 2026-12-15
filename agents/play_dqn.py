#!/usr/bin/env python3
"""加载已训练的 DQN 权重，通过本地服务在浏览器里实时围观 AI 扫雷。

用法示例::

    # 终端 1：启动游戏服务
    uv run minesweeper

    # 终端 2：让训好的 DQN 下 1 局并打印浏览器围观地址
    uv run python agents/play_dqn.py --model runs/dqn_9x9/best.pt --speed 400

    # 也可以直接把 9×9 权重放到 16×16 棋盘上围观！
    uv run python agents/play_dqn.py --model runs/dqn_9x9/best.pt \\
        --rows 16 --cols 16 --mines 40 --speed 250
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agents.client import DEFAULT_URL, ApiClient  # noqa: E402
from minesweeper.dqn import (  # noqa: E402
    load_checkpoint,
    pick_device,
    select_action,
)
from minesweeper.engine import HIDDEN  # noqa: E402
from minesweeper.env import encode_board  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="用训好的 DQN 玩一局，供浏览器实时围观。")
    p.add_argument("--model", required=True, help="DQN checkpoint 路径（.pt）。")
    p.add_argument(
        "--url", default=DEFAULT_URL, help=f"服务地址（默认 {DEFAULT_URL}）。"
    )
    p.add_argument("--rows", type=int, default=9, help="行数（默认 9）。")
    p.add_argument("--cols", type=int, default=9, help="列数（默认 9）。")
    p.add_argument("--mines", type=int, default=10, help="雷数（默认 10）。")
    p.add_argument("--seed", type=int, default=None, help="可选：指定固定 seed。")
    p.add_argument(
        "--speed", type=int, default=350, help="每步间隔毫秒（默认 350）。"
    )
    p.add_argument(
        "--delay-start",
        type=float,
        default=3.0,
        help="打印围观地址后等待多少秒再落子（默认 3.0s，方便打开网页）。",
    )
    p.add_argument(
        "--device", default="auto", help="推理设备：auto / cpu / mps / cuda。"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    device = pick_device(args.device)
    model, meta = load_checkpoint(args.model, device=device)

    base = args.url.rstrip("/")
    with ApiClient(base) as client:
        client.health()
        game = client.create(
            rows=args.rows, cols=args.cols, mines=args.mines, seed=args.seed
        )
        game_id = game["id"]
        print(
            f"已加载模型 {args.model}（训练配置：{meta.get('board', '未知')}，"
            f"步数：{meta.get('step', '?')}）"
        )
        print(f"围观地址：{base}/?game={game_id}")
        if args.delay_start > 0:
            print(f"{args.delay_start:.1f} 秒后开始落子，请先在浏览器打开上方链接...")
            time.sleep(args.delay_start)

        step_interval = max(0.0, args.speed / 1000.0)
        n = args.rows * args.cols

        while game["status"] not in ("won", "lost"):
            cells = game["cells"]
            obs = encode_board(cells, args.rows, args.cols, mines=args.mines)
            mask = np.fromiter((c == HIDDEN for c in cells), dtype=bool, count=n)
            if not mask.any():
                break
            action = select_action(model, obs, mask, device=device, eps=0.0)
            resp = client.action(game_id, "reveal", index=action)
            game = resp["game"]
            if game["status"] not in ("won", "lost") and step_interval > 0:
                time.sleep(step_interval)

        outcome = "胜利 🎉" if game["status"] == "won" else "踩雷 💥"
        print(
            f"对局结束：{outcome} | 步数={game['steps']} | "
            f"揭开={game['revealed']}/{n - args.mines} | seed={game['seed']}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
