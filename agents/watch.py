#!/usr/bin/env python3
"""开一局 autoplay 并打印围观地址，然后退出（服务端任务继续跑）。

用法::

    uv run python agents/watch.py --url http://127.0.0.1:8765 \
        --strategy rule --speed 300

浏览器打开打印出的 ``http://127.0.0.1:8765/?game=<id>`` 即可实时围观；
停止方法：页面上的「让机器人停下」，或打印出的 ``curl -X DELETE`` 命令。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agents.client import DEFAULT_URL, ApiClient  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="创建一局、启动 autoplay，打印可实时围观的地址后退出。",
    )
    parser.add_argument(
        "--url", default=DEFAULT_URL, help=f"服务地址（默认 {DEFAULT_URL}）。"
    )
    parser.add_argument(
        "--strategy",
        choices=("rule", "random"),
        default="rule",
        help="机器人策略（默认 rule）。",
    )
    parser.add_argument(
        "--speed", type=int, default=300, help="每步间隔毫秒（默认 300）。"
    )
    parser.add_argument("--rows", type=int, default=9, help="行数（默认 9）。")
    parser.add_argument("--cols", type=int, default=9, help="列数（默认 9）。")
    parser.add_argument(
        "--mines", type=int, default=10, help="雷数（默认 10）。"
    )
    return parser


def run(
    *,
    base_url: str,
    strategy: str,
    speed: int,
    rows: int,
    cols: int,
    mines: int,
) -> int:
    base = base_url.rstrip("/")
    with ApiClient(base) as client:
        client.health()
        game = client.create(rows=rows, cols=cols, mines=mines)
        game_id = game["id"]
        client.start_autoplay(
            game_id, strategy=strategy, speed_ms=speed
        )

    print(
        f"已创建会话 {game_id}（{rows}×{cols} / {mines} 雷，"
        f"strategy={strategy}，speed={speed}ms）。"
    )
    print(f"围观地址：{base}/?game={game_id}")
    print(
        "停止：页面点「让机器人停下」，或执行 "
        f"curl -X DELETE {base}/api/games/{game_id}/autoplay"
    )
    print("本脚本已退出；服务端后台任务会继续推进，直到终局或被停止。")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return run(
        base_url=args.url,
        strategy=args.strategy,
        speed=args.speed,
        rows=args.rows,
        cols=args.cols,
        mines=args.mines,
    )


if __name__ == "__main__":  # pragma: no cover - 手工运行入口
    raise SystemExit(main())
