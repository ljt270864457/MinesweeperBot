#!/usr/bin/env python3
"""随机 agent 基准：用 HTTP 接口随机揭格，下完 N 局并统计。

用法::

    uv run python agents/random_agent.py --games 100 --url http://127.0.0.1:8765

每局只在**服务端返回的隐藏格**里随机挑一个 reveal；因此正常情况下的
无效动作数应为 0。统计口径：

* 胜率 = 胜利局数 / 总局数；
* 平均步数 = 所有局最终 ``steps`` 的平均值（含失败局）；
* 无效动作 = 被服务端拒绝的动作请求数。
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# 允许直接 `python agents/random_agent.py` 或 `python -m agents.random_agent`。
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agents.client import DEFAULT_URL, ApiClient, ApiError  # noqa: E402

HIDDEN: int = -1
TERMINAL: frozenset[str] = frozenset({"won", "lost"})


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="随机下完 N 局扫雷并统计胜率 / 平均步数 / 无效动作。",
    )
    parser.add_argument(
        "--games", type=int, default=100, help="局数（默认 100）。"
    )
    parser.add_argument(
        "--url", default=DEFAULT_URL, help=f"服务地址（默认 {DEFAULT_URL}）。"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="随机种子（便于复现）。"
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
    games: int,
    seed: int | None,
    rows: int,
    cols: int,
    mines: int,
) -> int:
    if games < 1:
        raise SystemExit("--games 必须至少为 1。")

    rng = random.Random(seed)
    wins = 0
    steps_total = 0
    invalid = 0
    completed = 0

    with ApiClient(base_url) as client:
        client.health()
        for number in range(1, games + 1):
            game = client.create(rows=rows, cols=cols, mines=mines)
            game_id = game["id"]
            try:
                for _ in range(rows * cols * 2):
                    if game["status"] in TERMINAL:
                        break
                    hidden = [
                        index
                        for index, value in enumerate(game["cells"])
                        if value == HIDDEN
                    ]
                    if not hidden:
                        break
                    index = hidden[rng.randrange(len(hidden))]
                    try:
                        body = client.action(game_id, "reveal", index=index)
                    except ApiError as exc:
                        invalid += 1
                        if exc.code in {"game_over", "unknown_game"}:
                            break
                        game = client.state(game_id)
                        continue
                    game = body["game"]
            finally:
                try:
                    client.delete(game_id)
                except ApiError:
                    pass

            completed += 1
            steps_total += int(game.get("steps", 0))
            if game["status"] == "won":
                wins += 1
            if number % 10 == 0 or number == games:
                print(
                    f"  已完成 {number}/{games} 局，"
                    f"当前胜率 {wins / number:.1%}",
                    file=sys.stderr,
                )

    average_steps = steps_total / completed if completed else 0.0
    win_rate = wins / completed if completed else 0.0
    print(f"URL:        {base_url.rstrip('/')}")
    print(f"configuration: {rows}×{cols} / {mines} 雷")
    print(f"games:      {completed}")
    print(f"wins:       {wins}")
    print(f"win rate:   {win_rate:.1%} ({wins}/{completed})")
    print(f"avg steps:  {average_steps:.2f}")
    print(f"invalid actions: {invalid}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return run(
        base_url=args.url,
        games=args.games,
        seed=args.seed,
        rows=args.rows,
        cols=args.cols,
        mines=args.mines,
    )


if __name__ == "__main__":  # pragma: no cover - 手工运行入口
    raise SystemExit(main())
