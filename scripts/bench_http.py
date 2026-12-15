#!/usr/bin/env python3
"""对已运行的 Minesweeper HTTP 服务做动作吞吐基准。

用法::

    uv run python scripts/bench_http.py --url http://127.0.0.1:8765 --steps 1000

每轮创建一个 9×9 / 10 雷的会话，依次 reveal 未揭开的格子；踩雷或胜利后
自动重开。只统计返回 200 的成功动作；会话创建与错误请求不计入 steps，
但会额外报告，便于判断吞吐是否被重开拖慢。
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import httpx


def _create_game(client: httpx.Client) -> dict[str, Any]:
    response = client.post(
        "/api/games", json={"rows": 9, "cols": 9, "mines": 10}
    )
    response.raise_for_status()
    return response.json()["game"]


def _first_hidden(cells: list[int]) -> int | None:
    for index, value in enumerate(cells):
        if value == -1:
            return index
    return None


def run(base_url: str, steps: int) -> int:
    url = base_url.rstrip("/")
    successes = 0
    requests = 0
    errors = 0
    games = 0

    with httpx.Client(base_url=url, timeout=10.0) as client:
        health = client.get("/api/health")
        health.raise_for_status()

        game = _create_game(client)
        games += 1
        started = time.perf_counter()

        while successes < steps:
            if game["status"] in {"won", "lost"}:
                game = _create_game(client)
                games += 1
                continue

            index = _first_hidden(game["cells"])
            if index is None:
                game = _create_game(client)
                games += 1
                continue

            response = client.post(
                f"/api/games/{game['id']}/actions",
                json={"action": "reveal", "index": index},
            )
            requests += 1
            if response.status_code == 200:
                game = response.json()["game"]
                successes += 1
                continue

            errors += 1
            if response.status_code >= 500:
                response.raise_for_status()
            if errors > steps * 2 + 100:
                raise RuntimeError(
                    f"错误请求过多（{errors}），终止基准：{response.text}"
                )
            game = _create_game(client)
            games += 1

        elapsed = time.perf_counter() - started

    rate = successes / elapsed if elapsed > 0 else float("inf")
    print(f"URL:        {url}")
    print(f"steps:      {successes}")
    print(f"elapsed:    {elapsed:.3f} s")
    print(f"throughput: {rate:.1f} steps/s")
    print(f"requests:   {requests}（errors={errors}, games={games}）")
    if rate < 500:
        print("警告：吞吐低于 500 steps/s 目标。", file=sys.stderr)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="对已运行的 Minesweeper 服务做 HTTP 动作吞吐基准。"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8765",
        help="服务地址（默认 http://127.0.0.1:8765）。",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="成功动作数（默认 1000）。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.steps <= 0:
        parser.error("--steps 必须大于 0。")
    try:
        return run(args.url, args.steps)
    except httpx.HTTPError as exc:
        print(f"基准失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
