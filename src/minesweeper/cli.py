"""``minesweeper`` 命令行入口：启动本地 uvicorn 服务。

默认只绑定 ``127.0.0.1:8765``（契约与任务书的安全要求），启动后打印访问
地址和 ``/docs`` 地址。``--host`` / ``--port`` 可覆盖。
"""

from __future__ import annotations

import argparse
import os
from typing import Sequence

import uvicorn

from .server import DEFAULT_MODEL_PATH

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8765


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minesweeper",
        description="启动 Minesweeper REST + WebSocket 服务。",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"监听地址（默认 {DEFAULT_HOST}，仅本机访问）。",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"监听端口（默认 {DEFAULT_PORT}）。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """解析参数并启动 uvicorn；``argv`` 便于测试时传入。"""

    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error(f"port 必须在 1..65535 之间，收到 {args.port}。")

    model_path = os.environ.setdefault(
        "MINESWEEPER_MODEL_PATH", DEFAULT_MODEL_PATH
    )

    # 0.0.0.0 只用于显示时替换成本机地址，不改实际绑定。
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    base_url = f"http://{display_host}:{args.port}"
    print(f"Minesweeper 服务已启动：{base_url}", flush=True)
    print(f"API 文档：{base_url}/docs", flush=True)
    print(f"默认 DQN 模型路径（MINESWEEPER_MODEL_PATH）：{model_path}", flush=True)

    uvicorn.run(
        "minesweeper.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":  # pragma: no cover - 手工启动入口
    main()
