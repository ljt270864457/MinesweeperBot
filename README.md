# Minesweeper Bot

> **English** | [简体中文](README.zh-CN.md)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ljt270864457/MinesweeperBot?quickstart=1)

A cartoon-styled Minesweeper game backed by a pure Python engine and a built-in **Dueling ResNet Double DQN** reinforcement learning agent. Play it yourself in the browser, or click **"让机器人试玩" (Auto-play)** to watch the neural network solve boards in real time.

<p align="center">
  <img src="assets/demo-16x16.gif" alt="16x16 Intermediate DQN Auto-play Demo" width="520" />
</p>

## Play Online (GitHub Codespaces)

Click the button above (or [launch Codespaces directly](https://codespaces.new/ljt270864457/MinesweeperBot?quickstart=1)) to spin up a cloud environment with zero local setup. Once the container finishes starting, port `8765` will open automatically in your browser.

## Quick Start (Local)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra rl
uv run minesweeper
```

Open <http://127.0.0.1:8765> in your browser to start playing.

## Controls & Features

- **Left-click**: Reveal a cell; click an already-revealed number to **chord** (reveal neighbors when the surrounding flag count matches).
- **Right-click / Long-press**: Place or remove a flag.
- **Keyboard**: Arrow keys to move, `Enter` / `Space` to reveal, `F` to flag, `Esc` to dismiss the result modal.
- **Board Presets**: Beginner (`9×9`, 10 mines), Intermediate (`16×16`, 40 mines), Expert (`16×30`, 99 mines), or custom dimensions and mine counts, with adjustable tile size.

## Built-in RL Bot (Pure Neural Network)

Click **"让机器人试玩"** in the bottom-right corner to let the server's built-in DQN model (`runs/dqn_16x16_v6/best.pt`) play step by step. If PyTorch or model weights are unavailable, it falls back automatically to the built-in rule-based solver.

Evaluated on 500 fixed seeds ($\epsilon = 0$, pure neural network inference without external rules or heuristics):

| Difficulty | Win Rate | Avg. Progress | Notes |
| :--- | :---: | :---: | :--- |
| **Beginner (`9×9` / 10 mines)** | **94.8%** | 99.2% | 0 fatal blunders across 500 games |
| **Intermediate (`16×16` / 40 mines)** | **81.0%** | 98.1% | Outperforms the built-in rule solver (47.0%) |

## CLI & Tests

```bash
# Evaluate the built-in DQN model
uv run --no-sync python scripts/eval_agent.py --rows 16 --cols 16 --mines 40 --games 100 --model runs/dqn_16x16_v6/best.pt --device cpu

# Run unit tests
uv run --no-sync pytest -m "not slow"
```

## HTTP / WebSocket API

All game rules run on the server, so any HTTP/WebSocket client or custom agent can play against it:

```bash
# Create a new game
curl -s -X POST http://127.0.0.1:8765/api/games \
  -H 'content-type: application/json' \
  -d '{"rows":9,"cols":9,"mines":10}'

# Reveal row 4, col 4 (0-indexed)
curl -s -X POST http://127.0.0.1:8765/api/games/<id>/actions \
  -H 'content-type: application/json' \
  -d '{"action":"reveal","row":4,"col":4}'
```

WebSocket `ws://127.0.0.1:8765/ws/games/<id>` pushes the updated board state after every move.
