# 扫雷小队 · Minesweeper Lab

> [English](README.md) | **简体中文**

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/ljt270864457/MinesweeperBot?quickstart=1)

一个卡通画风的纯 Python 扫雷游戏，内置基于 **Dueling ResNet Double DQN** 的纯强化学习机器人。你可以亲自上手游玩，也可以点击「让机器人试玩」观看 AI 自动推理通关。

<p align="center">
  <img src="assets/demo-16x16.gif" alt="16×16 中级场 DQN 机器人自动通关演示" width="520" />
</p>

## 在线试玩（GitHub Codespaces）

点击上方徽章或[直接启动 Codespaces](https://codespaces.new/ljt270864457/MinesweeperBot?quickstart=1)，无需本地配置环境。容器启动完成后会自动运行服务并弹出 `8765` 端口的浏览器页面，直接开玩。

## 本地快速开始

需要 Python 3.12 与 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync --extra rl
uv run minesweeper
```

启动后在浏览器打开 <http://127.0.0.1:8765> 即可开始游玩。

## 操作说明

- **左键**：揭开格子；点击已揭开的数字格可自动 **chord**（周围旗数匹配时掀开其余邻格）
- **右键 / 触屏长按**：插旗标记地雷
- **键盘**：方向键移动、`Enter` / `Space` 揭开、`F` 插旗、`Esc` 关闭结果弹窗
- **难度切换**：支持初级（9×9 / 10 雷）、中级（16×16 / 40 雷）、高级（16×30 / 99 雷）以及自定义棋盘大小与雷数，格砖大小可自由调节

## 机器人试玩（纯强化学习）

点击页面右下角 **「让机器人试玩」**，服务端会自动调用内置的 DQN 模型（`runs/dqn_16x16_v6/best.pt`）逐帧推理；如果本地未加载模型权重或未安装 PyTorch，会自动回退到内置规则求解器。

内置模型（纯神经网络推理、无外部规则辅助）在固定 500 局盲测（$\epsilon = 0$）下的表现：

| 棋盘规格 | 胜率 | 平均完成进度 | 说明 |
| :--- | :---: | :---: | :--- |
| **初级 9×9 / 10 雷** | **94.8%** | 99.2% | 500 局零致命低级失误 |
| **中级 16×16 / 40 雷** | **81.0%** | 98.1% | 超越内置基础规则求解器（47.0%） |

## 命令行与测试

```bash
# 评估内置模型胜率
uv run --no-sync python scripts/eval_agent.py --rows 16 --cols 16 --mines 40 --games 100 --model runs/dqn_16x16_v6/best.pt --device cpu

# 运行单元测试
uv run --no-sync pytest -m "not slow"
```

## HTTP / WebSocket 接口

游戏规则完全运行在服务端，任何客户端或外部脚本都可以通过 REST + WebSocket 对局：

```bash
# 创建一局
curl -s -X POST http://127.0.0.1:8765/api/games \
  -H 'content-type: application/json' \
  -d '{"rows":9,"cols":9,"mines":10}'

# 揭开第 5 行第 5 列（0-indexed）
curl -s -X POST http://127.0.0.1:8765/api/games/<id>/actions \
  -H 'content-type: application/json' \
  -d '{"action":"reveal","row":4,"col":4}'
```

WebSocket `ws://127.0.0.1:8765/ws/games/<id>` 会在每次棋盘状态变化后实时推送最新状态。
