#!/usr/bin/env python3
"""固定 seed 评估脚本：横向对比 Random / Rule (solver.py) / DQN 模型。

输出四项核心指标（见 ``docs/rl-guide.md`` §8）：
- 胜率（Win%）
- 平均安全揭开进度（Prog%）
- 平均步数 / 踩雷局平均步数
- 低级失误率（Blunder%：盘面存在单步必安全格时未选安全格的占比）

用法示例::

    # 先看随机和规则基线（9×9 / 10 雷，固定 500 局）
    uv run python scripts/eval_agent.py --games 500

    # 加入训好的 DQN 权重一起对比
    uv run python scripts/eval_agent.py --games 500 --model runs/dqn_9x9/best.pt

    # 用 9×9 训好的权重跨级挑战 16×30 高级棋盘
    uv run python scripts/eval_agent.py --rows 16 --cols 30 --mines 99 \\
        --games 100 --model runs/dqn_9x9/best.pt
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from minesweeper.dqn import (  # noqa: E402
    MinesweeperDQN,
    load_checkpoint,
    pick_device,
    select_actions_batch,
)
from minesweeper.engine import (  # noqa: E402
    HIDDEN,
    STATUS_IDLE,
    STATUS_LOST,
    STATUS_WON,
    Config,
    Game,
)
from minesweeper.env import encode_board  # noqa: E402
from minesweeper.ppo import (  # noqa: E402
    PPO_MODEL_TYPE,
    MinesweeperResNetAC,
    detect_checkpoint_type,
    load_ppo_checkpoint,
    select_ppo_actions_batch,
)
from minesweeper.solver import suggest  # noqa: E402


@dataclass
class EvalMetrics:
    name: str
    games: int
    wins: int
    avg_progress: float
    avg_steps: float
    avg_lost_steps: float | None
    blunder_rate: float | None
    fatal_blunder_rate: float | None = None
    guess_survival_rate: float | None = None
    loss_buckets: tuple[float, float, float] | None = None

    @property
    def win_rate(self) -> float:
        return (self.wins / self.games) * 100.0 if self.games else 0.0


def _compute_loss_buckets(
    lost_progresses: list[float],
) -> tuple[float, float, float] | None:
    if not lost_progresses:
        return None
    total = len(lost_progresses)
    early = sum(1 for p in lost_progresses if p < 0.25) / total * 100.0
    mid = sum(1 for p in lost_progresses if 0.25 <= p <= 0.75) / total * 100.0
    late = sum(1 for p in lost_progresses if p > 0.75) / total * 100.0
    return (early, mid, late)


def find_definite_safe_cells(game: Game) -> set[int]:
    """用单步确定性推理找出当前公开盘面上的 100% 必安全隐藏格（不依赖插旗）。

    两遍扫描：
    1. 某数字格 ``v > 0`` 的隐藏邻格数（含已有旗）== ``v`` → 这些隐藏邻格必为雷；
    2. 某数字格 ``v > 0`` 周围已知必雷数 == ``v`` → 其余隐藏邻格必安全。
    """

    cells = game.cells
    inferred_mines: set[int] = set()
    # 兼容同时有旗或无旗的盘面
    for idx, val in enumerate(cells):
        if val < 1 or val > 8:
            continue
        hidden_nbs: list[int] = []
        flag_cnt = 0
        for nb in game._neighbors[idx]:
            c = cells[nb]
            if c == HIDDEN:
                hidden_nbs.append(nb)
            elif c == -2:
                flag_cnt += 1
        if hidden_nbs and flag_cnt + len(hidden_nbs) == val:
            inferred_mines.update(hidden_nbs)

    safe_cells: set[int] = set()
    for idx, val in enumerate(cells):
        if val < 1 or val > 8:
            continue
        mine_cnt = 0
        other_hidden: list[int] = []
        for nb in game._neighbors[idx]:
            c = cells[nb]
            if c == -2 or nb in inferred_mines:
                mine_cnt += 1
            elif c == HIDDEN:
                other_hidden.append(nb)
        if other_hidden and mine_cnt == val:
            safe_cells.update(other_hidden)
    return safe_cells


def evaluate_random(
    rows: int, cols: int, mines: int, *, seeds: list[int]
) -> EvalMetrics:
    config = Config(rows=rows, cols=cols, mines=mines)
    total_safe = rows * cols - mines
    rng = random.Random(0)

    wins = 0
    progress_sum = 0.0
    steps_sum = 0
    lost_steps: list[int] = []
    lost_progresses: list[float] = []
    safe_opps = 0
    blunders = 0
    fatal_blunder_games = 0
    guess_opps = 0
    guess_survives = 0

    for seed in seeds:
        game = Game(config, seed=seed)
        while not game.is_over():
            hidden = [i for i, c in enumerate(game.cells) if c == HIDDEN]
            if not hidden:
                break
            is_first = game.status == STATUS_IDLE
            definite_safe = find_definite_safe_cells(game)
            action = hidden[rng.randrange(len(hidden))]
            if definite_safe:
                safe_opps += 1
                if action not in definite_safe:
                    blunders += 1
            elif not is_first:
                guess_opps += 1
            game.reveal(action)
            if not definite_safe and not is_first and game.status != STATUS_LOST:
                guess_survives += 1
            if game.status == STATUS_LOST and definite_safe:
                fatal_blunder_games += 1

        prog = game.revealed / total_safe
        if game.status == STATUS_WON:
            wins += 1
        else:
            lost_steps.append(game.steps)
            lost_progresses.append(prog)
        progress_sum += prog
        steps_sum += game.steps

    return EvalMetrics(
        name="Random",
        games=len(seeds),
        wins=wins,
        avg_progress=(progress_sum / len(seeds)) * 100.0,
        avg_steps=steps_sum / len(seeds),
        avg_lost_steps=(sum(lost_steps) / len(lost_steps)) if lost_steps else None,
        blunder_rate=(blunders / safe_opps * 100.0) if safe_opps else None,
        fatal_blunder_rate=(
            fatal_blunder_games / len(seeds) * 100.0 if seeds else None
        ),
        guess_survival_rate=(
            guess_survives / guess_opps * 100.0 if guess_opps else None
        ),
        loss_buckets=_compute_loss_buckets(lost_progresses),
    )


def evaluate_rule(
    rows: int, cols: int, mines: int, *, seeds: list[int]
) -> EvalMetrics:
    config = Config(rows=rows, cols=cols, mines=mines)
    total_safe = rows * cols - mines
    rng = random.Random(0)

    wins = 0
    progress_sum = 0.0
    steps_sum = 0
    lost_steps: list[int] = []
    lost_progresses: list[float] = []
    guess_opps = 0
    guess_survives = 0

    for seed in seeds:
        game = Game(config, seed=seed)
        while not game.is_over():
            is_first = game.status == STATUS_IDLE
            definite_safe = find_definite_safe_cells(game)
            move = suggest(game, rng=rng)
            if move is None:
                break
            if move.action == "reveal":
                is_guess = (not is_first) and (not definite_safe)
                if is_guess:
                    guess_opps += 1
                game.reveal(move.index)
                if is_guess and game.status != STATUS_LOST:
                    guess_survives += 1
            else:
                game.flag(move.index)

        prog = game.revealed / total_safe
        if game.status == STATUS_WON:
            wins += 1
        else:
            lost_steps.append(game.steps)
            lost_progresses.append(prog)
        progress_sum += prog
        steps_sum += game.steps

    return EvalMetrics(
        name="Rule (solver.py)",
        games=len(seeds),
        wins=wins,
        avg_progress=(progress_sum / len(seeds)) * 100.0,
        avg_steps=steps_sum / len(seeds),
        avg_lost_steps=(sum(lost_steps) / len(lost_steps)) if lost_steps else None,
        blunder_rate=0.0,
        fatal_blunder_rate=0.0,
        guess_survival_rate=(
            guess_survives / guess_opps * 100.0 if guess_opps else None
        ),
        loss_buckets=_compute_loss_buckets(lost_progresses),
    )


def evaluate_policy(
    act_batch_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    rows: int,
    cols: int,
    mines: int,
    *,
    seeds: list[int],
    name: str = "Agent",
    batch_size: int = 128,
) -> EvalMetrics:
    """在固定种子集上批量评估任意策略函数 ``(obs_batch, mask_batch) -> actions``。"""

    config = Config(rows=rows, cols=cols, mines=mines)
    total_safe = rows * cols - mines
    n = rows * cols

    wins = 0
    progress_sum = 0.0
    steps_sum = 0
    lost_steps: list[int] = []
    lost_progresses: list[float] = []
    safe_opps = 0
    blunders = 0
    fatal_blunder_games = 0
    guess_opps = 0
    guess_survives = 0

    for start in range(0, len(seeds), batch_size):
        active = [
            Game(config, seed=seed) for seed in seeds[start : start + batch_size]
        ]
        while active:
            obs_batch = np.stack(
                [encode_board(g.cells, rows, cols, mines=mines) for g in active],
                axis=0,
            )
            mask_batch = np.stack(
                [
                    np.fromiter(
                        (c == HIDDEN for c in g.cells), dtype=bool, count=n
                    )
                    for g in active
                ],
                axis=0,
            )
            actions = act_batch_fn(obs_batch, mask_batch)
            next_active: list[Game] = []
            for g, action in zip(active, actions):
                is_first = g.status == STATUS_IDLE
                definite_safe = find_definite_safe_cells(g)
                if definite_safe:
                    safe_opps += 1
                    if int(action) not in definite_safe:
                        blunders += 1
                elif not is_first:
                    guess_opps += 1
                g.reveal(int(action))
                if not definite_safe and not is_first and g.status != STATUS_LOST:
                    guess_survives += 1
                if g.is_over():
                    prog = g.revealed / total_safe
                    if g.status == STATUS_WON:
                        wins += 1
                    else:
                        lost_steps.append(g.steps)
                        lost_progresses.append(prog)
                        if definite_safe:
                            fatal_blunder_games += 1
                    progress_sum += prog
                    steps_sum += g.steps
                else:
                    next_active.append(g)
            active = next_active

    return EvalMetrics(
        name=name,
        games=len(seeds),
        wins=wins,
        avg_progress=(progress_sum / len(seeds)) * 100.0,
        avg_steps=steps_sum / len(seeds),
        avg_lost_steps=(sum(lost_steps) / len(lost_steps)) if lost_steps else None,
        blunder_rate=(blunders / safe_opps * 100.0) if safe_opps else None,
        fatal_blunder_rate=(
            fatal_blunder_games / len(seeds) * 100.0 if seeds else None
        ),
        guess_survival_rate=(
            guess_survives / guess_opps * 100.0 if guess_opps else None
        ),
        loss_buckets=_compute_loss_buckets(lost_progresses),
    )


def evaluate_dqn(
    model: MinesweeperDQN,
    rows: int,
    cols: int,
    mines: int,
    *,
    seeds: list[int],
    device: torch.device,
    name: str = "DQN",
    batch_size: int = 128,
) -> EvalMetrics:
    """在固定种子集上以确定性策略（ε=0）批量评估 DQN 模型。"""

    model.eval()

    def _act(obs_batch: np.ndarray, mask_batch: np.ndarray) -> np.ndarray:
        return select_actions_batch(
            model, obs_batch, mask_batch, device=device, eps=0.0
        )

    return evaluate_policy(
        _act,
        rows,
        cols,
        mines,
        seeds=seeds,
        name=name,
        batch_size=batch_size,
    )


def evaluate_ppo(
    model: MinesweeperResNetAC,
    rows: int,
    cols: int,
    mines: int,
    *,
    seeds: list[int],
    device: torch.device,
    name: str = "PPO",
    batch_size: int = 128,
) -> EvalMetrics:
    """在固定种子集上以确定性策略（argmax）批量评估 PPO 模型。"""

    model.eval()

    def _act(obs_batch: np.ndarray, mask_batch: np.ndarray) -> np.ndarray:
        return select_ppo_actions_batch(
            model, obs_batch, mask_batch, device=device, deterministic=True
        )

    return evaluate_policy(
        _act,
        rows,
        cols,
        mines,
        seeds=seeds,
        name=name,
        batch_size=batch_size,
    )


def format_report(
    rows: int,
    cols: int,
    mines: int,
    seed_start: int,
    games: int,
    results: list[EvalMetrics],
) -> str:
    seed_end = seed_start + games - 1
    header = (
        f"评估集: {rows}×{cols} / {mines} 雷, 固定 {games} 局 "
        f"(seed {seed_start}..{seed_end}), 确定性策略 (ε=0)"
    )
    sep = "-" * 118
    cols_line = (
        f"{'Agent':<22} {'胜率(Win%)':>9} {'进度(Prog%)':>11} "
        f"{'均步':>6} {'败步':>6} {'失误步%':>8} "
        f"{'致命失误局%':>10} {'猜雷存活%':>9} {'败局(开/中/残)':>16}"
    )
    lines = [header, sep, cols_line, sep]
    for m in results:
        lost_str = f"{m.avg_lost_steps:.1f}" if m.avg_lost_steps is not None else "-"
        blunder_str = (
            f"{m.blunder_rate:.1f}%" if m.blunder_rate is not None else "-"
        )
        fatal_str = (
            f"{m.fatal_blunder_rate:.1f}%"
            if m.fatal_blunder_rate is not None
            else "-"
        )
        guess_str = (
            f"{m.guess_survival_rate:.1f}%"
            if m.guess_survival_rate is not None
            else "-"
        )
        if m.loss_buckets is not None:
            e, mid, late = m.loss_buckets
            bucket_str = f"{e:4.0f}/{mid:4.0f}/{late:4.0f}%"
        else:
            bucket_str = "-"
        lines.append(
            f"{m.name:<22} {m.win_rate:>8.1f}% {m.avg_progress:>10.1f}% "
            f"{m.avg_steps:>6.1f} {lost_str:>6} {blunder_str:>8} "
            f"{fatal_str:>10} {guess_str:>9} {bucket_str:>16}"
        )
    lines.append(sep)
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="固定 seed 扫雷 agent 评估。")
    parser.add_argument("--rows", type=int, default=9, help="行数（默认 9）。")
    parser.add_argument("--cols", type=int, default=9, help="列数（默认 9）。")
    parser.add_argument("--mines", type=int, default=10, help="雷数（默认 10）。")
    parser.add_argument(
        "--games", type=int, default=500, help="评估局数（默认 500）。"
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=10000,
        help="固定测试集起始 seed（默认 10000）。",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="可选：要评估的 DQN checkpoint 路径（.pt）。",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="推理设备：auto / cpu / mps / cuda（默认 auto）。",
    )
    parser.add_argument(
        "--only-model",
        action="store_true",
        help="只评估 --model，跳过 Random 与 Rule 基线。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.games))
    results: list[EvalMetrics] = []

    if not args.only_model:
        results.append(evaluate_random(args.rows, args.cols, args.mines, seeds=seeds))
        results.append(evaluate_rule(args.rows, args.cols, args.mines, seeds=seeds))

    if args.model:
        device = pick_device(args.device)
        ckpt_type = detect_checkpoint_type(args.model)
        if ckpt_type == PPO_MODEL_TYPE:
            model, meta = load_ppo_checkpoint(args.model, device=device)
            label = f"PPO ({Path(args.model).name})"
            if "step" in meta:
                label = f"PPO ({meta['step'] // 1000}k steps)"
            results.append(
                evaluate_ppo(
                    model,
                    args.rows,
                    args.cols,
                    args.mines,
                    seeds=seeds,
                    device=device,
                    name=label,
                )
            )
        else:
            model, meta = load_checkpoint(args.model, device=device)
            label = f"DQN ({Path(args.model).name})"
            if "step" in meta:
                label = f"DQN ({meta['step'] // 1000}k steps)"
            results.append(
                evaluate_dqn(
                    model,
                    args.rows,
                    args.cols,
                    args.mines,
                    seeds=seeds,
                    device=device,
                    name=label,
                )
            )

    print(
        format_report(
            args.rows, args.cols, args.mines, args.seed_start, args.games, results
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
