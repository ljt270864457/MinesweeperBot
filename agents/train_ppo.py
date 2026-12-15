#!/usr/bin/env python3
"""全卷积 ResNet + GlobalContext + Maskable PPO 扫雷训练脚本（v5）。

严格对应 ``docs/v5-ppo-plan.md``：
1. **算法**：Maskable PPO（Actor-Critic + GAE + Clipped Surrogate + Entropy 退火 + Cosine LR）；
2. **网络**：``MinesweeperResNetAC``（尺寸无关，支持 9×9 预训练 → 16×16 迁移微调）；
3. **数据与并行**：多进程 ``SubprocMinesweeperEnv`` + 8× 空间对称增强 + 比例式进度奖励 ``area``；
4. **评估**：同步输出 ``Win% / Prog% / Blunder% / Fatal Blunder Game% / Guess Survival%``。

用法示例::

    # 阶段 1：9×9 / 10 雷 500k 步预训练
    uv run python agents/train_ppo.py --rows 9 --cols 9 --mines 10 \\
        --steps 500000 --num-envs 32 --rollout-steps 128 \\
        --out-dir runs/ppo_9x9_v5

    # 阶段 2：16×16 / 40 雷 200万步课程学习迁移微调
    uv run python agents/train_ppo.py --rows 16 --cols 16 --mines 40 \\
        --resume runs/ppo_9x9_v5/best.pt --lr 1.5e-4 --lr-min 2e-5 \\
        --ent-start 0.01 --ent-end 0.002 --steps 2000000 \\
        --num-envs 32 --rollout-steps 128 --out-dir runs/ppo_16x16_v5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from minesweeper.dqn import pick_device  # noqa: E402
from minesweeper.env import NUM_CHANNELS  # noqa: E402
from minesweeper.ppo import (  # noqa: E402
    MinesweeperResNetAC,
    augment_ppo_minibatch,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
)
from minesweeper.vec_env import SubprocMinesweeperEnv  # noqa: E402
from scripts.eval_agent import evaluate_ppo  # noqa: E402


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _cosine_lr(progress: float, lr_start: float, lr_min: float) -> float:
    p = min(1.0, max(0.0, progress))
    return lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * p))


def _linear_schedule(progress: float, start: float, end: float) -> float:
    p = min(1.0, max(0.0, progress))
    return start + p * (end - start)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="训练扫雷全卷积 ResNet + Maskable PPO (v5)。")
    p.add_argument("--rows", type=int, default=9, help="行数（默认 9）。")
    p.add_argument("--cols", type=int, default=9, help="列数（默认 9）。")
    p.add_argument("--mines", type=int, default=10, help="雷数（默认 10）。")
    p.add_argument(
        "--reward-mode",
        choices=("area", "shaped", "sparse"),
        default="area",
        help="奖励模式（默认 area 比例式进度奖励）。",
    )
    p.add_argument(
        "--area-reward-scale",
        type=float,
        default=1.0,
        help="area 模式下整盘安全揭开累计奖励上限（默认 1.0）。",
    )
    p.add_argument("--win-reward", type=float, default=1.0, help="胜利终局奖励（默认 1.0）。")
    p.add_argument("--lose-reward", type=float, default=-1.0, help="踩雷终局惩罚（默认 -1.0）。")
    p.add_argument(
        "--random-first-step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="训练时是否由环境自动随机点开第 1 步（默认开启，评估始终关闭）。",
    )
    p.add_argument("--steps", type=int, default=500_000, help="总环境交互步数（默认 500000）。")
    p.add_argument("--num-envs", type=int, default=32, help="并行环境总数（默认 32）。")
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="多进程 worker 数量（默认自动选 min(num_envs, cpu_count, 16)）。",
    )
    p.add_argument(
        "--rollout-steps",
        type=int,
        default=128,
        help="每次更新前每个环境采集的步数（默认 128）。",
    )
    p.add_argument("--ppo-epochs", type=int, default=4, help="每轮数据 PPO 更新轮数（默认 4）。")
    p.add_argument("--minibatch-size", type=int, default=512, help="小批大小（默认 512）。")
    p.add_argument("--gamma", type=float, default=0.95, help="折扣因子（默认 0.95）。")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda（默认 0.95）。")
    p.add_argument("--lr", type=float, default=3e-4, help="初始学习率（默认 3e-4）。")
    p.add_argument("--lr-min", type=float, default=3e-5, help="余弦衰减最低学习率（默认 3e-5）。")
    p.add_argument("--clip-coef", type=float, default=0.2, help="PPO 策略裁剪系数（默认 0.2）。")
    p.add_argument("--vf-coef", type=float, default=0.5, help="价值损失权重（默认 0.5）。")
    p.add_argument("--ent-start", type=float, default=0.015, help="初始熵正则系数（默认 0.015）。")
    p.add_argument("--ent-end", type=float, default=0.002, help="最终熵正则系数（默认 0.002）。")
    p.add_argument("--max-grad-norm", type=float, default=0.5, help="梯度裁剪阈值（默认 0.5）。")
    p.add_argument(
        "--target-kl",
        type=float,
        default=0.02,
        help="内层 KL 早停阈值（超过 1.5*target_kl 提前结束本轮 epoch；<=0 关闭，默认 0.02）。",
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="外层评估早停耐心次数（连续 N 次评估未创新高则停止；<=0 关闭，默认 0）。",
    )
    p.add_argument(
        "--early-stop-min-steps",
        type=int,
        default=0,
        help="外层早停生效前的最小训练步数（默认 0）。",
    )
    p.add_argument("--channels", type=int, default=96, help="ResNet 通道数（默认 96）。")
    p.add_argument("--blocks", type=int, default=4, help="ResBlock 数量（默认 4，共 8 层卷积）。")
    p.add_argument(
        "--global-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用 GlobalContextBlock（默认开启）。",
    )
    p.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否启用 minibatch 空间对称增强（默认关闭：避免与原图 old_logp 错位拉高 KL）。",
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=50_000,
        help="每隔多少环境步在固定集评估一次（默认 50000）。",
    )
    p.add_argument("--eval-games", type=int, default=200, help="中期评估局数（默认 200）。")
    p.add_argument("--eval-seed-start", type=int, default=10_000, help="评估起始 seed（默认 10000）。")
    p.add_argument("--log-every", type=int, default=1, help="每隔多少轮 rollout 输出心跳日志（默认 1）。")
    p.add_argument(
        "--tb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否写入 TensorBoard 日志（默认开启）。",
    )
    p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）。")
    p.add_argument("--device", type=str, default="auto", help="设备：auto / cpu / mps / cuda。")
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="可选：加载已有 PPO checkpoint 做课程学习迁移或续训（不继承优化器）。",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="runs/ppo_v5",
        help="权重与日志输出目录（默认 runs/ppo_v5）。",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"

    device = pick_device(args.device)
    if device.type == "cuda":
        torch.set_num_threads(1)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.resume:
        model, prev_meta = load_ppo_checkpoint(args.resume, device=device)
        model.train()
        print(
            f"已加载 PPO 权重 {args.resume}（原配置：{prev_meta.get('board', '未知')}，"
            f"ch={model.channels}, blocks={model.num_blocks}, gc={model.use_global_context}）",
            flush=True,
        )
    else:
        model = MinesweeperResNetAC(
            in_channels=NUM_CHANNELS,
            channels=args.channels,
            num_blocks=args.blocks,
            use_global_context=bool(args.global_context),
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    num_envs = max(1, int(args.num_envs))
    rollout_steps = max(4, int(args.rollout_steps))
    batch_size = num_envs * rollout_steps
    minibatch_size = min(batch_size, max(32, int(args.minibatch_size)))
    num_updates = max(1, math.ceil(args.steps / batch_size))
    total_target_steps = num_updates * batch_size

    eval_seeds = list(
        range(args.eval_seed_start, args.eval_seed_start + args.eval_games)
    )
    eval_guard_count = max(args.eval_games, 1000)

    writer = None
    if args.tb:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(out_dir / "tb"))
        except ImportError:
            print("提示：未安装 tensorboard，已跳过 TensorBoard 日志写入。", flush=True)

    param_count = sum(p.numel() for p in model.parameters())
    n_cells = args.rows * args.cols

    with SubprocMinesweeperEnv(
        num_envs=num_envs,
        rows=args.rows,
        cols=args.cols,
        mines=args.mines,
        reward_mode=args.reward_mode,
        area_reward_scale=args.area_reward_scale,
        win_reward=args.win_reward,
        lose_reward=args.lose_reward,
        guess_penalty=0.0,
        random_first_step=bool(args.random_first_step),
        num_workers=args.num_workers,
        seed=args.seed,
        eval_seed_start=args.eval_seed_start,
        eval_guard_count=eval_guard_count,
    ) as vec_env:
        print(
            f"开始训练 Maskable PPO (ResNetAC) | 棋盘 {args.rows}×{args.cols}/{args.mines}雷 | "
            f"envs={num_envs} (workers={vec_env.num_workers}) rollout={rollout_steps} "
            f"mb={minibatch_size} epochs={args.ppo_epochs} gamma={args.gamma} "
            f"reward={args.reward_mode} aug={args.augment} rand1st={args.random_first_step} | "
            f"ch={model.channels} blocks={model.num_blocks} gc={model.use_global_context} "
            f"参数量={param_count:,} | 设备={device}",
            flush=True,
        )
        print(
            f"{'Step':>9} {'LR':>8} {'EntC':>6} {'PLoss':>8} {'VLoss':>8} "
            f"{'Win%':>7} {'Prog%':>7} {'Fatal%':>7} {'Guess%':>7} {'Steps/s':>8}",
            flush=True,
        )
        print("-" * 88, flush=True)

        obs_buf = np.empty(
            (rollout_steps, num_envs, NUM_CHANNELS, args.rows, args.cols),
            dtype=np.float32,
        )
        mask_buf = np.empty((rollout_steps, num_envs, n_cells), dtype=bool)
        act_buf = np.empty((rollout_steps, num_envs), dtype=np.int64)
        logp_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)
        val_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)
        rew_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)
        done_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)

        obs, masks = vec_env.reset()
        global_step = 0
        next_eval = args.eval_every
        best_score = (-1.0, -1.0, -1.0)
        no_improve_evals = 0
        t0 = time.perf_counter()

        for update in range(1, num_updates + 1):
            progress = (update - 1) / max(1, num_updates - 1) if num_updates > 1 else 1.0
            cur_lr = _cosine_lr(progress, args.lr, args.lr_min)
            cur_ent = _linear_schedule(progress, args.ent_start, args.ent_end)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # 1. 采集 rollout_steps 步
            model.eval()
            rollout_ep_done = 0
            rollout_ep_wins = 0
            rollout_ep_prog = 0.0
            with torch.no_grad():
                for t in range(rollout_steps):
                    obs_buf[t] = obs
                    mask_buf[t] = masks

                    obs_t = torch.from_numpy(obs).to(device)
                    mask_t = torch.from_numpy(masks).to(device)
                    action_t, logp_t, _, val_t = model.get_action_and_value(
                        obs_t, mask_t, deterministic=False
                    )
                    actions_np = action_t.cpu().numpy()
                    act_buf[t] = actions_np
                    logp_buf[t] = logp_t.cpu().numpy()
                    val_buf[t] = val_t.cpu().numpy()

                    obs, masks, rewards, dones, stats = vec_env.step(actions_np)
                    rew_buf[t] = rewards
                    done_buf[t] = dones.astype(np.float32)
                    rollout_ep_done += int(stats["ep_done"])
                    rollout_ep_wins += int(stats["ep_wins"])
                    rollout_ep_prog += float(stats["ep_progress_sum"])

                # Bootstrap 末步价值
                _, next_val_t = model(torch.from_numpy(obs).to(device))
                next_val = next_val_t.cpu().numpy()

            global_step += batch_size

            # 2. 计算 GAE 优势与回报
            advantages = np.zeros_like(rew_buf, dtype=np.float32)
            last_gae = np.zeros((num_envs,), dtype=np.float32)
            for t in range(rollout_steps - 1, -1, -1):
                next_nonterminal = 1.0 - done_buf[t]
                next_v = next_val if t == rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * next_v * next_nonterminal - val_buf[t]
                last_gae = (
                    delta
                    + args.gamma * args.gae_lambda * next_nonterminal * last_gae
                )
                advantages[t] = last_gae
            returns = advantages + val_buf

            # 展平为 (batch_size, ...)
            b_obs = obs_buf.reshape(batch_size, NUM_CHANNELS, args.rows, args.cols)
            b_masks = mask_buf.reshape(batch_size, n_cells)
            b_acts = act_buf.reshape(batch_size)
            b_logp = logp_buf.reshape(batch_size)
            b_adv = advantages.reshape(batch_size)
            b_ret = returns.reshape(batch_size)

            # 3. PPO 多轮 minibatch 更新
            model.train()
            pg_losses: list[float] = []
            v_losses: list[float] = []
            entropies: list[float] = []
            approx_kls: list[float] = []

            idxs = np.arange(batch_size)
            kl_stopped = False
            for _ in range(args.ppo_epochs):
                rng.shuffle(idxs)
                for start in range(0, batch_size, minibatch_size):
                    mb_idx = idxs[start : start + minibatch_size]
                    mb_obs = b_obs[mb_idx]
                    mb_acts = b_acts[mb_idx]
                    mb_masks = b_masks[mb_idx]
                    if args.augment:
                        mb_obs, mb_acts, mb_masks = augment_ppo_minibatch(
                            mb_obs, mb_acts, mb_masks, rng
                        )

                    mb_obs_t = torch.from_numpy(mb_obs).to(device)
                    mb_acts_t = torch.from_numpy(mb_acts).to(device)
                    mb_masks_t = torch.from_numpy(mb_masks).to(device)
                    mb_old_logp_t = torch.from_numpy(b_logp[mb_idx]).to(device)
                    mb_adv_t = torch.from_numpy(b_adv[mb_idx]).to(device)
                    mb_ret_t = torch.from_numpy(b_ret[mb_idx]).to(device)

                    if mb_adv_t.numel() > 1:
                        mb_adv_t = (mb_adv_t - mb_adv_t.mean()) / (
                            mb_adv_t.std() + 1e-8
                        )

                    _, new_logp, entropy, new_val = model.get_action_and_value(
                        mb_obs_t, mb_masks_t, action=mb_acts_t
                    )
                    log_ratio = new_logp - mb_old_logp_t
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        approx_kls.append(approx_kl)

                    if args.target_kl > 0.0 and approx_kl > 1.5 * args.target_kl:
                        kl_stopped = True
                        break

                    pg_loss1 = -mb_adv_t * ratio
                    pg_loss2 = -mb_adv_t * torch.clamp(
                        ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    v_loss = 0.5 * F.mse_loss(new_val, mb_ret_t)
                    ent_loss = entropy.mean()
                    loss = pg_loss - cur_ent * ent_loss + args.vf_coef * v_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=args.max_grad_norm
                    )
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(ent_loss.item()))
                if kl_stopped:
                    break

            avg_pg = sum(pg_losses) / max(1, len(pg_losses))
            avg_vl = sum(v_losses) / max(1, len(v_losses))
            avg_ent = sum(entropies) / max(1, len(entropies))
            avg_kl = sum(approx_kls) / max(1, len(approx_kls))

            elapsed = max(1e-6, time.perf_counter() - t0)
            sps = global_step / elapsed

            if writer is not None:
                writer.add_scalar("train/lr", cur_lr, global_step)
                writer.add_scalar("train/ent_coef", cur_ent, global_step)
                writer.add_scalar("train/policy_loss", avg_pg, global_step)
                writer.add_scalar("train/value_loss", avg_vl, global_step)
                writer.add_scalar("train/entropy", avg_ent, global_step)
                writer.add_scalar("train/approx_kl", avg_kl, global_step)
                writer.add_scalar("train/steps_per_sec", sps, global_step)
                if rollout_ep_done > 0:
                    writer.add_scalar(
                        "train/rollout_win_rate",
                        rollout_ep_wins / rollout_ep_done * 100.0,
                        global_step,
                    )
                    writer.add_scalar(
                        "train/rollout_progress",
                        rollout_ep_prog / rollout_ep_done * 100.0,
                        global_step,
                    )

            if args.log_every > 0 and update % args.log_every == 0:
                pct = min(100.0, global_step / max(1, total_target_steps) * 100.0)
                eta = _format_eta(max(0, total_target_steps - global_step) / max(1e-6, sps))
                r_win = (
                    f"{rollout_ep_wins / rollout_ep_done * 100.0:4.1f}%"
                    if rollout_ep_done > 0
                    else "  n/a"
                )
                print(
                    f"  [log] {global_step:>8}/{total_target_steps} ({pct:5.1f}%) | "
                    f"r_win={r_win} pl={avg_pg:+.4f} vl={avg_vl:.4f} ent={avg_ent:.3f} "
                    f"kl={avg_kl:.4f} | {sps:.0f} sps | ETA {eta}",
                    flush=True,
                )

            # 4. 定期固定集评估与保存
            if global_step >= next_eval or update == num_updates:
                while next_eval <= global_step:
                    next_eval += args.eval_every
                metrics = evaluate_ppo(
                    model,
                    args.rows,
                    args.cols,
                    args.mines,
                    seeds=eval_seeds,
                    device=device,
                )
                model.train()

                fatal_val = metrics.fatal_blunder_rate
                guess_val = metrics.guess_survival_rate
                fatal_str = f"{fatal_val:6.1f}%" if fatal_val is not None else "      -"
                guess_str = f"{guess_val:6.1f}%" if guess_val is not None else "      -"
                print(
                    f"{global_step:>9} {cur_lr:>8.5f} {cur_ent:>6.4f} "
                    f"{avg_pg:>8.4f} {avg_vl:>8.4f} "
                    f"{metrics.win_rate:>6.1f}% {metrics.avg_progress:>6.1f}% "
                    f"{fatal_str} {guess_str} {sps:>8.0f}",
                    flush=True,
                )

                meta = {
                    "board": f"{args.rows}x{args.cols}/{args.mines}",
                    "rows": args.rows,
                    "cols": args.cols,
                    "mines": args.mines,
                    "step": global_step,
                    "num_envs": num_envs,
                    "win_rate": round(metrics.win_rate, 2),
                    "avg_progress": round(metrics.avg_progress, 2),
                    "blunder_rate": (
                        round(metrics.blunder_rate, 2)
                        if metrics.blunder_rate is not None
                        else None
                    ),
                    "fatal_blunder_rate": (
                        round(fatal_val, 2) if fatal_val is not None else None
                    ),
                    "guess_survival_rate": (
                        round(guess_val, 2) if guess_val is not None else None
                    ),
                    "loss_buckets": (
                        [round(x, 1) for x in metrics.loss_buckets]
                        if metrics.loss_buckets is not None
                        else None
                    ),
                    "reward_mode": args.reward_mode,
                    "gamma": args.gamma,
                    "gae_lambda": args.gae_lambda,
                    "augment": bool(args.augment),
                    "global_context": model.use_global_context,
                    "seed": args.seed,
                }
                save_ppo_checkpoint(out_dir / "latest.pt", model, meta)
                # 选模优先看胜率，其次看低致命失误，再次看进度
                score = (
                    metrics.win_rate,
                    -(fatal_val if fatal_val is not None else 100.0),
                    metrics.avg_progress,
                )
                if score > best_score:
                    best_score = score
                    no_improve_evals = 0
                    save_ppo_checkpoint(out_dir / "best.pt", model, meta)
                else:
                    no_improve_evals += 1

                if writer is not None:
                    writer.add_scalar("eval/win_rate", metrics.win_rate, global_step)
                    writer.add_scalar("eval/avg_progress", metrics.avg_progress, global_step)
                    writer.add_scalar("eval/avg_steps", metrics.avg_steps, global_step)
                    if metrics.blunder_rate is not None:
                        writer.add_scalar("eval/blunder_rate", metrics.blunder_rate, global_step)
                    if fatal_val is not None:
                        writer.add_scalar("eval/fatal_blunder_rate", fatal_val, global_step)
                    if guess_val is not None:
                        writer.add_scalar("eval/guess_survival_rate", guess_val, global_step)
                    writer.flush()

                with log_path.open("a", encoding="utf-8") as fp:
                    fp.write(
                        json.dumps(
                            {
                                **meta,
                                "lr": round(cur_lr, 6),
                                "ent_coef": round(cur_ent, 5),
                                "policy_loss": round(avg_pg, 5),
                                "value_loss": round(avg_vl, 5),
                                "entropy": round(avg_ent, 4),
                                "approx_kl": round(avg_kl, 5),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                if (
                    args.early_stop_patience > 0
                    and global_step >= args.early_stop_min_steps
                    and no_improve_evals >= args.early_stop_patience
                ):
                    print(
                        f"\n触发外层早停：连续 {no_improve_evals} 次评估未刷新最佳成绩"
                        f"（当前步数 {global_step} >= {args.early_stop_min_steps}）。",
                        flush=True,
                    )
                    break

    if writer is not None:
        writer.flush()
        writer.close()

    print(
        f"\n训练完成！最佳胜率 {best_score[0]:.1f}%（致命失误 {-best_score[1]:.1f}%，"
        f"进度 {best_score[2]:.1f}%），权重已保存至 {out_dir / 'best.pt'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
