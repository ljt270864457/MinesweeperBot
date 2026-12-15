#!/usr/bin/env python3
"""全卷积 Double DQN + PER（优先经验回放）+ 对称增强 扫雷训练脚本（v2）。

相对 v1 的 4 项核心升级（见 ``docs/rl-iterations.md``）：
1. **修复奖励倒挂**：``gamma`` 默认降为 ``0.1``，杜绝“拖延拿进度奖比赢下整局分更高”；
2. **Double DQN + 余弦学习率衰减**：在线网络选动作、目标网络估值，压低 Q 值高估与后期震荡；
3. **优先经验回放（PER）+ 对称数据增强**：按 TD-Error 重点复习错题，并利用棋盘 8 倍对称性；
4. **11 通道边角感知 + 128 通道全卷积**：显式区分棋盘内外边界，提升边角与多格联合推理能力。

用法示例::

    # 9×9 / 10 雷 v2 训练
    uv run python agents/train_dqn.py --rows 9 --cols 9 --mines 10 \\
        --steps 200000 --eval-every 20000 --out-dir runs/dqn_9x9_v2
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from minesweeper.dqn import (  # noqa: E402
    DQNModel,
    MinesweeperDQN,
    MinesweeperResNetDQN,
    load_checkpoint,
    pick_device,
    save_checkpoint,
    select_actions_batch,
)
from minesweeper.env import NUM_CHANNELS  # noqa: E402
from minesweeper.vec_env import SubprocMinesweeperEnv  # noqa: E402
from scripts.eval_agent import evaluate_dqn  # noqa: E402


def augment_transition_batch(
    s: np.ndarray,
    a: np.ndarray,
    s_next: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对一个 batch 的 ``(s, a, s_next)`` 施加随机空间对称变换。

    - 正方形棋盘（如 5×5 / 9×9 / 16×16）：8 种对称（4 种旋转 × 是否水平翻转）
    - 长方形棋盘（如 16×30）：4 种对称（是否水平翻转 × 是否垂直翻转）
    """

    rows, cols = s.shape[2], s.shape[3]
    r = a // cols
    c = a % cols

    if rows == cols:
        k = int(rng.integers(0, 4))
        flip_h = bool(rng.integers(0, 2))
        if k:
            s = np.rot90(s, k=k, axes=(2, 3))
            s_next = np.rot90(s_next, k=k, axes=(2, 3))
            if k == 1:
                r, c = cols - 1 - c, r
            elif k == 2:
                r, c = rows - 1 - r, cols - 1 - c
            elif k == 3:
                r, c = c, rows - 1 - r
        if flip_h:
            s = s[:, :, :, ::-1]
            s_next = s_next[:, :, :, ::-1]
            c = cols - 1 - c
    else:
        flip_h = bool(rng.integers(0, 2))
        flip_v = bool(rng.integers(0, 2))
        if flip_h:
            s = s[:, :, :, ::-1]
            s_next = s_next[:, :, :, ::-1]
            c = cols - 1 - c
        if flip_v:
            s = s[:, :, ::-1, :]
            s_next = s_next[:, :, ::-1, :]
            r = rows - 1 - r

    return (
        np.ascontiguousarray(s),
        (r * cols + c).astype(np.int64, copy=False),
        np.ascontiguousarray(s_next),
    )


def augment_transition_batch_torch(
    s: torch.Tensor,
    a: torch.Tensor,
    s_next: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """在目标设备（GPU）上对 batch 张量施加随机空间对称变换，减少 CPU 拷贝阻塞。"""

    rows, cols = int(s.shape[2]), int(s.shape[3])
    r = torch.div(a, cols, rounding_mode="floor")
    c = a % cols

    if rows == cols:
        k = int(rng.integers(0, 4))
        flip_h = bool(rng.integers(0, 2))
        if k:
            s = torch.rot90(s, k=k, dims=(2, 3))
            s_next = torch.rot90(s_next, k=k, dims=(2, 3))
            if k == 1:
                r, c = cols - 1 - c, r
            elif k == 2:
                r, c = rows - 1 - r, cols - 1 - c
            elif k == 3:
                r, c = c, rows - 1 - r
        if flip_h:
            s = torch.flip(s, dims=(3,))
            s_next = torch.flip(s_next, dims=(3,))
            c = cols - 1 - c
    else:
        flip_h = bool(rng.integers(0, 2))
        flip_v = bool(rng.integers(0, 2))
        if flip_h:
            s = torch.flip(s, dims=(3,))
            s_next = torch.flip(s_next, dims=(3,))
            c = cols - 1 - c
        if flip_v:
            s = torch.flip(s, dims=(2,))
            s_next = torch.flip(s_next, dims=(2,))
            r = rows - 1 - r

    return s, r * cols + c, s_next


class ReplayBuffer:
    """支持优先经验回放（PER）的环形缓冲池，存储五元组 ``(s, a, r, s_next, done)``。"""

    def __init__(
        self,
        capacity: int,
        rows: int,
        cols: int,
        *,
        in_channels: int = NUM_CHANNELS,
        use_per: bool = True,
        per_alpha: float = 0.6,
    ) -> None:
        self.capacity = capacity
        self.use_per = use_per
        self.per_alpha = per_alpha
        self.s = np.zeros((capacity, in_channels, rows, cols), dtype=np.float32)
        self.a = np.zeros((capacity,), dtype=np.int64)
        self.r = np.zeros((capacity,), dtype=np.float32)
        self.s_next = np.zeros(
            (capacity, in_channels, rows, cols), dtype=np.float32
        )
        self.done = np.zeros((capacity,), dtype=np.float32)
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self._max_priority = 1.0
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        s: np.ndarray,
        a: int,
        r: float,
        s_next: np.ndarray,
        done: bool,
    ) -> None:
        idx = self._ptr
        self.s[idx] = s
        self.a[idx] = a
        self.r[idx] = r
        self.s_next[idx] = s_next
        self.done[idx] = 1.0 if done else 0.0
        self.priorities[idx] = self._max_priority
        self._ptr = (self._ptr + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def push_batch(
        self,
        s: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        s_next: np.ndarray,
        done: np.ndarray,
    ) -> None:
        """批量写入 ``N`` 条经验五元组到环形缓冲池。"""

        n = int(a.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            s = s[-self.capacity :]
            a = a[-self.capacity :]
            r = r[-self.capacity :]
            s_next = s_next[-self.capacity :]
            done = done[-self.capacity :]
            n = self.capacity

        end = self._ptr + n
        if end <= self.capacity:
            sl = slice(self._ptr, end)
            self.s[sl] = s
            self.a[sl] = a
            self.r[sl] = r
            self.s_next[sl] = s_next
            self.done[sl] = done
            self.priorities[sl] = self._max_priority
        else:
            first = self.capacity - self._ptr
            second = n - first
            self.s[self._ptr :] = s[:first]
            self.a[self._ptr :] = a[:first]
            self.r[self._ptr :] = r[:first]
            self.s_next[self._ptr :] = s_next[:first]
            self.done[self._ptr :] = done[:first]
            self.priorities[self._ptr :] = self._max_priority
            self.s[:second] = s[first:]
            self.a[:second] = a[first:]
            self.r[:second] = r[first:]
            self.s_next[:second] = s_next[first:]
            self.done[:second] = done[first:]
            self.priorities[:second] = self._max_priority

        self._ptr = (self._ptr + n) % self.capacity
        self._size = min(self.capacity, self._size + n)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        *,
        beta: float = 0.4,
        augment: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
    ]:
        if self.use_per:
            prios = self.priorities[: self._size] ** self.per_alpha
            probs = prios / prios.sum()
            idxs = rng.choice(self._size, size=batch_size, replace=False, p=probs)
            weights = (self._size * probs[idxs]) ** (-beta)
            weights = (weights / weights.max()).astype(np.float32)
        else:
            idxs = rng.integers(0, self._size, size=batch_size)
            weights = np.ones((batch_size,), dtype=np.float32)

        s_np = self.s[idxs]
        a_np = self.a[idxs]
        s_next_np = self.s_next[idxs]
        if augment and device.type != "cuda":
            s_np, a_np, s_next_np = augment_transition_batch(
                s_np, a_np, s_next_np, rng
            )

        s_t = torch.from_numpy(s_np).to(device, non_blocking=True)
        a_t = torch.from_numpy(a_np).to(device, non_blocking=True)
        s_next_t = torch.from_numpy(s_next_np).to(device, non_blocking=True)
        if augment and device.type == "cuda":
            s_t, a_t, s_next_t = augment_transition_batch_torch(
                s_t, a_t, s_next_t, rng
            )

        return (
            s_t,
            a_t.unsqueeze(1),
            torch.from_numpy(self.r[idxs]).to(device, non_blocking=True),
            s_next_t,
            torch.from_numpy(self.done[idxs]).to(device, non_blocking=True),
            torch.from_numpy(weights).to(device, non_blocking=True),
            idxs,
        )

    def update_priorities(
        self, idxs: np.ndarray, td_errors: np.ndarray
    ) -> None:
        if not self.use_per:
            return
        new_prios = np.abs(td_errors).astype(np.float32) + 1e-4
        self.priorities[idxs] = new_prios
        max_p = float(new_prios.max())
        if max_p > self._max_priority:
            self._max_priority = max_p


def compute_linear(
    step: int, start: float, end: float, decay_steps: int
) -> float:
    """线性插值（用于 ε 衰减与 PER β 退火）。"""

    if decay_steps <= 0:
        return end
    ratio = min(1.0, step / decay_steps)
    return start + ratio * (end - start)


@torch.no_grad()
def soft_update_target(
    target_net: torch.nn.Module, online_net: torch.nn.Module, tau: float
) -> None:
    """Polyak 软更新：``target = (1 - tau) * target + tau * online``（融合算子）。"""

    t_params = [p.data for p in target_net.parameters()]
    o_params = [p.data for p in online_net.parameters()]
    if t_params:
        torch._foreach_lerp_(t_params, o_params, tau)


def train_step(
    q_net: DQNModel,
    target_net: DQNModel,
    optimizer: torch.optim.Optimizer,
    batch: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
    ],
    *,
    gamma: float,
    double_dqn: bool = True,
    return_td_errors: bool = True,
    amp_enabled: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, np.ndarray]:
    """执行一次（Double）DQN 梯度更新，返回 ``(loss, td_errors)``。"""

    s, a, r, s_next, done, weights, _ = batch
    mask_fill = -1e4 if amp_enabled else -1e9

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        # 1. 当前网络预测 Q(s, a)
        q_all = q_net(s)
        q_pred = q_all.gather(1, a).squeeze(1)

        # 2. 目标值计算（含第二处 Action Mask）
        with torch.no_grad():
            next_mask = s_next[:, 0].flatten(1)  # 通道 0 即下一帧未揭开格掩码
            if double_dqn:
                # Double DQN：在线网络选动作，目标网络评估该动作的 Q 值
                online_next_q = q_net(s_next).masked_fill(
                    next_mask < 0.5, mask_fill
                )
                best_next_a = online_next_q.argmax(dim=1, keepdim=True)
                target_next_q = (
                    target_net(s_next).gather(1, best_next_a).squeeze(1)
                )
            else:
                next_q = target_net(s_next).masked_fill(
                    next_mask < 0.5, mask_fill
                )
                target_next_q = next_q.max(dim=1).values

            target_y = r + (1.0 - done) * gamma * target_next_q

        # 3. 加权 Huber Loss
        per_sample_loss = F.smooth_l1_loss(
            q_pred.float(), target_y.float(), reduction="none"
        )
        loss = (weights * per_sample_loss).mean()

    td_errors = (
        (q_pred.float() - target_y.float()).detach().cpu().numpy()
        if return_td_errors
        else np.empty(0, dtype=np.float32)
    )

    optimizer.zero_grad(set_to_none=True)
    if amp_enabled and scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
        optimizer.step()
    return float(loss.item()), td_errors


def _format_eta(seconds: float) -> str:
    """将预计剩余秒数格式化为可读短串（如 ``1h23m`` / ``12m05s`` / ``45s``）。"""

    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _next_train_seed(
    rng: np.random.Generator, eval_start: int, eval_count: int
) -> int:
    """抽取与固定评估集严格隔离的训练种子。"""

    eval_end = eval_start + eval_count
    while True:
        seed = int(rng.integers(0, 1 << 30))
        if not (eval_start <= seed < eval_end):
            return seed


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="训练扫雷全卷积 Double DQN（v6 Dueling ResNet / FCN）。")
    p.add_argument("--rows", type=int, default=9, help="行数（默认 9）。")
    p.add_argument("--cols", type=int, default=9, help="列数（默认 9）。")
    p.add_argument("--mines", type=int, default=10, help="雷数（默认 10）。")
    p.add_argument(
        "--reward-mode",
        choices=("shaped", "sparse"),
        default="shaped",
        help="奖励模式（默认 shaped）。",
    )
    p.add_argument(
        "--guess-penalty",
        type=float,
        default=0.0,
        help="纯盲猜安全格奖励（默认 0.0，保证安全边界 > 低雷空地 > 高危边界 > 必雷）。",
    )
    p.add_argument(
        "--steps", type=int, default=300_000, help="总环境交互步数（默认 300000）。"
    )
    p.add_argument(
        "--num-envs",
        type=int,
        default=32,
        help="并行采样的环境数量（默认 32）。",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="多进程 worker 数量（默认自动选择；设为 1 退化为单进程同步）。",
    )
    p.add_argument("--batch-size", type=int, default=128, help="批大小（默认 128）。")
    p.add_argument(
        "--buffer-size", type=int, default=100_000, help="回放池容量（默认 100000）。"
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=4_000,
        help="开始梯度更新前的热身步数（默认 4000）。",
    )
    p.add_argument(
        "--train-every",
        type=int,
        default=8,
        help="每隔多少个环境步做一次梯度更新（默认 8）。",
    )
    p.add_argument(
        "--tau",
        type=float,
        default=0.005,
        help="目标网络 Polyak 软更新系数（默认 0.005；设为 0 退回 --target-update 硬拷贝）。",
    )
    p.add_argument(
        "--target-update",
        type=int,
        default=1_000,
        help="当 --tau=0 时每隔多少步硬拷贝目标网络（默认 1000）。",
    )
    p.add_argument("--lr", type=float, default=5e-4, help="初始学习率（默认 5e-4）。")
    p.add_argument(
        "--lr-min", type=float, default=5e-5, help="余弦衰减最低学习率（默认 5e-5）。"
    )
    p.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="折扣因子（默认 0.1，避免拖延奖励倒挂与后期猜雷噪声）。",
    )
    p.add_argument(
        "--eps-start", type=float, default=1.0, help="初始探索率（默认 1.0）。"
    )
    p.add_argument(
        "--eps-end", type=float, default=0.02, help="最终探索率（默认 0.02）。"
    )
    p.add_argument(
        "--eps-decay-steps",
        type=int,
        default=None,
        help="探索率线性衰减步数（默认总步数的 50%%）。",
    )
    p.add_argument(
        "--arch",
        choices=("dueling_resnet", "fcn"),
        default="dueling_resnet",
        help="网络架构：dueling_resnet（v6 默认，8层残差+Dueling）或 fcn（v1-v4 标准全卷积）。",
    )
    p.add_argument(
        "--channels", type=int, default=96, help="卷积通道数（默认 96）。"
    )
    p.add_argument(
        "--blocks",
        type=int,
        default=4,
        help="dueling_resnet 的 ResBlock 数量（默认 4，共 8 层 3×3 卷积）。",
    )
    p.add_argument(
        "--dueling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="dueling_resnet 是否启用 Dueling 双头（默认开启）。",
    )
    p.add_argument(
        "--layers", type=int, default=4, help="fcn 架构的 3×3 卷积层数（默认 4）。"
    )
    p.add_argument(
        "--global-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在主干中插入轻量 GlobalContextBlock（默认开启）。",
    )
    p.add_argument(
        "--no-double-dqn",
        action="store_true",
        help="关闭 Double DQN（退回标准 DQN 以便消融对比）。",
    )
    p.add_argument(
        "--per",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否开启优先经验回放 PER（默认关闭，可用 --per 开启）。",
    )
    p.add_argument(
        "--no-augment",
        action="store_true",
        help="关闭 8 倍对称旋转/翻转增强。",
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=20_000,
        help="每隔多少步做一次固定集评估（默认 20000）。",
    )
    p.add_argument(
        "--eval-games",
        type=int,
        default=200,
        help="训练中途每次评估的局数（默认 200）。",
    )
    p.add_argument(
        "--eval-seed-start",
        type=int,
        default=10_000,
        help="评估集起始 seed（默认 10000，训练自动避开）。",
    )
    p.add_argument(
        "--log-every",
        type=int,
        default=1_000,
        help="每隔多少步输出一次训练心跳日志并写入 TensorBoard（默认 1000）。",
    )
    p.add_argument(
        "--tb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否写入 TensorBoard 日志到 <out-dir>/tb（默认开启）。",
    )
    p.add_argument("--seed", type=int, default=42, help="训练随机种子（默认 42）。")
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="设备：auto / cpu / mps / cuda（默认 auto）。",
    )
    p.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否在 CUDA 上启用 FP16 混合精度训练（T4/L4/A100 强烈建议开启；默认关闭）。",
    )
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="可选：加载已有 checkpoint 继续训练或跨尺寸微调。",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="runs/dqn_v2",
        help="权重与日志输出目录（默认 runs/dqn_v2）。",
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
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    use_double = not args.no_double_dqn
    use_per = bool(args.per)
    use_aug = not args.no_augment
    use_gc = bool(args.global_context)
    use_amp = bool(args.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    num_envs = max(1, int(args.num_envs))
    tau = max(0.0, float(args.tau))

    if args.resume:
        q_net, prev_meta = load_checkpoint(args.resume, device=device)
        q_net.train()
        use_gc = q_net.use_global_context
        arch_name = (
            "dueling_resnet" if isinstance(q_net, MinesweeperResNetDQN) else "fcn"
        )
        print(
            f"已加载权重 {args.resume}（架构={arch_name}，原配置：{prev_meta.get('board', '未知')}）",
            flush=True,
        )
    elif args.arch == "dueling_resnet":
        arch_name = "dueling_resnet"
        q_net = MinesweeperResNetDQN(
            in_channels=NUM_CHANNELS,
            channels=args.channels,
            num_blocks=args.blocks,
            use_global_context=use_gc,
            dueling=bool(args.dueling),
        ).to(device)
    else:
        arch_name = "fcn"
        q_net = MinesweeperDQN(
            in_channels=NUM_CHANNELS,
            channels=args.channels,
            num_layers=args.layers,
            use_global_context=use_gc,
        ).to(device)

    target_net = copy.deepcopy(q_net).to(device)
    target_net.eval()

    optimizer = torch.optim.Adam(q_net.parameters(), lr=args.lr)
    total_updates = max(1, (args.steps - args.warmup) // max(1, args.train_every))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates, eta_min=args.lr_min
    )
    buffer = ReplayBuffer(
        args.buffer_size,
        args.rows,
        args.cols,
        in_channels=q_net.in_channels,
        use_per=use_per,
    )

    eps_decay = (
        args.eps_decay_steps
        if args.eps_decay_steps is not None
        else max(1, int(args.steps * 0.5))
    )
    eval_seeds = list(
        range(args.eval_seed_start, args.eval_seed_start + args.eval_games)
    )
    eval_guard_count = max(args.eval_games, 1000)

    param_count = sum(p.numel() for p in q_net.parameters())
    writer = None
    if args.tb:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = out_dir / "tb"
            writer = SummaryWriter(log_dir=str(tb_dir))
        except ImportError:
            print("提示：未安装 tensorboard，已跳过 TensorBoard 日志写入。", flush=True)

    with SubprocMinesweeperEnv(
        num_envs=num_envs,
        rows=args.rows,
        cols=args.cols,
        mines=args.mines,
        reward_mode=args.reward_mode,
        guess_penalty=args.guess_penalty,
        random_first_step=False,
        num_workers=args.num_workers,
        seed=args.seed,
        eval_seed_start=args.eval_seed_start,
        eval_guard_count=eval_guard_count,
    ) as vec_env:
        print(
            f"开始训练 Double DQN ({arch_name}) | 棋盘 {args.rows}×{args.cols}/{args.mines}雷 | "
            f"envs={num_envs} (workers={vec_env.num_workers}) bs={args.batch_size} "
            f"train_every={args.train_every} tau={tau} guess_p={args.guess_penalty} "
            f"ch={q_net.channels} gc={use_gc} gamma={args.gamma} "
            f"double={use_double} per={use_per} aug={use_aug} amp={use_amp} | "
            f"参数量={param_count:,} | 设备={device}",
            flush=True,
        )
        print(
            f"{'Step':>9} {'Eps':>5} {'LR':>8} {'Loss':>8} "
            f"{'Win%':>7} {'Prog%':>7} {'Fatal%':>7} {'Guess%':>7} {'Blund%':>7} {'Steps/s':>8}",
            flush=True,
        )
        print("-" * 89, flush=True)

        obs_batch, mask_batch = vec_env.reset()

        best_score = (-1.0, -101.0, -1.0)
        recent_losses: list[float] = []
        tb_losses: list[float] = []
        t0 = time.perf_counter()

        step = 0
        next_train_step = max(args.warmup, args.train_every)
        next_target_update = args.target_update
        next_eval = args.eval_every
        next_tb_log = max(1, args.log_every)
        in_ch = q_net.in_channels

        while step < args.steps:
            eps = compute_linear(step + 1, args.eps_start, args.eps_end, eps_decay)
            actions = select_actions_batch(
                q_net, obs_batch, mask_batch, device=device, eps=eps, rng=rng
            )

            next_obs_batch, next_mask_batch, rewards_batch, dones_bool, _ = (
                vec_env.step(actions)
            )
            dones_batch = dones_bool.astype(np.float32)

            buffer.push_batch(
                obs_batch[:, :in_ch],
                actions,
                rewards_batch,
                next_obs_batch[:, :in_ch],
                dones_batch,
            )
            obs_batch = next_obs_batch
            mask_batch = next_mask_batch
            step += num_envs

            # 梯度更新
            while step >= next_train_step:
                next_train_step += args.train_every
                if len(buffer) >= args.batch_size:
                    beta = compute_linear(step, 0.4, 1.0, args.steps)
                    batch = buffer.sample(
                        args.batch_size, rng, device, beta=beta, augment=use_aug
                    )
                    loss, td_errors = train_step(
                        q_net,
                        target_net,
                        optimizer,
                        batch,
                        gamma=args.gamma,
                        double_dqn=use_double,
                        return_td_errors=use_per,
                        amp_enabled=use_amp,
                        scaler=scaler,
                    )
                    if use_per:
                        buffer.update_priorities(batch[6], td_errors)
                    if tau > 0.0:
                        soft_update_target(target_net, q_net, tau)
                    scheduler.step()
                    recent_losses.append(loss)
                    tb_losses.append(loss)

            # 高频输出训练心跳日志并写入 TensorBoard
            if step >= next_tb_log:
                while next_tb_log <= step:
                    next_tb_log += max(1, args.log_every)
                elapsed_tb = max(1e-6, time.perf_counter() - t0)
                sps_tb = step / elapsed_tb
                cur_lr_tb = optimizer.param_groups[0]["lr"]
                avg_tb_loss = (
                    sum(tb_losses) / len(tb_losses) if tb_losses else None
                )
                tb_losses.clear()

                if writer is not None:
                    writer.add_scalar("train/eps", eps, step)
                    writer.add_scalar("train/lr", cur_lr_tb, step)
                    writer.add_scalar("train/steps_per_sec", sps_tb, step)
                    if avg_tb_loss is not None:
                        writer.add_scalar("train/loss", avg_tb_loss, step)
                    writer.flush()

                pct = min(100.0, step / max(1, args.steps) * 100.0)
                eta_str = _format_eta(
                    max(0, args.steps - step) / max(1e-6, sps_tb)
                )
                loss_str = (
                    f"{avg_tb_loss:.4f}" if avg_tb_loss is not None else "warmup"
                )
                print(
                    f"  [log] {step:>8}/{args.steps} ({pct:5.1f}%) | "
                    f"eps={eps:.2f} lr={cur_lr_tb:.5f} loss={loss_str} | "
                    f"{sps_tb:.0f} steps/s | ETA {eta_str}",
                    flush=True,
                )

            # 硬拷贝目标网络（仅在 --tau=0 时启用）
            if tau <= 0.0 and step >= next_target_update:
                target_net.load_state_dict(q_net.state_dict())
                while next_target_update <= step:
                    next_target_update += args.target_update

            # 定期评估并保存权重
            if step >= next_eval or step >= args.steps:
                while next_eval <= step:
                    next_eval += args.eval_every
                metrics = evaluate_dqn(
                    q_net,
                    args.rows,
                    args.cols,
                    args.mines,
                    seeds=eval_seeds,
                    device=device,
                )
                q_net.train()
                avg_loss = (
                    sum(recent_losses) / len(recent_losses)
                    if recent_losses
                    else 0.0
                )
                recent_losses.clear()
                elapsed = max(1e-6, time.perf_counter() - t0)
                sps = step / elapsed
                cur_lr = optimizer.param_groups[0]["lr"]
                fatal_val = metrics.fatal_blunder_rate
                guess_val = metrics.guess_survival_rate
                blunder_val = metrics.blunder_rate
                fatal_str = (
                    f"{fatal_val:6.1f}%" if fatal_val is not None else "      -"
                )
                guess_str = (
                    f"{guess_val:6.1f}%" if guess_val is not None else "      -"
                )
                blunder_str = (
                    f"{blunder_val:6.1f}%" if blunder_val is not None else "      -"
                )
                print(
                    f"{step:>9} {eps:>5.2f} {cur_lr:>8.5f} {avg_loss:>8.4f} "
                    f"{metrics.win_rate:>6.1f}% {metrics.avg_progress:>6.1f}% "
                    f"{fatal_str} {guess_str} {blunder_str} {sps:>8.0f}",
                    flush=True,
                )

                meta = {
                    "board": f"{args.rows}x{args.cols}/{args.mines}",
                    "rows": args.rows,
                    "cols": args.cols,
                    "mines": args.mines,
                    "arch": arch_name,
                    "step": step,
                    "num_envs": num_envs,
                    "win_rate": round(metrics.win_rate, 2),
                    "avg_progress": round(metrics.avg_progress, 2),
                    "fatal_blunder_rate": (
                        round(fatal_val, 2) if fatal_val is not None else None
                    ),
                    "guess_survival_rate": (
                        round(guess_val, 2) if guess_val is not None else None
                    ),
                    "blunder_rate": (
                        round(blunder_val, 2) if blunder_val is not None else None
                    ),
                    "reward_mode": args.reward_mode,
                    "guess_penalty": args.guess_penalty,
                    "gamma": args.gamma,
                    "tau": tau,
                    "double_dqn": use_double,
                    "per": use_per,
                    "augment": use_aug,
                    "global_context": use_gc,
                    "seed": args.seed,
                }
                save_checkpoint(out_dir / "latest.pt", q_net, meta)
                score = (
                    metrics.win_rate,
                    -(fatal_val if fatal_val is not None else 100.0),
                    metrics.avg_progress,
                )
                if score > best_score:
                    best_score = score
                    save_checkpoint(out_dir / "best.pt", q_net, meta)

                if writer is not None:
                    writer.add_scalar("eval/win_rate", metrics.win_rate, step)
                    writer.add_scalar(
                        "eval/avg_progress", metrics.avg_progress, step
                    )
                    writer.add_scalar("eval/avg_steps", metrics.avg_steps, step)
                    if metrics.avg_lost_steps is not None:
                        writer.add_scalar(
                            "eval/avg_lost_steps", metrics.avg_lost_steps, step
                        )
                    if fatal_val is not None:
                        writer.add_scalar("eval/fatal_blunder_rate", fatal_val, step)
                    if guess_val is not None:
                        writer.add_scalar(
                            "eval/guess_survival_rate", guess_val, step
                        )
                    if blunder_val is not None:
                        writer.add_scalar("eval/blunder_rate", blunder_val, step)
                    writer.flush()

                with log_path.open("a", encoding="utf-8") as fp:
                    fp.write(
                        json.dumps(
                            {
                                **meta,
                                "eps": round(eps, 4),
                                "lr": round(cur_lr, 6),
                                "loss": round(avg_loss, 5),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    if writer is not None:
        writer.flush()
        writer.close()

    print(
        f"\n训练完成！最佳胜率 {best_score[0]:.1f}%（致命失误 {-best_score[1]:.1f}%，进度 {best_score[2]:.1f}%），"
        f"权重已保存至 {out_dir / 'best.pt'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
