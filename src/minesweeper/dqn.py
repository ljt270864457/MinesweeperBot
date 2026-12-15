"""扫雷全卷积 DQN 网络结构（标准 FCN 与 Dueling ResNet）与模型存取工具。

支持两种完全尺寸无关（无固定空间全连接层）的架构：
1. ``MinesweeperDQN``（v1–v4）：多层 3×3 卷积 + 可选 ``GlobalContextBlock`` → 1×1 卷积输出 Q 值；
2. ``MinesweeperResNetDQN``（v6）：Stem + ``num_blocks`` 个无 BatchNorm ``ResBlock``（GroupNorm）
   + ``GlobalContextBlock`` + **Dueling 双头**（仅在合法隐藏格上中心化优势头）。

9×9 训练的权重可直接零改动推理 5×5 / 16×16 / 16×30。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def _pick_num_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """无 BatchNorm 的 3×3 残差块（GroupNorm + ReLU + 跳连）。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _pick_num_groups(channels, 8)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.relu(out + x)


def pick_device(preferred: str = "auto") -> torch.device:
    """根据参数选择训练/推理设备。"""

    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GlobalContextBlock(nn.Module):
    """轻量全局上下文调制块（Global Avg+Max Pool → FiLM）。

    将全盘任意角落的局部推理汇总后广播回每个像素，保持对棋盘尺寸 ``H×W`` 的完全无关性。
    """

    def __init__(self, channels: int, reduction: int = 2) -> None:
        super().__init__()
        hidden = max(32, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )
        # 零初始化末层，训练初期近似恒等映射，收敛更稳
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = x.mean(dim=(2, 3))
        max_pool = x.amax(dim=(2, 3))
        ctx = torch.cat([avg_pool, max_pool], dim=1)
        gamma, beta = self.mlp(ctx).chunk(2, dim=1)
        gamma = torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class MinesweeperDQN(nn.Module):
    """无下采样全卷积 DQN 网络（可选全局上下文 FiLM 调制）。"""

    def __init__(
        self,
        in_channels: int = 13,
        channels: int = 128,
        num_layers: int = 4,
        use_global_context: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_layers = num_layers
        self.use_global_context = use_global_context

        layers: list[nn.Module] = []
        c_in = in_channels
        mid_idx = max(0, (num_layers // 2) - 1)
        for i in range(num_layers):
            layers.append(nn.Conv2d(c_in, channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            if use_global_context and i in (mid_idx, num_layers - 1):
                layers.append(GlobalContextBlock(channels))
            c_in = channels
        layers.append(nn.Conv2d(channels, 1, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 ``(B, C, H, W)``，返回 ``(B, H*W)`` 的 Q 值。"""

        if x.shape[1] > self.in_channels:
            x = x[:, : self.in_channels]
        out = self.net(x)  # (B, 1, H, W)
        return out.flatten(1)


class MinesweeperResNetDQN(nn.Module):
    """尺寸无关的全卷积 Dueling ResNet + GlobalContext DQN 网络（v6）。"""

    def __init__(
        self,
        in_channels: int = 13,
        channels: int = 96,
        num_blocks: int = 4,
        use_global_context: bool = True,
        dueling: bool = True,
        adv_hidden: int = 32,
        val_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.use_global_context = use_global_context
        self.dueling = dueling
        self.adv_hidden = adv_hidden
        self.val_hidden = val_hidden

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        backbone_layers: list[nn.Module] = []
        mid_idx = max(0, (num_blocks // 2) - 1)
        for i in range(num_blocks):
            backbone_layers.append(ResBlock(channels))
            if use_global_context and i in (mid_idx, num_blocks - 1):
                backbone_layers.append(GlobalContextBlock(channels))
        self.backbone = nn.Sequential(*backbone_layers)

        self.adv_head = nn.Sequential(
            nn.Conv2d(channels, adv_hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(adv_hidden, 1, kernel_size=1),
        )
        if dueling:
            self.val_head: nn.Module | None = nn.Sequential(
                nn.Linear(channels * 2, val_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(val_hidden, 1),
            )
        else:
            self.val_head = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 ``(B, C, H, W)``，返回 ``(B, H*W)`` 的 Q 值。"""

        if x.shape[1] > self.in_channels:
            x = x[:, : self.in_channels]
        feat = self.backbone(self.stem(x))
        adv = self.adv_head(feat).flatten(1)
        if not self.dueling or self.val_head is None:
            return adv

        avg_pool = feat.mean(dim=(2, 3))
        max_pool = feat.amax(dim=(2, 3))
        val = self.val_head(torch.cat([avg_pool, max_pool], dim=1))  # (B, 1)

        # 仅在合法隐藏格（通道 0）上计算优势均值；全零输入时回退全局均值
        valid_mask = (x[:, 0].flatten(1) > 0.5).to(adv.dtype)
        valid_count = valid_mask.sum(dim=1, keepdim=True)
        has_valid = valid_count > 0.5
        valid_mean = (adv * valid_mask).sum(dim=1, keepdim=True) / valid_count.clamp(
            min=1.0
        )
        adv_mean = torch.where(has_valid, valid_mean, adv.mean(dim=1, keepdim=True))
        return val + (adv - adv_mean)


DQNModel = MinesweeperDQN | MinesweeperResNetDQN


@torch.no_grad()
def select_action(
    q_net: DQNModel,
    obs: np.ndarray,
    action_mask: np.ndarray,
    *,
    device: torch.device,
    eps: float = 0.0,
    rng: np.random.Generator | None = None,
) -> int:
    """带 Action Mask 的 ε-greedy 选动作。"""

    valid_actions = np.flatnonzero(action_mask)
    if valid_actions.size == 0:
        raise ValueError("当前盘面没有合法隐藏格。")

    if eps > 0.0:
        r = float(rng.random()) if rng is not None else float(np.random.random())
        if r < eps:
            if rng is not None:
                return int(rng.choice(valid_actions))
            return int(np.random.choice(valid_actions))

    if obs.shape[0] > q_net.in_channels:
        obs = obs[: q_net.in_channels]
    state_t = torch.from_numpy(obs).unsqueeze(0).to(device)
    q_values = q_net(state_t).squeeze(0).cpu().numpy()
    q_values = np.where(action_mask, q_values, -1e9)
    return int(np.argmax(q_values))


@torch.no_grad()
def select_actions_batch(
    q_net: DQNModel,
    obs_batch: np.ndarray,
    mask_batch: np.ndarray,
    *,
    device: torch.device,
    eps: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """对 ``N`` 个并行环境批量执行带 Action Mask 的 ε-greedy 选动作。"""

    n = obs_batch.shape[0]
    actions = np.empty(n, dtype=np.int64)

    if eps >= 1.0:
        explore_flags = np.ones(n, dtype=bool)
    elif eps > 0.0:
        r = rng.random(n) if rng is not None else np.random.random(n)
        explore_flags = r < eps
    else:
        explore_flags = np.zeros(n, dtype=bool)

    greedy_idxs = np.flatnonzero(~explore_flags)
    if greedy_idxs.size > 0:
        sub_mask = mask_batch[greedy_idxs]
        if not np.all(sub_mask.any(axis=1)):
            raise ValueError("当前盘面没有合法隐藏格。")
        sub_obs = obs_batch[greedy_idxs]
        if sub_obs.shape[1] > q_net.in_channels:
            sub_obs = sub_obs[:, : q_net.in_channels]
        state_t = torch.from_numpy(np.ascontiguousarray(sub_obs)).to(device)
        q_values = q_net(state_t).cpu().numpy()
        q_values = np.where(sub_mask, q_values, -1e9)
        actions[greedy_idxs] = np.argmax(q_values, axis=1)

    explore_idxs = np.flatnonzero(explore_flags)
    for i in explore_idxs:
        valid = np.flatnonzero(mask_batch[i])
        if valid.size == 0:
            raise ValueError("当前盘面没有合法隐藏格。")
        actions[i] = int(
            rng.choice(valid) if rng is not None else np.random.choice(valid)
        )

    return actions


def save_checkpoint(
    path: str | Path,
    q_net: DQNModel,
    meta: dict[str, Any] | None = None,
) -> Path:
    """保存模型权重与架构元信息（兼容标准 FCN 与 Dueling ResNet）。"""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(q_net, MinesweeperResNetDQN):
        arch: dict[str, Any] = {
            "arch_type": "dueling_resnet",
            "in_channels": q_net.in_channels,
            "channels": q_net.channels,
            "num_blocks": q_net.num_blocks,
            "use_global_context": q_net.use_global_context,
            "dueling": q_net.dueling,
            "adv_hidden": q_net.adv_hidden,
            "val_hidden": q_net.val_hidden,
        }
    else:
        arch = {
            "arch_type": "fcn",
            "in_channels": q_net.in_channels,
            "channels": q_net.channels,
            "num_layers": q_net.num_layers,
            "use_global_context": q_net.use_global_context,
        }
    payload = {
        "arch": arch,
        "state_dict": q_net.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[DQNModel, dict[str, Any]]:
    """加载已保存的 DQN 权重，返回 ``(model, meta)``（已切至 eval 模式）。"""

    dev = torch.device(device)
    payload = torch.load(path, map_location=dev, weights_only=False)
    arch = payload["arch"]
    arch_type = arch.get("arch_type", "fcn")
    if arch_type == "dueling_resnet":
        model: DQNModel = MinesweeperResNetDQN(
            in_channels=arch["in_channels"],
            channels=arch["channels"],
            num_blocks=arch["num_blocks"],
            use_global_context=bool(arch.get("use_global_context", True)),
            dueling=bool(arch.get("dueling", True)),
            adv_hidden=int(arch.get("adv_hidden", 32)),
            val_hidden=int(arch.get("val_hidden", 128)),
        ).to(dev)
    else:
        model = MinesweeperDQN(
            in_channels=arch["in_channels"],
            channels=arch["channels"],
            num_layers=arch["num_layers"],
            use_global_context=bool(arch.get("use_global_context", False)),
        ).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})
