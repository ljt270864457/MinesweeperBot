"""扫雷全卷积 ResNet Actor-Critic 网络与 Maskable PPO 存取/增强工具。

结构与 ``docs/v5-ppo-plan.md`` 严格一致：
- 输入：``(B, 13, H, W)`` 棋盘特征张量
- Stem：``Conv2d(13 -> C, 3×3, pad=1) + ReLU``
- Backbone：``num_blocks`` 个 ``ResBlock``（无 BatchNorm，使用 ``GroupNorm``）
  + 可选 ``GlobalContextBlock``（中段与末段）
- 双输出头：
  - Actor：``Conv2d(C -> 32, 3×3) + ReLU -> Conv2d(32 -> 1, 1×1) -> Flatten``
    得到 ``(B, H*W)`` Logits，经 Action Mask（非法格置 ``-1e9``）后构建 Categorical 分布
  - Critic：``Global AvgPool + MaxPool -> MLP -> (B,)`` 局面价值 ``V(s)``

全网尺寸无关，可在 9×9 预训练后无缝迁移至 16×16 / 16×30。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .dqn import GlobalContextBlock, ResBlock

PPO_MODEL_TYPE: str = "ppo_resnet_ac"
MASK_FILL_VALUE: float = -1e9


def _ortho_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MinesweeperResNetAC(nn.Module):
    """尺寸无关的全卷积 ResNet + GlobalContext Actor-Critic 网络。"""

    def __init__(
        self,
        in_channels: int = 13,
        channels: int = 96,
        num_blocks: int = 4,
        use_global_context: bool = True,
        actor_hidden: int = 32,
        critic_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.use_global_context = use_global_context
        self.actor_hidden = actor_hidden
        self.critic_hidden = critic_hidden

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

        self.actor_head = nn.Sequential(
            nn.Conv2d(channels, actor_hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(actor_hidden, 1, kernel_size=1),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(channels * 2, critic_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(critic_hidden, 1),
        )

        # 正交初始化：Actor 末层小增益保持初始均匀探索，Critic 末层增益 1.0
        self.stem.apply(lambda m: _ortho_init(m, gain=np.sqrt(2.0)))
        for m in self.backbone.modules():
            if isinstance(m, ResBlock):
                _ortho_init(m.conv1, gain=np.sqrt(2.0))
                _ortho_init(m.conv2, gain=np.sqrt(2.0))
        _ortho_init(self.actor_head[0], gain=np.sqrt(2.0))
        _ortho_init(self.actor_head[2], gain=0.01)
        _ortho_init(self.critic_head[0], gain=np.sqrt(2.0))
        _ortho_init(self.critic_head[2], gain=1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入 ``(B, C, H, W)``，返回 ``(logits: (B, H*W), values: (B,))``。"""

        if x.shape[1] > self.in_channels:
            x = x[:, : self.in_channels]
        feat = self.backbone(self.stem(x))
        logits = self.actor_head(feat).flatten(1)

        avg_pool = feat.mean(dim=(2, 3))
        max_pool = feat.amax(dim=(2, 3))
        ctx = torch.cat([avg_pool, max_pool], dim=1)
        values = self.critic_head(ctx).squeeze(-1)
        return logits, values

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算带 Action Mask 的动作、对数概率、策略熵与局面价值。"""

        logits, values = self.forward(x)
        dist = masked_categorical(logits, action_mask)
        if action is None:
            if deterministic:
                action = dist.logits.argmax(dim=-1)
            else:
                action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), values


def masked_categorical(
    logits: torch.Tensor, action_mask: torch.Tensor
) -> Categorical:
    """在 Softmax 之前屏蔽非法动作（非法格概率严格归零）。"""

    mask_bool = action_mask.bool()
    masked_logits = logits.masked_fill(~mask_bool, MASK_FILL_VALUE)
    return Categorical(logits=masked_logits)


def augment_ppo_minibatch(
    obs: np.ndarray,
    actions: np.ndarray,
    masks: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对 PPO minibatch 的 ``(obs, actions, masks)`` 同步施加随机空间对称变换。

    - 正方形棋盘（9×9 / 16×16）：8 种对称（4 种旋转 × 水平翻转）
    - 长方形棋盘（16×30）：4 种对称（水平翻转 × 垂直翻转）
    标量 ``old_log_prob`` / ``advantage`` / ``returns`` 在空间对称下严格不变。
    """

    batch_size, _, rows, cols = obs.shape
    mask_2d = masks.reshape(batch_size, rows, cols)
    r = actions // cols
    c = actions % cols

    if rows == cols:
        k = int(rng.integers(0, 4))
        flip_h = bool(rng.integers(0, 2))
        if k:
            obs = np.rot90(obs, k=k, axes=(2, 3))
            mask_2d = np.rot90(mask_2d, k=k, axes=(1, 2))
            if k == 1:
                r, c = cols - 1 - c, r
            elif k == 2:
                r, c = rows - 1 - r, cols - 1 - c
            elif k == 3:
                r, c = c, rows - 1 - r
        if flip_h:
            obs = obs[:, :, :, ::-1]
            mask_2d = mask_2d[:, :, ::-1]
            c = cols - 1 - c
    else:
        flip_h = bool(rng.integers(0, 2))
        flip_v = bool(rng.integers(0, 2))
        if flip_h:
            obs = obs[:, :, :, ::-1]
            mask_2d = mask_2d[:, :, ::-1]
            c = cols - 1 - c
        if flip_v:
            obs = obs[:, :, ::-1, :]
            mask_2d = mask_2d[:, ::-1, :]
            r = rows - 1 - r

    return (
        np.ascontiguousarray(obs),
        (r * cols + c).astype(np.int64, copy=False),
        np.ascontiguousarray(mask_2d.reshape(batch_size, rows * cols)),
    )


@torch.no_grad()
def select_ppo_action(
    model: MinesweeperResNetAC,
    obs: np.ndarray,
    action_mask: np.ndarray,
    *,
    device: torch.device,
    deterministic: bool = True,
) -> int:
    """单盘面 PPO 推理选动作（测试默认 ``deterministic=True`` 取 argmax）。"""

    if not np.any(action_mask):
        raise ValueError("当前盘面没有合法隐藏格。")
    if obs.shape[0] > model.in_channels:
        obs = obs[: model.in_channels]
    obs_t = torch.from_numpy(np.ascontiguousarray(obs)).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(action_mask)).unsqueeze(0).to(device)
    action, _, _, _ = model.get_action_and_value(
        obs_t, mask_t, deterministic=deterministic
    )
    return int(action.item())


@torch.no_grad()
def select_ppo_actions_batch(
    model: MinesweeperResNetAC,
    obs_batch: np.ndarray,
    mask_batch: np.ndarray,
    *,
    device: torch.device,
    deterministic: bool = True,
) -> np.ndarray:
    """批量 PPO 推理选动作。"""

    if not np.all(mask_batch.any(axis=1)):
        raise ValueError("当前盘面没有合法隐藏格。")
    if obs_batch.shape[1] > model.in_channels:
        obs_batch = obs_batch[:, : model.in_channels]
    obs_t = torch.from_numpy(np.ascontiguousarray(obs_batch)).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask_batch)).to(device)
    actions, _, _, _ = model.get_action_and_value(
        obs_t, mask_t, deterministic=deterministic
    )
    return actions.cpu().numpy().astype(np.int64, copy=False)


def save_ppo_checkpoint(
    path: str | Path,
    model: MinesweeperResNetAC,
    meta: dict[str, Any] | None = None,
) -> Path:
    """保存 PPO Actor-Critic 模型权重与架构元信息。"""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": PPO_MODEL_TYPE,
        "arch": {
            "in_channels": model.in_channels,
            "channels": model.channels,
            "num_blocks": model.num_blocks,
            "use_global_context": model.use_global_context,
            "actor_hidden": model.actor_hidden,
            "critic_hidden": model.critic_hidden,
        },
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, target)
    return target


def load_ppo_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[MinesweeperResNetAC, dict[str, Any]]:
    """加载 PPO Actor-Critic 权重，返回 ``(model, meta)``（已切至 eval 模式）。"""

    dev = torch.device(device)
    payload = torch.load(path, map_location=dev, weights_only=False)
    arch = payload["arch"]
    model = MinesweeperResNetAC(
        in_channels=arch["in_channels"],
        channels=arch["channels"],
        num_blocks=arch["num_blocks"],
        use_global_context=bool(arch.get("use_global_context", True)),
        actor_hidden=int(arch.get("actor_hidden", 32)),
        critic_hidden=int(arch.get("critic_hidden", 128)),
    ).to(dev)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})


def detect_checkpoint_type(path: str | Path) -> str:
    """读取 checkpoint 的 ``model_type``（旧版未标注的视为 ``'dqn'``）。"""

    payload = torch.load(path, map_location="cpu", weights_only=False)
    return str(payload.get("model_type", "dqn"))
