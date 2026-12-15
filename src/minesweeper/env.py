"""扫雷 Gymnasium 强化学习环境（进程内直连 ``minesweeper.engine.Game``）。

观测：``Box(0, 1, shape=(13, rows, cols), dtype=float32)`` 的 13 通道特征张量：
- 通道 0：未揭开（``HIDDEN = -1``），同时也是合法动作掩码
- 通道 1..9：已揭开的数字 ``0..8``
- 通道 10：有效棋盘区域掩码（棋盘内全为 ``1.0``，配合卷积 ``padding=1`` 帮网络识别边角）
- 通道 11：全局剩余平均雷率 ``mines / hidden_count``（残局数雷核心信号）
- 通道 12：全局剩余安全格比例 ``(hidden_count - mines) / hidden_count``

动作：``Discrete(rows * cols)``，仅包含 ``reveal``（不引入 ``flag`` / ``chord``）。
支持 ``action_masks()`` 与 ``info["action_mask"]``，同时适配手写 DQN 与 ``sb3-contrib``。
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .engine import (
    FLAG,
    HIDDEN,
    MAX_SEED,
    STATUS_IDLE,
    STATUS_LOST,
    STATUS_WON,
    Config,
    Game,
)

RewardMode = Literal["shaped", "sparse", "area"]
InvalidActionMode = Literal["raise", "penalize", "noop"]
NUM_CHANNELS: int = 13


def encode_board(
    cells: Sequence[int],
    rows: int,
    cols: int,
    *,
    mines: int | None = None,
) -> np.ndarray:
    """将引擎一维 ``cells`` 编码为 ``(13, rows, cols)`` 的 float32 特征张量。

    注：若盘面存在人类插旗（``FLAG = -2``），在通道 0 中视同未揭开格，
    避免出现从未见过的全零黑洞；``action_mask`` 仍仅允许 ``HIDDEN`` 格。
    """

    flat = np.asarray(cells, dtype=np.int16)
    obs = np.zeros((NUM_CHANNELS, rows * cols), dtype=np.float32)
    hidden_mask = (flat == HIDDEN) | (flat == FLAG)
    obs[0, hidden_mask] = 1.0
    revealed_pos = np.flatnonzero((flat >= 0) & (flat <= 8))
    if revealed_pos.size:
        obs[flat[revealed_pos] + 1, revealed_pos] = 1.0
    obs[10, :] = 1.0
    if mines is not None:
        hidden_count = int(np.count_nonzero(hidden_mask))
        if hidden_count > 0:
            mine_density = min(1.0, max(0.0, mines / hidden_count))
            safe_ratio = min(1.0, max(0.0, (hidden_count - mines) / hidden_count))
            obs[11, :] = mine_density
            obs[12, :] = safe_ratio
    return obs.reshape(NUM_CHANNELS, rows, cols)


class MinesweeperEnv(gym.Env[np.ndarray, int]):
    """面向强化学习训练的进程内扫雷环境。"""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        mines: int = 10,
        *,
        reward_mode: RewardMode = "shaped",
        invalid_action: InvalidActionMode = "raise",
        max_steps: int | None = None,
        win_reward: float = 1.0,
        lose_reward: float = -1.0,
        progress_reward: float = 0.3,
        area_reward_scale: float = 1.0,
        guess_penalty: float = -0.3,
        invalid_penalty: float = -1.0,
        random_first_step: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if reward_mode not in ("shaped", "sparse", "area"):
            raise ValueError(f"不支持的 reward_mode: {reward_mode!r}")
        if invalid_action not in ("raise", "penalize", "noop"):
            raise ValueError(f"不支持的 invalid_action: {invalid_action!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"不支持的 render_mode: {render_mode!r}")

        self.config = Config(rows=rows, cols=cols, mines=mines)
        self.rows = rows
        self.cols = cols
        self.mines = mines
        self.n = rows * cols
        self.total_safe = self.n - self.mines

        self.reward_mode: RewardMode = reward_mode
        self.invalid_action: InvalidActionMode = invalid_action
        self.max_steps = max_steps if max_steps is not None else 2 * self.n
        self.win_reward = float(win_reward)
        self.lose_reward = float(lose_reward)
        self.progress_reward = float(progress_reward)
        self.area_reward_scale = float(area_reward_scale)
        self.guess_penalty = float(guess_penalty)
        self.invalid_penalty = float(invalid_penalty)
        self.random_first_step = bool(random_first_step)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(NUM_CHANNELS, self.rows, self.cols),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n)

        self.game: Game = Game(self.config, seed=0)
        self._episode_steps = 0

    # ------------------------------------------------------------------
    # Gymnasium 标准接口
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            game_seed = int(seed) % (MAX_SEED + 1)
        else:
            game_seed = int(self.np_random.integers(0, MAX_SEED + 1))

        mines_layout = options.get("mines") if options else None
        self.game = Game(self.config, seed=game_seed, mines=mines_layout)
        self._episode_steps = 0

        if self.random_first_step and mines_layout is None:
            for _ in range(16):
                first_idx = int(self.np_random.integers(0, self.n))
                self.game.reveal(first_idx)
                if not self.game.is_over():
                    break
                game_seed = int(self.np_random.integers(0, MAX_SEED + 1))
                self.game = Game(self.config, seed=game_seed)

        return self._observe(), self._info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        idx = int(action)
        if self.game.is_over():
            raise RuntimeError("当前对局已结束，请先调用 reset()。")

        # 非法动作处理（未越界但已揭开，或越界）
        is_valid = 0 <= idx < self.n and self.game.cells[idx] == HIDDEN
        if not is_valid:
            if self.invalid_action == "raise":
                raise ValueError(
                    f"非法动作 index={idx}（已揭开或越界，请检查 Action Mask）。"
                )
            self._episode_steps += 1
            truncated = self._episode_steps >= self.max_steps
            reward = (
                self.invalid_penalty if self.invalid_action == "penalize" else 0.0
            )
            return self._observe(), reward, False, truncated, self._info()

        # 在 reveal 之前判定：是否首步、是否紧邻已揭开数字（边界格）
        is_first_step = self.game.status == STATUS_IDLE
        is_frontier = self._is_frontier(idx)
        prev_revealed = self.game.revealed

        res = self.game.reveal(idx)
        self._episode_steps += 1

        terminated = res.done
        truncated = (not terminated) and (self._episode_steps >= self.max_steps)

        if res.status == STATUS_WON:
            reward = self.win_reward
        elif res.status == STATUS_LOST:
            reward = self.lose_reward
        elif self.reward_mode == "sparse":
            reward = 0.0
        elif self.reward_mode == "area":
            if is_first_step:
                reward = 0.0
            else:
                delta = self.game.revealed - prev_revealed
                reward = (delta / self.total_safe) * self.area_reward_scale
        else:
            if is_first_step:
                reward = 0.0
            elif is_frontier:
                reward = self.progress_reward
            else:
                reward = self.guess_penalty

        return self._observe(), float(reward), terminated, truncated, self._info()

    def action_masks(self) -> np.ndarray:
        """返回长度为 ``rows * cols`` 的布尔掩码：``True`` 表示可揭开的隐藏格。"""

        return np.fromiter(
            (cell == HIDDEN for cell in self.game.cells),
            dtype=bool,
            count=self.n,
        )

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        lines: list[str] = []
        for r in range(self.rows):
            row_chars: list[str] = []
            for c in range(self.cols):
                v = self.game.cells[r * self.cols + c]
                if v == HIDDEN:
                    row_chars.append(".")
                elif v == 0:
                    row_chars.append(" ")
                elif 1 <= v <= 8:
                    row_chars.append(str(v))
                elif v == -3:
                    row_chars.append("*")
                else:
                    row_chars.append("F")
            lines.append(" ".join(row_chars))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _is_frontier(self, index: int) -> bool:
        """判断隐藏格 ``index`` 的 8 邻域中是否存在已揭开的数字格。"""

        cells = self.game.cells
        for nb in self.game._neighbors[index]:
            if 0 <= cells[nb] <= 8:
                return True
        return False

    def _observe(self) -> np.ndarray:
        return encode_board(
            self.game.cells, self.rows, self.cols, mines=self.mines
        )

    def _info(self) -> dict[str, Any]:
        return {
            "action_mask": self.action_masks(),
            "status": self.game.status,
            "win": self.game.status == STATUS_WON,
            "revealed": self.game.revealed,
            "total_safe": self.total_safe,
            "progress": self.game.revealed / self.total_safe,
            "steps": self.game.steps,
            "seed": self.game.seed,
        }
