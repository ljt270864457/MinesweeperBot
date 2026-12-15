"""纯 Python 扫雷引擎。

对应契约：§1 棋盘与格子编码、§2 状态机、§3 种子与布雷（PRNG / 安全区 /
洗牌）、§4 动作与 flood / 计时 / 终局、§5 引擎错误码、§6 引擎状态、
§11 公开 API（不含本轮明确延后的 ``observe`` / ``action_mask``）。

本模块是纯逻辑：不读写文件、不打印、不使用模块级可变状态；计时依赖
构造时注入的单调时钟，默认 ``time.monotonic``。
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .prng import Mulberry32

# ---------------------------------------------------------------------------
# 格子编码（契约 §1）
# ---------------------------------------------------------------------------

HIDDEN: int = -1
"""未揭开。"""

FLAG: int = -2
"""插旗（或胜利时自动插在雷上）。"""

MINE: int = -3
"""雷，仅 ``lost`` 状态出现。"""

WRONG: int = -4
"""插错的旗，仅 ``lost`` 状态出现。"""

# ---------------------------------------------------------------------------
# 错误码（契约 §5）
# ---------------------------------------------------------------------------

OUT_OF_BOUNDS: str = "out_of_bounds"
CELL_ALREADY_REVEALED: str = "cell_already_revealed"
CELL_FLAGGED: str = "cell_flagged"
GAME_OVER: str = "game_over"
CHORD_MISMATCH: str = "chord_mismatch"
NOTHING_TO_CHORD: str = "nothing_to_chord"
NOT_A_NUMBER: str = "not_a_number"
INVALID_CONFIG: str = "invalid_config"

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

MIN_SIZE: int = 5
MAX_SIZE: int = 40
MIN_SEED: int = 0
MAX_SEED: int = (1 << 31) - 1

STATUS_IDLE: str = "idle"
STATUS_PLAYING: str = "playing"
STATUS_WON: str = "won"
STATUS_LOST: str = "lost"


def _is_int(value: object) -> bool:
    """``bool`` 是 ``int`` 的子类，但不应被当作索引/尺寸。"""

    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Config:
    """棋盘配置；非法值在构造时抛 ``ValueError``（消息为中文）。"""

    rows: int
    cols: int
    mines: int

    def __post_init__(self) -> None:
        if not _is_int(self.rows):
            raise ValueError(f"rows 必须是整数，收到 {self.rows!r}。")
        if not _is_int(self.cols):
            raise ValueError(f"cols 必须是整数，收到 {self.cols!r}。")
        if not MIN_SIZE <= self.rows <= MAX_SIZE:
            raise ValueError(
                f"rows 必须在 {MIN_SIZE}..{MAX_SIZE} 之间，收到 {self.rows}。"
            )
        if not MIN_SIZE <= self.cols <= MAX_SIZE:
            raise ValueError(
                f"cols 必须在 {MIN_SIZE}..{MAX_SIZE} 之间，收到 {self.cols}。"
            )
        if not _is_int(self.mines):
            raise ValueError(f"mines 必须是整数，收到 {self.mines!r}。")
        limit = self.rows * self.cols - 1
        if not 1 <= self.mines <= limit:
            raise ValueError(
                f"mines 必须在 1..{limit}（rows*cols-1）之间，收到 {self.mines}。"
            )


@dataclass
class StepResult:
    """一次动作的结果（契约 §11）。"""

    ok: bool
    code: str | None
    newly: list[dict[str, int]]
    status: str
    done: bool
    reward: int


class Game:
    """一局扫雷。规则逐条对应契约 §2–§4。"""

    def __init__(
        self,
        config: Config,
        *,
        seed: int | None = None,
        mines: Sequence[int] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(config, Config):
            raise ValueError("config 必须是 Config 实例。")
        if seed is None:
            seed = random.randrange(MIN_SEED, MAX_SEED + 1)
        elif not _is_int(seed):
            raise ValueError(f"seed 必须是整数，收到 {seed!r}。")
        elif not MIN_SEED <= seed <= MAX_SEED:
            raise ValueError(
                f"seed 必须在 {MIN_SEED}..{MAX_SEED} 之间，收到 {seed}。"
            )
        if not callable(clock):
            raise ValueError("clock 必须是可调用对象。")
        assert seed is not None  # 仅用于收窄类型；上面已保证。

        self.rows: int = config.rows
        self.cols: int = config.cols
        self.mines: int = config.mines
        self.n: int = self.rows * self.cols
        self.seed: int = seed
        self._clock: Callable[[], float] = clock

        self.status: str = STATUS_IDLE
        self.cells: list[int] = [HIDDEN] * self.n
        self.steps: int = 0
        self.flags: int = 0
        self.revealed: int = 0

        self._mine: list[bool] = [False] * self.n
        self._adj: list[int] = [0] * self.n
        self._neighbors: list[list[int]] = self._build_neighbors()
        self._generated: bool = False
        self._hit: int = -1
        self._started_at: float | None = None
        self._ended_at: float | None = None

        if mines is not None:
            self._install_mines(mines)

    # ------------------------------------------------------------------
    # 构造辅助
    # ------------------------------------------------------------------

    def _build_neighbors(self) -> list[list[int]]:
        """按原型顺序（行优先、dr/dc 由 -1 到 1）预计算 8 邻域。"""

        neighbors: list[list[int]] = [[] for _ in range(self.n)]
        for row in range(self.rows):
            for col in range(self.cols):
                index = row * self.cols + col
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        rr = row + dr
                        cc = col + dc
                        if 0 <= rr < self.rows and 0 <= cc < self.cols:
                            neighbors[index].append(rr * self.cols + cc)
        return neighbors

    def _install_mines(self, layout: Iterable[int]) -> None:
        """注入固定雷布局（测试/基准用），不再随机生成。"""

        values = list(layout)
        for value in values:
            if not _is_int(value):
                raise ValueError(f"mines 布局中的索引必须是整数，收到 {value!r}。")
            if not 0 <= value < self.n:
                raise ValueError(
                    f"mines 布局中的索引 {value} 越界，必须在 0..{self.n - 1} 之间。"
                )
        if len(values) != self.mines:
            raise ValueError(
                f"mines 布局数量不符：需要 {self.mines} 个，收到 {len(values)} 个。"
            )
        if len(set(values)) != len(values):
            raise ValueError("mines 布局中存在重复索引。")

        for index in values:
            self._mine[index] = True
        self._compute_adjacency()
        self._generated = True

    def _compute_adjacency(self) -> None:
        for index in range(self.n):
            count = 0
            for neighbor in self._neighbors[index]:
                if self._mine[neighbor]:
                    count += 1
            self._adj[index] = count

    # ------------------------------------------------------------------
    # 只读查询
    # ------------------------------------------------------------------

    def is_over(self) -> bool:
        """是否已经胜利或失败。"""

        return self.status in (STATUS_WON, STATUS_LOST)

    def elapsed_ms(self) -> int:
        """已用毫秒数；``idle`` 为 0，终局后冻结（契约 §4.6）。"""

        if self._started_at is None:
            return 0
        end = self._ended_at if self._ended_at is not None else self._clock()
        elapsed = (end - self._started_at) * 1000.0 + 0.5
        return max(0, math.floor(elapsed))

    def mine_indices(self) -> list[int]:
        """升序雷索引；尚未布雷时为空（仅供测试/调试）。"""

        return [index for index in range(self.n) if self._mine[index]]

    def state(self) -> dict[str, object]:
        """契约 §6 的状态字典，可直接 ``json.dumps``。"""

        return {
            "rows": self.rows,
            "cols": self.cols,
            "mines": self.mines,
            "seed": self.seed,
            "status": self.status,
            "cells": list(self.cells),
            "steps": self.steps,
            "flags": self.flags,
            "minesLeft": self.mines - self.flags,
            "revealed": self.revealed,
            "elapsedMs": self.elapsed_ms(),
        }

    # ------------------------------------------------------------------
    # 布雷（契约 §3）
    # ------------------------------------------------------------------

    def _generate(self, first: int) -> None:
        """首点之后布雷：3×3 安全区、Fisher–Yates、邻接数。"""

        safe: set[int] = {first}
        if self.mines <= self.n - 9:
            safe.update(self._neighbors[first])

        pool = [index for index in range(self.n) if index not in safe]
        rng = Mulberry32(self.seed)
        for j in range(len(pool) - 1, 0, -1):
            t = int(rng.next_float() * (j + 1))
            pool[j], pool[t] = pool[t], pool[j]

        for index in pool[: self.mines]:
            self._mine[index] = True
        self._compute_adjacency()
        self._generated = True

    # ------------------------------------------------------------------
    # 动作（契约 §4）
    # ------------------------------------------------------------------

    def reveal(self, index: int) -> StepResult:
        """揭开一格；首点会触发布雷并启动计时。"""

        if self.is_over():
            return self._fail(GAME_OVER)
        if not self._valid_index(index):
            return self._fail(OUT_OF_BOUNDS)
        if self.cells[index] == FLAG:
            return self._fail(CELL_FLAGGED)
        if self.cells[index] != HIDDEN:
            return self._fail(CELL_ALREADY_REVEALED)

        if not self._generated:
            self._generate(index)
        if self.status == STATUS_IDLE:
            self._start()

        newly, hit = self._flood([index])
        self.steps += 1
        return self._settle(newly, hit)

    def flag(self, index: int) -> StepResult:
        """切换插旗；不启动计时（契约 §4.2）。"""

        if self.is_over():
            return self._fail(GAME_OVER)
        if not self._valid_index(index):
            return self._fail(OUT_OF_BOUNDS)

        if self.cells[index] == HIDDEN:
            self.cells[index] = FLAG
            self.flags += 1
        elif self.cells[index] == FLAG:
            self.cells[index] = HIDDEN
            self.flags -= 1
        else:
            return self._fail(CELL_ALREADY_REVEALED)

        self.steps += 1
        return StepResult(
            ok=True,
            code=None,
            newly=[{"index": index, "count": 0, "depth": 0}],
            status=self.status,
            done=self.is_over(),
            reward=0,
        )

    def chord(self, index: int) -> StepResult:
        """在已揭开的数字格上，按周围旗数掀开其余隐藏邻格（契约 §4.3）。"""

        if self.is_over():
            return self._fail(GAME_OVER)
        if not self._valid_index(index):
            return self._fail(OUT_OF_BOUNDS)

        value = self.cells[index]
        if value < 0 or value > 8:
            return self._fail(NOT_A_NUMBER)

        flanked = 0
        targets: list[int] = []
        for neighbor in self._neighbors[index]:
            if self.cells[neighbor] == FLAG:
                flanked += 1
            elif self.cells[neighbor] == HIDDEN:
                targets.append(neighbor)

        if not targets:
            return self._fail(NOTHING_TO_CHORD)
        if flanked != value:
            return self._fail(CHORD_MISMATCH)

        # 原型在 idle 时也会 _start；正常流程下 chord 只可能发生在 playing。
        if self.status == STATUS_IDLE:
            self._start()

        newly, hit = self._flood(targets)
        self.steps += 1
        return self._settle(newly, hit)

    # ------------------------------------------------------------------
    # 内部：flood / 终局 / 计时
    # ------------------------------------------------------------------

    def _flood(self, seeds: Iterable[int]) -> tuple[list[dict[str, int]], int]:
        """栈式深度优先级联；旗子会阻断（契约 §4.4）。

        返回 ``(newly, hit)``。``newly`` 按 depth 升序稳定排序。
        """

        newly: list[dict[str, int]] = []
        stack: list[tuple[int, int]] = [(seed, 0) for seed in seeds]
        hit = -1

        while stack:
            index, depth = stack.pop()
            if self.cells[index] != HIDDEN:
                continue
            if self._mine[index]:
                self.cells[index] = MINE
                self._hit = index
                hit = index
                newly.append({"index": index, "count": -1, "depth": depth})
                break
            self.cells[index] = self._adj[index]
            self.revealed += 1
            newly.append(
                {"index": index, "count": self._adj[index], "depth": depth}
            )
            if self._adj[index] == 0:
                for neighbor in self._neighbors[index]:
                    if self.cells[neighbor] == HIDDEN:
                        stack.append((neighbor, depth + 1))

        newly.sort(key=lambda item: item["depth"])
        return newly, hit

    def _settle(self, newly: list[dict[str, int]], hit: int) -> StepResult:
        """判定胜负并组织 ``StepResult``。"""

        if hit >= 0:
            self._lose()
        elif self.revealed == self.n - self.mines:
            self._win()
        return StepResult(
            ok=True,
            code=None,
            newly=newly,
            status=self.status,
            done=self.is_over(),
            reward=1 if self.status == STATUS_WON else (
                -1 if self.status == STATUS_LOST else 0
            ),
        )

    def _lose(self) -> None:
        self.status = STATUS_LOST
        self._ended_at = self._clock()
        for index in range(self.n):
            if self._mine[index] and self.cells[index] == HIDDEN:
                self.cells[index] = MINE
            elif not self._mine[index] and self.cells[index] == FLAG:
                self.cells[index] = WRONG

    def _win(self) -> None:
        self.status = STATUS_WON
        self._ended_at = self._clock()
        for index in range(self.n):
            if self._mine[index]:
                self.cells[index] = FLAG
        self.flags = self.mines

    def _start(self) -> None:
        self.status = STATUS_PLAYING
        self._started_at = self._clock()

    # ------------------------------------------------------------------
    # 内部：校验与失败结果
    # ------------------------------------------------------------------

    def _valid_index(self, index: int) -> bool:
        return _is_int(index) and 0 <= index < self.n

    def _fail(self, code: str) -> StepResult:
        return StepResult(
            ok=False,
            code=code,
            newly=[],
            status=self.status,
            done=self.is_over(),
            reward=0,
        )
