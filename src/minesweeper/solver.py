"""规则推理 + 随机兜底的扫雷 agent（M5）。

只读取引擎的**公开**状态：``Game.cells`` / ``rows`` / ``cols`` / ``n``，以及
由行列几何直接算出的 8 邻域。这里不访问 ``Game._mine``、``_adj`` 或任何
私有字段，也不跨局缓存状态。

规则（与任务书一致）：

1. 已揭开的数字格 ``v > 0``，若周围旗数 ``== v`` 且还有隐藏邻格，则
   reveal 其中一个隐藏邻格（它是安全的）；
2. 若某数字格「周围旗数 + 隐藏邻格数 == v」且旗数 ``< v``，则该格周围的
   隐藏格全是雷，flag 其中一个；
3. 两条都推不出来时，用注入的 ``rng`` 随机 reveal 一个隐藏格。

返回的 :class:`Move` 永远指向隐藏格（``-1``）；没有隐藏格时返回 ``None``。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .engine import FLAG, HIDDEN, Game

__all__ = ["Move", "suggest"]


@dataclass(frozen=True)
class Move:
    """一步动作：``action`` 为 ``"reveal"`` 或 ``"flag"``。"""

    action: str
    index: int


def _neighbors(rows: int, cols: int, index: int) -> list[int]:
    """按行优先、``dr``/``dc`` 从 -1 到 1 返回 8 邻域。"""

    row, col = divmod(index, cols)
    result: list[int] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rr = row + dr
            cc = col + dc
            if 0 <= rr < rows and 0 <= cc < cols:
                result.append(rr * cols + cc)
    return result


def _hidden_indices(game: Game) -> list[int]:
    return [index for index, value in enumerate(game.cells) if value == HIDDEN]


def suggest(game: Game, rng: random.Random | None = None) -> Move | None:
    """根据当前公开盘面给下一步建议；没有隐藏格时返回 ``None``。

    ``rng`` 只影响随机兜底，注入固定种子即可复现。
    """

    cells = game.cells
    rows = game.rows
    cols = game.cols

    # 规则 1：旗数与数字吻合，剩余隐藏邻格必安全。
    for index, value in enumerate(cells):
        if value < 1 or value > 8:
            continue
        neighbors = _neighbors(rows, cols, index)
        flags = 0
        hidden: list[int] = []
        for neighbor in neighbors:
            cell = cells[neighbor]
            if cell == FLAG:
                flags += 1
            elif cell == HIDDEN:
                hidden.append(neighbor)
        if hidden and flags == value:
            return Move("reveal", hidden[0])

    # 规则 2：旗数 + 隐藏邻格数恰等于数字，隐藏邻格全是雷。
    for index, value in enumerate(cells):
        if value < 1 or value > 8:
            continue
        neighbors = _neighbors(rows, cols, index)
        flags = 0
        hidden: list[int] = []
        for neighbor in neighbors:
            cell = cells[neighbor]
            if cell == FLAG:
                flags += 1
            elif cell == HIDDEN:
                hidden.append(neighbor)
        if hidden and flags < value and flags + len(hidden) == value:
            return Move("flag", hidden[0])

    # 规则 3：随机兜底。
    hidden = _hidden_indices(game)
    if not hidden:
        return None
    chooser = rng if rng is not None else random.Random()
    return Move("reveal", hidden[chooser.randrange(len(hidden))])
