"""M5 solver 测试：规则推理、随机兜底、公开信息依赖。

覆盖：

* 用 ``Game(..., mines=[...])`` 构造已知局面，验证必安全格与必雷格；
* 随机 200 个中间局面：返回值永远是隐藏格、不越界，``None`` 只在没有
  隐藏格时出现；
* 注入固定 ``rng`` 时结果可复现；
* 故意打乱 / 清空 ``_mine`` 后 solver 行为不变（证明没有依赖私有雷表）。
"""

from __future__ import annotations

import random

from minesweeper.engine import FLAG, HIDDEN, Config, Game
from minesweeper.solver import Move, suggest


def _blank_game(rows: int, cols: int, mines: list[int]) -> Game:
    game = Game(Config(rows=rows, cols=cols, mines=len(mines)), mines=mines)
    game.cells[:] = [HIDDEN] * game.n
    return game


def test_rule_reveals_known_safe_cell() -> None:
    """数字 1 周围恰好 1 面旗，其余隐藏邻格必安全。"""

    game = _blank_game(5, 5, [0, 24])
    game.cells[0] = FLAG
    game.cells[6] = 1  # (2,2) 的邻域里只有 index 0 是雷

    move = suggest(game, random.Random(0))

    # 邻域按行优先：0(旗) → 1 是第一个隐藏格。
    assert move == Move("reveal", 1)
    assert game.cells[move.index] == HIDDEN


def test_rule_flags_known_mine() -> None:
    """旗数 + 隐藏邻格数 == 数字，隐藏邻格全是雷。"""

    game = _blank_game(5, 5, [0, 24])
    # 只留下 0 一个隐藏邻格；其余邻格已揭开且数字合法。
    for index, value in {
        1: 1,
        2: 0,
        5: 1,
        6: 1,
        7: 0,
        10: 0,
        11: 0,
        12: 0,
    }.items():
        game.cells[index] = value

    move = suggest(game, random.Random(0))

    assert move == Move("flag", 0)
    assert game.cells[move.index] == HIDDEN


def test_returns_none_only_when_no_hidden_cells() -> None:
    game = _blank_game(5, 5, [0, 24])
    game.cells[:] = [0] * game.n

    assert suggest(game) is None


def test_random_midgames_always_pick_hidden_in_bounds() -> None:
    """随机 200 个合法中间局面，检查动作的基本不变量。"""

    rng = random.Random(2026)
    checked = 0

    while checked < 200:
        rows = rng.randint(5, 8)
        cols = rng.randint(5, 8)
        mines = rng.randint(1, max(1, rows * cols // 8))
        game = Game(
            Config(rows=rows, cols=cols, mines=mines),
            seed=rng.randrange(0, 2**31),
        )

        # 用引擎的公开动作制造一个真实的中间局面。
        for _ in range(rng.randint(1, 12)):
            if game.is_over():
                break
            hidden = [
                index
                for index, value in enumerate(game.cells)
                if value == HIDDEN
            ]
            if not hidden:
                break
            index = rng.choice(hidden)
            if rng.random() < 0.2:
                game.flag(index)
            else:
                game.reveal(index)

        if game.is_over():
            continue

        move = suggest(game, random.Random(rng.random()))
        hidden = [
            index
            for index, value in enumerate(game.cells)
            if value == HIDDEN
        ]

        if move is None:
            assert not hidden, "还有隐藏格时不应返回 None"
        else:
            assert move.action in {"reveal", "flag"}
            assert 0 <= move.index < game.n, "返回了越界索引"
            assert game.cells[move.index] == HIDDEN, "返回了已揭开 / 已插旗的格子"
            assert hidden, "没有隐藏格时应返回 None"
        checked += 1


def test_fixed_rng_is_reproducible() -> None:
    game = _blank_game(9, 9, list(range(10)))

    first = suggest(game, random.Random(1234))
    second = suggest(game, random.Random(1234))

    assert first == second
    assert first is not None
    assert first.action == "reveal"


def test_solver_ignores_private_mine_layout() -> None:
    """把 ``_mine`` 清空 / 打乱后，solver 的选择不应改变。"""

    mines = [0, 24]
    original = _blank_game(5, 5, mines)
    tampered = _blank_game(5, 5, mines)
    for game in (original, tampered):
        game.cells[0] = FLAG
        game.cells[6] = 1

    tampered._mine = [False] * tampered.n
    tampered._adj = [0] * tampered.n

    assert suggest(original, random.Random(7)) == suggest(
        tampered, random.Random(7)
    )

    # 随机兜底同样只看 cells。
    original_blank = _blank_game(5, 5, mines)
    tampered_blank = _blank_game(5, 5, mines)
    tampered_blank._mine = [False] * tampered_blank.n
    tampered_blank._adj = [0] * tampered_blank.n

    assert suggest(original_blank, random.Random(9)) == suggest(
        tampered_blank, random.Random(9)
    )
