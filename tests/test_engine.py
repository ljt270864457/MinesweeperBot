"""引擎补充单元测试（fixtures 未覆盖的边界与不变量）。

覆盖任务书要求：非法动作、插旗切换、chord 全部分支、失败/胜利终局、
注入时钟计时、状态 JSON、注入布局校验、随机不变量、确定性。
"""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from minesweeper.engine import (
    CELL_ALREADY_REVEALED,
    CELL_FLAGGED,
    CHORD_MISMATCH,
    FLAG,
    GAME_OVER,
    HIDDEN,
    MAX_SEED,
    MINE,
    NOT_A_NUMBER,
    NOTHING_TO_CHORD,
    OUT_OF_BOUNDS,
    STATUS_IDLE,
    STATUS_LOST,
    STATUS_PLAYING,
    STATUS_WON,
    WRONG,
    Config,
    Game,
    StepResult,
)

# 5×5 四角雷。首点 6（r1c1）的邻雷数为 1，便于构造 chord 场景。
CORNERS = [0, 4, 20, 24]
CORNERS_CFG = Config(rows=5, cols=5, mines=4)

# 来自 fixture `chord-success` 的 9×9 布局：先 reveal 40、flag 4/14，再 chord 13。
CHORD_LAYOUT = [4, 14, 16, 34, 53, 62, 65, 69, 70, 73]
CHORD_CFG = Config(rows=9, cols=9, mines=10)

# 来自 fixture `dense-5x5-16`：16 雷，reveal 12 一步胜利。
DENSE_LAYOUT = [0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24]
DENSE_CFG = Config(rows=5, cols=5, mines=16)

ALLOWED_CELL_VALUES = {HIDDEN, FLAG, MINE, WRONG, 0, 1, 2, 3, 4, 5, 6, 7, 8}


class FakeClock:
    """可手动推进的假单调时钟（秒）。"""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_game(
    config: Config = CORNERS_CFG,
    layout: list[int] = CORNERS,
    **kwargs: Any,
) -> Game:
    return Game(config, seed=7, mines=layout, **kwargs)


def snapshot(game: Game) -> tuple[list[int], int, int, str, int]:
    return (
        list(game.cells),
        game.steps,
        game.flags,
        game.status,
        game.revealed,
    )


def neighbors_of(game: Game, index: int) -> list[int]:
    """测试侧的 8 邻域计算，避免依赖引擎私有字段。"""

    row, col = divmod(index, game.cols)
    result: list[int] = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rr, cc = row + dr, col + dc
            if 0 <= rr < game.rows and 0 <= cc < game.cols:
                result.append(rr * game.cols + cc)
    return result


# ---------------------------------------------------------------------------
# Config / seed / clock / 注入布局校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows,cols,mines",
    [(5, 5, 1), (5, 5, 24), (40, 40, 1599), (5, 40, 199)],
)
def test_config_accepts_boundaries(rows: int, cols: int, mines: int) -> None:
    config = Config(rows=rows, cols=cols, mines=mines)
    assert (config.rows, config.cols, config.mines) == (rows, cols, mines)


@pytest.mark.parametrize(
    "rows,cols,mines",
    [
        (4, 5, 1),
        (41, 5, 1),
        (5, 4, 1),
        (5, 41, 1),
        (5, 5, 0),
        (5, 5, 25),
        (5, 5, 26),
        (5, 5, -1),
        ("5", 5, 1),
        (5, "5", 1),
        (5, 5, 1.0),
        (True, 5, 1),
        (5, False, 1),
        (5, 5, True),
    ],
)
def test_config_rejects_invalid_values_with_chinese_message(
    rows: Any, cols: Any, mines: Any
) -> None:
    with pytest.raises(ValueError) as excinfo:
        Config(rows=rows, cols=cols, mines=mines)
    message = str(excinfo.value)
    assert message
    assert any("\u4e00" <= char <= "\u9fff" for char in message)


def test_seed_validation_and_random_default() -> None:
    config = Config(5, 5, 1)
    for bad in (-1, MAX_SEED + 1, 1.5, True):
        with pytest.raises(ValueError, match="seed"):
            Game(config, seed=bad)

    game = Game(config)
    assert isinstance(game.seed, int)
    assert 0 <= game.seed <= MAX_SEED

    with pytest.raises(ValueError, match="clock"):
        Game(config, clock=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Config"):
        Game(object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "layout",
    [
        [0, 1, 2],  # 数量不符
        [0, 0, 1, 2],  # 重复
        [-1, 1, 2, 3],  # 越界（负）
        [0, 1, 2, 25],  # 越界（等于 n）
        [0, 1, 2, "3"],  # 非整数
    ],
)
def test_injected_mines_validation(layout: list[Any]) -> None:
    with pytest.raises(ValueError):
        Game(CORNERS_CFG, mines=layout)


def test_injected_mines_are_sorted_and_not_regenerated() -> None:
    game = Game(CORNERS_CFG, seed=12345, mines=[24, 0, 20, 4])
    assert game.mine_indices() == CORNERS
    # 首点不会重新随机布雷。
    assert game.reveal(6).ok
    assert game.mine_indices() == CORNERS


# ---------------------------------------------------------------------------
# 初始状态 / 公开属性 / JSON
# ---------------------------------------------------------------------------


def test_initial_state_and_public_attributes() -> None:
    game = make_game()
    assert game.rows == 5
    assert game.cols == 5
    assert game.mines == 4
    assert game.n == 25
    assert game.seed == 7
    assert game.status == STATUS_IDLE
    assert game.cells == [HIDDEN] * 25
    assert game.steps == 0
    assert game.flags == 0
    assert game.revealed == 0
    assert game.is_over() is False
    assert game.elapsed_ms() == 0
    assert game.mine_indices() == CORNERS

    state = game.state()
    assert set(state) == {
        "rows",
        "cols",
        "mines",
        "seed",
        "status",
        "cells",
        "steps",
        "flags",
        "minesLeft",
        "revealed",
        "elapsedMs",
    }
    assert state["cells"] == [HIDDEN] * 25
    assert state["minesLeft"] == 4
    assert state["elapsedMs"] == 0
    assert json.loads(json.dumps(state)) == state


def test_mine_indices_empty_before_generation() -> None:
    game = Game(Config(5, 5, 1), seed=1)
    assert game.mine_indices() == []
    assert game.reveal(12).ok
    assert len(game.mine_indices()) == 1
    assert game.mine_indices() == sorted(game.mine_indices())


def test_first_reveal_has_3x3_safe_zone_when_it_fits() -> None:
    game = Game(Config(9, 9, 10), seed=42)
    assert game.reveal(40).ok
    safe = {40, *neighbors_of(game, 40)}
    assert set(game.mine_indices()).isdisjoint(safe)


def test_dense_board_only_guarantees_first_cell_safe() -> None:
    game = Game(Config(5, 5, 24), seed=99)
    assert game.reveal(12).ok
    mines = set(game.mine_indices())
    assert 12 not in mines
    # 24 雷 / 25 格、放不下 3×3 安全区：首点之外全是雷。
    assert mines == set(range(25)) - {12}


def test_state_cells_length_and_value_domain_for_every_status() -> None:
    idle = make_game()
    playing = make_game()
    playing.reveal(6)
    lost = make_game()
    lost.reveal(24)
    won = Game(DENSE_CFG, seed=99, mines=DENSE_LAYOUT)
    won.reveal(12)

    for game in (idle, playing, lost, won):
        state = game.state()
        assert len(state["cells"]) == game.n
        assert set(state["cells"]) <= ALLOWED_CELL_VALUES
        assert json.dumps(state)  # 不抛异常即可

    assert playing.status == STATUS_PLAYING
    assert lost.status == STATUS_LOST
    assert won.status == STATUS_WON
    assert MINE not in playing.cells
    assert WRONG not in playing.cells


# ---------------------------------------------------------------------------
# 插旗
# ---------------------------------------------------------------------------


def test_flag_toggles_count_and_does_not_start_timer() -> None:
    clock = FakeClock()
    game = make_game(clock=clock)

    result = game.flag(6)
    assert result.ok is True
    assert result.code is None
    assert result.newly == [{"index": 6, "count": 0, "depth": 0}]
    assert result.status == STATUS_IDLE
    assert result.done is False
    assert result.reward == 0
    assert game.cells[6] == FLAG
    assert game.flags == 1
    assert game.steps == 1
    assert game.status == STATUS_IDLE
    assert game.elapsed_ms() == 0
    assert clock.calls == 0

    result = game.flag(6)
    assert result.ok is True
    assert game.cells[6] == HIDDEN
    assert game.flags == 0
    assert game.steps == 2
    assert clock.calls == 0
    assert game.elapsed_ms() == 0


def test_mines_left_can_go_negative_when_over_flagged() -> None:
    game = Game(Config(5, 5, 1), seed=1, mines=[12])
    for index in (0, 1, 2):
        assert game.flag(index).ok
    state = game.state()
    assert state["flags"] == 3
    assert state["minesLeft"] == -2


# ---------------------------------------------------------------------------
# 非法动作：状态与 steps 不变
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("index", [-1, 25, 1.5, True, "6"])
def test_out_of_bounds_for_all_actions(index: Any) -> None:
    game = make_game()
    for action in (game.reveal, game.flag, game.chord):
        before = snapshot(game)
        result = action(index)
        assert result.ok is False
        assert result.code == OUT_OF_BOUNDS
        assert result.reward == 0
        assert snapshot(game) == before


def test_reveal_invalid_targets_are_rejected_without_state_change() -> None:
    game = make_game()
    # 先插旗，再尝试揭开旗子。
    assert game.flag(0).ok
    before = snapshot(game)
    result = game.reveal(0)
    assert result.ok is False
    assert result.code == CELL_FLAGGED
    assert snapshot(game) == before

    # 揭开一个数字格后，再揭一次。
    assert game.reveal(6).ok
    before = snapshot(game)
    result = game.reveal(6)
    assert result.ok is False
    assert result.code == CELL_ALREADY_REVEALED
    assert snapshot(game) == before

    result = game.flag(6)
    assert result.ok is False
    assert result.code == CELL_ALREADY_REVEALED
    assert snapshot(game) == before


def test_actions_after_game_over_return_game_over_without_state_change() -> None:
    clock = FakeClock()
    game = make_game(clock=clock)
    assert game.reveal(24).ok  # 踩雷
    assert game.is_over() is True
    before = snapshot(game)
    elapsed = game.elapsed_ms()
    clock.advance(10)

    for action, index in (
        (game.reveal, 6),
        (game.flag, 6),
        (game.chord, 6),
    ):
        result = action(index)
        assert result.ok is False
        assert result.code == GAME_OVER
        assert result.status == STATUS_LOST
        assert result.done is True
        assert result.reward == 0
        assert snapshot(game) == before
        assert game.elapsed_ms() == elapsed


# ---------------------------------------------------------------------------
# chord
# ---------------------------------------------------------------------------


def test_chord_requires_a_revealed_number() -> None:
    game = make_game()
    assert game.chord(6).code == NOT_A_NUMBER  # 未揭开
    assert game.flag(6).ok
    assert game.chord(6).code == NOT_A_NUMBER  # 旗子
    assert game.reveal(7).ok
    result = game.chord(24)  # 未揭开的雷
    assert result.code == NOT_A_NUMBER


def test_chord_mismatch_does_not_count_a_step() -> None:
    game = make_game()
    assert game.reveal(6).ok
    assert game.cells[6] == 1  # 邻雷数 1，周围 0 面旗
    before = snapshot(game)
    result = game.chord(6)
    assert result.ok is False
    assert result.code == CHORD_MISMATCH
    assert result.reward == 0
    assert snapshot(game) == before


def test_chord_without_hidden_neighbors_returns_nothing_to_chord() -> None:
    game = make_game()
    assert game.reveal(6).ok
    for index in [0, 1, 2, 5, 7, 10, 11, 12]:
        assert game.flag(index).ok
    assert game.steps == 9
    result = game.chord(6)
    assert result.ok is False
    assert result.code == NOTHING_TO_CHORD
    assert game.steps == 9
    assert result.reward == 0


def test_chord_success_counts_one_step_and_keeps_playing() -> None:
    game = Game(CHORD_CFG, seed=1234, mines=CHORD_LAYOUT)
    assert game.reveal(40).ok
    assert game.flag(4).ok
    assert game.flag(14).ok
    assert game.steps == 3
    assert game.cells[13] == 2

    result = game.chord(13)
    assert result.ok is True
    assert result.code is None
    assert result.status == STATUS_PLAYING
    assert result.done is False
    assert result.reward == 0
    assert game.steps == 4
    assert result.newly
    depths = [item["depth"] for item in result.newly]
    assert depths == sorted(depths)
    for item in result.newly:
        assert set(item) == {"index", "count", "depth"}
        assert isinstance(item["index"], int)
        assert isinstance(item["count"], int)
        assert isinstance(item["depth"], int)


def test_chord_can_hit_a_mine_through_a_wrong_flag() -> None:
    game = make_game()
    assert game.reveal(6).ok
    assert game.flag(1).ok  # 1 不是雷，但凑出和数字 1 相同的旗数
    result = game.chord(6)
    assert result.ok is True
    assert result.status == STATUS_LOST
    assert result.reward == -1
    assert result.done is True
    assert game.steps == 3
    assert game.flags == 1
    assert game.cells[0] == MINE  # 踩中的雷
    assert game.cells[1] == WRONG  # 错旗
    assert game.cells[4] == MINE
    assert game.cells[20] == MINE
    assert game.cells[24] == MINE


def test_chord_on_zero_value_is_allowed() -> None:
    # 先给中心格的一个邻格插旗，阻止首次 flood 揭开它；再取消旗子后 chord 数字 0。
    game = Game(Config(5, 5, 2), seed=1, mines=[0, 24])
    assert game.flag(7).ok
    assert game.reveal(12).ok
    assert game.cells[12] == 0
    assert game.status == STATUS_PLAYING
    assert game.cells[7] == FLAG  # 旗子阻断了级联，没有被 flood 揭开
    assert game.flag(7).ok  # 取消旗子，7 重新变为隐藏
    assert game.cells[7] == HIDDEN

    result = game.chord(12)
    assert result.ok is True
    assert result.status == STATUS_WON
    assert result.reward == 1
    assert game.cells[7] == 0
    assert game.revealed == game.n - game.mines


# ---------------------------------------------------------------------------
# 失败 / 胜利终局
# ---------------------------------------------------------------------------


def test_loss_marks_all_mines_and_distinguishes_flags() -> None:
    game = make_game()
    assert game.flag(0).ok  # 正确旗
    assert game.flag(1).ok  # 错旗
    result = game.reveal(24)  # 踩雷
    assert result.status == STATUS_LOST
    assert result.reward == -1
    assert result.done is True
    assert game.is_over() is True
    assert game.steps == 3
    assert game.flags == 2

    assert game.cells[0] == FLAG  # 正确的旗保留
    assert game.cells[1] == WRONG  # 错旗变 -4
    assert game.cells[4] == MINE
    assert game.cells[20] == MINE
    assert game.cells[24] == MINE
    # 没被揭开的非雷格仍是 -1。
    assert game.cells[2] == HIDDEN
    # lost 后 flags == 正确旗 + 错旗（契约 §4.7 与黄金用例的行为）。
    assert game.flags == game.cells.count(FLAG) + game.cells.count(WRONG)


def test_win_auto_flags_all_mines() -> None:
    game = Game(DENSE_CFG, seed=99, mines=DENSE_LAYOUT)
    result = game.reveal(12)
    assert result.ok is True
    assert result.status == STATUS_WON
    assert result.reward == 1
    assert result.done is True
    assert game.is_over() is True
    assert game.revealed == 25 - 16
    assert game.flags == 16
    assert game.flags == game.cells.count(FLAG)
    assert all(game.cells[index] == FLAG for index in DENSE_LAYOUT)
    assert HIDDEN not in game.cells
    assert game.state()["minesLeft"] == 0
    assert game.state()["revealed"] == 9


# ---------------------------------------------------------------------------
# 计时
# ---------------------------------------------------------------------------


def test_timing_starts_on_first_reveal_and_freezes_at_end() -> None:
    clock = FakeClock(1000.0)
    game = make_game(clock=clock)

    assert game.elapsed_ms() == 0
    assert clock.calls == 0
    assert game.flag(0).ok
    assert game.elapsed_ms() == 0
    assert clock.calls == 0

    assert game.reveal(6).ok
    assert game.status == STATUS_PLAYING
    assert clock.calls == 1
    assert game.elapsed_ms() == 0

    clock.advance(1.2346)
    assert game.elapsed_ms() == 1235  # floor(1234.6 + 0.5)
    assert game.state()["elapsedMs"] == 1235

    clock.advance(2.0)
    assert game.reveal(24).ok  # 踩雷
    assert game.status == STATUS_LOST
    frozen_calls = clock.calls
    frozen = game.elapsed_ms()
    clock.advance(10.0)
    assert game.elapsed_ms() == frozen
    assert clock.calls == frozen_calls  # 终局后不再读时钟


def test_elapsed_never_negative() -> None:
    clock = FakeClock(1000.0)
    game = make_game(clock=clock)
    assert game.reveal(6).ok
    clock.now = 999.0
    assert game.elapsed_ms() == 0


def test_chord_does_not_restart_timer() -> None:
    clock = FakeClock(1000.0)
    game = Game(CHORD_CFG, seed=1234, mines=CHORD_LAYOUT, clock=clock)
    assert game.reveal(40).ok
    clock.advance(2.0)
    assert game.flag(4).ok
    assert game.flag(14).ok
    clock.advance(1.0)  # 1003，chord 发生在这里
    assert game.chord(13).ok
    clock.advance(1.0)  # 1004
    assert game.elapsed_ms() == 4000  # 从首次 reveal 的 1000 起算


# ---------------------------------------------------------------------------
# 确定性
# ---------------------------------------------------------------------------


def _play_fixed_sequence(clock: FakeClock) -> tuple[list[tuple[Any, ...]], dict[str, Any]]:
    game = Game(Config(9, 9, 10), seed=2026, clock=clock)
    results: list[tuple[Any, ...]] = []
    sequence = [
        ("reveal", 40),
        ("flag", 12),
        ("reveal", 0),
        ("reveal", 1),
        ("flag", 12),
        ("chord", 40),
        ("reveal", 80),
        ("flag", 12),
        ("reveal", 12),
    ]
    for name, index in sequence:
        result = getattr(game, name)(index)
        results.append(
            (
                result.ok,
                result.code,
                result.newly,
                result.status,
                result.done,
                result.reward,
            )
        )
    return results, game.state()


def test_same_seed_and_actions_are_deterministic() -> None:
    results_a, state_a = _play_fixed_sequence(FakeClock(500.0))
    results_b, state_b = _play_fixed_sequence(FakeClock(500.0))
    assert results_a == results_b
    assert state_a == state_b

    game_a = Game(Config(9, 9, 10), seed=2026, mines=CHORD_LAYOUT)
    game_b = Game(Config(9, 9, 10), seed=2026, mines=CHORD_LAYOUT)
    assert game_a.reveal(40).newly == game_b.reveal(40).newly
    assert game_a.mine_indices() == game_b.mine_indices()


# ---------------------------------------------------------------------------
# 随机不变量
# ---------------------------------------------------------------------------


def _legal_actions(game: Game) -> list[tuple[str, int]]:
    actions: list[tuple[str, int]] = []
    for index, value in enumerate(game.cells):
        if value == HIDDEN:
            actions.append(("reveal", index))
            actions.append(("flag", index))
        elif value == FLAG:
            actions.append(("flag", index))
        elif 0 <= value <= 8:
            neighbors = neighbors_of(game, index)
            flanked = sum(
                1 for neighbor in neighbors if game.cells[neighbor] == FLAG
            )
            has_target = any(
                game.cells[neighbor] == HIDDEN for neighbor in neighbors
            )
            if has_target and flanked == value:
                actions.append(("chord", index))
    return actions


def _assert_invariants(game: Game) -> None:
    assert len(game.cells) == game.n
    assert game.revealed == sum(1 for value in game.cells if 0 <= value <= 8)
    if game.status != STATUS_LOST:
        assert game.flags == game.cells.count(FLAG)
    else:
        # 失败时错旗变 -4，但 flags 计数保持（契约 §4.7 / 黄金用例）。
        assert game.flags == game.cells.count(FLAG) + game.cells.count(WRONG)
    if game.status == STATUS_PLAYING:
        assert MINE not in game.cells
        assert WRONG not in game.cells
    if game.status == STATUS_IDLE:
        # idle 时未布雷，允许已插旗，但不允许数字 / 雷 / 错旗。
        assert all(value in (HIDDEN, FLAG) for value in game.cells)


def test_random_games_keep_engine_invariants() -> None:
    rng = random.Random(2026)
    statuses: set[str] = set()

    for _ in range(300):
        rows = rng.randint(5, 9)
        cols = rng.randint(5, 9)
        n = rows * cols
        mines = rng.randint(1, n - 1)
        game = Game(Config(rows, cols, mines), seed=rng.randrange(MAX_SEED + 1))
        _assert_invariants(game)

        for _ in range(rng.randint(1, 80)):
            if game.is_over():
                break
            actions = _legal_actions(game)
            if not actions:
                break
            name, index = rng.choice(actions)
            result: StepResult = getattr(game, name)(index)
            assert result.ok is True
            assert result.status == game.status
            assert result.done is game.is_over()
            _assert_invariants(game)

        _assert_invariants(game)
        statuses.add(game.status)

    # 随机策略至少覆盖 playing 与 lost（won 由专门用例覆盖）。
    assert STATUS_PLAYING in statuses
    assert STATUS_LOST in statuses
