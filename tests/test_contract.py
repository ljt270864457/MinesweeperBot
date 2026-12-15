"""黄金用例契约测试（M1）。

数据源：``tests/fixtures/prototype/episodes.json``，由原型生成，是 JS 与
Python 规则是否漂移的唯一真值。对应任务书的四类断言：

1. ``prngVectors``：3 个种子 × 12 个输出逐个相等；
2. 生成一致性：真实 seed 布雷后与 ``minesLayout`` 完全一致；
3. 规则回放：注入 ``minesLayout`` 后回放全部动作，终态逐字段一致；
4. traces：逐 step 比较 ``cells/status/steps/flags`` 与 ``ok/code``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from minesweeper.engine import Config, Game
from minesweeper.prng import Mulberry32

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "prototype" / "episodes.json"
DATA: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

EPISODES: list[dict[str, Any]] = DATA["episodes"]
TRACES: list[dict[str, Any]] = DATA["traces"]
PRNG_VECTORS: list[dict[str, Any]] = DATA["prngVectors"]


def _apply(game: Game, action: dict[str, Any]) -> Any:
    """按 fixture 的 action 字段调用对应引擎动作。"""

    name = action["action"]
    if name == "reveal":
        return game.reveal(action["index"])
    if name == "flag":
        return game.flag(action["index"])
    if name == "chord":
        return game.chord(action["index"])
    raise AssertionError(f"未知动作：{name!r}")


def _game_from(entry: dict[str, Any], **kwargs: Any) -> Game:
    config = Config(
        rows=entry["rows"], cols=entry["cols"], mines=entry["mines"]
    )
    return Game(config, **kwargs)


# ---------------------------------------------------------------------------
# 1. PRNG 向量
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vector",
    PRNG_VECTORS,
    ids=[f"seed-{vector['seed']}" for vector in PRNG_VECTORS],
)
def test_prng_vectors_match_exactly(vector: dict[str, Any]) -> None:
    rng = Mulberry32(vector["seed"])
    outputs = [rng.next_float() for _ in range(12)]
    assert outputs == vector["outputs"]


def test_prng_vectors_cover_expected_shapes() -> None:
    assert len(PRNG_VECTORS) == 3
    for vector in PRNG_VECTORS:
        assert len(vector["outputs"]) == 12
        assert all(0.0 <= value < 1.0 for value in vector["outputs"])


def test_prng_uses_low_32_bits_like_js() -> None:
    # JS 的 ``a |= 0`` 只保留低 32 位：-1、0xFFFFFFFF、1 + 2**32 语义一致。
    negatives = Mulberry32(-1)
    unsigned = Mulberry32(0xFFFFFFFF)
    wrapped = Mulberry32(1 + (1 << 32))
    plain = Mulberry32(1)
    assert [negatives.next_float() for _ in range(4)] == [
        unsigned.next_float() for _ in range(4)
    ]
    assert [wrapped.next_float() for _ in range(4)] == [
        plain.next_float() for _ in range(4)
    ]


# ---------------------------------------------------------------------------
# 2. 生成一致性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("episode", EPISODES, ids=[ep["name"] for ep in EPISODES])
def test_generation_matches_mines_layout(episode: dict[str, Any]) -> None:
    game = _game_from(episode, seed=episode["seed"])

    for action in episode["actions"]:
        # 执行到第一次 reveal（之前可能先插旗，插旗不会触发布雷）。
        result = _apply(game, action)
        assert result.ok, f"{episode['name']} 的 {action} 本应成功：{result.code}"
        if action["action"] == "reveal":
            break
    else:  # pragma: no cover - fixtures 中每局都有 reveal
        pytest.fail(f"{episode['name']} 没有任何 reveal 动作")

    assert game.mine_indices() == episode["minesLayout"]


# traces 的布局同样由 seed 生成，补一条覆盖。
@pytest.mark.parametrize("trace", TRACES, ids=[t["name"] for t in TRACES])
def test_trace_generation_matches_mines_layout(trace: dict[str, Any]) -> None:
    game = _game_from(trace, seed=trace["seed"])
    for step in trace["steps"]:
        action = step["action"]
        result = _apply(game, action)
        assert result.ok
        if action["action"] == "reveal":
            break
    assert game.mine_indices() == trace["minesLayout"]


# ---------------------------------------------------------------------------
# 3. 规则回放
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("episode", EPISODES, ids=[ep["name"] for ep in EPISODES])
def test_episode_replay_matches_expected_state(episode: dict[str, Any]) -> None:
    game = _game_from(episode, seed=episode["seed"], mines=episode["minesLayout"])

    for action in episode["actions"]:
        result = _apply(game, action)
        assert result.ok, f"{episode['name']} 的 {action} 本应成功：{result.code}"

    state = game.state()
    expected = episode["expected"]
    assert state["cells"] == expected["cells"]
    assert state["status"] == expected["status"]
    assert state["steps"] == expected["steps"]
    assert state["flags"] == expected["flags"]
    assert state["revealed"] == expected["revealed"]
    # 黄金用例不包含 elapsedMs，但状态其余字段也必须是自洽的。
    assert state["rows"] == episode["rows"]
    assert state["cols"] == episode["cols"]
    assert state["mines"] == episode["mines"]
    assert state["seed"] == episode["seed"]
    assert state["minesLeft"] == episode["mines"] - expected["flags"]


# ---------------------------------------------------------------------------
# 4. 逐步 trace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trace", TRACES, ids=[t["name"] for t in TRACES])
def test_trace_replay_matches_every_step(trace: dict[str, Any]) -> None:
    game = _game_from(trace, seed=trace["seed"], mines=trace["minesLayout"])

    for step in trace["steps"]:
        result = _apply(game, step["action"])
        assert result.ok is step["ok"]
        assert result.code == step["code"]

        state = game.state()
        assert state["cells"] == step["cells"]
        assert state["status"] == step["status"]
        assert state["steps"] == step["steps"]
        assert state["flags"] == step["flags"]


def test_fixture_metadata_sane() -> None:
    assert DATA["schemaVersion"] == 1
    assert DATA["generatedFrom"] == "prototype.html"
    assert DATA["errors"] == []
    assert len(EPISODES) == 26
    assert len(TRACES) == 2
