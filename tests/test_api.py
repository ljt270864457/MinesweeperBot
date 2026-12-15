"""M3 服务层测试（契约 §5、§7–§10）。

覆盖范围：完整 HTTP 链路、字段完整性、错误码映射、``ifRevision``、
会话 TTL / 上限、playing 状态不泄雷、WebSocket 初始推送与广播、
revision 单调性。全部通过 ``TestClient`` + 注入假时钟完成，不占端口。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from minesweeper import server as server_module
from minesweeper.engine import (
    FLAG,
    HIDDEN,
    MINE,
    WRONG,
    Config,
    Game,
)
from minesweeper.server import create_app
from minesweeper.sessions import SessionManager

# 契约 §7 中 `game` 对象的全部字段（也是唯一允许出现的字段）。
GAME_FIELDS = {
    "id",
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
    "revision",
    "serverTimeMs",
    "autoplay",
}

PLAYING_CELL_VALUES = {HIDDEN, FLAG, 0, 1, 2, 3, 4, 5, 6, 7, 8}
ALLOWED_MINE_KEYS = {"mines", "minesLeft"}

_OMIT = object()
"""用于区分「不传 seed」与「seed=None」。"""


class FakeClock:
    """可手动推进的假单调时钟（秒），与 tests/test_engine.py 风格一致。"""

    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def manager(clock: FakeClock) -> SessionManager:
    return SessionManager(clock=clock)


@pytest.fixture()
def client(manager: SessionManager):
    with TestClient(create_app(manager)) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def create_game(
    client: TestClient,
    *,
    rows: int = 9,
    cols: int = 9,
    mines: int = 10,
    seed: Any = 42,
) -> dict[str, Any]:
    """创建一局；默认固定 seed=42，让行为类断言可复现。

    传 ``seed=_OMIT`` 可测试「省略 seed」的路径。
    """

    payload: dict[str, Any] = {"rows": rows, "cols": cols, "mines": mines}
    if seed is not _OMIT:
        payload["seed"] = seed
    response = client.post("/api/games", json=payload)
    assert response.status_code == 201, response.text
    return response.json()["game"]


def assert_game_shape(game: dict[str, Any]) -> None:
    """字段齐全、类型正确、格子数量自洽（契约 §1 / §7）。"""

    assert set(game) == GAME_FIELDS
    for key in (
        "rows",
        "cols",
        "mines",
        "steps",
        "flags",
        "minesLeft",
        "revealed",
        "elapsedMs",
        "revision",
        "serverTimeMs",
    ):
        assert type(game[key]) is int, (key, game[key])
    assert isinstance(game["id"], str) and game["id"].startswith("g_")
    assert game["status"] in {"idle", "playing", "won", "lost"}
    # 这些测试都不启动 autoplay；契约 §7 要求字段存在且为 null。
    assert game["autoplay"] is None
    # seed 只在终局暴露；终局前必须是 null，防止复现雷布局。
    if game["status"] in {"won", "lost"}:
        assert type(game["seed"]) is int, game["seed"]
        assert 0 <= game["seed"] <= 2**31 - 1
    else:
        assert game["seed"] is None, game["seed"]
    assert isinstance(game["cells"], list)
    assert len(game["cells"]) == game["rows"] * game["cols"]
    assert all(type(value) is int for value in game["cells"])
    assert game["minesLeft"] == game["mines"] - game["flags"]
    assert game["elapsedMs"] >= 0
    # serverTimeMs 是序列化那一刻的 Unix 毫秒时间。
    assert abs(game["serverTimeMs"] - int(time.time() * 1000)) < 10_000


def assert_error(
    response: Any, status_code: int, code: str
) -> dict[str, Any]:
    assert response.status_code == status_code, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str)
    assert body["error"]["message"]
    return body


def first_hidden(game: dict[str, Any]) -> int:
    for index, value in enumerate(game["cells"]):
        if value == HIDDEN:
            return index
    raise AssertionError("棋盘上已没有未揭开的格子")


def snapshot(game: dict[str, Any]) -> dict[str, Any]:
    """用于比较「状态不变」的字段（排除随时间变化的 elapsed/serverTime）。"""

    return {
        "cells": list(game["cells"]),
        "status": game["status"],
        "steps": game["steps"],
        "flags": game["flags"],
        "minesLeft": game["minesLeft"],
        "revealed": game["revealed"],
        "revision": game["revision"],
    }


def collect_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(key)
            keys |= collect_keys(item)
    elif isinstance(value, list):
        for item in value:
            keys |= collect_keys(item)
    return keys


# ---------------------------------------------------------------------------
# 1. 完整链路
# ---------------------------------------------------------------------------


def test_create_get_action_delete_flow(client: TestClient) -> None:
    game = create_game(client)
    assert_game_shape(game)
    assert game["status"] == "idle"
    assert game["revision"] == 0
    assert game["steps"] == 0
    assert game["revealed"] == 0
    assert game["flags"] == 0
    assert game["elapsedMs"] == 0
    assert game["cells"] == [HIDDEN] * 81

    game_id = game["id"]

    fetched = client.get(f"/api/games/{game_id}")
    assert fetched.status_code == 200
    assert_game_shape(fetched.json()["game"])
    assert fetched.json()["game"]["id"] == game_id
    assert fetched.json()["game"]["revision"] == 0

    response = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "row": 4, "col": 4},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"game", "newly", "ok"}
    assert body["ok"] is True
    assert isinstance(body["newly"], list) and body["newly"]
    for item in body["newly"]:
        assert set(item) == {"index", "count", "depth"}
        assert all(type(value) is int for value in item.values())

    played = body["game"]
    assert_game_shape(played)
    assert played["revision"] == 1
    assert played["steps"] == 1
    assert played["status"] in {"playing", "won"}

    # 读取不增加 revision。
    again = client.get(f"/api/games/{game_id}")
    assert again.status_code == 200
    assert again.json()["game"]["revision"] == 1

    deleted = client.delete(f"/api/games/{game_id}")
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert_error(client.get(f"/api/games/{game_id}"), 404, "unknown_game")


def test_seed_optional_is_random_but_valid(client: TestClient) -> None:
    response = client.post(
        "/api/games", json={"rows": 5, "cols": 5, "mines": 1}
    )
    assert response.status_code == 201, response.text
    game = response.json()["game"]
    assert_game_shape(game)
    # 终局前 seed 隐藏；随机 seed 的第一层校验见下方终局用例。
    assert game["seed"] is None

    # 显式 seed=0 也必须被接受（边界值），但同样先隐藏。
    zero = create_game(client, rows=5, cols=5, mines=1, seed=0)
    assert zero["seed"] is None


def test_seed_hidden_before_game_over(client: TestClient) -> None:
    # 指定 seed：create / playing 阶段都不暴露。
    specified = create_game(client, seed=123)
    assert specified["seed"] is None

    played = client.post(
        f"/api/games/{specified['id']}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert played.status_code == 200, played.text
    playing = played.json()["game"]
    assert playing["status"] == "playing"
    assert playing["seed"] is None

    # 随机 seed：create / playing 阶段同样不暴露。
    response = client.post(
        "/api/games", json={"rows": 5, "cols": 5, "mines": 1}
    )
    assert response.status_code == 201, response.text
    random_game = response.json()["game"]
    assert_game_shape(random_game)
    assert random_game["seed"] is None

    random_played = client.post(
        f"/api/games/{random_game['id']}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert random_played.status_code == 200, random_played.text
    random_played_game = random_played.json()["game"]
    # 随机布局下首点级联可能直接清盘，因此按实际状态判断：
    # 终局才允许暴露 seed；idle / playing 一律 null。
    if random_played_game["status"] in {"won", "lost"}:
        assert type(random_played_game["seed"]) is int
    else:
        assert random_played_game["status"] in {"idle", "playing"}
        assert random_played_game["seed"] is None
    assert_game_shape(random_played_game)


def test_seed_revealed_after_game_over(client: TestClient) -> None:
    # 指定 seed：终局后返回创建时的 seed。
    game = create_game(client, seed=42)
    probe = Game(Config(rows=9, cols=9, mines=10), seed=42)
    probe.reveal(0)
    mine = probe.mine_indices()[0]

    first = client.post(
        f"/api/games/{game['id']}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert first.status_code == 200, first.text
    lost = client.post(
        f"/api/games/{game['id']}/actions",
        json={"action": "reveal", "index": mine},
    )
    assert lost.status_code == 200, lost.text
    lost_game = lost.json()["game"]
    assert lost_game["status"] == "lost"
    assert lost_game["seed"] == 42
    assert_game_shape(lost_game)

    # 随机 seed：打到终局后 seed 是服务端实际使用的非负整数。
    response = client.post(
        "/api/games", json={"rows": 5, "cols": 5, "mines": 1}
    )
    assert response.status_code == 201, response.text
    current = response.json()["game"]
    game_id = current["id"]
    for _ in range(current["rows"] * current["cols"] + 1):
        if current["status"] in {"won", "lost"}:
            break
        hidden = first_hidden(current)
        action = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "reveal", "index": hidden},
        )
        assert action.status_code == 200, action.text
        current = action.json()["game"]

    assert current["status"] in {"won", "lost"}
    assert type(current["seed"]) is int
    assert 0 <= current["seed"] <= 2**31 - 1
    assert_game_shape(current)


def test_index_takes_precedence_over_row_col(client: TestClient) -> None:
    game = create_game(client)
    response = client.post(
        f"/api/games/{game['id']}/actions",
        json={
            "action": "reveal",
            "index": 40,
            "row": 999,
            "col": 999,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["game"]["cells"][40] != HIDDEN


# ---------------------------------------------------------------------------
# 2. 配置 / 请求体错误
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"rows": 4, "cols": 9, "mines": 10},  # rows 太小
        {"rows": 9, "cols": 4, "mines": 10},  # cols 太小
        {"rows": 41, "cols": 9, "mines": 10},  # rows 太大
        {"rows": 9, "cols": 9, "mines": 0},  # mines 太小
        {"rows": 9, "cols": 9, "mines": 81},  # mines 超过 rows*cols-1
    ],
)
def test_invalid_config_maps_to_422(
    client: TestClient,
    manager: SessionManager,
    payload: dict[str, Any],
) -> None:
    response = client.post("/api/games", json=payload)
    body = assert_error(response, 422, "invalid_config")
    assert any(
        word in body["error"]["message"] for word in ("rows", "cols", "mines")
    )
    # 非法配置不应留下会话。
    assert len(manager) == 0


def test_seed_out_of_range_maps_to_422(
    client: TestClient, manager: SessionManager
) -> None:
    response = client.post(
        "/api/games",
        json={"rows": 9, "cols": 9, "mines": 10, "seed": 2**31},
    )
    assert_error(response, 422, "invalid_config")
    assert len(manager) == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"cols": 9, "mines": 10},  # 缺 rows
        {"rows": 9, "mines": 10},  # 缺 cols
        {"rows": 9, "cols": 9},  # 缺 mines
        {},  # 全缺
        {"rows": "9", "cols": 9, "mines": 10},  # 类型错误
        {"rows": True, "cols": 9, "mines": 10},  # bool 不是合法整数
        {"rows": 9, "cols": 9, "mines": 10, "seed": "42"},  # seed 类型错误
    ],
)
def test_bad_create_request_maps_to_400(
    client: TestClient,
    manager: SessionManager,
    payload: dict[str, Any],
) -> None:
    response = client.post("/api/games", json=payload)
    assert_error(response, 400, "bad_request")
    assert len(manager) == 0


# ---------------------------------------------------------------------------
# 3. 未知会话
# ---------------------------------------------------------------------------


def test_unknown_game_returns_404(client: TestClient) -> None:
    assert_error(client.get("/api/games/g_does_not_exist"), 404, "unknown_game")
    assert_error(
        client.post(
            "/api/games/g_does_not_exist/actions",
            json={"action": "reveal", "index": 0},
        ),
        404,
        "unknown_game",
    )
    assert_error(
        client.delete("/api/games/g_does_not_exist"), 404, "unknown_game"
    )


# ---------------------------------------------------------------------------
# 4. 终局
# ---------------------------------------------------------------------------


def test_game_over_rejects_actions_and_freezes_state(
    client: TestClient,
) -> None:
    game = create_game(client, seed=42)
    game_id = game["id"]

    # 用同 seed 的本地引擎推算一个雷，首点 0 保证安全。
    probe = Game(Config(rows=9, cols=9, mines=10), seed=42)
    probe.reveal(0)
    mine = probe.mine_indices()[0]

    first = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert first.status_code == 200, first.text

    lost = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": mine},
    )
    assert lost.status_code == 200, lost.text
    lost_game = lost.json()["game"]
    assert lost_game["status"] == "lost"
    assert lost_game["seed"] == 42
    assert lost_game["revision"] == 2
    assert MINE in lost_game["cells"]
    before = snapshot(lost_game)

    hidden = first_hidden(lost_game)
    rejected = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "flag", "index": hidden},
    )
    body = assert_error(rejected, 409, "game_over")
    assert "结束" in body["error"]["message"]

    after = client.get(f"/api/games/{game_id}").json()["game"]
    assert snapshot(after) == before
    assert after["revision"] == 2


# ---------------------------------------------------------------------------
# 5. 动作错误码
# ---------------------------------------------------------------------------


def test_reveal_already_revealed(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]
    first = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert first.status_code == 200
    before = snapshot(first.json()["game"])

    rejected = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert_error(rejected, 409, "cell_already_revealed")
    after = client.get(f"/api/games/{game_id}").json()["game"]
    assert snapshot(after) == before


def test_reveal_flagged_cell(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]
    first = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert first.status_code == 200
    hidden = first_hidden(first.json()["game"])

    flagged = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "flag", "index": hidden},
    )
    assert flagged.status_code == 200, flagged.text
    assert flagged.json()["game"]["cells"][hidden] == FLAG
    before = snapshot(flagged.json()["game"])

    rejected = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": hidden},
    )
    assert_error(rejected, 409, "cell_flagged")
    after = client.get(f"/api/games/{game_id}").json()["game"]
    assert snapshot(after) == before


def test_out_of_bounds_actions(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]
    payloads = [
        {"action": "reveal", "index": 81},
        {"action": "reveal", "index": -1},
        {"action": "flag", "index": -1},
        {"action": "reveal", "row": 9, "col": 0},
        {"action": "reveal", "row": 0, "col": 9},
        # 若直接算 row*cols+col，row=1/col=-1 会错误地落到 index=8。
        {"action": "reveal", "row": 1, "col": -1},
    ]
    for payload in payloads:
        response = client.post(
            f"/api/games/{game_id}/actions", json=payload
        )
        assert_error(response, 400, "out_of_bounds")


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "reveal"},  # 缺 index / row+col
        {"action": "reveal", "row": 1},  # 只有 row
        {"action": "reveal", "col": 1},  # 只有 col
        {"action": "flag", "row": 1},  # flag 也一样
        {"index": 0},  # 缺 action
        {"action": "explode", "index": 0},  # 非法 action
        {"action": "reveal", "index": "0"},  # index 类型错误
        {"action": "reveal", "index": 0, "ifRevision": "1"},  # ifRevision 类型错误
    ],
)
def test_bad_action_request_maps_to_400(
    client: TestClient, payload: dict[str, Any]
) -> None:
    game = create_game(client)
    response = client.post(
        f"/api/games/{game['id']}/actions", json=payload
    )
    assert_error(response, 400, "bad_request")
    # 坏请求不改变状态。
    after = client.get(f"/api/games/{game['id']}").json()["game"]
    assert after["revision"] == 0
    assert after["steps"] == 0


def test_other_engine_errors_map_to_409(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]
    first = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert first.status_code == 200
    hidden = first_hidden(first.json()["game"])

    # chord 一个隐藏格 → not_a_number（其余引擎错误一律 409）。
    assert_error(
        client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "chord", "index": hidden},
        ),
        409,
        "not_a_number",
    )


# ---------------------------------------------------------------------------
# 6. ifRevision
# ---------------------------------------------------------------------------


def test_stale_if_revision_does_not_mutate(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]

    first = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0, "ifRevision": 0},
    )
    assert first.status_code == 200, first.text
    assert first.json()["game"]["revision"] == 1
    before = snapshot(first.json()["game"])
    hidden = first_hidden(first.json()["game"])

    stale = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "flag", "index": hidden, "ifRevision": 0},
    )
    assert_error(stale, 409, "stale_revision")
    after = client.get(f"/api/games/{game_id}").json()["game"]
    assert snapshot(after) == before
    assert after["revision"] == 1
    assert after["cells"][hidden] == HIDDEN

    # 当前 revision 的动作成功。
    current = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "flag", "index": hidden, "ifRevision": 1},
    )
    assert current.status_code == 200, current.text
    assert current.json()["game"]["revision"] == 2
    assert current.json()["game"]["cells"][hidden] == FLAG

    # 未来 revision 也是 stale，且不改状态。
    before_future = snapshot(current.json()["game"])
    future = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "flag", "index": hidden, "ifRevision": 99},
    )
    assert_error(future, 409, "stale_revision")
    after_future = client.get(f"/api/games/{game_id}").json()["game"]
    assert snapshot(after_future) == before_future


# ---------------------------------------------------------------------------
# 7. 不泄露雷布局
# ---------------------------------------------------------------------------


def test_playing_response_never_exposes_mines(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]
    response = client.post(
        f"/api/games/{game_id}/actions",
        json={"action": "reveal", "index": 0},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    played = body["game"]

    assert played["status"] in {"playing", "won"}
    assert set(played["cells"]) <= PLAYING_CELL_VALUES
    assert MINE not in played["cells"]
    assert WRONG not in played["cells"]

    # 动作响应、GET 响应都只允许契约字段；除了雷数，没有任何 mine 布局键。
    for payload in (body, client.get(f"/api/games/{game_id}").json()):
        keys = collect_keys(payload)
        suspicious = {
            key
            for key in keys
            if "mine" in key.lower() and key not in ALLOWED_MINE_KEYS
        }
        assert suspicious == set()
        assert "minesLayout" not in json.dumps(payload)

    assert set(played["cells"]) <= PLAYING_CELL_VALUES
    assert_game_shape(played)


# ---------------------------------------------------------------------------
# 8. WebSocket
# ---------------------------------------------------------------------------


def test_websocket_initial_push_and_broadcast(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]

    with client.websocket_connect(f"/ws/games/{game_id}") as websocket:
        initial = websocket.receive_json()
        assert initial["type"] == "game"
        assert initial["game"]["id"] == game_id
        assert initial["game"]["revision"] == 0
        assert initial["game"]["seed"] is None
        assert_game_shape(initial["game"])

        response = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "reveal", "index": 0},
        )
        assert response.status_code == 200, response.text

        update = websocket.receive_json()
        assert update["type"] == "game"
        assert update["game"]["revision"] == 1
        assert update["game"]["revision"] == response.json()["game"]["revision"]
        assert update["game"]["cells"] == response.json()["game"]["cells"]
        assert update["game"]["seed"] is None


def test_websocket_broadcasts_to_all_clients(client: TestClient) -> None:
    game = create_game(client)
    game_id = game["id"]

    with client.websocket_connect(
        f"/ws/games/{game_id}"
    ) as first, client.websocket_connect(f"/ws/games/{game_id}") as second:
        assert first.receive_json()["game"]["revision"] == 0
        assert second.receive_json()["game"]["revision"] == 0

        response = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "reveal", "index": 0},
        )
        assert response.status_code == 200, response.text
        expected = response.json()["game"]

        update_first = first.receive_json()
        update_second = second.receive_json()
        assert update_first["game"]["revision"] == 1
        assert update_second["game"]["revision"] == 1
        assert update_first["game"]["cells"] == expected["cells"]
        assert update_second["game"]["cells"] == expected["cells"]


def test_websocket_seed_null_until_terminal(client: TestClient) -> None:
    game = create_game(client, seed=42)
    game_id = game["id"]
    probe = Game(Config(rows=9, cols=9, mines=10), seed=42)
    probe.reveal(0)
    mine = probe.mine_indices()[0]

    with client.websocket_connect(f"/ws/games/{game_id}") as websocket:
        initial = websocket.receive_json()
        assert initial["game"]["seed"] is None

        playing = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "reveal", "index": 0},
        )
        assert playing.status_code == 200, playing.text
        playing_update = websocket.receive_json()
        assert playing_update["game"]["status"] == "playing"
        assert playing_update["game"]["seed"] is None

        lost = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "reveal", "index": mine},
        )
        assert lost.status_code == 200, lost.text
        final_update = websocket.receive_json()
        assert final_update["game"]["status"] == "lost"
        assert final_update["game"]["seed"] == 42
        assert_game_shape(final_update["game"])


def test_websocket_unknown_game_closes_1008(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as excinfo:
        with client.websocket_connect("/ws/games/g_missing") as websocket:
            websocket.receive_json()
    assert excinfo.value.code == 1008


# ---------------------------------------------------------------------------
# 9. 静态资源
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    server_module._WEB_DIR.is_dir(),
    reason="web/ 已存在，根路径由 StaticFiles 接管",
)
def test_root_returns_json_hint_without_web(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert "web/" in body["message"]


def test_web_directory_mounts_after_api_routes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 模拟 M4 只新增 web/ 文件：server.py 无需改动就能挂载静态站点。
    (tmp_path / "index.html").write_text(
        "<!doctype html><title>M4 static</title>", encoding="utf-8"
    )
    monkeypatch.setattr(server_module, "_WEB_DIR", tmp_path)

    with TestClient(create_app()) as test_client:
        # API 与文档路由仍优先于挂到 "/" 的静态资源。
        assert test_client.get("/api/health").status_code == 200
        assert test_client.get("/docs").status_code == 200
        assert test_client.get("/openapi.json").status_code == 200
        root = test_client.get("/")
        assert root.status_code == 200
        assert "M4 static" in root.text


# ---------------------------------------------------------------------------
# 10. 会话 TTL / 上限 / revision
# ---------------------------------------------------------------------------


def test_ttl_purge_expires_session(clock: FakeClock) -> None:
    manager = SessionManager(clock=clock, ttl_seconds=60.0)
    with TestClient(create_app(manager)) as test_client:
        game = create_game(test_client)
        game_id = game["id"]
        clock.advance(61.0)

        assert manager.purge_expired() == 1
        assert len(manager) == 0
        assert_error(
            test_client.get(f"/api/games/{game_id}"), 404, "unknown_game"
        )


def test_expired_session_delete_returns_404(clock: FakeClock) -> None:
    manager = SessionManager(clock=clock, ttl_seconds=60.0)
    with TestClient(create_app(manager)) as test_client:
        game = create_game(test_client)
        clock.advance(61.0)
        assert_error(
            test_client.delete(f"/api/games/{game['id']}"),
            404,
            "unknown_game",
        )
        assert len(manager) == 0


def test_session_limit_evicts_least_recently_used(clock: FakeClock) -> None:
    manager = SessionManager(clock=clock, max_sessions=3)
    with TestClient(create_app(manager)) as test_client:
        ids: list[str] = []
        for _ in range(3):
            clock.advance(1.0)
            ids.append(create_game(test_client)["id"])
        assert len(manager) == 3

        clock.advance(1.0)
        assert test_client.get(f"/api/games/{ids[0]}").status_code == 200

        clock.advance(1.0)
        fourth = create_game(test_client)["id"]
        assert len(manager) == 3

        # ids[0] 刚被 GET 过，ids[1] 成为最久未用并被淘汰。
        assert test_client.get(f"/api/games/{ids[0]}").status_code == 200
        assert_error(
            test_client.get(f"/api/games/{ids[1]}"), 404, "unknown_game"
        )
        assert test_client.get(f"/api/games/{ids[2]}").status_code == 200
        assert test_client.get(f"/api/games/{fourth}").status_code == 200


def test_revision_monotonic_only_successful_actions(
    client: TestClient,
) -> None:
    game = create_game(client)
    game_id = game["id"]
    current = game
    revisions = [current["revision"]]

    # 同一格反复 flag / unflag：每次成功动作 +1。
    for _ in range(3):
        hidden = first_hidden(current)
        flagged = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "flag", "index": hidden},
        )
        assert flagged.status_code == 200
        current = flagged.json()["game"]
        revisions.append(current["revision"])

        unflagged = client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "flag", "index": hidden},
        )
        assert unflagged.status_code == 200
        current = unflagged.json()["game"]
        revisions.append(current["revision"])

    assert revisions == list(range(0, len(revisions)))
    before = current["revision"]

    # 失败动作与读取都不推进 revision。
    assert (
        client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "reveal", "index": 999},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/games/{game_id}/actions",
            json={"action": "flag", "index": 0, "ifRevision": 0},
        ).status_code
        == 409
    )
    for _ in range(3):
        read = client.get(f"/api/games/{game_id}").json()["game"]
        assert read["revision"] == before
