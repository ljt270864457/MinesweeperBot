"""M5 autoplay 测试（``TestClient``）。

覆盖：

* 启动后任务推进 revision / 到终局后停止；
* DELETE 停止、重复 DELETE 仍 204；
* 未知会话 404、已终局 409；
* 重启不报错且继续推进；
* 参数省略 / 夹取 / 非整数；
* WebSocket 能收到 autoplay 产生的推送。

所有等待都是「轮询到条件成立」，speedMs 统一用 20（服务端夹到 50ms），
单测总时长控制在几秒。
"""

from __future__ import annotations

import time
from typing import Any, Callable

from fastapi.testclient import TestClient

from minesweeper.engine import Config, Game
from minesweeper.server import create_app
from minesweeper.sessions import SessionManager

TERMINAL = {"won", "lost"}


def _create(
    client: TestClient,
    *,
    rows: int = 9,
    cols: int = 9,
    mines: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    response = client.post(
        "/api/games",
        json={"rows": rows, "cols": cols, "mines": mines, "seed": seed},
    )
    assert response.status_code == 201, response.text
    return response.json()["game"]


def _game(client: TestClient, game_id: str) -> dict[str, Any]:
    response = client.get(f"/api/games/{game_id}")
    assert response.status_code == 200, response.text
    return response.json()["game"]


def _wait_for(
    client: TestClient,
    game_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """轮询到条件成立；避免依赖固定 sleep 的偶然性。"""

    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        last = _game(client, game_id)
        if predicate(last):
            return last
        time.sleep(0.01)
    raise AssertionError(f"等待超时，最后状态：{last}")


def test_autoplay_advances_and_stops_at_terminal() -> None:
    with TestClient(create_app()) as client:
        game = _create(client, rows=5, cols=5, mines=1)
        game_id = game["id"]

        response = client.post(
            f"/api/games/{game_id}/autoplay",
            json={"strategy": "rule", "speedMs": 20},
        )
        assert response.status_code == 202, response.text
        assert response.json() == {"ok": True, "strategy": "rule", "speedMs": 50}

        final = _wait_for(
            client, game_id, lambda state: state["status"] in TERMINAL
        )
        # autoplay 与 HTTP 动作走同一条提交路径：每步 +1。
        assert final["revision"] >= 1
        assert final["revision"] == final["steps"]
        assert final["seed"] is not None  # 终局后才暴露 seed

        revision = final["revision"]
        time.sleep(0.25)  # 终局后应已停止；再等几个周期确认不动
        again = _game(client, game_id)
        assert again["revision"] == revision
        assert again["status"] == final["status"]


def test_delete_stops_autoplay_and_repeat_delete_is_204() -> None:
    with TestClient(create_app()) as client:
        game = _create(client)
        game_id = game["id"]

        response = client.post(
            f"/api/games/{game_id}/autoplay", json={"speedMs": 50}
        )
        assert response.status_code == 202, response.text

        running = _wait_for(
            client, game_id, lambda state: state["revision"] >= 2
        )
        assert running["status"] not in TERMINAL

        first = client.delete(f"/api/games/{game_id}/autoplay")
        assert first.status_code == 204
        revision = _game(client, game_id)["revision"]

        time.sleep(0.25)
        assert _game(client, game_id)["revision"] == revision

        second = client.delete(f"/api/games/{game_id}/autoplay")
        assert second.status_code == 204


def test_unknown_game_returns_404() -> None:
    with TestClient(create_app()) as client:
        assert (
            client.post("/api/games/g_missing/autoplay", json={}).status_code
            == 404
        )
        assert (
            client.delete("/api/games/g_missing/autoplay").status_code == 404
        )


def test_game_over_returns_409() -> None:
    with TestClient(create_app()) as client:
        game = _create(client, rows=5, cols=5, mines=1, seed=42)
        game_id = game["id"]

        probe = Game(Config(rows=5, cols=5, mines=1), seed=42)
        assert probe.reveal(0).ok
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
        assert lost.json()["game"]["status"] == "lost"

        response = client.post(
            f"/api/games/{game_id}/autoplay", json={"strategy": "rule"}
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "game_over"

        # 终局后 DELETE 仍然幂等。
        assert client.delete(f"/api/games/{game_id}/autoplay").status_code == 204


def test_restart_keeps_advancing() -> None:
    with TestClient(create_app()) as client:
        game = _create(client)
        game_id = game["id"]

        first = client.post(
            f"/api/games/{game_id}/autoplay",
            json={"strategy": "rule", "speedMs": 50},
        )
        assert first.status_code == 202, first.text
        progressed = _wait_for(
            client, game_id, lambda state: state["revision"] >= 1
        )
        before = progressed["revision"]

        restarted = client.post(
            f"/api/games/{game_id}/autoplay",
            json={"strategy": "random", "speedMs": 50},
        )
        assert restarted.status_code == 202, restarted.text
        assert restarted.json()["strategy"] == "random"

        after = _wait_for(
            client, game_id, lambda state: state["revision"] > before
        )
        assert after["revision"] > before

        client.delete(f"/api/games/{game_id}/autoplay")


def test_speed_and_body_defaults() -> None:
    with TestClient(create_app()) as client:
        game = _create(client)
        game_id = game["id"]
        path = f"/api/games/{game_id}/autoplay"

        # 无 body → 默认 rule / 300。
        default = client.post(path)
        assert default.status_code == 202, default.text
        assert default.json() == {
            "ok": True,
            "strategy": "rule",
            "speedMs": 300,
        }

        clamped_low = client.post(path, json={"speedMs": 20})
        assert clamped_low.json()["speedMs"] == 50

        clamped_high = client.post(path, json={"speedMs": 99999})
        assert clamped_high.json()["speedMs"] == 5000

        for bad in ({"speedMs": 20.5}, {"speedMs": "fast"}, {"speedMs": True}):
            response = client.post(path, json=bad)
            assert response.status_code == 400, response.text
            assert response.json()["error"]["code"] == "bad_request"

        client.delete(path)


def test_payload_exposes_autoplay_without_bumping_revision() -> None:
    with TestClient(create_app()) as client:
        game = _create(client)
        game_id = game["id"]
        assert game["autoplay"] is None
        assert game["revision"] == 0

        # 用最大间隔，确保读取 / 删除之间不会插入自动动作。
        response = client.post(
            f"/api/games/{game_id}/autoplay",
            json={"strategy": "random", "speedMs": 5000},
        )
        assert response.status_code == 202, response.text
        running = _game(client, game_id)
        assert running["autoplay"] == {"strategy": "random", "speedMs": 5000}
        assert running["revision"] == 0

        assert client.delete(f"/api/games/{game_id}/autoplay").status_code == 204
        stopped = _game(client, game_id)
        assert stopped["autoplay"] is None
        assert stopped["revision"] == 0


def test_websocket_broadcasts_start_and_stop_without_revision_change() -> None:
    with TestClient(create_app()) as client:
        game = _create(client)
        game_id = game["id"]

        with client.websocket_connect(f"/ws/games/{game_id}") as websocket:
            initial = websocket.receive_json()
            assert initial["type"] == "game"
            assert initial["game"]["revision"] == 0
            assert initial["game"]["autoplay"] is None

            response = client.post(
                f"/api/games/{game_id}/autoplay",
                json={"strategy": "rule", "speedMs": 5000},
            )
            assert response.status_code == 202, response.text

            started = websocket.receive_json()
            assert started["type"] == "game"
            assert started["game"]["revision"] == 0
            assert started["game"]["autoplay"] == {
                "strategy": "rule",
                "speedMs": 5000,
            }

            assert (
                client.delete(f"/api/games/{game_id}/autoplay").status_code
                == 204
            )

            stopped = websocket.receive_json()
            assert stopped["type"] == "game"
            assert stopped["game"]["revision"] == 0
            assert stopped["game"]["autoplay"] is None


def test_websocket_receives_autoplay_pushes() -> None:
    with TestClient(create_app()) as client:
        game = _create(client)
        game_id = game["id"]

        with client.websocket_connect(f"/ws/games/{game_id}") as websocket:
            initial = websocket.receive_json()
            assert initial["type"] == "game"
            assert initial["game"]["revision"] == 0
            assert initial["game"]["autoplay"] is None

            response = client.post(
                f"/api/games/{game_id}/autoplay", json={"speedMs": 50}
            )
            assert response.status_code == 202, response.text

            # 启动广播：revision 不变，只多出 autoplay 字段。
            started = websocket.receive_json()
            assert started["type"] == "game"
            assert started["game"]["revision"] == 0
            assert started["game"]["autoplay"] is not None

            # 先通过 HTTP 确认至少走了一步，再看后续动作推送。
            _wait_for(client, game_id, lambda state: state["revision"] >= 1)
            update = websocket.receive_json()
            assert update["type"] == "game"
            assert update["game"]["id"] == game_id
            assert update["game"]["revision"] >= 1

            client.delete(f"/api/games/{game_id}/autoplay")


def test_delete_game_cancels_autoplay() -> None:
    manager = SessionManager()
    app = create_app(manager)
    with TestClient(app) as client:
        game = _create(client)
        game_id = game["id"]
        response = client.post(
            f"/api/games/{game_id}/autoplay", json={"speedMs": 50}
        )
        assert response.status_code == 202, response.text
        _wait_for(client, game_id, lambda state: state["revision"] >= 1)

        assert client.delete(f"/api/games/{game_id}").status_code == 204

        # 任务已被取消并移出登记表（done callback 在事件循环下一拍执行）。
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and app.state.autoplay_tasks:
            time.sleep(0.01)
        assert not app.state.autoplay_tasks
        assert client.get(f"/api/games/{game_id}").status_code == 404
