"""同步 HTTP 客户端：给示例 agent / 围观脚本复用（M5）。

所有方法只调用契约 §8 的公开接口；失败统一抛 :class:`ApiError`，并带上
``status`` / ``code`` / ``message``，方便脚本区分 404 / 409 / 网络错误。
"""

from __future__ import annotations

from typing import Any

import httpx

DEFAULT_URL: str = "http://127.0.0.1:8765"


class ApiError(Exception):
    """接口调用失败；``status=0`` 表示网络层错误。"""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return f"{self.status} {self.code}: {self.message}"


class ApiClient:
    """薄同步客户端，``httpx.Client`` 的上下文管理可直接复用。"""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ApiClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 基础请求
    # ------------------------------------------------------------------

    def _request(
        self, method: str, path: str, *, json: dict[str, Any] | None = None
    ) -> Any:
        try:
            response = self._client.request(method, path, json=json)
        except httpx.HTTPError as exc:
            raise ApiError(
                0, "network_error", f"无法连接 {self.base_url}：{exc}"
            ) from exc

        if response.status_code == 204:
            return None

        try:
            body = response.json()
        except ValueError:
            body = None

        if not response.is_success:
            info = body.get("error") if isinstance(body, dict) else None
            code = (info or {}).get("code") or "http_error"
            message = (info or {}).get("message") or (
                response.text or "请求失败。"
            )
            raise ApiError(response.status_code, code, message)
        return body

    # ------------------------------------------------------------------
    # 契约 §8 接口
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health")

    def create(
        self,
        *,
        rows: int = 9,
        cols: int = 9,
        mines: int = 10,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """创建一局，返回 ``game`` 对象。``seed`` 省略时由服务端随机。"""

        payload: dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "mines": mines,
        }
        if seed is not None:
            payload["seed"] = seed
        body = self._request("POST", "/api/games", json=payload)
        return body["game"]

    def state(self, game_id: str) -> dict[str, Any]:
        """读取完整状态，返回 ``game`` 对象。"""

        body = self._request("GET", f"/api/games/{game_id}")
        return body["game"]

    def action(
        self,
        game_id: str,
        action: str,
        *,
        index: int | None = None,
        row: int | None = None,
        col: int | None = None,
        if_revision: int | None = None,
    ) -> dict[str, Any]:
        """执行动作，返回 ``{"game": ..., "newly": ..., "ok": True}``。"""

        payload: dict[str, Any] = {"action": action}
        if index is not None:
            payload["index"] = index
        if row is not None:
            payload["row"] = row
        if col is not None:
            payload["col"] = col
        if if_revision is not None:
            payload["ifRevision"] = if_revision
        return self._request(
            "POST", f"/api/games/{game_id}/actions", json=payload
        )

    def start_autoplay(
        self,
        game_id: str,
        *,
        strategy: str = "rule",
        speed_ms: int = 300,
    ) -> dict[str, Any]:
        """启动 autoplay；已在跑时服务端会按新参数重启。"""

        return self._request(
            "POST",
            f"/api/games/{game_id}/autoplay",
            json={"strategy": strategy, "speedMs": speed_ms},
        )

    def stop_autoplay(self, game_id: str) -> None:
        """停止 autoplay；本来没在跑也返回成功（204）。"""

        self._request("DELETE", f"/api/games/{game_id}/autoplay")

    def delete(self, game_id: str) -> None:
        """删除会话（同时取消 autoplay）。"""

        self._request("DELETE", f"/api/games/{game_id}")
