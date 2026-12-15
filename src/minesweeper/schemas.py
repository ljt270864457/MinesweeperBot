"""HTTP / WebSocket 层使用的 pydantic 模型（契约 §7–§9）。

这里只做「形状」校验：字段是否齐全、类型是否正确。棋盘配置的取值范围
（``rows`` / ``cols`` / ``mines`` / ``seed``）仍交给引擎的 ``Config`` /
``Game`` 校验，以便把 ``ValueError`` 统一映射成 ``invalid_config``（422）。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, StrictInt, model_serializer

ActionName = Literal["reveal", "flag", "chord"]
"""契约 §8 允许的动作。"""

StatusName = Literal["idle", "playing", "won", "lost"]
"""契约 §2 的四种状态。"""


class CreateGameRequest(BaseModel):
    """``POST /api/games`` 的请求体（契约 §8）。

    ``seed`` 可省略：省略时由引擎随机生成。所有字段都用严格整数，
    因此字符串、布尔值等类型错误会由 FastAPI 转成 400 ``bad_request``，
    而不会悄悄做类型转换。
    """

    rows: StrictInt
    cols: StrictInt
    mines: StrictInt
    seed: StrictInt | None = None


class ActionRequest(BaseModel):
    """``POST /api/games/{id}/actions`` 的请求体（契约 §8）。

    ``index`` 与 ``row`` + ``col`` 二选一；两者都给时以 ``index`` 为准。
    ``ifRevision`` 可选，用于乐观并发控制。
    """

    action: ActionName
    index: StrictInt | None = None
    row: StrictInt | None = None
    col: StrictInt | None = None
    ifRevision: StrictInt | None = None


class NewlyItem(BaseModel):
    """一次动作中发生变化的格子（契约 §4.8）。"""

    index: int
    count: int
    depth: int


class AutoplayInfo(BaseModel):
    """服务端自动演示状态（契约 §7）；``null`` 表示没在跑。"""

    strategy: Literal["dqn", "rule", "random"]
    speedMs: int
    label: str | None = None
    fallbackReason: str | None = None

    @model_serializer
    def _serialize(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "strategy": self.strategy,
            "speedMs": self.speedMs,
        }
        if self.label is not None:
            data["label"] = self.label
        if self.fallbackReason is not None:
            data["fallbackReason"] = self.fallbackReason
        return data


class GameState(BaseModel):
    """服务端完整状态（契约 §7），绝不含雷的位置。"""

    id: str
    rows: int
    cols: int
    mines: int
    seed: int | None
    """终局（``won`` / ``lost``）前为 ``None``，避免通过 seed 复现雷布局。"""
    status: StatusName
    cells: list[int]
    steps: int
    flags: int
    minesLeft: int
    revealed: int
    elapsedMs: int
    revision: int
    serverTimeMs: int
    autoplay: AutoplayInfo | None = None
    """在跑时为 ``{"strategy","speedMs"}``；不改变 ``revision``。"""


class GameEnvelope(BaseModel):
    """``GET /api/games/{id}`` 与 WS 推送中的 ``game`` 包装。"""

    game: GameState


class ActionResponse(GameEnvelope):
    """动作成功的响应（契约 §8）。"""

    newly: list[NewlyItem]
    ok: bool


class HealthResponse(BaseModel):
    """``GET /api/health``（契约 §8）。"""

    ok: bool
    version: str


class ErrorDetail(BaseModel):
    """契约 §5 的错误对象。"""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """契约 §5 的统一错误响应体。"""

    error: ErrorDetail
