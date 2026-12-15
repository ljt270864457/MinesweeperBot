"""FastAPI 服务层：HTTP + WebSocket + 静态资源（契约 §5、§7–§10）。

设计要点：

* 所有状态都在 :class:`~minesweeper.sessions.SessionManager` 里；本模块只做
  协议转换、错误映射和广播。
* 引擎抛出的 ``ValueError``（配置 / 种子等）统一映射为 422
  ``invalid_config``；动作返回的失败码按契约 §5 映射为 400/404/409。
* 响应只通过 :func:`_game_payload` 序列化：它只叠加 ``id`` / ``revision`` /
  ``serverTimeMs``，不会、也不允许加入雷布局。
* autoplay（M5）由每个会话一个 ``asyncio.Task`` 驱动；它和 HTTP 动作共用
  ``Session.lock`` 与同一段提交逻辑（引擎动作 → revision +1 → WS 广播）。
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictInt

from . import __version__, solver
from .engine import (
    CELL_ALREADY_REVEALED,
    CELL_FLAGGED,
    CHORD_MISMATCH,
    GAME_OVER,
    HIDDEN,
    INVALID_CONFIG,
    NOT_A_NUMBER,
    NOTHING_TO_CHORD,
    OUT_OF_BOUNDS,
    Config,
    Game,
    StepResult,
)
from .schemas import (
    ActionRequest,
    ActionResponse,
    CreateGameRequest,
    GameEnvelope,
    HealthResponse,
)
from .sessions import Session, SessionManager
from .solver import Move

# 契约 §5 中由服务端产生的错误码（引擎未定义）。
UNKNOWN_GAME: str = "unknown_game"
STALE_REVISION: str = "stale_revision"
BAD_REQUEST: str = "bad_request"

#: 引擎错误码 → HTTP 状态码（契约 §5）。未列出的引擎错误按契约归入 409。
_ENGINE_ERROR_STATUS: dict[str, int] = {
    OUT_OF_BOUNDS: 400,
    CELL_ALREADY_REVEALED: 409,
    CELL_FLAGGED: 409,
    GAME_OVER: 409,
    CHORD_MISMATCH: 409,
    NOTHING_TO_CHORD: 409,
    NOT_A_NUMBER: 409,
    INVALID_CONFIG: 422,
    STALE_REVISION: 409,
    UNKNOWN_GAME: 404,
    BAD_REQUEST: 400,
}

_ERROR_MESSAGES: dict[str, str] = {
    OUT_OF_BOUNDS: "索引超出棋盘范围。",
    CELL_ALREADY_REVEALED: "该格已经揭开了。",
    CELL_FLAGGED: "该格插着旗，需要先取消插旗。",
    GAME_OVER: "游戏已经结束。",
    CHORD_MISMATCH: "周围旗数与数字不符。",
    NOTHING_TO_CHORD: "周围没有可以揭开的隐藏格。",
    NOT_A_NUMBER: "只能在已揭开的数字格上执行 chord。",
    INVALID_CONFIG: "棋盘配置不合法。",
    STALE_REVISION: "ifRevision 与服务端当前 revision 不一致。",
    UNKNOWN_GAME: "会话不存在或已过期。",
    BAD_REQUEST: "请求体缺少必要字段或字段类型错误。",
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WEB_DIR = _REPO_ROOT / "web"

# ---------------------------------------------------------------------------
# autoplay（契约 §8；任务书 M5）
# ---------------------------------------------------------------------------

AUTOPLAY_DEFAULT_STRATEGY: str = "rule"
AUTOPLAY_DEFAULT_SPEED_MS: int = 300
AUTOPLAY_MIN_SPEED_MS: int = 50
AUTOPLAY_MAX_SPEED_MS: int = 5000

AutoplayStrategy = Literal["auto", "dqn", "rule", "random"]

DEFAULT_MODEL_PATH: str = "runs/dqn_16x16_v6/best.pt"

_DEFAULT_DQN_CANDIDATES: tuple[Path, ...] = (
    _REPO_ROOT / DEFAULT_MODEL_PATH,
    _REPO_ROOT / "runs" / "dqn_9x9_v6" / "best.pt",
    _REPO_ROOT / "runs" / "dqn_16x16_v4" / "best.pt",
    _REPO_ROOT / "runs" / "dqn_9x9_v3" / "best.pt",
    _REPO_ROOT / "runs" / "dqn_9x9_v2" / "best.pt",
    _REPO_ROOT / "runs" / "dqn_9x9" / "best.pt",
    _REPO_ROOT / "runs" / "dqn" / "best.pt",
)


class _DQNRunner:
    """按需懒加载并缓存本地强化学习权重（兼容 DQN 与 PPO），供服务端 autoplay 调用。"""

    def __init__(self, explicit_path: str | Path | None = None) -> None:
        self._explicit_path = Path(explicit_path) if explicit_path else None
        self._cached_key: tuple[Path, float] | None = None
        self._model: Any = None
        self._model_type: str = "dqn"
        self._device: Any = None
        self._label: str = "DQN 模型"

    def _find_checkpoint(self) -> Path | None:
        if self._explicit_path is not None:
            p = self._explicit_path
            if not p.is_absolute() and not p.is_file():
                p = _REPO_ROOT / p
            return p if p.is_file() else None
        env_path = os.environ.get("MINESWEEPER_MODEL_PATH")
        if env_path:
            p = Path(env_path)
            if not p.is_absolute() and not p.is_file():
                p = _REPO_ROOT / p
            return p if p.is_file() else None
        for candidate in _DEFAULT_DQN_CANDIDATES:
            if candidate.is_file():
                return candidate
        return None

    def ensure_loaded(self) -> tuple[bool, str, str | None]:
        """校验模型是否存在且可加载；返回 ``(可用, 展示名, 不可用原因)``。"""

        ckpt = self._find_checkpoint()
        if ckpt is None:
            return False, "规则机器人", "未找到已训练的模型文件"

        try:
            mtime = ckpt.stat().st_mtime
        except OSError as exc:
            return False, "规则机器人", f"模型文件不可读：{exc}"

        key = (ckpt.resolve(), mtime)
        if self._cached_key == key and self._model is not None:
            return True, self._label, None

        try:
            import numpy as np  # noqa: F401
            import torch

            from .dqn import load_checkpoint
            from .env import encode_board
            from .ppo import (
                PPO_MODEL_TYPE,
                detect_checkpoint_type,
                load_ppo_checkpoint,
            )

            device = torch.device("cpu")
            ckpt_type = detect_checkpoint_type(ckpt)
            if ckpt_type == PPO_MODEL_TYPE:
                model, meta = load_ppo_checkpoint(ckpt, device=device)
                dummy = encode_board([-1] * 25, 5, 5, mines=3)[: model.in_channels]
                with torch.no_grad():
                    logits, values = model(
                        torch.from_numpy(dummy).unsqueeze(0).to(device)
                    )
                if logits.shape != (1, 25) or values.shape != (1,):
                    return False, "规则机器人", "PPO 模型输出形状异常"
                prefix = "PPO 强化学习模型"
            else:
                model, meta = load_checkpoint(ckpt, device=device)
                # 用一个最小 5×5 哑输入验证前向传播确实可用
                dummy = encode_board([-1] * 25, 5, 5, mines=3)[: model.in_channels]
                with torch.no_grad():
                    out = model(torch.from_numpy(dummy).unsqueeze(0).to(device))
                if out.shape != (1, 25):
                    return False, "规则机器人", "模型输出形状异常"
                prefix = "DQN 强化学习模型"

            try:
                rel = str(ckpt.resolve().relative_to(_REPO_ROOT))
            except ValueError:
                rel = ckpt.name
            step = meta.get("step")
            win = meta.get("win_rate")
            detail_parts = [rel]
            if isinstance(step, int):
                detail_parts.append(f"{step // 1000}k步")
            if isinstance(win, (int, float)):
                detail_parts.append(f"胜率{win:.1f}%")
            self._model = model
            self._model_type = ckpt_type
            self._device = device
            self._label = f"{prefix}（{' / '.join(detail_parts)}）"
            self._cached_key = key
            return True, self._label, None
        except Exception as exc:
            self._model = None
            self._cached_key = None
            return False, "规则机器人", f"模型加载失败：{exc}"

    def suggest(self, game: Game) -> Move | None:
        if self._model is None:
            return None
        import numpy as np

        from .dqn import select_action
        from .env import encode_board
        from .ppo import PPO_MODEL_TYPE, select_ppo_action

        mask = np.fromiter(
            (c == HIDDEN for c in game.cells), dtype=bool, count=game.n
        )
        if not mask.any():
            return None
        obs = encode_board(
            game.cells, game.rows, game.cols, mines=game.mines
        )
        if self._model_type == PPO_MODEL_TYPE:
            action = select_ppo_action(
                self._model, obs, mask, device=self._device, deterministic=True
            )
        else:
            action = select_action(
                self._model, obs, mask, device=self._device, eps=0.0
            )
        return Move("reveal", action)


class AutoplayRequest(BaseModel):
    """``POST /api/games/{id}/autoplay`` 的请求体；两个字段都可省略。"""

    strategy: AutoplayStrategy = AUTOPLAY_DEFAULT_STRATEGY
    speedMs: StrictInt = AUTOPLAY_DEFAULT_SPEED_MS


@dataclass
class AutoplayState:
    """一个会话的 autoplay 任务句柄与参数（挂在 ``Session.autoplay``）。"""

    strategy: str
    speed_ms: int
    label: str | None = None
    fallback_reason: str | None = None
    task: asyncio.Task[None] | None = field(default=None, repr=False)


def _clamp_speed(speed_ms: int) -> int:
    return max(AUTOPLAY_MIN_SPEED_MS, min(AUTOPLAY_MAX_SPEED_MS, speed_ms))


def _random_hidden_move(game: Game, rng: random.Random) -> Move | None:
    """``strategy="random"``：只在隐藏格中均匀随机 reveal。"""

    hidden = [
        index for index, value in enumerate(game.cells) if value == HIDDEN
    ]
    if not hidden:
        return None
    return Move("reveal", hidden[rng.randrange(len(hidden))])


def _suggest_move(
    game: Game,
    strategy: str,
    rng: random.Random,
    dqn_runner: _DQNRunner | None = None,
) -> Move | None:
    """按策略给下一步；``dqn`` 走模型，``rule`` 走 solver，``random`` 随机。"""

    if strategy == "dqn" and dqn_runner is not None:
        return dqn_runner.suggest(game)
    if strategy == "random":
        return _random_hidden_move(game, rng)
    return solver.suggest(game, rng)


class ApiError(Exception):
    """路由内部抛出、由异常处理器转换成契约 §5 错误体的异常。"""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _error(
    status_code: int, code: str, message: str | None = None
) -> ApiError:
    """构造带默认中文消息的 :class:`ApiError`。"""

    return ApiError(
        status_code,
        code,
        message if message is not None else _ERROR_MESSAGES.get(code, "请求失败。"),
    )


def _engine_error(code: str | None) -> ApiError:
    """把引擎失败码映射成 HTTP 错误（未知码默认 409）。"""

    resolved = code or "internal_error"
    status = _ENGINE_ERROR_STATUS.get(resolved, 409)
    return _error(status, resolved)


def _json_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _server_time_ms() -> int:
    """序列化那一刻的 Unix 毫秒时间（契约 §7 / §10）。"""

    return int(time.time() * 1000)


def _game_payload(session: Session) -> dict[str, Any]:
    """契约 §7 的完整状态；唯一的格子信息来自引擎的 ``cells``。

    终局前隐藏 ``seed``：布雷算法完全确定，``seed`` + 首点即可复现雷布局。
    因此只有 ``won`` / ``lost`` 才返回真实 seed，其余状态返回 ``null``。
    """

    # 只展开引擎 state（rows/cols/mines/seed/status/cells/steps/flags/
    # minesLeft/revealed/elapsedMs），再叠加服务端字段。引擎的
    # mine_indices() 仅供测试，绝不进入任何响应。
    state = session.game.state()
    autoplay_state = session.autoplay
    autoplay: dict[str, Any] | None = None
    if isinstance(autoplay_state, AutoplayState):
        autoplay = {
            "strategy": autoplay_state.strategy,
            "speedMs": autoplay_state.speed_ms,
        }
        if autoplay_state.label is not None:
            autoplay["label"] = autoplay_state.label
        if autoplay_state.fallback_reason is not None:
            autoplay["fallbackReason"] = autoplay_state.fallback_reason
    return {
        **state,
        "seed": state["seed"] if session.game.is_over() else None,
        "id": session.id,
        "revision": session.revision,
        "serverTimeMs": _server_time_ms(),
        "autoplay": autoplay,
    }


def _resolve_index(body: ActionRequest, game: Game) -> int:
    """按契约 §8 解析动作目标：``index`` 优先，否则 ``row`` + ``col``。"""

    if body.index is not None:
        return body.index
    if body.row is None or body.col is None:
        raise _error(
            400,
            BAD_REQUEST,
            "动作需要 index，或同时提供 row 与 col。",
        )
    if not (0 <= body.row < game.rows and 0 <= body.col < game.cols):
        raise _error(400, OUT_OF_BOUNDS)
    return body.row * game.cols + body.col


def _apply_action(game: Game, body: ActionRequest, index: int) -> StepResult:
    """调用引擎动作；引擎意外抛出的 ``ValueError`` 统一转 422。"""

    try:
        if body.action == "reveal":
            return game.reveal(index)
        if body.action == "flag":
            return game.flag(index)
        return game.chord(index)
    except ValueError as exc:  # 防御性：引擎配置/种子校验失败
        raise _error(422, INVALID_CONFIG, str(exc)) from exc


class ConnectionRegistry:
    """``game_id -> WebSocket 集合``；广播失败时自动摘除死连接。"""

    def __init__(self) -> None:
        self._sockets: dict[str, set[WebSocket]] = {}

    def add(self, game_id: str, websocket: WebSocket) -> None:
        self._sockets.setdefault(game_id, set()).add(websocket)

    def discard(self, game_id: str, websocket: WebSocket) -> None:
        sockets = self._sockets.get(game_id)
        if sockets is None:
            return
        sockets.discard(websocket)
        if not sockets:
            self._sockets.pop(game_id, None)

    async def broadcast(self, game_id: str, payload: dict[str, Any]) -> None:
        """向该会话的全部连接推送同一条完整状态（契约 §9）。"""

        for websocket in tuple(self._sockets.get(game_id, ())):
            try:
                await websocket.send_json(payload)
            except Exception:  # noqa: BLE001 - 连接已断，清理即可
                self.discard(game_id, websocket)

    async def close_game(self, game_id: str, code: int = 1008) -> None:
        """会话删除后关闭其所有连接。"""

        for websocket in tuple(self._sockets.get(game_id, ())):
            try:
                await websocket.close(code=code)
            except Exception:  # noqa: BLE001 - 已经关闭
                pass
            finally:
                self.discard(game_id, websocket)
        self._sockets.pop(game_id, None)


async def _stop_autoplay(session: Session) -> None:
    """取消并等待该会话的 autoplay 任务（幂等）。"""

    state = session.autoplay
    if not isinstance(state, AutoplayState):
        return
    session.autoplay = None
    task = state.task
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:  # noqa: BLE001 - 任务自身的异常不应影响删除/终局
        pass


def create_app(
    manager: SessionManager | None = None,
    *,
    dqn_model_path: str | Path | None = None,
) -> FastAPI:
    """构建 FastAPI 应用；``manager`` 可注入（测试用假时钟 / 小容量）。

    默认不依赖任何真实端口，可直接交给 ``TestClient``。
    """

    sessions = manager if manager is not None else SessionManager()
    connections = ConnectionRegistry()
    autoplay_tasks: set[asyncio.Task[None]] = set()
    dqn_runner = _DQNRunner(dqn_model_path)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        # 应用关闭：取消全部 autoplay，避免任务泄漏。
        tasks = list(autoplay_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(
        title="Minesweeper API",
        version=__version__,
        description="扫雷引擎的 REST + WebSocket 服务（契约 v1）。",
        lifespan=_lifespan,
    )
    app.state.sessions = sessions
    app.state.connections = connections
    app.state.autoplay_tasks = autoplay_tasks

    async def _commit_action(
        session: Session, body: ActionRequest, index: int
    ) -> tuple[StepResult, dict[str, Any]]:
        """HTTP 动作与 autoplay 共用的提交路径（调用方必须持有 ``lock``）。

        顺序固定为：引擎动作 → revision +1 → 组装 payload → WS 广播。
        失败时抛 :class:`ApiError`，不改 revision。
        """

        result = _apply_action(session.game, body, index)
        if not result.ok:
            raise _engine_error(result.code)

        session.revision += 1
        payload = _game_payload(session)
        await connections.broadcast(
            session.id, {"type": "game", "game": payload}
        )
        return result, payload

    # ------------------------------------------------------------------
    # autoplay 后台任务
    # ------------------------------------------------------------------

    async def _autoplay_loop(session: Session, state: AutoplayState) -> None:
        """每 ``speed_ms`` 走一步，复用与 HTTP 动作相同的提交路径。"""

        rng = random.Random()
        try:
            while True:
                await asyncio.sleep(state.speed_ms / 1000.0)
                async with session.lock:
                    # 任务可能已被替换 / 会话可能已被删除。
                    if session.autoplay is not state:
                        return
                    if sessions.get(session.id, touch=False) is not session:
                        return
                    game = session.game
                    if game.is_over():
                        return
                    move = _suggest_move(
                        game, state.strategy, rng, dqn_runner=dqn_runner
                    )
                    if move is None:
                        return
                    body = ActionRequest(
                        action=move.action, index=move.index
                    )
                    try:
                        result, _payload = await _commit_action(
                            session, body, move.index
                        )
                    except ApiError:
                        # 理论上 solver 不产生非法动作；真发生就停下。
                        return
                    if result.done:
                        return
        finally:
            if session.autoplay is state:
                session.autoplay = None

    async def _start_autoplay(
        session: Session,
        strategy: str,
        speed_ms: int,
        *,
        label: str | None = None,
        fallback_reason: str | None = None,
    ) -> None:
        await _stop_autoplay(session)
        state = AutoplayState(
            strategy=strategy,
            speed_ms=speed_ms,
            label=label,
            fallback_reason=fallback_reason,
        )
        session.autoplay = state
        task = asyncio.create_task(_autoplay_loop(session, state))
        state.task = task
        autoplay_tasks.add(task)
        task.add_done_callback(autoplay_tasks.discard)

    # ------------------------------------------------------------------
    # 异常处理：请求体错误 → 400 bad_request；ApiError → 契约错误体
    # ------------------------------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def _on_request_validation_error(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return _json_error(400, BAD_REQUEST, _ERROR_MESSAGES[BAD_REQUEST])

    @app.exception_handler(ApiError)
    async def _on_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return _json_error(exc.status_code, exc.code, exc.message)

    # ------------------------------------------------------------------
    # HTTP API（契约 §8）
    # ------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.post("/api/games", status_code=201, response_model=GameEnvelope)
    async def create_game(body: CreateGameRequest) -> dict[str, Any]:
        try:
            config = Config(rows=body.rows, cols=body.cols, mines=body.mines)
            game = Game(config, seed=body.seed)
        except ValueError as exc:
            raise _error(422, INVALID_CONFIG, str(exc)) from exc
        session = sessions.create(game)
        return {"game": _game_payload(session)}

    @app.get("/api/games/{game_id}", response_model=GameEnvelope)
    async def get_game(game_id: str) -> dict[str, Any]:
        session = sessions.get(game_id)
        if session is None:
            raise _error(404, UNKNOWN_GAME)
        return {"game": _game_payload(session)}

    @app.post(
        "/api/games/{game_id}/actions", response_model=ActionResponse
    )
    async def act(game_id: str, body: ActionRequest) -> dict[str, Any]:
        session = sessions.get(game_id)
        if session is None:
            raise _error(404, UNKNOWN_GAME)

        # 与 autoplay 共用 session.lock：revision 校验、引擎状态变更、
        # revision +1 和广播在同一个临界区里完成。
        async with session.lock:
            # 乐观并发：先校验 revision，失败时绝不改状态。
            if (
                body.ifRevision is not None
                and body.ifRevision != session.revision
            ):
                raise _error(409, STALE_REVISION)

            index = _resolve_index(body, session.game)
            result, payload = await _commit_action(session, body, index)

        # 人类动作把游戏打完时，顺带取消 autoplay（若在跑）。
        if result.done:
            await _stop_autoplay(session)
        return {"game": payload, "newly": result.newly, "ok": True}

    @app.post("/api/games/{game_id}/autoplay", status_code=202)
    async def start_autoplay(
        game_id: str, body: AutoplayRequest | None = None
    ) -> dict[str, Any]:
        session = sessions.get(game_id)
        if session is None:
            raise _error(404, UNKNOWN_GAME)

        request = body if body is not None else AutoplayRequest()
        speed_ms = _clamp_speed(request.speedMs)

        if session.game.is_over():
            await _stop_autoplay(session)
            raise _error(409, GAME_OVER)

        # 解析策略：auto 优先尝试 DQN 模型，不可用时自动回退规则并告知前端原因
        resolved_strategy: str = request.strategy
        label: str | None = None
        fallback_reason: str | None = None
        if request.strategy == "auto":
            ok, model_label, reason = dqn_runner.ensure_loaded()
            if ok:
                resolved_strategy = "dqn"
                label = model_label
            else:
                resolved_strategy = "rule"
                label = "规则机器人（solver）"
                fallback_reason = reason
        elif request.strategy == "dqn":
            ok, model_label, reason = dqn_runner.ensure_loaded()
            if not ok:
                raise _error(409, "model_unavailable", reason or "DQN 模型不可用。")
            resolved_strategy = "dqn"
            label = model_label

        # 已经在跑：先取消旧任务，再按新参数重启（仍然 202）。
        await _start_autoplay(
            session,
            resolved_strategy,
            speed_ms,
            label=label,
            fallback_reason=fallback_reason,
        )
        # 启动不改 revision，但要广播一条完整状态（契约 §7 / §8）。
        await connections.broadcast(
            game_id, {"type": "game", "game": _game_payload(session)}
        )
        resp: dict[str, Any] = {
            "ok": True,
            "strategy": resolved_strategy,
            "speedMs": speed_ms,
        }
        if label is not None:
            resp["label"] = label
        if fallback_reason is not None:
            resp["fallbackReason"] = fallback_reason
        return resp

    @app.delete("/api/games/{game_id}/autoplay", status_code=204)
    async def stop_autoplay(game_id: str) -> Response:
        session = sessions.get(game_id)
        if session is None:
            raise _error(404, UNKNOWN_GAME)
        await _stop_autoplay(session)
        # 停止不改 revision，同样广播完整状态（幂等 DELETE 也广播）。
        await connections.broadcast(
            game_id, {"type": "game", "game": _game_payload(session)}
        )
        return Response(status_code=204)

    @app.delete("/api/games/{game_id}", status_code=204)
    async def delete_game(game_id: str) -> Response:
        session = sessions.get(game_id)
        if session is None:
            raise _error(404, UNKNOWN_GAME)
        await _stop_autoplay(session)
        if not sessions.delete(game_id):
            raise _error(404, UNKNOWN_GAME)
        await connections.close_game(game_id, code=1008)
        return Response(status_code=204)

    # ------------------------------------------------------------------
    # WebSocket（契约 §9）
    # ------------------------------------------------------------------

    @app.websocket("/ws/games/{game_id}")
    async def game_websocket(websocket: WebSocket, game_id: str) -> None:
        await websocket.accept()
        session = sessions.get(game_id)
        if session is None:
            # 契约要求未知会话直接关闭（1008）。
            await websocket.close(code=1008)
            return

        connections.add(game_id, websocket)
        try:
            await websocket.send_json(
                {"type": "game", "game": _game_payload(session)}
            )
            # 本服务不接受客户端指令，只保持连接直到断开。
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            connections.discard(game_id, websocket)

    # ------------------------------------------------------------------
    # 静态资源：必须放在所有 /api 路由之后；M4 只需新增 web/ 文件。
    # ------------------------------------------------------------------

    if _WEB_DIR.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(_WEB_DIR), html=True),
            name="web",
        )
    else:

        @app.get("/", include_in_schema=False)
        async def root() -> dict[str, Any]:
            return {
                "ok": True,
                "version": __version__,
                "message": "Minesweeper API 已就绪；web/ 目录不存在，暂无前端页面。",
            }

    return app


#: uvicorn / `minesweeper` CLI 使用的模块级应用（create_app 可被测试直接调用）。
app = create_app()
