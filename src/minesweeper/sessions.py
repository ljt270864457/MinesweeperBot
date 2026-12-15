"""内存会话表（契约 §7、§8）。

每个会话保存引擎实例与两个服务端字段：

* ``revision``：从 0 开始，只由**成功**的动作 +1，读取不变；
* ``created_at`` / ``last_seen_at``：用注入的时钟记录，用于 TTL 与 LRU。

TTL 基于 ``last_seen_at``：任何读写（成功或失败）都算一次「使用」。
默认 30 分钟、最多 500 局，超限时淘汰最久未使用的会话。

本模块不依赖 FastAPI，便于单元测试；``clock`` 可注入（默认
``time.monotonic``，单位秒）。
"""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable

from .engine import Game

DEFAULT_TTL_SECONDS: float = 30.0 * 60.0
"""默认空闲 TTL：30 分钟。"""

DEFAULT_MAX_SESSIONS: int = 500
"""默认会话上限。"""


@dataclass
class Session:
    """一局服务端会话。"""

    id: str
    game: Game
    revision: int = 0
    created_at: float = 0.0
    last_seen_at: float = 0.0

    # M5：autoplay 的策略、任务句柄、速度等（服务层定义，不序列化）。
    autoplay: object | None = field(default=None, repr=False)

    # 串行化「读 revision → 改引擎状态 → revision +1 → 广播」这一整段，
    # 让 HTTP 动作与后台 autoplay 走同一条路径，不丢 revision。
    # ``asyncio.Lock`` 在 3.12 里懒绑定事件循环，构造本身不需要 loop。
    lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, repr=False, compare=False
    )

    def touch(self, now: float) -> None:
        """记录一次访问。"""

        self.last_seen_at = now


class SessionManager:
    """线程内使用的内存会话表；所有时间操作都走注入的 ``clock``。"""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> None:
        if not callable(clock):
            raise ValueError("clock 必须是可调用对象。")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须大于 0。")
        if max_sessions < 1:
            raise ValueError("max_sessions 必须至少为 1。")

        self._clock: Callable[[], float] = clock
        self._ttl_seconds: float = ttl_seconds
        self._max_sessions: int = max_sessions
        self._sessions: dict[str, Session] = {}

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    @property
    def max_sessions(self) -> int:
        return self._max_sessions

    @property
    def clock(self) -> Callable[[], float]:
        return self._clock

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, game_id: object) -> bool:
        return game_id in self._sessions

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def create(self, game: Game) -> Session:
        """登记一局新游戏；必要时按 LRU 淘汰，再返回会话。"""

        self.purge_expired()
        now = self._clock()
        session = Session(
            id=self._new_id(),
            game=game,
            revision=0,
            created_at=now,
            last_seen_at=now,
        )
        self._sessions[session.id] = session
        self._evict_to_limit()
        return session

    def get(self, game_id: str, *, touch: bool = True) -> Session | None:
        """按 id 取会话；不存在或已过期返回 ``None``。

        默认会刷新 ``last_seen_at``，因此读取也会延长会话寿命。
        """

        session = self._sessions.get(game_id)
        if session is None:
            return None
        now = self._clock()
        if self._is_expired(session, now):
            del self._sessions[game_id]
            return None
        if touch:
            session.touch(now)
        return session

    def delete(self, game_id: str) -> bool:
        """删除会话；不存在或已过期都返回 ``False``。"""

        session = self._sessions.get(game_id)
        if session is None:
            return False
        if self._is_expired(session, self._clock()):
            del self._sessions[game_id]
            return False
        del self._sessions[game_id]
        return True

    def purge_expired(self, now: float | None = None) -> int:
        """删除所有过期会话，返回删除数量。"""

        moment = self._clock() if now is None else now
        expired = [
            game_id
            for game_id, session in self._sessions.items()
            if self._is_expired(session, moment)
        ]
        for game_id in expired:
            del self._sessions[game_id]
        return len(expired)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _is_expired(self, session: Session, now: float) -> bool:
        return now - session.last_seen_at >= self._ttl_seconds

    def _evict_to_limit(self) -> None:
        """按 ``last_seen_at`` 从旧到新淘汰，直到不超过上限。"""

        while len(self._sessions) > self._max_sessions:
            victim = min(
                self._sessions.values(),
                key=lambda session: (session.last_seen_at, session.created_at),
            )
            del self._sessions[victim.id]

    def _new_id(self) -> str:
        """生成 ``g_`` + 6 位十六进制、当前表内唯一的 id（契约示例格式）。"""

        while True:
            game_id = "g_" + secrets.token_hex(3)
            if game_id not in self._sessions:
                return game_id
