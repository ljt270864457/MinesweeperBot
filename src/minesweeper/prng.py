"""Mulberry32 伪随机数生成器。

逐位复现契约 §3.1 与 ``prototype.html`` 中的 JS 实现。所有中间值都按
32 位无符号整数语义计算，``next_float()`` 返回 ``[0, 1)`` 内的双精度浮点，
与 JS 的 ``((t ^ (t >>> 14)) >>> 0) / 4294967296`` 完全一致。

注意：``docs/contract.md`` §3.1 的 Python 示例漏掉了 JS 第二行的
``... ^ t``；本文以 JS 原文（以及 ``tests/fixtures/prototype/episodes.json``
里的 ``prngVectors``）为准补齐了这一步，否则输出对不上黄金用例。
"""

from __future__ import annotations

MASK32: int = 0xFFFFFFFF
"""32 位无符号掩码。"""


class Mulberry32:
    """与原型同一份 mulberry32 的 Python 实现。"""

    __slots__ = ("_a",)

    def __init__(self, seed: int) -> None:
        # JS 的 ``a |= 0`` 保留低 32 位；负种子同样按无符号低 32 位处理。
        self._a: int = seed & MASK32

    def next_float(self) -> float:
        """返回下一个 ``[0, 1)`` 浮点数（与 JS 逐位一致）。"""

        self._a = (self._a + 0x6D2B79F5) & MASK32
        t = ((self._a ^ (self._a >> 15)) * (1 | self._a)) & MASK32
        # 对应 JS：t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        mixed = (t + (((t ^ (t >> 7)) * (61 | t)) & MASK32)) & MASK32
        t = mixed ^ t
        return ((t ^ (t >> 14)) & MASK32) / 4294967296.0
