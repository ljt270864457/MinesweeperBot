"""M4 前端静态资源测试（不依赖浏览器）。

覆盖：

* ``web/`` 三个文件存在；
* ``index.html`` 只引用本地资源（无 ``http://`` / ``https://`` 外链）；
* ``app.js`` 不含任何会把规则搬回前端的标识符；
* 静态挂载不遮蔽 ``/api``，且 MIME 类型正确；
* ``?game=不存在`` 只是前端参数，静态页仍返回 200。
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from minesweeper.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"

#: 原型里属于规则实现的标识符。瘦客户端只允许出现 ``mines`` / ``cells``
#: 这类状态字段名，不允许出现生成、级联、邻接数或胜负推导。
FORBIDDEN_RULE_IDENTIFIERS = (
    "mulberry32",
    "Math.imul",
    "_flood",
    "buildNeighbors",
    "_build_neighbors",
    "_generate",
    "_install_mines",
    "mineLayout",
    "adj[",
    "countAdjacent",
    "neighbors[",
)


def _read(name: str) -> str:
    return (WEB_DIR / name).read_text(encoding="utf-8")


def test_web_files_exist() -> None:
    for name in ("index.html", "styles.css", "app.js"):
        path = WEB_DIR / name
        assert path.is_file(), f"缺少 web/{name}"
        assert path.stat().st_size > 0, f"web/{name} 为空"


def test_index_html_has_title_and_local_assets() -> None:
    html = _read("index.html")

    assert "<title>" in html
    assert "./styles.css" in html
    assert "./app.js" in html

    # 全局无外部地址：favicon 使用内联 data URI，字体/图标全部本地或内联。
    assert "http://" not in html
    assert "https://" not in html

    for target in re.findall(r'(?:src|href)="([^"]+)"', html):
        assert not re.match(r"(?:https?:)?//", target), f"外链资源：{target}"


def test_index_html_has_no_inline_script() -> None:
    html = _read("index.html")
    # 只允许带 src 的外链脚本，避免把规则写回页面内联脚本。
    assert re.search(r"<script(?=[^>]*\bsrc=)[^>]*>\s*</script>", html)


def test_app_js_has_no_rule_identifiers() -> None:
    source = _read("app.js")
    for identifier in FORBIDDEN_RULE_IDENTIFIERS:
        assert identifier not in source, f"app.js 出现了规则标识符：{identifier}"

    # 状态字段名是允许的（只渲染，不推导）。
    assert "mines" in source
    assert "cells" in source


def test_static_assets_are_served_with_correct_mime_types() -> None:
    client = TestClient(create_app())

    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].split(";")[0] == "text/html"
    assert "<title>" in index.text

    script = client.get("/app.js")
    assert script.status_code == 200
    assert script.headers["content-type"].split(";")[0] == "application/javascript"

    styles = client.get("/styles.css")
    assert styles.status_code == 200
    assert styles.headers["content-type"].split(";")[0] == "text/css"


def test_static_mount_does_not_shadow_api() -> None:
    client = TestClient(create_app())

    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_unknown_game_query_is_still_a_static_page() -> None:
    client = TestClient(create_app())

    response = client.get("/?game=does-not-exist")
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == "text/html"
    assert "扫雷小队" in response.text
