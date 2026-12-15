#!/usr/bin/env bash
#
# 自包含 smoke 测试：
#   1. 在 127.0.0.1:8799 启动服务（uvicorn）；
#   2. 用 curl 创建一局 5×5 / 1 雷，按本地引擎算出的序列打完整一局（胜利）；
#   3. 校验 /docs、/openapi.json、DELETE 204 与删除后 404；
#   4. 退出时 trap 清理服务进程与临时日志。
#
# 用法：bash scripts/smoke.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HOST="127.0.0.1"
PORT="8799"
BASE="http://${HOST}:${PORT}"
LOG="$(mktemp "${TMPDIR:-/tmp}/minesweeper-smoke.XXXXXX.log")"
SERVER_PID=""

json_get() {
  # 从 stdin 的 JSON 里取点分路径，例如 game.id。
  python3 -c '
import json
import sys

data = json.load(sys.stdin)
for part in sys.argv[1].split("."):
    data = data[part]
print(data)
' "$1"
}

cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  if [[ "${status}" -ne 0 ]]; then
    echo "--- 服务日志（tail -n 80） ---" >&2
    tail -n 80 "${LOG}" >&2 || true
  fi
  rm -f "${LOG}"
  exit "${status}"
}
trap cleanup EXIT

# 先离线算出一局能赢的 reveal 序列；与 API 使用相同 seed / 规则。
TARGETS="$(
  uv run python - <<'PY'
from minesweeper.engine import Config, Game

game = Game(Config(rows=5, cols=5, mines=1), seed=7)
first = 0
assert game.reveal(first).ok
targets = [first]
mines = set(game.mine_indices())
for index in range(25):
    if game.is_over():
        break
    if index in mines or game.cells[index] != -1:
        continue
    result = game.reveal(index)
    assert result.ok, (index, result.code)
    targets.append(index)
assert game.status == "won", game.status
print(" ".join(str(index) for index in targets))
PY
)"

if [[ -z "${TARGETS}" ]]; then
  echo "无法生成测试动作序列。" >&2
  exit 1
fi

echo "启动服务：${BASE}"
uv run python -m minesweeper.cli --host "${HOST}" --port "${PORT}" \
  >"${LOG}" 2>&1 &
SERVER_PID=$!

# 等待 /api/health；最多约 10 秒。
for _ in {1..100}; do
  if curl -fsS --max-time 1 "${BASE}/api/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "服务进程提前退出。" >&2
    exit 1
  fi
  sleep 0.1
done

HEALTH="$(curl -fsS --max-time 2 "${BASE}/api/health")"
[[ "$(printf '%s' "${HEALTH}" | json_get ok)" == "True" ]]
[[ "$(printf '%s' "${HEALTH}" | json_get version)" == "0.1.0" ]]
echo "健康检查通过：${HEALTH}"

CREATE="$(curl -fsS -X POST "${BASE}/api/games" \
  -H 'Content-Type: application/json' \
  -d '{"rows":5,"cols":5,"mines":1,"seed":7}')"
GAME_ID="$(printf '%s' "${CREATE}" | json_get game.id)"
[[ "$(printf '%s' "${CREATE}" | json_get game.status)" == "idle" ]]
echo "创建会话：${GAME_ID}"

# 按预计算序列逐格 reveal；本地模拟保证不会命中已揭开格或雷。
STATUS="idle"
REVISION=0
for index in ${TARGETS}; do
  RESPONSE="$(curl -fsS -X POST "${BASE}/api/games/${GAME_ID}/actions" \
    -H 'Content-Type: application/json' \
    -d "{\"action\":\"reveal\",\"index\":${index}}")"
  [[ "$(printf '%s' "${RESPONSE}" | json_get ok)" == "True" ]]
  STATUS="$(printf '%s' "${RESPONSE}" | json_get game.status)"
  REVISION="$(printf '%s' "${RESPONSE}" | json_get game.revision)"
  if [[ "${STATUS}" == "won" ]]; then
    break
  fi
done

[[ "${STATUS}" == "won" ]] || {
  echo "预期胜利，实际状态：${STATUS}" >&2
  exit 1
}

FINAL="$(curl -fsS "${BASE}/api/games/${GAME_ID}")"
FINAL_STATUS="$(printf '%s' "${FINAL}" | json_get game.status)"
FINAL_STEPS="$(printf '%s' "${FINAL}" | json_get game.steps)"
FINAL_REVISION="$(printf '%s' "${FINAL}" | json_get game.revision)"
FINAL_REVEALED="$(printf '%s' "${FINAL}" | json_get game.revealed)"
FINAL_MINES_LEFT="$(printf '%s' "${FINAL}" | json_get game.minesLeft)"

[[ "${FINAL_STATUS}" == "won" ]]
[[ "${FINAL_STEPS}" -ge 2 ]]
[[ "${FINAL_REVISION}" -ge 2 ]]
[[ "${FINAL_REVEALED}" -eq 24 ]]
[[ "${FINAL_MINES_LEFT}" -eq 0 ]]
echo "完整一局胜利：steps=${FINAL_STEPS} revision=${FINAL_REVISION} revealed=${FINAL_REVEALED}"

# 静态资源 / API 文档。
curl -fsS "${BASE}/openapi.json" >/dev/null
curl -fsS "${BASE}/docs" >/dev/null
curl -fsS "${BASE}/" >/dev/null
echo "openapi / docs / root 可访问。"

# 删除后应 204，再 GET 应 404。
DELETE_CODE="$(curl -sS -o /dev/null -w '%{http_code}' \
  -X DELETE "${BASE}/api/games/${GAME_ID}")"
[[ "${DELETE_CODE}" == "204" ]]
GET_AFTER="$(curl -sS -o /dev/null -w '%{http_code}' \
  "${BASE}/api/games/${GAME_ID}")"
[[ "${GET_AFTER}" == "404" ]]
echo "DELETE=204，删除后 GET=404。"

echo "SMOKE OK"
