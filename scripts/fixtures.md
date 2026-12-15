# 黄金用例（tests/fixtures/prototype/episodes.json）

这份文件把 **原型 `prototype.html` 的实际行为** 冻结成 Python 必须复现的期望值。它是「JS 与 Python 规则漂移」的唯一硬约束。

## 来源

- 生成于 `prototype.html` 的 `window.MineBuddy` 接口（不是 Python 实现，避免自证）。
- 生成脚本：[`scripts/gen_fixtures.js`](gen_fixtures.js)。
- 生成时间、条数写在 JSON 顶部字段里。

## 结构

```jsonc
{
  "schemaVersion": 1,
  "generatedFrom": "prototype.html",
  "generatedAt": "…",
  "prngVectors": [ { "seed": 1, "outputs": [12 个 float] }, … ],
  "episodes": [
    {
      "name": "random-42",
      "seed": 42, "rows": 9, "cols": 9, "mines": 10,
      "minesLayout": [6, 14, 17, 18, …],       // 升序雷索引
      "actions": [ {"action": "reveal", "index": 40}, … ],
      "expected": {
        "cells": [ … ],                        // 终局（或最后一个动作后）的完整盘面
        "status": "won | lost | playing",
        "steps": 12, "flags": 3, "revealed": 40
      }
    }
  ],
  "traces": [
    {
      "name": "trace-9x9",
      "seed": 2026, "rows": 9, "cols": 9, "mines": 10,
      "minesLayout": [ … ],
      "steps": [
        {
          "action": {"action": "reveal", "index": 40},
          "ok": true, "code": null,
          "cells": [ … ], "status": "playing", "steps": 1, "flags": 0
        }
      ]
    }
  ]
}
```

## 约定

- `episodes[*].actions` 只包含**成功执行**的动作；按顺序回放。
- `episodes[*].expected` 是最后一个动作之后的状态；**不包含 `elapsedMs`**（计时不属于黄金用例）。
- `traces[*].steps` 记录每一步之后的状态；**最后一步可能是预期失败**（`ok: false` + `code`），用于覆盖错误码。
- `minesLayout` 是原型在首次 `reveal` 时生成的雷布局，用来单独验证 PRNG 与布雷算法是否逐位一致。

## 怎么用（Python 侧）

两类断言：

1. **生成一致性**：`Game(Config(rows, cols, mines), seed=seed)`，按顺序执行到第一个 `reveal`，比较 `game.mine_indices()` 与 `minesLayout`。
2. **规则回放**：`Game(Config(...), mines=minesLayout)`，按顺序执行全部动作，比较最终 `state()` 与 `expected`（traces 则逐 step 比较）。

## 什么时候重新生成

只在**规则变更**时（例如改级联、改插旗语义）：

1. 浏览器打开 `prototype.html`；
2. 执行下面这段（ego-browser 用法，或任何能跑页面脚本的方式）；
3. 覆盖 `tests/fixtures/prototype/episodes.json`，在 commit 里写清改了什么。

```js
// ego-browser nodejs
const fs = await import('node:fs/promises');
const base = '/Users/liujiatian/Desktop/code/minesweeper';
const task = await taskSpace(1);
const page = task.page('p1');
await page.goto('file://' + base + '/prototype.html');
await page.waitForTimeout(900);
const src = await fs.readFile(base + '/scripts/gen_fixtures.js', 'utf8');
const payload = await page.evaluate('(' + src + ')()');
await fs.writeFile(base + '/tests/fixtures/prototype/episodes.json', JSON.stringify(payload, null, 1) + '\n');
console.log(payload.episodes.length, payload.traces.length, payload.errors);
```

生成后检查 `payload.errors` 必须为空。
