/* 在 prototype.html 页面里执行，导出黄金用例。
 *
 * 用法（开发机，一次性）：
 *   1. 浏览器打开 prototype.html
 *   2. 执行 scripts/fixtures.md 里的 ego-browser 命令，它会读取本文件并 eval
 *   3. 生成的 JSON 写入 tests/fixtures/prototype/episodes.json
 *
 * 注意：本文件必须在页面里运行，依赖 window.MineBuddy（原型导出的接口）。
 * 这份数据的唯一作用是把「原型的行为」冻结成 Python 侧必须复现的期望值。
 */
function generateFixtures() {
  var M = window.MineBuddy;
  var payload = { schemaVersion: 1, generatedFrom: 'prototype.html', generatedAt: new Date().toISOString(), episodes: [], traces: [], errors: [] };

  // 生成器自己的伪随机数（与游戏无关），保证每次生成的动作序列一致
  var lcg = 987654321;
  function rnd() {
    lcg = (Math.imul(lcg, 1664525) + 1013904223) & 0x7fffffff;
    return lcg / 0x80000000;
  }
  function pick(arr) { return arr[(rnd() * arr.length) | 0]; }

  function minesOf(g) {
    var out = [];
    for (var i = 0; i < g.n; i++) if (g.mine[i]) out.push(i);
    return out;
  }
  function snap() {
    var s = M.state();
    return { cells: s.cells, status: s.status, steps: s.steps, flags: s.flags, revealed: s.revealed };
  }
  function record(name, seed, rows, cols, mines, actions, g) {
    payload.episodes.push({
      name: name, seed: seed, rows: rows, cols: cols, mines: mines,
      minesLayout: g.generated ? minesOf(g) : [],
      actions: actions,
      expected: snap()
    });
  }

  // ---------- 20 局随机对局 ----------
  var seeds = [1, 2, 3, 5, 7, 11, 13, 17, 23, 29, 42, 57, 99, 123, 256, 777, 1024, 2026, 4096, 8191];
  for (var s = 0; s < seeds.length; s++) {
    var seed = seeds[s];
    M.newGame({ rows: 9, cols: 9, mines: 10, seed: seed });
    var g = M.game;
    var actions = [];
    var guard = 0;
    while (!g.isOver() && guard < 400) {
      var hidden = [];
      for (var i = 0; i < g.n; i++) if (g.cells[i] === -1) hidden.push(i);
      if (!hidden.length) break;
      var a = (hidden.length > 2 && rnd() < 0.18)
        ? { action: 'flag', index: pick(hidden) }
        : { action: 'reveal', index: pick(hidden) };
      var res = M.step(a);
      if (!res.ok) { payload.errors.push({ episode: 'random-' + seed, action: a, code: res.code }); break; }
      actions.push(a);
      guard++;
    }
    record('random-' + seed, seed, 9, 9, 10, actions, g);
  }

  // ---------- 定向场景 ----------

  // 1) 左上角首点：安全区被边界裁剪
  (function () {
    var seedVal = 42;
    M.newGame({ rows: 9, cols: 9, mines: 10, seed: seedVal });
    var g = M.game;
    var a = { action: 'reveal', index: 0 };
    M.step(a);
    record('corner-first', seedVal, 9, 9, 10, [a], g);
  })();

  // 2) chord 成功：周围旗数 == 数字，揭开其余安全邻格
  (function () {
    var seedVal = 1234;
    M.newGame({ rows: 9, cols: 9, mines: 10, seed: seedVal });
    var g = M.game;
    var actions = [];
    var first = { action: 'reveal', index: 40 };
    M.step(first); actions.push(first);

    var setup = null, tries = 0;
    while (!setup && tries < 60 && !g.isOver()) {
      for (var i = 0; i < g.n && !setup; i++) {
        var v = g.cells[i];
        if (v < 1 || v > 8) continue;
        var hid = g.nb[i].filter(function (j) { return g.cells[j] === -1; });
        var mineHid = hid.filter(function (j) { return g.mine[j]; });
        var safeHid = hid.filter(function (j) { return !g.mine[j]; });
        if (mineHid.length === v && safeHid.length >= 1) setup = { cell: i, mines: mineHid };
      }
      if (!setup) {
        var safe = [];
        for (var k = 0; k < g.n; k++) if (g.cells[k] === -1 && !g.mine[k]) safe.push(k);
        if (!safe.length) break;
        var rv = { action: 'reveal', index: safe[0] };
        M.step(rv); actions.push(rv);
        tries++;
      }
    }
    if (setup) {
      for (var m = 0; m < setup.mines.length; m++) {
        var f = { action: 'flag', index: setup.mines[m] };
        M.step(f); actions.push(f);
      }
      var c = { action: 'chord', index: setup.cell };
      M.step(c); actions.push(c);
    }
    record('chord-success', seedVal, 9, 9, 10, actions, g);
  })();

  // 3) 插错旗后踩雷：终局里出现 -3 与 -4
  (function () {
    var seedVal = 7;
    M.newGame({ rows: 9, cols: 9, mines: 10, seed: seedVal });
    var g = M.game;
    var actions = [];
    var a1 = { action: 'reveal', index: 40 };
    M.step(a1); actions.push(a1);
    var hid = [];
    for (var i = 0; i < g.n; i++) if (g.cells[i] === -1) hid.push(i);
    var wrong = null, mine = null;
    for (var k = 0; k < hid.length; k++) {
      if (!g.mine[hid[k]] && wrong === null) wrong = hid[k];
      if (g.mine[hid[k]] && mine === null) mine = hid[k];
    }
    if (wrong !== null) { var a2 = { action: 'flag', index: wrong }; M.step(a2); actions.push(a2); }
    if (mine !== null) { var a3 = { action: 'reveal', index: mine }; M.step(a3); actions.push(a3); }
    record('wrong-flag-loss', seedVal, 9, 9, 10, actions, g);
  })();

  // 4) 全清：胜利时自动补旗
  (function () {
    var seedVal = 777;
    M.newGame({ rows: 9, cols: 9, mines: 10, seed: seedVal });
    var g = M.game;
    var actions = [];
    var first = { action: 'reveal', index: 40 };
    M.step(first); actions.push(first);
    for (var i = 0; i < g.n; i++) {
      if (g.mine[i] || g.cells[i] !== -1) continue;
      var a = { action: 'reveal', index: i };
      M.step(a); actions.push(a);
      if (g.isOver()) break;
    }
    record('win-full-clear', seedVal, 9, 9, 10, actions, g);
  })();

  // 5) 高密度：5x5 / 16 雷（3x3 安全区刚好放得下）
  (function () {
    M.newGame({ rows: 5, cols: 5, mines: 16, seed: 99 });
    var g = M.game;
    var a = { action: 'reveal', index: 12 };
    M.step(a);
    record('dense-5x5-16', 99, 5, 5, 16, [a], g);
  })();

  // 6) 极限密度：5x5 / 24 雷（只能保证首格安全）
  (function () {
    M.newGame({ rows: 5, cols: 5, mines: 24, seed: 99 });
    var g = M.game;
    var a = { action: 'reveal', index: 12 };
    M.step(a);
    record('dense-5x5-24', 99, 5, 5, 24, [a], g);
  })();

  // ---------- 逐步 trace（每一步之后的完整状态） ----------
  // 动作是自适应的：只挑隐藏的安全格，保证 trace 真的能往下走；
  // 最后一步故意点已插旗的格子，覆盖 cell_flagged 错误码。
  function trace(name, cfg) {
    M.newGame(cfg);
    var g = M.game;
    var steps = [];
    function act(a) {
      var r = M.step(a);
      var s = M.state();
      steps.push({
        action: a, ok: r.ok, code: r.code,
        cells: s.cells, status: s.status, steps: s.steps, flags: s.flags
      });
      return r;
    }
    function hidden() {
      var out = [];
      for (var i = 0; i < g.n; i++) if (g.cells[i] === -1) out.push(i);
      return out;
    }
    function hiddenSafe() {
      var out = [];
      for (var i = 0; i < g.n; i++) if (g.cells[i] === -1 && !g.mine[i]) out.push(i);
      return out;
    }

    act({ action: 'reveal', index: cfg.center });
    var safe = hiddenSafe();
    if (safe.length) act({ action: 'reveal', index: safe[0] });
    safe = hiddenSafe();
    var flagged = null;
    if (safe.length) {
      flagged = safe[safe.length - 1];
      act({ action: 'flag', index: flagged });
    }
    safe = hiddenSafe();
    if (safe.length) act({ action: 'reveal', index: safe[0] });
    if (flagged !== null) act({ action: 'reveal', index: flagged }); // 预期 cell_flagged

    payload.traces.push({
      name: name, seed: cfg.seed, rows: cfg.rows, cols: cfg.cols, mines: cfg.mines,
      minesLayout: minesOf(g), steps: steps
    });
  }

  trace('trace-5x5', { rows: 5, cols: 5, mines: 5, seed: 5, center: 12 });
  trace('trace-9x9', { rows: 9, cols: 9, mines: 10, seed: 2026, center: 40 });

  // ---------- PRNG 向量（与原型同一份 mulberry32） ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  payload.prngVectors = [1, 42, 123456789].map(function (seed) {
    var rng = mulberry32(seed);
    var out = [];
    for (var i = 0; i < 12; i++) out.push(rng());
    return { seed: seed, outputs: out };
  });

  return payload;
}
