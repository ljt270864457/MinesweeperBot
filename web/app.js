(function () {
  'use strict';

  /* ============================================================
     扫雷小队 · 瘦客户端
     ------------------------------------------------------------
     本文件只做两件事：把服务端返回的完整状态画出来，把用户的
     意图发出去。棋盘尺寸、格子内容、步数、用时、胜负全部以
     /api/games 与 /ws/games 的响应为准；这里没有、也不允许有
     任何生成雷布局或推导格子内容的代码。
     ============================================================ */

  /* 契约 §1 的格子编码与视觉常量；仅用于选择样式，不推导任何内容。 */
  var HIDDEN = -1;
  var FLAG = -2;
  var MINE = -3;
  var WRONG = -4;

  var GAP = 5;
  var LONG_PRESS_MS = 320;
  var RECONNECT_DELAYS = [500, 1000, 2000, 4000, 8000];

  var PRESETS = {
    beginner: { rows: 9, cols: 9, mines: 10 },
    medium: { rows: 16, cols: 16, mines: 40 },
    expert: { rows: 16, cols: 30, mines: 99 }
  };

  /* ============================================================
     小工具
     ============================================================ */

  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function nowMs() {
    return (typeof performance !== 'undefined' && performance.now)
      ? performance.now()
      : Date.now();
  }

  function fmtTime(ms) {
    var total = Math.max(0, Math.floor((Number(ms) || 0) / 1000));
    var minutes = Math.floor(total / 60);
    var seconds = total % 60;
    return String(minutes).padStart(2, '0') + ':' + String(seconds).padStart(2, '0');
  }

  function finished(status) {
    return status === 'won' || status === 'lost';
  }

  /** 契约 §10：playing 时用 elapsedMs + (Date.now() - serverTimeMs) 插值。 */
  function displayElapsed(game) {
    if (!game) return 0;
    if (game.status === 'playing' && typeof game.serverTimeMs === 'number') {
      return game.elapsedMs + Math.max(0, Date.now() - game.serverTimeMs);
    }
    return game.elapsedMs || 0;
  }

  function presetFor(config) {
    var keys = Object.keys(PRESETS);
    for (var i = 0; i < keys.length; i++) {
      var preset = PRESETS[keys[i]];
      if (preset.rows === config.rows && preset.cols === config.cols && preset.mines === config.mines) {
        return keys[i];
      }
    }
    return 'custom';
  }

  function checkConfig(rows, cols, mines) {
    if (!Number.isFinite(rows) || !Number.isFinite(cols)) return '行和列都要填数字。';
    if (rows < 5 || rows > 40 || cols < 5 || cols > 40) return '行和列都填 5 到 40。';
    var total = rows * cols;
    if (!Number.isFinite(mines) || mines < 1) return '至少放 1 颗雷。';
    if (mines > total - 1) return rows + '×' + cols + ' 最多放 ' + (total - 1) + ' 颗雷。';
    return null;
  }

  /* ============================================================
     DOM
     ============================================================ */

  var DOM = {
    board: $('#board'),
    well: $('#well'),
    mascot: $('#mascot'),
    time: $('#g-time'),
    steps: $('#g-steps'),
    mines: $('#g-mines'),
    net: $('#net'),
    reset: $('#reset'),
    levels: $('#levels'),
    drawer: $('#drawer'),
    err: $('#err'),
    inRows: $('#in-rows'),
    inCols: $('#in-cols'),
    inMines: $('#in-mines'),
    startCustom: $('#startCustom'),
    size: $('#size'),
    robot: $('#robot'),
    scrim: $('#scrim'),
    rTitle: $('#r-title'),
    rSub: $('#r-sub'),
    rAgain: $('#r-again'),
    rSame: $('#r-same'),
    notice: $('#notice'),
    nTitle: $('#n-title'),
    nSub: $('#n-sub'),
    nAction: $('#n-action'),
    confetti: $('#confetti')
  };

  var S = {
    game: null,
    cells: [],
    size: 46,
    preset: 'beginner',
    config: { rows: 9, cols: 9, mines: 10 },
    busy: false,
    creating: false,
    focus: 0,
    lastTime: '',
    lastFlagAt: -1e9,
    hitIndex: -1,
    resultTimer: null,
    resultScheduledRevision: null,
    resultDismissedRevision: null,
    endEffectRevision: null,
    dealTimer: null,
    confettiTimer: null,
    socket: null,
    connectionToken: 0,
    reconnectTimer: null,
    reconnectAttempt: 0,
    noticeAction: null,
    robot: false,
    robotPending: false,
    robotRequest: 0,
    robotHintTimer: null
  };

  /* ============================================================
     网络：只发意图、只收完整状态
     ============================================================ */

  function requestJson(path, options) {
    return fetch(path, options).then(function (response) {
      return response.json().catch(function () {
        return null;
      }).then(function (body) {
        if (!response.ok) {
          var info = (body && body.error) ? body.error : {};
          var error = new Error(info.message || ('请求失败（HTTP ' + response.status + '）。'));
          error.status = response.status;
          error.code = info.code || 'http_error';
          throw error;
        }
        return body;
      });
    }, function () {
      var networkError = new Error('无法连接服务。');
      networkError.network = true;
      throw networkError;
    });
  }

  function createGameRequest(config, seed) {
    var payload = {
      rows: config.rows,
      cols: config.cols,
      mines: config.mines
    };
    if (seed !== null && seed !== undefined) payload.seed = seed;
    return requestJson('/api/games', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
  }

  function getGameRequest(gameId) {
    return requestJson('/api/games/' + encodeURIComponent(gameId), {
      method: 'GET',
      cache: 'no-store'
    });
  }

  function postActionRequest(gameId, action, index, revision) {
    return requestJson('/api/games/' + encodeURIComponent(gameId) + '/actions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: action, index: index, ifRevision: revision })
    });
  }

  function startAutoplayRequest(gameId) {
    return requestJson('/api/games/' + encodeURIComponent(gameId) + '/autoplay', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ strategy: 'auto', speedMs: 300 })
    });
  }

  function stopAutoplayRequest(gameId) {
    return requestJson('/api/games/' + encodeURIComponent(gameId) + '/autoplay', {
      method: 'DELETE'
    });
  }

  /* ============================================================
     状态条 / 弹窗 / 请求锁
     ============================================================ */

  function setNet(text, offline) {
    if (!text) {
      DOM.net.hidden = true;
      DOM.net.textContent = '';
      DOM.net.className = 'net';
      return;
    }
    DOM.net.hidden = false;
    DOM.net.textContent = text;
    DOM.net.className = 'net' + (offline ? ' offline' : '');
  }

  function setBusy(value) {
    S.busy = !!value;
    DOM.board.setAttribute('aria-busy', S.busy ? 'true' : 'false');
  }

  function showNotice(title, detail, actionLabel, action) {
    DOM.nTitle.textContent = title;
    DOM.nSub.textContent = detail || '';
    DOM.nAction.textContent = actionLabel;
    S.noticeAction = action || null;
    DOM.notice.hidden = false;
    DOM.nAction.focus();
  }

  function hideNotice() {
    DOM.notice.hidden = true;
    S.noticeAction = null;
  }

  function showMissingGame() {
    closeSocket();
    S.game = null;
    if (robotEngaged()) clearRobotState();
    setBusy(false);
    setNet('');
    clearResultArtifacts();
    showNotice(
      '这一局不在了。',
      '服务端没有这个会话，可能已经过期或被删除。',
      '开始新局',
      function () {
        hideNotice();
        startNewGame({ rows: 9, cols: 9, mines: 10 }, { preset: 'beginner' });
      }
    );
  }

  function showServiceUnavailable(detail, retry) {
    showNotice('连不上服务。', detail, '重试', function () {
      hideNotice();
      if (typeof retry === 'function') retry();
    });
    setBusy(true);
    setNet('服务不可达，正在等待恢复…', 'offline');
  }

  function showConfigInvalid(error) {
    showNotice(
      '配置不合法。',
      (error && error.message) ? error.message : '棋盘配置不合法。',
      '用默认配置',
      function () {
        hideNotice();
        startNewGame({ rows: 9, cols: 9, mines: 10 }, { preset: 'beginner' });
      }
    );
  }

  /* ============================================================
     机器人试玩：只发 autoplay 意图，规则全部在服务端
     ============================================================ */

  function robotHint(text) {
    setNet(text);
    clearTimeout(S.robotHintTimer);
    S.robotHintTimer = setTimeout(function () {
      S.robotHintTimer = null;
      if (DOM.net.classList.contains('offline')) return;
      if (DOM.net.textContent === text) setNet('');
    }, 3600);
  }

  function robotErrorMessage(error) {
    if (error && error.code === 'game_over') return '这局已经结束了。';
    if (error && error.code === 'unknown_game') return '这一局不在了。';
    if (error && error.network) return '连不上服务，机器人没能启动。';
    return '机器人没能启动，请稍后再试。';
  }

  function robotEngaged() {
    return S.robot || S.robotPending;
  }

  function setRobotRunning(running, autoplayInfo) {
    S.robot = !!running;
    S.robotPending = false;
    if (running) {
      var strat = autoplayInfo && autoplayInfo.strategy;
      if (strat === 'dqn') {
        DOM.robot.textContent = '停下（DQN 试玩中）';
      } else if (strat === 'rule') {
        DOM.robot.textContent = '停下（规则试玩中）';
      } else {
        DOM.robot.textContent = '让机器人停下';
      }
    } else {
      DOM.robot.textContent = '让机器人试玩';
    }
    if (!running) setBusy(false);
  }

  function clearRobotState() {
    S.robotRequest += 1;
    setRobotRunning(false);
  }

  /** 新局/终局前调用：先把旧会话的 autoplay DELETE 掉，再继续。 */
  function cleanupRobot() {
    var gameId = S.game ? S.game.id : null;
    var engaged = robotEngaged();
    clearRobotState();
    if (!engaged || !gameId) return Promise.resolve();
    return stopAutoplayRequest(gameId).catch(function () {
      return null;
    });
  }

  function startRobot() {
    if (S.creating) return;
    if (!S.game) {
      robotHint('还没有可以试玩的局面。');
      return;
    }
    if (finished(S.game.status)) {
      robotHint('这局已经结束了。');
      return;
    }
    if (S.busy) {
      robotHint('先等当前操作完成。');
      return;
    }

    var gameId = S.game.id;
    var token = ++S.robotRequest;
    S.robotPending = true;
    setBusy(true);

    startAutoplayRequest(gameId).then(function (data) {
      if (token !== S.robotRequest) {
        stopAutoplayRequest(gameId).catch(function () {});
        return;
      }
      if (!S.game || S.game.id !== gameId || finished(S.game.status)) {
        stopAutoplayRequest(gameId).catch(function () {});
        setRobotRunning(false);
        return;
      }
      setRobotRunning(true, data);
    }, function (error) {
      if (token !== S.robotRequest) return;
      setRobotRunning(false);
      robotHint(robotErrorMessage(error));
    });
  }

  function stopRobot() {
    var gameId = S.game ? S.game.id : null;
    var engaged = robotEngaged();
    clearRobotState();
    if (!engaged || !gameId) return;
    stopAutoplayRequest(gameId).catch(function (error) {
      robotHint(robotErrorMessage(error));
    });
  }

  /**
   * 以服务端 `game.autoplay` 为准同步按钮与锁盘状态。
   * 这样 watch.py / 其他页面在外部启动的演示也能被正确围观；
   * 终局时无论字段是否已清空都一律复位。
   */
  function syncRobotFromGame(game, nowOver) {
    if (nowOver) {
      if (robotEngaged()) clearRobotState();
      return;
    }
    if (game.autoplay) {
      setRobotRunning(true, game.autoplay);
      setBusy(true);
      return;
    }
    // 本地刚发出启动请求、还没拿到响应时，先不因旧状态复位。
    if (S.robotPending) return;
    if (S.robot) setRobotRunning(false);
  }

  /* ============================================================
     绘制：所有内容都直接来自 S.game.cells
     ============================================================ */

  function buildBoard(game) {
    DOM.board.style.setProperty('--cols', game.cols);
    DOM.board.innerHTML = '';
    S.cells = [];

    var fragment = document.createDocumentFragment();
    var centerRow = (game.rows - 1) / 2;
    var centerCol = (game.cols - 1) / 2;
    var total = game.rows * game.cols;

    for (var i = 0; i < total; i++) {
      var row = Math.floor(i / game.cols);
      var col = i % game.cols;
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'cell';
      button.dataset.i = String(i);
      button.tabIndex = -1;
      button.style.setProperty('--i', Math.abs(row - centerRow) + Math.abs(col - centerCol));
      fragment.appendChild(button);
      S.cells.push(button);
    }

    DOM.board.appendChild(fragment);
    S.cells[0].tabIndex = 0;
    S.focus = 0;
  }

  function markHtml(kind) {
    return '<svg class="mark" aria-hidden="true"><use href="#i-' + kind + '"></use></svg>';
  }

  function cellLabel(index, value) {
    var game = S.game;
    var row = Math.floor(index / game.cols) + 1;
    var col = (index % game.cols) + 1;
    var head = '第 ' + row + ' 行第 ' + col + ' 列，';
    if (value >= 0 && value <= 8) return head + '数字 ' + value;
    if (value === FLAG) return head + '插旗';
    if (value === MINE) return head + '雷';
    if (value === WRONG) return head + '插错的旗';
    return head + '未揭开';
  }

  function paint(index, hitIndex) {
    var game = S.game;
    var element = S.cells[index];
    if (!game || !element) return;

    var value = game.cells[index];
    element.className = 'cell';
    element.removeAttribute('data-n');
    element.innerHTML = '';

    if (value >= 0 && value <= 8) {
      element.classList.add('open');
      if (value > 0) {
        element.textContent = String(value);
        element.dataset.n = String(value);
      }
    } else if (value === FLAG) {
      element.classList.add('flag');
      element.innerHTML = markHtml('flag');
    } else if (value === MINE) {
      element.classList.add('mine');
      if (index === hitIndex) element.classList.add('hit');
      element.innerHTML = markHtml('mine');
    } else if (value === WRONG) {
      element.classList.add('wrong');
      element.innerHTML = markHtml('flag');
    }

    element.setAttribute('aria-label', cellLabel(index, value));
  }

  function paintAll(hitIndex) {
    if (!S.game) return;
    var total = S.game.rows * S.game.cols;
    for (var i = 0; i < total; i++) paint(i, hitIndex);
  }

  function setRoving(index) {
    S.focus = index;
    for (var i = 0; i < S.cells.length; i++) {
      S.cells[i].tabIndex = (i === index) ? 0 : -1;
    }
  }

  function focusBoard() {
    var element = S.cells[S.focus] || S.cells[0];
    if (element) element.focus();
  }

  function nudge(index) {
    var element = S.cells[index];
    if (!element) return;
    element.classList.remove('no');
    void element.offsetWidth;
    element.classList.add('no');
    setTimeout(function () {
      element.classList.remove('no');
    }, 300);
  }

  function cellsDiffer(previous, next) {
    if (!previous || previous.length !== next.length) return true;
    for (var i = 0; i < next.length; i++) {
      if (previous[i] !== next[i]) return true;
    }
    return false;
  }

  function setFace(name) {
    if (DOM.mascot.dataset.face !== name) DOM.mascot.dataset.face = name;
  }

  function updateHud(bump) {
    var game = S.game;
    if (!game) return;

    var timeText = fmtTime(displayElapsed(game));
    if (timeText !== S.lastTime) {
      DOM.time.textContent = timeText;
      S.lastTime = timeText;
    }

    var stepsText = String(game.steps);
    if (DOM.steps.textContent !== stepsText) {
      DOM.steps.textContent = stepsText;
      if (bump) {
        var gauge = DOM.steps.parentNode;
        gauge.classList.remove('tick');
        void gauge.offsetWidth;
        gauge.classList.add('tick');
      }
    }

    var minesText = String(game.minesLeft);
    if (DOM.mines.dataset.value !== minesText) {
      DOM.mines.textContent = minesText;
      var unit = document.createElement('em');
      unit.textContent = '颗雷';
      DOM.mines.appendChild(unit);
      DOM.mines.dataset.value = minesText;
    }
  }

  function fitCell() {
    if (!S.game) return;
    var available = Math.min(window.innerWidth - 40, 900) - 24;
    var cell = Math.floor((available - (S.game.cols - 1) * GAP) / S.game.cols);
    cell = Math.min(cell, S.size);
    if (cell < 18) cell = 18;
    DOM.board.style.setProperty('--cell', cell + 'px');
  }

  function deal() {
    DOM.board.classList.remove('dealing');
    void DOM.board.offsetWidth;
    DOM.board.classList.add('dealing');
    clearTimeout(S.dealTimer);
    S.dealTimer = setTimeout(function () {
      DOM.board.classList.remove('dealing');
    }, 1500);
  }

  function shakeWell() {
    DOM.well.classList.remove('boom');
    void DOM.well.offsetWidth;
    DOM.well.classList.add('boom');
    setTimeout(function () {
      DOM.well.classList.remove('boom');
    }, 520);
  }

  function animateUpdate(previousCells, nextCells, options) {
    var items = [];
    var i;

    if (options.newly && options.newly.length) {
      for (i = 0; i < options.newly.length; i++) {
        var item = options.newly[i];
        var value = nextCells[item.index];
        if (value >= 0 && value <= 8) {
          items.push({ index: item.index, depth: item.depth || 0 });
        }
      }
    } else if (previousCells) {
      for (i = 0; i < nextCells.length; i++) {
        if (previousCells[i] !== nextCells[i] && nextCells[i] >= 0 && nextCells[i] <= 8) {
          items.push({ index: i, depth: Math.min(items.length, 10) });
        }
      }
    }

    for (i = 0; i < items.length; i++) {
      (function (entry) {
        var element = S.cells[entry.index];
        if (!element) return;
        var depth = Math.min(entry.depth, 12);
        element.style.setProperty('--d', depth);
        element.classList.add('pop');
        setTimeout(function () {
          element.classList.remove('pop');
        }, 260 + depth * 16);
      })(items[i]);
    }
  }

  /* ============================================================
     结果牌与动效
     ============================================================ */

  function clearResultArtifacts() {
    clearTimeout(S.resultTimer);
    S.resultTimer = null;
    S.resultScheduledRevision = null;
    S.resultDismissedRevision = null;
    S.endEffectRevision = null;
    DOM.scrim.hidden = true;
    DOM.confetti.innerHTML = '';
    DOM.well.classList.remove('boom');
  }

  function renderResult(game) {
    var win = game.status === 'won';
    var seconds = displayElapsed(game) / 1000;
    var took = seconds < 1 ? '不到 1 秒' : Math.round(seconds) + ' 秒';

    DOM.rTitle.textContent = win ? '全清！' : '踩到雷了。';
    DOM.rSub.textContent = win
      ? game.rows + '×' + game.cols + '，' + game.steps + ' 步，用了' + took + '。'
      : '这局用了' + took + '，走了 ' + game.steps + ' 步。';
    DOM.rSame.disabled = (game.seed === null || game.seed === undefined);
    DOM.scrim.hidden = false;
    DOM.rAgain.focus();
  }

  function maybeShowResult(game, instant) {
    if (!finished(game.status)) return;
    if (S.resultDismissedRevision === game.revision) return;
    if (S.resultScheduledRevision === game.revision) return;

    S.resultScheduledRevision = game.revision;
    clearTimeout(S.resultTimer);
    S.resultTimer = setTimeout(function () {
      S.resultTimer = null;
      if (!S.game || S.game.id !== game.id || !finished(S.game.status)) return;
      if (S.resultDismissedRevision === S.game.revision) return;
      renderResult(S.game);
    }, instant ? 0 : (game.status === 'won' ? 240 : 440));
  }

  function burst() {
    if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    var colors = ['#FFD37A', '#F2545B', '#9BE3C8', '#C9B6FF', '#8FD0FF', '#FFF8EC'];
    var fragment = document.createDocumentFragment();
    for (var i = 0; i < 28; i++) {
      var piece = document.createElement('i');
      piece.style.left = (Math.random() * 100) + 'vw';
      piece.style.background = colors[i % colors.length];
      piece.style.animationDelay = (Math.random() * 0.45) + 's';
      piece.style.animationDuration = (1.7 + Math.random() * 0.9) + 's';
      piece.style.transform = 'rotate(' + ((Math.random() * 90) | 0) + 'deg)';
      fragment.appendChild(piece);
    }
    DOM.confetti.innerHTML = '';
    DOM.confetti.appendChild(fragment);
    clearTimeout(S.confettiTimer);
    S.confettiTimer = setTimeout(function () {
      DOM.confetti.innerHTML = '';
    }, 3200);
  }

  /* ============================================================
     把一次服务端完整状态落到界面上
     ============================================================ */

  function applyGame(game, options) {
    options = options || {};

    var previous = S.game;
    var sameGame = !!previous && previous.id === game.id;
    if (sameGame && previous.revision > game.revision) return;

    var previousStatus = previous ? previous.status : null;
    var previousCells = previous ? previous.cells : null;
    var layoutChanged = !sameGame
      || previous.rows !== game.rows
      || previous.cols !== game.cols
      || previous.cells.length !== game.cells.length;
    var changed = layoutChanged || cellsDiffer(previousCells, game.cells);
    var wasOver = previous ? finished(previousStatus) : false;
    var nowOver = finished(game.status);
    var suppliedHit = (typeof options.hitIndex === 'number' && options.hitIndex >= 0)
      ? options.hitIndex
      : -1;

    if (suppliedHit >= 0) S.hitIndex = suppliedHit;
    if (!sameGame) S.hitIndex = suppliedHit;
    var hitIndex = S.hitIndex;

    S.game = game;
    document.body.dataset.gameId = game.id;
    document.body.dataset.revision = String(game.revision);

    if (layoutChanged) {
      buildBoard(game);
      fitCell();
      paintAll(hitIndex);
      deal();
    } else if (changed) {
      paintAll(hitIndex);
      animateUpdate(previousCells, game.cells, options);
    } else if (hitIndex >= 0 && game.status === 'lost') {
      paint(hitIndex, hitIndex);
    }

    updateHud(true);

    if (options.fromAction) {
      setFace(game.status === 'lost' ? 'boom' : game.status === 'won' ? 'win' : 'play');
    } else if (!sameGame) {
      setFace(game.status === 'playing' ? 'play'
        : game.status === 'won' ? 'win'
          : game.status === 'lost' ? 'boom' : 'idle');
    } else if (game.status === 'playing') {
      setFace('play');
    } else if (game.status === 'won') {
      setFace('win');
    } else if (game.status === 'lost') {
      setFace('boom');
    }

    if (!sameGame) {
      clearResultArtifacts();
      if (nowOver) maybeShowResult(game, true);
    } else {
      var justOver = !wasOver && nowOver;
      if (justOver && S.endEffectRevision !== game.revision) {
        S.endEffectRevision = game.revision;
        if (game.status === 'won') burst();
        else shakeWell();
      }
      if (nowOver) maybeShowResult(game, !!options.instantResult);
    }

    syncRobotFromGame(game, nowOver);
  }

  /* ============================================================
     动作
     ============================================================ */

  function canAct() {
    return !!S.game && !S.busy && !S.creating && !finished(S.game.status);
  }

  function hitFromNewly(newly, game) {
    if (!newly || game.status !== 'lost') return -1;
    for (var i = 0; i < newly.length; i++) {
      if (newly[i].count === -1) return newly[i].index;
    }
    return -1;
  }

  function handleActivate(index) {
    if (!canAct()) return;
    var value = S.game.cells[index];
    var action = (value >= 0 && value <= 8) ? 'chord' : 'reveal';
    sendAction(action, index);
  }

  function sendAction(action, index) {
    if (!canAct()) return;

    var gameId = S.game.id;
    var revision = S.game.revision;
    setBusy(true);

    postActionRequest(gameId, action, index, revision).then(function (body) {
      if (S.game && S.game.id === gameId) {
        applyGame(body.game, {
          newly: body.newly,
          hitIndex: hitFromNewly(body.newly, body.game),
          fromAction: true
        });
      }
      setBusy(false);
    }, function (error) {
      if (S.game && S.game.id === gameId) {
        if (error.code === 'stale_revision' || error.code === 'game_over') {
          resync(gameId, S.connectionToken);
        } else if (error.code === 'unknown_game') {
          showMissingGame();
          return;
        } else {
          nudge(index);
          if (error.network || error.status >= 500) {
            setNet('服务暂时没有响应，正在等待重连…', 'offline');
          }
        }
      }
      setBusy(false);
    });
  }

  function resync(gameId, token) {
    return getGameRequest(gameId).then(function (body) {
      if (token !== S.connectionToken) return;
      if (!S.game || S.game.id !== gameId) return;
      applyGame(body.game, {});
    }, function (error) {
      if (token !== S.connectionToken) return;
      if (error.status === 404) showMissingGame();
    });
  }

  /* ============================================================
     WebSocket：断线指数退避；重连前先 GET 一次全量
     ============================================================ */

  function closeSocket() {
    S.connectionToken += 1;
    clearTimeout(S.reconnectTimer);
    S.reconnectTimer = null;
    if (S.socket) {
      var socket = S.socket;
      S.socket = null;
      try {
        socket.close();
      } catch (error) {
        /* 已经关闭 */
      }
    }
  }

  function connectSocket(gameId) {
    closeSocket();
    var token = S.connectionToken;
    var protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    var url = protocol + '//' + window.location.host + '/ws/games/' + encodeURIComponent(gameId);
    var socket;

    try {
      socket = new WebSocket(url);
    } catch (error) {
      scheduleReconnect(gameId, token);
      return;
    }

    S.socket = socket;

    socket.addEventListener('open', function () {
      if (token !== S.connectionToken) return;
      S.reconnectAttempt = 0;
      setNet('');
    });

    socket.addEventListener('message', function (event) {
      if (token !== S.connectionToken) return;
      var message;
      try {
        message = JSON.parse(event.data);
      } catch (error) {
        return;
      }
      if (message && message.type === 'game' && message.game) {
        applyGame(message.game, {});
      }
    });

    socket.addEventListener('close', function () {
      if (token !== S.connectionToken) return;
      S.socket = null;
      scheduleReconnect(gameId, token);
    });

    socket.addEventListener('error', function () {
      /* close 事件会跟着触发，统一在那里退避重连 */
    });
  }

  function scheduleReconnect(gameId, token) {
    if (token !== S.connectionToken) return;
    if (!S.game || S.game.id !== gameId) return;
    if (S.reconnectTimer) return;

    var attempt = S.reconnectAttempt;
    S.reconnectAttempt += 1;
    var delay = RECONNECT_DELAYS[Math.min(attempt, RECONNECT_DELAYS.length - 1)];
    setNet('连接断开了，' + Math.max(1, Math.ceil(delay / 1000)) + ' 秒后重连…', 'offline');

    S.reconnectTimer = setTimeout(function () {
      S.reconnectTimer = null;
      if (token !== S.connectionToken) return;
      if (!S.game || S.game.id !== gameId) return;
      resyncBeforeReconnect(gameId, token);
    }, delay);
  }

  function resyncBeforeReconnect(gameId, token) {
    if (token !== S.connectionToken) return;
    setNet('正在重新连接…', 'offline');

    getGameRequest(gameId).then(function (body) {
      if (token !== S.connectionToken) return;
      applyGame(body.game, {});
      connectSocket(gameId);
    }, function (error) {
      if (token !== S.connectionToken) return;
      if (error.status === 404) {
        showMissingGame();
        return;
      }
      scheduleReconnect(gameId, token);
    });
  }

  /* ============================================================
     开局 / 设置
     ============================================================ */

  function syncControls() {
    var buttons = DOM.levels.querySelectorAll('.lv');
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].classList.toggle('active', buttons[i].dataset.lv === S.preset);
    }
    DOM.inRows.value = String(S.config.rows);
    DOM.inCols.value = String(S.config.cols);
    DOM.inMines.value = String(S.config.mines);
  }

  function setPresetActive(level) {
    var buttons = DOM.levels.querySelectorAll('.lv');
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].classList.toggle('active', buttons[i].dataset.lv === level);
    }
  }

  function intParam(raw, fallback) {
    if (raw === null || raw === undefined || raw === '') return fallback;
    var value = Number(raw);
    return Number.isInteger(value) ? value : fallback;
  }

  function readUrlParams() {
    var params = new URLSearchParams(window.location.search);
    var config = {
      rows: intParam(params.get('rows'), 9),
      cols: intParam(params.get('cols'), 9),
      mines: intParam(params.get('mines'), 10)
    };
    var seedValue = intParam(params.get('seed'), null);
    var seed = (seedValue !== null && seedValue >= 0 && seedValue <= 0x7fffffff) ? seedValue : null;
    return {
      gameId: params.get('game') || null,
      config: config,
      seed: seed
    };
  }

  function boot() {
    var params = readUrlParams();
    S.config = params.config;
    S.preset = presetFor(params.config);
    syncControls();

    if (params.gameId) {
      connectExisting(params.gameId);
    } else {
      createFirstGame(params.config, params.seed);
    }
  }

  function connectExisting(gameId) {
    getGameRequest(gameId).then(function (body) {
      var game = body.game;
      S.config = { rows: game.rows, cols: game.cols, mines: game.mines };
      S.preset = presetFor(S.config);
      syncControls();
      hideNotice();
      setBusy(false);
      setNet('');
      applyGame(game, { instantResult: true });
      connectSocket(game.id);
    }, function (error) {
      if (error.status === 404) {
        showMissingGame();
        return;
      }
      showServiceUnavailable('请确认服务已启动：uv run minesweeper。', boot);
    });
  }

  function createFirstGame(config, seed) {
    S.creating = true;
    setBusy(true);

    createGameRequest(config, seed).then(function (body) {
      S.creating = false;
      var game = body.game;
      S.config = { rows: game.rows, cols: game.cols, mines: game.mines };
      S.preset = presetFor(S.config);
      syncControls();
      hideNotice();
      setBusy(false);
      setNet('');
      applyGame(game, {});
      connectSocket(game.id);
    }, function (error) {
      S.creating = false;
      if (error.status === 422) {
        setBusy(false);
        showConfigInvalid(error);
        return;
      }
      showServiceUnavailable('请确认服务已启动：uv run minesweeper。', boot);
    });
  }

  function startNewGame(config, options) {
    options = options || {};
    if (S.creating) return;

    // 「再来一局 / 同一盘再玩 / 换档位」：先停掉旧会话的机器人，再继续。
    var cleanup = cleanupRobot();
    S.creating = true;
    setBusy(true);
    hideNotice();
    setNet('');

    var seed = (config.seed === null || config.seed === undefined) ? null : config.seed;

    cleanup.then(function () {
      return createGameRequest(config, seed);
    }).then(function (body) {
      S.creating = false;
      var game = body.game;
      // 只有新局创建成功才拆掉旧局；422 等失败时旧局和 WS 保持原样。
      clearResultArtifacts();
      closeSocket();
      S.config = { rows: game.rows, cols: game.cols, mines: game.mines };
      S.preset = options.preset || presetFor(S.config);
      syncControls();
      if (options.closeDrawer) DOM.drawer.hidden = true;
      if (options.clearDrawerError) DOM.err.textContent = '';
      applyGame(game, {});
      setBusy(false);
      connectSocket(game.id);
    }, function (error) {
      S.creating = false;
      if (error.status === 422) {
        setBusy(false);
        if (typeof options.onError === 'function') {
          DOM.drawer.hidden = false;
          options.onError(error.message || '棋盘配置不合法。');
        } else {
          showConfigInvalid(error);
        }
        return;
      }
      showServiceUnavailable('服务暂时不可达，请稍后重试。', function () {
        startNewGame(config, options);
      });
    });
  }

  /* ============================================================
     输入：点击 / 右键 / 触屏长按 / 键盘
     ============================================================ */

  DOM.board.addEventListener('click', function (event) {
    var element = event.target.closest('.cell');
    if (!element) return;
    if (nowMs() - S.lastFlagAt < 500) return;

    var index = Number(element.dataset.i);
    setRoving(index);
    handleActivate(index);
  });

  DOM.board.addEventListener('contextmenu', function (event) {
    var element = event.target.closest('.cell');
    if (!element) return;
    event.preventDefault();
    clearPress();
    if (nowMs() - S.lastFlagAt < 500) return;
    S.lastFlagAt = nowMs();
    setRoving(Number(element.dataset.i));
    sendAction('flag', Number(element.dataset.i));
  });

  DOM.board.addEventListener('keydown', function (event) {
    var element = event.target.closest('.cell');
    if (!element || !S.game) return;

    var game = S.game;
    var index = Number(element.dataset.i);
    var row = Math.floor(index / game.cols);
    var col = index % game.cols;
    var key = event.key;

    if (key === 'ArrowUp' || key === 'ArrowDown' || key === 'ArrowLeft' || key === 'ArrowRight') {
      event.preventDefault();
      if (key === 'ArrowUp') row = Math.max(0, row - 1);
      if (key === 'ArrowDown') row = Math.min(game.rows - 1, row + 1);
      if (key === 'ArrowLeft') col = Math.max(0, col - 1);
      if (key === 'ArrowRight') col = Math.min(game.cols - 1, col + 1);
      var next = row * game.cols + col;
      setRoving(next);
      S.cells[next].focus();
      return;
    }

    if (key === 'Enter' || key === ' ') {
      event.preventDefault();
      handleActivate(index);
      return;
    }

    if (key === 'f' || key === 'F') {
      event.preventDefault();
      if (nowMs() - S.lastFlagAt < 500) return;
      S.lastFlagAt = nowMs();
      sendAction('flag', index);
    }
  });

  /* 触屏长按 320ms 插旗；移动超过 8px 视为滑动。 */
  var pressTimer = null;
  var pressIndex = -1;
  var pressX = 0;
  var pressY = 0;

  function clearPress() {
    clearTimeout(pressTimer);
    pressTimer = null;
  }

  DOM.board.addEventListener('pointerdown', function (event) {
    if (event.pointerType !== 'touch') return;
    var element = event.target.closest('.cell');
    if (!element) return;

    pressIndex = Number(element.dataset.i);
    pressX = event.clientX;
    pressY = event.clientY;
    clearPress();
    pressTimer = setTimeout(function () {
      pressTimer = null;
      if (!canAct()) return;
      S.lastFlagAt = nowMs();
      setRoving(pressIndex);
      sendAction('flag', pressIndex);
      if (navigator.vibrate) navigator.vibrate(8);
    }, LONG_PRESS_MS);
  });

  DOM.board.addEventListener('pointermove', function (event) {
    if (event.pointerType !== 'touch') return;
    if (Math.abs(event.clientX - pressX) > 8 || Math.abs(event.clientY - pressY) > 8) {
      clearPress();
    }
  });

  ['pointerup', 'pointercancel', 'pointerleave'].forEach(function (type) {
    DOM.board.addEventListener(type, clearPress);
  });

  /* ============================================================
     控件
     ============================================================ */

  DOM.reset.addEventListener('click', function () {
    startNewGame(
      { rows: S.config.rows, cols: S.config.cols, mines: S.config.mines },
      { preset: S.preset }
    );
  });

  DOM.levels.addEventListener('click', function (event) {
    var button = event.target.closest('.lv');
    if (!button) return;

    var level = button.dataset.lv;
    setPresetActive(level);

    if (level === 'custom') {
      DOM.drawer.hidden = false;
      DOM.inRows.focus();
      return;
    }

    DOM.drawer.hidden = true;
    var preset = PRESETS[level];
    startNewGame(
      { rows: preset.rows, cols: preset.cols, mines: preset.mines },
      { preset: level, closeDrawer: true }
    );
  });

  DOM.startCustom.addEventListener('click', function () {
    var rows = parseInt(DOM.inRows.value, 10);
    var cols = parseInt(DOM.inCols.value, 10);
    var mines = parseInt(DOM.inMines.value, 10);
    var problem = checkConfig(rows, cols, mines);
    if (problem) {
      DOM.err.textContent = problem;
      return;
    }

    DOM.err.textContent = '';
    startNewGame(
      { rows: rows, cols: cols, mines: mines },
      {
        preset: 'custom',
        closeDrawer: true,
        clearDrawerError: true,
        onError: function (message) {
          DOM.err.textContent = message;
        }
      }
    );
  });

  [DOM.inRows, DOM.inCols, DOM.inMines].forEach(function (input) {
    input.addEventListener('input', function () {
      DOM.err.textContent = '';
    });
  });

  DOM.size.addEventListener('input', function () {
    S.size = Number(DOM.size.value);
    fitCell();
  });

  DOM.robot.addEventListener('click', function () {
    if (robotEngaged()) stopRobot();
    else startRobot();
  });

  DOM.rAgain.addEventListener('click', function () {
    startNewGame(
      { rows: S.config.rows, cols: S.config.cols, mines: S.config.mines },
      { preset: S.preset }
    );
  });

  DOM.rSame.addEventListener('click', function () {
    if (!S.game || S.game.seed === null || S.game.seed === undefined) return;
    var seed = S.game.seed;
    startNewGame(
      { rows: S.config.rows, cols: S.config.cols, mines: S.config.mines, seed: seed },
      { preset: S.preset }
    );
  });

  DOM.nAction.addEventListener('click', function () {
    if (typeof S.noticeAction === 'function') S.noticeAction();
  });

  document.addEventListener('keydown', function (event) {
    if (event.key !== 'Escape') return;
    if (DOM.scrim.hidden) return;
    DOM.scrim.hidden = true;
    S.resultDismissedRevision = S.game ? S.game.revision : null;
    focusBoard();
  });

  var resizeTimer = null;
  window.addEventListener('resize', function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(fitCell, 120);
  });

  window.addEventListener('online', function () {
    if (!S.game || S.socket) return;
    clearTimeout(S.reconnectTimer);
    S.reconnectTimer = null;
    S.reconnectAttempt = 0;
    resyncBeforeReconnect(S.game.id, S.connectionToken);
  });

  window.addEventListener('offline', function () {
    if (S.game) setNet('网络已断开，正在等待恢复…', 'offline');
  });

  /* ============================================================
     时间循环 + 启动
     ============================================================ */

  function loop() {
    if (S.game && S.game.status === 'playing') {
      var text = fmtTime(displayElapsed(S.game));
      if (text !== S.lastTime) {
        DOM.time.textContent = text;
        S.lastTime = text;
      }
    }
    window.requestAnimationFrame(loop);
  }

  window.requestAnimationFrame(loop);
  boot();
})();
