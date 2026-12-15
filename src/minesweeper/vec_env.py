"""多进程向量化扫雷环境（专供 PPO 高吞吐采集）。

将 ``num_envs`` 个 ``MinesweeperEnv`` 均匀分配给 ``num_workers`` 个子进程，
每个子进程锁定单线程（``OMP_NUM_THREADS=1``）避免与主进程 PyTorch 抢核，
单次通信打包处理多个环境，大幅降低进程间 IPC 开销。
"""

from __future__ import annotations

import multiprocessing as mp
import os
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from .env import NUM_CHANNELS, MinesweeperEnv, RewardMode


def _next_isolated_seed(
    rng: np.random.Generator, eval_seed_start: int, eval_guard_count: int
) -> int:
    eval_end = eval_seed_start + eval_guard_count
    while True:
        seed = int(rng.integers(0, 1 << 30))
        if not (eval_seed_start <= seed < eval_end):
            return seed


def _worker_loop(
    conn: Connection,
    env_kwargs: dict[str, Any],
    count: int,
    worker_seed: int,
    eval_seed_start: int,
    eval_guard_count: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    rng = np.random.default_rng(worker_seed)
    envs = [MinesweeperEnv(**env_kwargs) for _ in range(count)]
    rows = envs[0].rows
    cols = envs[0].cols
    n_cells = rows * cols

    obs_buf = np.empty((count, NUM_CHANNELS, rows, cols), dtype=np.float32)
    mask_buf = np.empty((count, n_cells), dtype=bool)
    rew_buf = np.empty((count,), dtype=np.float32)
    done_buf = np.empty((count,), dtype=bool)

    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                for i, env in enumerate(envs):
                    s = _next_isolated_seed(rng, eval_seed_start, eval_guard_count)
                    o, inf = env.reset(seed=s)
                    obs_buf[i] = o
                    mask_buf[i] = inf["action_mask"]
                conn.send((obs_buf.copy(), mask_buf.copy()))
            elif cmd == "step":
                actions = data
                ep_wins = 0
                ep_done = 0
                ep_progress_sum = 0.0
                for i, env in enumerate(envs):
                    o, r, term, trunc, inf = env.step(int(actions[i]))
                    done = term or trunc
                    rew_buf[i] = r
                    done_buf[i] = done
                    if done:
                        ep_done += 1
                        if inf["win"]:
                            ep_wins += 1
                        ep_progress_sum += float(inf["progress"])
                        s = _next_isolated_seed(rng, eval_seed_start, eval_guard_count)
                        o, inf = env.reset(seed=s)
                    obs_buf[i] = o
                    mask_buf[i] = inf["action_mask"]
                conn.send(
                    (
                        obs_buf.copy(),
                        mask_buf.copy(),
                        rew_buf.copy(),
                        done_buf.copy(),
                        (ep_done, ep_wins, ep_progress_sum),
                    )
                )
            elif cmd == "close":
                conn.close()
                break
    except EOFError:
        pass


class SubprocMinesweeperEnv:
    """多进程向量化扫雷环境（``num_workers <= 1`` 时自动降级为进程内同步运行）。"""

    def __init__(
        self,
        num_envs: int,
        *,
        rows: int = 9,
        cols: int = 9,
        mines: int = 10,
        reward_mode: RewardMode = "area",
        area_reward_scale: float = 1.0,
        win_reward: float = 1.0,
        lose_reward: float = -1.0,
        guess_penalty: float = 0.0,
        random_first_step: bool = True,
        num_workers: int | None = None,
        seed: int = 42,
        eval_seed_start: int = 10_000,
        eval_guard_count: int = 1_000,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs 必须 >= 1")
        self.num_envs = int(num_envs)
        self.rows = rows
        self.cols = cols
        self.mines = mines
        self.n_cells = rows * cols
        self._closed = False

        self._env_kwargs: dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "mines": mines,
            "reward_mode": reward_mode,
            "area_reward_scale": area_reward_scale,
            "win_reward": win_reward,
            "lose_reward": lose_reward,
            "guess_penalty": guess_penalty,
            "random_first_step": random_first_step,
        }
        self._eval_seed_start = eval_seed_start
        self._eval_guard_count = eval_guard_count

        if num_workers is None:
            cpu_cnt = os.cpu_count() or 1
            num_workers = min(self.num_envs, cpu_cnt, 16)
        self.num_workers = max(1, min(int(num_workers), self.num_envs))

        self._sync_envs: list[MinesweeperEnv] | None = None
        self._sync_rng: np.random.Generator | None = None
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        self._slices: list[tuple[int, int]] = []

        if self.num_workers == 1:
            self._sync_rng = np.random.default_rng(seed)
            self._sync_envs = [MinesweeperEnv(**self._env_kwargs) for _ in range(self.num_envs)]
        else:
            ctx = mp.get_context("spawn")
            base, rem = divmod(self.num_envs, self.num_workers)
            offset = 0
            for w in range(self.num_workers):
                cnt = base + (1 if w < rem else 0)
                parent_conn, child_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_worker_loop,
                    args=(
                        child_conn,
                        self._env_kwargs,
                        cnt,
                        seed + 1009 * (w + 1),
                        eval_seed_start,
                        eval_guard_count,
                    ),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)
                self._slices.append((offset, offset + cnt))
                offset += cnt

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """重置全部环境，返回 ``(obs_batch, mask_batch)``。"""

        if self._sync_envs is not None:
            assert self._sync_rng is not None
            obs = np.empty(
                (self.num_envs, NUM_CHANNELS, self.rows, self.cols), dtype=np.float32
            )
            masks = np.empty((self.num_envs, self.n_cells), dtype=bool)
            for i, env in enumerate(self._sync_envs):
                s = _next_isolated_seed(
                    self._sync_rng, self._eval_seed_start, self._eval_guard_count
                )
                o, inf = env.reset(seed=s)
                obs[i] = o
                masks[i] = inf["action_mask"]
            return obs, masks

        for conn in self._conns:
            conn.send(("reset", None))
        obs_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        for conn in self._conns:
            o, m = conn.recv()
            obs_list.append(o)
            mask_list.append(m)
        return np.concatenate(obs_list, axis=0), np.concatenate(mask_list, axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """并行步进全部环境，返回 ``(next_obs, next_masks, rewards, dones, stats)``。"""

        if self._sync_envs is not None:
            assert self._sync_rng is not None
            obs = np.empty(
                (self.num_envs, NUM_CHANNELS, self.rows, self.cols), dtype=np.float32
            )
            masks = np.empty((self.num_envs, self.n_cells), dtype=bool)
            rewards = np.empty((self.num_envs,), dtype=np.float32)
            dones = np.empty((self.num_envs,), dtype=bool)
            ep_done = 0
            ep_wins = 0
            ep_progress_sum = 0.0
            for i, env in enumerate(self._sync_envs):
                o, r, term, trunc, inf = env.step(int(actions[i]))
                done = term or trunc
                rewards[i] = r
                dones[i] = done
                if done:
                    ep_done += 1
                    if inf["win"]:
                        ep_wins += 1
                    ep_progress_sum += float(inf["progress"])
                    s = _next_isolated_seed(
                        self._sync_rng, self._eval_seed_start, self._eval_guard_count
                    )
                    o, inf = env.reset(seed=s)
                obs[i] = o
                masks[i] = inf["action_mask"]
            return (
                obs,
                masks,
                rewards,
                dones,
                {
                    "ep_done": float(ep_done),
                    "ep_wins": float(ep_wins),
                    "ep_progress_sum": ep_progress_sum,
                },
            )

        for conn, (start, end) in zip(self._conns, self._slices):
            conn.send(("step", actions[start:end]))

        obs_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        rew_list: list[np.ndarray] = []
        done_list: list[np.ndarray] = []
        ep_done = 0
        ep_wins = 0
        ep_progress_sum = 0.0
        for conn in self._conns:
            o, m, r, d, (ed, ew, ep) = conn.recv()
            obs_list.append(o)
            mask_list.append(m)
            rew_list.append(r)
            done_list.append(d)
            ep_done += ed
            ep_wins += ew
            ep_progress_sum += ep

        return (
            np.concatenate(obs_list, axis=0),
            np.concatenate(mask_list, axis=0),
            np.concatenate(rew_list, axis=0),
            np.concatenate(done_list, axis=0),
            {
                "ep_done": float(ep_done),
                "ep_wins": float(ep_wins),
                "ep_progress_sum": ep_progress_sum,
            },
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.close()
            except (BrokenPipeError, EOFError, OSError):
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()

    def __enter__(self) -> SubprocMinesweeperEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
