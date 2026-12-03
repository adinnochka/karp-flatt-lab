import hashlib
import math
import multiprocessing as mp
import os
import random
import time
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_karp_flatt_metrics,
    get_machine_seed_hex,
    get_rusage_self,
)

LOG_PATH = "logs/task2.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 3
STEPS = 500


def init_grid(grid_size: int, seed_hex: str) -> bytearray:
    rng = random.Random(int(seed_hex[:16], 16))
    return bytearray(rng.getrandbits(8) for _ in range(grid_size))


def stencil_slice_step(args: tuple) -> tuple:
    """Один шаг 1D-стенсила (радиус 2) над локальным срезом с граничными (ghost) ячейками."""
    slice_bytes, left_halo, right_halo = args
    local = left_halo + slice_bytes + right_halo
    n = len(slice_bytes)
    out = bytearray(n)

    # Стенсил 5-точечный по плоскому массиву байтов
    for i in range(n):
        idx = i + 2
        val = (
            local[idx - 2]
            + 2 * local[idx - 1]
            + 4 * local[idx]
            + 2 * local[idx + 1]
            + local[idx + 2]
        ) // 10
        out[i] = val

    return os.getpid(), bytes(out)


def calibrate_grid_size(target_s: float = 2.0) -> int:
    print(f"[Task 2] Калибровка размера сетки под целевое время T1 ~ {target_s}s...", flush=True)
    seed_hex = get_machine_seed_hex()
    probe_size = 20_000
    grid = bytes(init_grid(probe_size, seed_hex))

    t0 = time.perf_counter_ns()
    for _ in range(25):
        _, grid = stencil_slice_step((grid, grid[-2:], grid[:2]))
    elapsed_25 = (time.perf_counter_ns() - t0) / 1e9

    est_500 = elapsed_25 * (STEPS / 25.0)
    grid_size = max(1_024, int(probe_size * (target_s / est_500)))
    # Округляем до кратного 64 для ровного деления на p in {1, 2, 4, 8}
    grid_size = (grid_size // 64) * 64
    print(f"[Task 2] Проба {probe_size} (25 шагов={elapsed_25:.3f}s) -> grid_size = {grid_size}", flush=True)
    return grid_size


def run_trial(p: int, trial: int, grid_size: int, seed_hex: str, t1_baseline: float) -> tuple:
    grid = bytes(init_grid(grid_size, seed_hex))
    chunk = grid_size // p
    bounds = [(i * chunk, grid_size if i == p - 1 else (i + 1) * chunk) for i in range(p)]

    pool = mp.Pool(processes=p)
    worker_pids = set()

    t_wall_start = time.perf_counter_ns()
    t_cpu_start = time.process_time_ns()

    for _ in range(STEPS):
        tasks = []
        for s, e in bounds:
            left_halo = bytes([grid[(s - 2) % grid_size], grid[(s - 1) % grid_size]])
            right_halo = bytes([grid[e % grid_size], grid[(e + 1) % grid_size]])
            tasks.append((grid[s:e], left_halo, right_halo))

        step_results = pool.map(stencil_slice_step, tasks)
        next_chunks = []
        for pid, sub in step_results:
            worker_pids.add(pid)
            next_chunks.append(sub)
        grid = b"".join(next_chunks)

    t_cpu_end = time.process_time_ns()
    t_wall_end = time.perf_counter_ns()

    pool.close()
    pool.join()

    tp_s = (t_wall_end - t_wall_start) / 1e9
    cpu_s = (t_cpu_end - t_cpu_start) / 1e9

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    out_hash = hashlib.sha256(grid).hexdigest()
    metrics = compute_karp_flatt_metrics(p, t1_baseline, tp_s)

    record = {
        "task": "task2_ipc",
        "student_id": STUDENT_ID,
        "p": p,
        "trial": trial,
        "grid_size": grid_size,
        "steps": STEPS,
        "parent_pid": os.getpid(),
        "worker_pids": sorted(worker_pids),
        "T1_s": round(t1_baseline, 6),
        "Tp_s": round(tp_s, 6),
        "process_cpu_s": round(cpu_s, 6),
        **metrics,
        "output_sha256": out_hash,
        "rusage": get_rusage_self(),
        "timestamp_ns": time.time_ns(),
    }
    append_jsonl(LOG_PATH, record)
    print(
        f"[Task 2 | IPC] p={p} trial={trial} | Tp={tp_s:.2f}s | S(p)={metrics['S_p']:.3f} "
        f"| E(p)={metrics['E_p']:.3f} | e(p)={metrics['e_p']:.4f} | hash={out_hash[:12]}",
        flush=True,
    )
    return tp_s, out_hash


def main():
    seed_hex = get_machine_seed_hex()
    # В тестовом режиме target_s = 2.0; для боевого прогона поставить 150.0 (или 300.0)
    grid_size = calibrate_grid_size(target_s=2.0)

    t1_runs = []
    t1_baseline = None
    baseline_hash = None

    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            tp, h = run_trial(p, trial, grid_size, seed_hex, t1_baseline)
            if p == 1:
                t1_runs.append(tp)
                t1_baseline = sum(t1_runs) / len(t1_runs)
                if baseline_hash is None:
                    baseline_hash = h
            assert h == baseline_hash, f"Hash mismatch at p={p}!"


if __name__ == "__main__":
    main()