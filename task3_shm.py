import hashlib
import json
import multiprocessing as mp
import os
import random
import time
from multiprocessing import shared_memory
from pathlib import Path
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_karp_flatt_metrics,
    get_machine_seed_hex,
    get_rusage_self,
)

LOG_PATH = "logs/task3.jsonl"
TASK2_LOG_PATH = "logs/task2.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 3
STEPS = 500


def init_grid(grid_size: int, seed_hex: str) -> bytearray:
    rng = random.Random(int(seed_hex[:16], 16))
    return bytearray(rng.getrandbits(8) for _ in range(grid_size))


def load_task2_reference() -> tuple:
    """Читаем grid_size и эталонный SHA-256 из logs/task2.jsonl для побитовой сверки."""
    p2 = Path(TASK2_LOG_PATH)
    if not p2.exists():
        raise FileNotFoundError("Сначала выполните task2_ipc.py, чтобы создать logs/task2.jsonl")
    with open(p2, "r", encoding="utf-8") as f:
        first_rec = json.loads(f.readline())
    return first_rec["grid_size"], first_rec["output_sha256"]


def shm_stencil_worker(
    worker_id: int,
    shm_a_name: str,
    shm_b_name: str,
    grid_size: int,
    start_idx: int,
    end_idx: int,
    steps: int,
    barrier: mp.Barrier,
    pid_queue: mp.Queue,
):
    pid_queue.put(os.getpid())
    shm_a = shared_memory.SharedMemory(name=shm_a_name)
    shm_b = shared_memory.SharedMemory(name=shm_b_name)
    buf_a = shm_a.buf
    buf_b = shm_b.buf
    n = grid_size

    for step in range(steps):
        src = buf_a if (step % 2 == 0) else buf_b
        dst = buf_b if (step % 2 == 0) else buf_a

        for i in range(start_idx, end_idx):
            val = (
                src[(i - 2) % n]
                + 2 * src[(i - 1) % n]
                + 4 * src[i]
                + 2 * src[(i + 1) % n]
                + src[(i + 2) % n]
            ) // 10
            dst[i] = val

        barrier.wait()

    buf_a.release()
    buf_b.release()
    shm_a.close()
    shm_b.close()


def run_trial(
    p: int,
    trial: int,
    grid_size: int,
    seed_hex: str,
    t1_baseline: float,
    expected_hash: str,
) -> tuple:
    initial_grid = init_grid(grid_size, seed_hex)
    shm_a = shared_memory.SharedMemory(create=True, size=grid_size)
    shm_b = shared_memory.SharedMemory(create=True, size=grid_size)
    shm_a.buf[:grid_size] = initial_grid

    barrier = mp.Barrier(p)
    pid_queue = mp.Queue()
    chunk = grid_size // p
    procs = []
    for wid in range(p):
        s = wid * chunk
        e = grid_size if wid == p - 1 else (wid + 1) * chunk
        proc = mp.Process(
            target=shm_stencil_worker,
            args=(wid, shm_a.name, shm_b.name, grid_size, s, e, STEPS, barrier, pid_queue),
        )
        procs.append(proc)

    t_wall_start = time.perf_counter_ns()
    t_cpu_start = time.process_time_ns()

    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()

    t_cpu_end = time.process_time_ns()
    t_wall_end = time.perf_counter_ns()

    worker_pids = sorted(pid_queue.get() for _ in range(p))
    final_shm = shm_b if (STEPS % 2 == 1) else shm_a
    final_bytes = bytes(final_shm.buf[:grid_size])
    out_hash = hashlib.sha256(final_bytes).hexdigest()

    shm_a.close()
    shm_a.unlink()
    shm_b.close()
    shm_b.unlink()

    assert out_hash == expected_hash, (
        f"Hash mismatch vs Task 2 at p={p}: got {out_hash}, expected {expected_hash}"
    )

    tp_s = (t_wall_end - t_wall_start) / 1e9
    cpu_s = (t_cpu_end - t_cpu_start) / 1e9

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    metrics = compute_karp_flatt_metrics(p, t1_baseline, tp_s)
    record = {
        "task": "task3_shm",
        "student_id": STUDENT_ID,
        "p": p,
        "trial": trial,
        "grid_size": grid_size,
        "steps": STEPS,
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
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
        f"[Task 3 | SHM] p={p} trial={trial} | Tp={tp_s:.2f}s | S(p)={metrics['S_p']:.3f} "
        f"| E(p)={metrics['E_p']:.3f} | e(p)={metrics['e_p']:.4f} | hash={out_hash[:12]} (MATCH)",
        flush=True,
    )
    return tp_s, out_hash


def main():
    seed_hex = get_machine_seed_hex()
    grid_size, expected_hash = load_task2_reference()
    print(f"[Task 3] Загружен grid_size={grid_size} и эталонный хэш {expected_hash[:12]} из Task 2", flush=True)

    t1_runs = []
    t1_baseline = None

    for p in WORKERS_LIST:
        for trial in range(1, TRIALS_PER_P + 1):
            tp, _ = run_trial(p, trial, grid_size, seed_hex, t1_baseline, expected_hash)
            if p == 1:
                t1_runs.append(tp)
                t1_baseline = sum(t1_runs) / len(t1_runs)


if __name__ == "__main__":
    main()