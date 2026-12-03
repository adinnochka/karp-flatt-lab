import hashlib
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_karp_flatt_metrics,
    get_machine_seed_hex,
    get_rusage_self,
)

LOG_PATH = "logs/task1.jsonl"
WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 3


def crypto_pow_chunk(args: tuple) -> tuple:
    """CPU-bound криптографический PoW + модулярная арифметика (держит GIL в потоках)."""
    worker_id, start_idx, end_idx, seed_hex = args
    modulus = (1 << 127) - 1  # простое число Мерсенна M127
    base = int(seed_hex[:16], 16) | 1
    acc = 0

    for x in range(start_idx, end_idx):
        # Модулярное возведение в степень в чистом Python
        val = pow(base + x, 65537, modulus)
        # Поиск псевдо-простых разрывов и битовое перемешивание
        v = val ^ (x * 0x9E3779B97F4A7C15)
        for _ in range(12):
            v = ((v * 6364136223846793005 + 1442695040888963407) >> 3) % modulus
        acc ^= v

    worker_ident = f"{os.getpid()}:{threading.get_ident()}"
    return os.getpid(), worker_ident, acc


def calibrate_n(target_s: float = 2.0) -> int:
    print(f"[Task 1] Калибровка N под целевое время T1 ~ {target_s}s...", flush=True)
    seed_hex = get_machine_seed_hex()
    probe_n = 25_000
    t0 = time.perf_counter_ns()
    crypto_pow_chunk((0, 0, probe_n, seed_hex))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9
    n_total = max(1_000, int((probe_n / elapsed_s) * target_s))
    print(f"[Task 1] Проба {probe_n} за {elapsed_s:.2f}s -> N = {n_total}", flush=True)
    return n_total


def run_benchmark(mode: str, p: int, trial: int, n_total: int, seed_hex: str, t1_baseline: float) -> tuple:
    chunk = n_total // p
    ranges = []
    for wid in range(p):
        s = wid * chunk
        e = n_total if wid == p - 1 else (wid + 1) * chunk
        ranges.append((wid, s, e, seed_hex))

    pool_cls = ThreadPoolExecutor if mode == "threads" else ProcessPoolExecutor

    t_wall_start = time.perf_counter_ns()
    t_cpu_start = time.process_time_ns()

    with pool_cls(max_workers=p) as executor:
        results = list(executor.map(crypto_pow_chunk, ranges))

    t_cpu_end = time.process_time_ns()
    t_wall_end = time.perf_counter_ns()

    tp_s = (t_wall_end - t_wall_start) / 1e9
    cpu_s = (t_cpu_end - t_cpu_start) / 1e9

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    worker_pids = sorted({r[0] for r in results})
    combined_acc = 0
    for _, _, acc in results:
        combined_acc ^= acc

    out_hash = hashlib.sha256(f"{n_total}:{combined_acc}".encode("utf-8")).hexdigest()
    metrics = compute_karp_flatt_metrics(p, t1_baseline, tp_s)

    record = {
        "task": "task1_gil",
        "student_id": STUDENT_ID,
        "mode": mode,
        "p": p,
        "trial": trial,
        "N": n_total,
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
        f"[Task 1 | {mode:<9}] p={p} trial={trial} | Tp={tp_s:.2f}s | S(p)={metrics['S_p']:.3f} "
        f"| E(p)={metrics['E_p']:.3f} | e(p)={metrics['e_p']:.4f}",
        flush=True,
    )
    return tp_s, out_hash


def main():
    seed_hex = get_machine_seed_hex()
    # В тестовом режиме target_s = 2.0; для боевого прогона поставить 190.0 (или 750.0 для p=1)
    n_total = calibrate_n(target_s=2.0)

    # Сначала замеряем p=1 (3 прогона) как общий эталон T1
    t1_runs = []
    baseline_hash = None
    for trial in range(1, TRIALS_PER_P + 1):
        tp, h = run_benchmark("baseline", 1, trial, n_total, seed_hex, None)
        t1_runs.append(tp)
        if baseline_hash is None:
            baseline_hash = h
        else:
            assert h == baseline_hash, "Baseline hash mismatch!"

    t1_avg = sum(t1_runs) / len(t1_runs)

    # Затем сравниваем ThreadPoolExecutor vs ProcessPoolExecutor на p in {2, 4, 8}
    for mode in ["threads", "processes"]:
        for p in [2, 4, 8]:
            for trial in range(1, TRIALS_PER_P + 1):
                _, h = run_benchmark(mode, p, trial, n_total, seed_hex, t1_avg)
                assert h == baseline_hash, f"Hash mismatch in {mode} p={p}!"


if __name__ == "__main__":
    main()