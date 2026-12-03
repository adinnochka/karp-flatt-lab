import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from telemetry import (
    STUDENT_ID,
    append_jsonl,
    compute_karp_flatt_metrics,
    get_machine_seed_hex,
    get_rusage_self,
)

LOG_PATH = "logs/task4.jsonl"
WORKERS_SWEEP = [4, 8]
MAX_ITER = 1_500


def mandelbrot_point(args: tuple) -> tuple:
    """Асимметричная область комплексной плоскости: нижняя часть списка попадает глубже в множество."""
    idx, m_total, seed_offset = args
    # Смещаем диапазон от лёгкой внешней области (-2.0) в глубокую границу множества (-0.745)
    t = idx / max(1, m_total - 1)
    cr = -1.9 + 1.155 * (t ** 2) + seed_offset
    ci = 0.02 + 0.11 * (t ** 1.5)

    zr = 0.0
    zi = 0.0
    iters = 0
    while (zr * zr + zi * zi <= 4.0) and (iters < MAX_ITER):
        zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
        iters += 1

    return os.getpid(), idx, iters


def calibrate_m(target_s: float = 2.0) -> int:
    print(f"[Task 4] Калибровка числа задач M под целевое время T1 ~ {target_s}s...", flush=True)
    seed_hex = get_machine_seed_hex()
    seed_offset = (int(seed_hex[:8], 16) % 1000) * 1e-7
    probe_m = 2_000

    t0 = time.perf_counter_ns()
    for i in range(probe_m):
        mandelbrot_point((i, probe_m, seed_offset))
    elapsed_s = (time.perf_counter_ns() - t0) / 1e9

    m_total = max(256, int(probe_m * (target_s / elapsed_s)))
    # Округляем до кратного 64 (8 * p при p=8)
    m_total = (m_total // 64) * 64
    print(f"[Task 4] Проба M={probe_m} за {elapsed_s:.2f}s -> M = {m_total}", flush=True)
    return m_total


def run_regime(
    regime_name: str,
    p: int,
    chunksize: int,
    tasks: list,
    t1_baseline: float,
) -> tuple:
    t_wall_start = time.perf_counter_ns()
    t_cpu_start = time.process_time_ns()

    with ProcessPoolExecutor(max_workers=p) as executor:
        results = list(executor.map(mandelbrot_point, tasks, chunksize=chunksize))

    t_cpu_end = time.process_time_ns()
    t_wall_end = time.perf_counter_ns()

    tp_s = (t_wall_end - t_wall_start) / 1e9
    cpu_s = (t_cpu_end - t_cpu_start) / 1e9

    if p == 1 and t1_baseline is None:
        t1_baseline = tp_s

    worker_pids = sorted({r[0] for r in results})
    checksum = sum((r[1] + 1) * r[2] for r in results)
    out_hash = hashlib.sha256(f"{len(tasks)}:{checksum}".encode("utf-8")).hexdigest()
    metrics = compute_karp_flatt_metrics(p, t1_baseline, tp_s)

    record = {
        "task": "task4_granularity",
        "student_id": STUDENT_ID,
        "regime": regime_name,
        "p": p,
        "M": len(tasks),
        "chunksize": chunksize,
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
        f"[Task 4 | {regime_name:<14}] p={p} chunk={chunksize:<5} | Tp={tp_s:.2f}s "
        f"| S(p)={metrics['S_p']:.3f} | E(p)={metrics['E_p']:.3f} | e(p)={metrics['e_p']:.4f}",
        flush=True,
    )
    return tp_s, out_hash


def main():
    seed_hex = get_machine_seed_hex()
    seed_offset = (int(seed_hex[:8], 16) % 1000) * 1e-7
    # В тестовом режиме target_s = 2.0; для боевого прогона поставить 240.0
    m_total = calibrate_m(target_s=2.0)
    tasks = [(i, m_total, seed_offset) for i in range(m_total)]

    # Эталонный прогон p=1
    t1_s, baseline_hash = run_regime("baseline_p1", 1, m_total, tasks, None)

    for p in WORKERS_SWEEP:
        regimes = [
            ("static_coarse", max(1, m_total // p)),
            ("medium_chunks", max(1, m_total // (8 * p))),
            ("dynamic_fine", 1),
        ]
        for regime_name, chunk_sz in regimes:
            _, h = run_regime(regime_name, p, chunk_sz, tasks, t1_s)
            assert h == baseline_hash, f"Hash mismatch in {regime_name} p={p}!"


if __name__ == "__main__":
    main()