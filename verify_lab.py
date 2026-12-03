import json
import sys
from collections import defaultdict
from pathlib import Path

LOG_FILES = [
    "logs/task1.jsonl",
    "logs/task2.jsonl",
    "logs/task3.jsonl",
    "logs/task4.jsonl",
]

REQUIRED_KEYS = {
    "task",
    "p",
    "parent_pid",
    "worker_pids",
    "T1_s",
    "Tp_s",
    "S_p",
    "E_p",
    "e_p",
    "output_sha256",
    "rusage",
}


def main():
    all_records = []
    for path_str in LOG_FILES:
        path = Path(path_str)
        if not path.exists():
            print(f"ERROR: Missing telemetry file {path_str}", file=sys.stderr)
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            if not lines:
                print(f"ERROR: Empty telemetry file {path_str}", file=sys.stderr)
                sys.exit(1)
            for idx, line in enumerate(lines, 1):
                rec = json.loads(line)
                missing = REQUIRED_KEYS - set(rec.keys())
                if missing:
                    print(f"ERROR: {path_str}:{idx} missing keys {missing}", file=sys.stderr)
                    sys.exit(1)
                all_records.append(rec)

    # Проверяем совпадение выходного хэша с эталоном p=1 внутри каждой задачи
    task_baselines = {}
    for rec in all_records:
        if rec["p"] == 1:
            task_baselines.setdefault(rec["task"], rec["output_sha256"])

    for rec in all_records:
        base_h = task_baselines.get(rec["task"])
        if not base_h or rec["output_sha256"] != base_h:
            print(
                f"ERROR: Hash mismatch in {rec['task']} (p={rec['p']}): "
                f"got {rec['output_sha256']} vs baseline {base_h}",
                file=sys.stderr,
            )
            sys.exit(1)

    total_wall_s = sum(r["Tp_s"] for r in all_records)

    grouped = defaultdict(list)
    for rec in all_records:
        sub = rec.get("mode") or rec.get("regime") or "default"
        label = f"{rec['task']} ({sub})"
        grouped[(label, rec["p"])].append(rec)

    header = (
        f"{'Task / Regime':<38} | {'p':>2} | {'T1 (s)':>8} | {'Tp (s)':>8} | "
        f"{'S(p)':>7} | {'E(p)':>7} | {'e(p)':>8}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    for (label, p), recs in grouped.items():
        t1_avg = sum(r["T1_s"] for r in recs) / len(recs)
        tp_avg = sum(r["Tp_s"] for r in recs) / len(recs)
        s_avg = sum(r["S_p"] for r in recs) / len(recs)
        e_avg = sum(r["E_p"] for r in recs) / len(recs)
        ekf_avg = sum(r["e_p"] for r in recs) / len(recs)
        print(
            f"{label:<38} | {p:>2} | {t1_avg:>8.2f} | {tp_avg:>8.2f} | "
            f"{s_avg:>7.3f} | {e_avg:>7.3f} | {ekf_avg:>8.4f}"
        )

    print(sep)
    print(f"Total Recorded Execution Time : {total_wall_s:.2f} s ({total_wall_s / 60.0:.2f} min)")
    print("Output SHA-256 Parity Check   : VERIFIED IDENTICAL ACROSS ALL WORKERS")

    if total_wall_s < 7000.0:
        print(
            f"FAILED GATE: Cumulative runtime {total_wall_s:.2f}s is below 7,000s (~117 min) minimum.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("STATUS                        : PASSED ALL VERIFICATION GATES (>= 7,000s)")


if __name__ == "__main__":
    main()