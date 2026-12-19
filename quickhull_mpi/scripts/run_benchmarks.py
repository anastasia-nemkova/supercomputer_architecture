import csv
import shutil
import statistics
import subprocess
from pathlib import Path

POINT_COUNTS = [1000, 10_000, 100_000, 500_000, 1_000_000]
PROCS = [1, 2, 4, 8]
DIST_TYPES = ["uniform_disk" , "circle", "square"] # "uniform_disk" , "circle", "square"
SEED = 42
REPEATS = 10

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
SEQ_BIN = ROOT_DIR / "quickhull_seq"
MPI_BIN = ROOT_DIR / "quickhull_mpi"


def ensure_sample_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "points.txt").write_text(
        "10\n"
        "0.0 0.0\n"
        "2.0 0.2\n"
        "1.0 1.5\n"
        "0.8 0.4\n"
        "-0.5 1.2\n"
        "1.8 1.6\n"
        "0.2 -0.6\n"
        "1.4 -0.4\n"
        "0.9 0.7\n"
        "-0.3 -0.2\n",
        encoding="utf-8",
    )


def detect_mpirun_flags() -> list[str]:
    """Проверяет, нужен ли флаг --oversubscribe."""
    if shutil.which("mpirun") is None:
        raise RuntimeError("mpirun не найден в PATH. Установите OpenMPI или MPICH.")
    probe = subprocess.run(
        ["mpirun", "--oversubscribe", "-np", "1", "true"],
        capture_output=True,
        text=True,
    )
    return ["--oversubscribe"] if probe.returncode == 0 else []


def run_seq_once(n: int, dist: str, tmp_csv: Path) -> tuple[int, float, float]:
    if tmp_csv.exists():
        tmp_csv.unlink()
    subprocess.run(
        [str(SEQ_BIN), "test", str(n), dist, str(SEED), str(tmp_csv)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    row = tmp_csv.read_text(encoding="utf-8").strip().split(",")
    return int(row[1]), float(row[2]), float(row[3])


def run_mpi_once(np_count: int, n: int, dist: str, mpi_flags: list[str], tmp_csv: Path) -> tuple[int, float, float]:
    if tmp_csv.exists():
        tmp_csv.unlink()
    subprocess.run(
        ["mpirun", *mpi_flags, "-np", str(np_count), str(MPI_BIN), "test", str(n), dist, str(SEED), str(tmp_csv)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    row = tmp_csv.read_text(encoding="utf-8").strip().split(",")
    return int(row[2]), float(row[3]), float(row[4])


def main() -> None:
    if not SEQ_BIN.exists() or not MPI_BIN.exists():
        raise FileNotFoundError("Сначала выполните `make`.")

    ensure_sample_data()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mpi_flags = detect_mpirun_flags()

    seq_csv = RESULTS_DIR / "bench_seq.csv"
    mpi_csv = RESULTS_DIR / "bench_mpi.csv"
    summary_csv = RESULTS_DIR / "summary_metrics.csv"
    tmp_csv = RESULTS_DIR / "_tmp_qh.csv"

    print("=== 1. Контрольный запуск на data/points.txt ===")
    demo_out = subprocess.run(
        ["mpirun", *mpi_flags, "-np", "2", str(MPI_BIN), "file", str(DATA_DIR / "points.txt")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    print(demo_out)

    with seq_csv.open("w", newline="", encoding="utf-8") as f_seq:
        csv.writer(f_seq).writerow(["dist", "n", "hull_vertices", "time_sec", "memory_mb"])
    with mpi_csv.open("w", newline="", encoding="utf-8") as f_mpi:
        csv.writer(f_mpi).writerow(["dist", "np", "n", "hull_vertices", "time_sec", "memory_mb"])
    with summary_csv.open("w", newline="", encoding="utf-8") as f_sum:
        csv.writer(f_sum).writerow(["dist", "np", "n", "hull_vertices", "seq_time_sec", "mpi_time_sec", "speedup", "efficiency"])

    for dist in DIST_TYPES:
        print(f"\n{'='*20} Распределение: {dist} {'='*20}")
        
        print("=== 2. Замеры последовательной версии ===")
        seq_times: dict[int, float] = {}
        with seq_csv.open("a", newline="", encoding="utf-8") as f_seq:
            w = csv.writer(f_seq)
            for n in POINT_COUNTS:
                run_seq_once(n, dist, tmp_csv)
                samples = [run_seq_once(n, dist, tmp_csv) for _ in range(REPEATS)]
                mean_t = statistics.median(s[1] for s in samples)
                mean_m = statistics.median(s[2] for s in samples)
                hull_k = samples[-1][0]
                seq_times[n] = mean_t
                w.writerow([dist, n, hull_k, f"{mean_t:.6f}", f"{mean_m:.2f}"])
                print(f"  [SEQ] N={n:7d} -> time={mean_t:.6f} s | mem={mean_m:.2f} MB | hull={hull_k}")

        print("\n=== 3. Замеры MPI-версии ===")
        mpi_p1_times: dict[int, float] = {}
        with (
            mpi_csv.open("a", newline="", encoding="utf-8") as f_mpi,
            summary_csv.open("a", newline="", encoding="utf-8") as f_sum,
        ):
            mw = csv.writer(f_mpi)
            sw = csv.writer(f_sum)

            for np_count in PROCS:
                for n in POINT_COUNTS:
                    run_mpi_once(np_count, n, dist, mpi_flags, tmp_csv)
                    samples = [run_mpi_once(np_count, n, dist, mpi_flags, tmp_csv) for _ in range(REPEATS)]
                    mean_t = statistics.median(s[1] for s in samples)
                    mean_m = statistics.median(s[2] for s in samples)
                    hull_k = samples[-1][0]
                    
                    if np_count == 1:
                        mpi_p1_times[n] = mean_t

                    t_seq = seq_times[n]
                    speedup = mpi_p1_times[n] / mean_t if mean_t > 0 else 0.0
                    eff = speedup / np_count

                    mw.writerow([dist, np_count, n, hull_k, f"{mean_t:.6f}", f"{mean_m:.2f}"])
                    sw.writerow([dist, np_count, n, hull_k, f"{t_seq:.6f}", f"{mean_t:.6f}", f"{speedup:.4f}", f"{eff:.4f}"])
                    print(
                        f"  [MPI np={np_count}] N={n:7d} -> time={mean_t:.6f} s | mem={mean_m:.2f} MB | "
                        f"speedup={speedup:.3f}x | eff={eff * 100:.1f}%"
                    )

    if tmp_csv.exists():
        tmp_csv.unlink()
    print(f"\nГотово! Результаты в {RESULTS_DIR}")


if __name__ == "__main__":
    main()