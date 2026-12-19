import csv
import shutil
import statistics
import subprocess
from pathlib import Path

DIMENSIONS = [100, 500, 1000, 2500, 5000]
PROCS = [1, 2, 4, 8]
STEPS = 100
T_END = 10.0
EPS = 1e-8
MAX_ITERS = 50
REPEATS = 3

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
SEQ_BIN = ROOT_DIR / "rk4_gl_seq"
MPI_BIN = ROOT_DIR / "rk4_gl_mpi"


def ensure_sample_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "matrix.txt").write_text(
        "-4   1   0   0   0\n"
        " 1  -5   1   0   0\n"
        " 0   1  -6   1   0\n"
        " 0   0   1  -7   1\n"
        " 0   0   0   1  -8\n",
        encoding="utf-8",
    )
    (DATA_DIR / "rhs.txt").write_text("2 6 12 20 36\n", encoding="utf-8")
    (DATA_DIR / "y0.txt").write_text("0 0 0 0 0\n", encoding="utf-8")


def detect_mpirun_flags() -> list[str]:
    if shutil.which("mpirun") is None:
        raise RuntimeError("mpirun не найден в PATH.")
    probe = subprocess.run(
        ["mpirun", "--bind-to", "core", "-np", "1", "true"],
        capture_output=True,
    )
    return ["--bind-to", "core"] if probe.returncode == 0 else []

def run_seq_once(n: int, tmp_csv: Path) -> tuple[float, int, float, float]:
    if tmp_csv.exists():
        tmp_csv.unlink()
    cmd = [
        str(SEQ_BIN), "test", str(n), str(STEPS), str(T_END),
        str(EPS), str(MAX_ITERS), str(tmp_csv),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    row = tmp_csv.read_text(encoding="utf-8").strip().split(",")
    return float(row[3]), int(row[4]), float(row[5]), float(row[6])


def run_mpi_once(np_count: int, n: int, mpi_flags: list[str], tmp_csv: Path) -> tuple[float, int, float, float]:
    if tmp_csv.exists():
        tmp_csv.unlink()
    cmd = [
        "mpirun", *mpi_flags, "-np", str(np_count), str(MPI_BIN),
        "test", str(n), str(STEPS), str(T_END), str(EPS), str(MAX_ITERS), str(tmp_csv),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    row = tmp_csv.read_text(encoding="utf-8").strip().split(",")
    return float(row[4]), int(row[5]), float(row[6]), float(row[7])


def main() -> None:
    if not SEQ_BIN.exists() or not MPI_BIN.exists():
        raise FileNotFoundError("Сначала скомпилируйте проект командой `make`.")

    ensure_sample_data()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mpi_flags = detect_mpirun_flags()

    seq_csv = RESULTS_DIR / "bench_seq.csv"
    mpi_csv = RESULTS_DIR / "bench_mpi.csv"
    summary_csv = RESULTS_DIR / "summary_metrics.csv"
    tmp_csv = RESULTS_DIR / "_tmp_run.csv"

    print("=== 1. Контрольный запуск на входных файлах (N = 5) ===")
    demo_cmd = [
        "mpirun",
        *mpi_flags,
        "-np",
        "2",
        str(MPI_BIN),
        "file",
        str(DATA_DIR / "matrix.txt"),
        str(DATA_DIR / "rhs.txt"),
        str(DATA_DIR / "y0.txt"),
        "20",
        "2.0",
        "1e-8",
        "50",
    ]
    demo_out = subprocess.run(demo_cmd, check=True, capture_output=True, text=True).stdout
    print(demo_out)

    print("=== 2. Замеры последовательной версии ===")
    seq_times: dict[int, float] = {}
    with seq_csv.open("w", newline="", encoding="utf-8") as f_seq:
        writer = csv.writer(f_seq)
        writer.writerow(["n", "steps", "T", "time_sec", "total_iters", "max_abs_err", "memory_mb"])
        for n in DIMENSIONS:
            run_seq_once(n, tmp_csv)
            samples = [run_seq_once(n, tmp_csv) for _ in range(REPEATS)]
            med_t = statistics.median(s[0] for s in samples)
            med_m = statistics.median(s[3] for s in samples)
            iters = samples[-1][1]
            err = samples[-1][2]
            seq_times[n] = med_t
            writer.writerow([n, STEPS, T_END, f"{med_t:.6f}", iters, f"{err:.6e}", f"{med_m:.2f}"])
            print(f"  [SEQ] N={n:5d} -> time={med_t:.6f} s | mem={med_m:.2f} MB | iters={iters} | err={err:.3e}")

    print("\n=== 3. Замеры параллельной MPI-версии ===")
    with (
        mpi_csv.open("w", newline="", encoding="utf-8") as f_mpi,
        summary_csv.open("w", newline="", encoding="utf-8") as f_sum,
    ):
        mpi_writer = csv.writer(f_mpi)
        sum_writer = csv.writer(f_sum)

        mpi_writer.writerow(["np", "n", "steps", "T", "time_sec", "total_iters", "max_abs_err", "memory_mb"])
        sum_writer.writerow(["np", "n", "seq_time_sec", "mpi_time_sec", "speedup", "efficiency", "max_abs_err", "memory_mb"]) 

        mpi_p1_times: dict[int, float] = {}

        for np_count in PROCS:
            for n in DIMENSIONS:
                run_mpi_once(np_count, n, mpi_flags, tmp_csv)
                samples = [run_mpi_once(np_count, n, mpi_flags, tmp_csv) for _ in range(REPEATS)]
                med_t = statistics.median(s[0] for s in samples)
                med_m = statistics.median(s[3] for s in samples)
                iters = samples[-1][1]
                err = samples[-1][2]
                if np_count == 1:
                    mpi_p1_times[n] = med_t
                t_seq = seq_times[n]
                t_base = mpi_p1_times[n]
                speedup = t_base / med_t if med_t > 0 else 0.0
                efficiency = speedup / np_count
                mpi_writer.writerow([np_count, n, STEPS, T_END, f"{med_t:.6f}", iters, f"{err:.6e}", f"{med_m:.2f}"])
                sum_writer.writerow([
                    np_count, n,
                    f"{t_seq:.6f}", f"{med_t:.6f}",
                    f"{speedup:.4f}", f"{efficiency:.4f}",
                    f"{err:.6e}", f"{med_m:.2f}",
                ])
                print(
                    f"  [MPI np={np_count}] N={n:5d} -> time={med_t:.6f} s | mem={med_m:.2f} MB | "
                    f"iters={iters} | speedup={speedup:.3f}x | eff={efficiency * 100:.1f}%"
                )
            if tmp_csv.exists():
                tmp_csv.unlink()

    print(f"\nРезультаты сохранены в:\n  - {seq_csv}\n  - {mpi_csv}\n  - {summary_csv}")


if __name__ == "__main__":
    main()