"""
Генерация N точек, запись в data/points.txt, запуск quickhull_mpi,
визуализация выпуклой оболочки и вывод её вершин.

Использование:
    python3 scripts/visualize_hull.py [N] [dist] [seed] [np] [--scale S] [--precision P]

Параметры:
    N             — количество точек (по умолчанию 100)
    dist          — uniform_disk | circle | square (по умолчанию uniform_disk)
    seed          — seed генератора (по умолчанию 42)
    np            — число MPI-процессов (по умолчанию 2)
    --scale S     — масштаб координат (по умолчанию 100)
    --precision P — число знаков после запятой, 0 = целые (по умолчанию 0)

"""
import subprocess
import shutil
import sys
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
MPI_BIN = ROOT_DIR / "quickhull_mpi"
DATA_DIR = ROOT_DIR / "results"
POINTS_FILE = DATA_DIR / "points.txt"
HULL_PLOT = DATA_DIR / "hull_plot.png"

MASK64 = 0xFFFFFFFFFFFFFFFF


def uniform01(k: int) -> float:
    k = (k + 0x9E3779B97F4A7C15) & MASK64
    k = ((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    k = ((k ^ (k >> 27)) * 0x94D049BB133111EB) & MASK64
    k = (k ^ (k >> 31)) & MASK64
    return (k >> 11) * (1.0 / (1 << 53))


def generate_points(n: int, dist: str, seed: int, scale: float = 1000.0, precision: int = 0) -> np.ndarray:
    TAU = 2.0 * math.pi
    base = (seed << 40) & MASK64
    pts = np.empty((n, 2), dtype=float)

    for j in range(n):
        k = (base + 3 * j) & MASK64
        u = uniform01(k)
        v = uniform01(k + 1)

        if dist == "square":
            x, y = 2.0 * u - 1.0, 2.0 * v - 1.0
        elif dist == "uniform_disk":
            r = math.sqrt(u)
            theta = TAU * v
            x, y = r * math.cos(theta), r * math.sin(theta)
        elif dist == "circle":
            w = uniform01(k + 2)
            r = 1.0 + 0.01 * math.sqrt(-2.0 * math.log(1.0 - u)) * math.cos(TAU * w)
            theta = TAU * v
            x, y = r * math.cos(theta), r * math.sin(theta)
        else:
            raise ValueError(f"Неизвестное распределение: {dist}")

        x = round(x * scale, precision)
        y = round(y * scale, precision)
        pts[j] = (x, y)

    return pts


def write_points(path: Path, pts: np.ndarray, precision: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "%d" if precision == 0 else f"%.{precision}f"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(pts)}\n")
        for x, y in pts:
            if precision == 0:
                f.write(f"{int(x)} {int(y)}\n")
            else:
                f.write(f"{x:.{precision}f} {y:.{precision}f}\n")
    print(f"Точки записаны: {path} ({len(pts)} шт., precision={precision})")


def read_points(path: Path) -> np.ndarray:
    pts = []
    with open(path, encoding="utf-8") as f:
        first = True
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 1 and first:
                first = False
                continue
            if len(parts) >= 2:
                first = False
                try:
                    pts.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue
    return np.array(pts, dtype=float)


def detect_mpirun_flags() -> list[str]:
    if shutil.which("mpirun") is None:
        raise RuntimeError("mpirun не найден в PATH")
    probe = subprocess.run(
        ["mpirun", "--oversubscribe", "-np", "1", "true"],
        capture_output=True, text=True,
    )
    return ["--oversubscribe"] if probe.returncode == 0 else []


def run_quickhull(points_file: Path, np_count: int) -> np.ndarray:
    if not MPI_BIN.exists():
        raise FileNotFoundError(f"Сначала выполните `make`: {MPI_BIN} не найден")

    hull_path = DATA_DIR / "_hull_tmp.txt"
    flags = detect_mpirun_flags()
    cmd = [
        "mpirun", *flags, "-np", str(np_count),
        str(MPI_BIN), "file", str(points_file),
        "--hull-out", str(hull_path),
    ]
    print(f"\nЗапуск: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        raise RuntimeError("quickhull_mpi завершился с ошибкой")
    print(res.stdout.strip())

    hull_pts = np.loadtxt(hull_path)
    if hull_pts.size == 0:
        hull_pts = np.empty((0, 2))
    elif hull_pts.ndim == 1:
        hull_pts = hull_pts.reshape(-1, 2)
    hull_path.unlink(missing_ok=True)
    return hull_pts


def sort_ccw(hull: np.ndarray) -> np.ndarray:
    if len(hull) < 3:
        return hull
    cx, cy = hull.mean(axis=0)
    angles = np.arctan2(hull[:, 1] - cy, hull[:, 0] - cx)
    return hull[np.argsort(angles)]



def parse_args():
    args = sys.argv[1:]
    positional = []
    scale = 100.0
    precision = 0

    i = 0
    while i < len(args):
        if args[i] == "--scale" and i + 1 < len(args):
            scale = float(args[i + 1])
            i += 2
        elif args[i] == "--precision" and i + 1 < len(args):
            precision = int(args[i + 1])
            i += 2
        else:
            positional.append(args[i])
            i += 1

    n = int(positional[0]) if len(positional) > 0 else 1000
    dist = positional[1] if len(positional) > 1 else "uniform_disk"
    seed = int(positional[2]) if len(positional) > 2 else 42
    np_count = int(positional[3]) if len(positional) > 3 else 2

    return n, dist, seed, np_count, scale, precision


def main():
    n, dist, seed, np_count, scale, precision = parse_args()

    if dist not in ("uniform_disk", "circle", "square"):
        print(f"Неизвестное распределение: {dist}. Используйте: uniform_disk, circle, square")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Генерация {n} точек (dist={dist}, seed={seed}, scale={scale}, precision={precision})...")
    pts = generate_points(n, dist, seed, scale=scale, precision=precision)

    unique_pts = np.unique(pts, axis=0)
    print(f"Уникальных точек: {len(unique_pts)} из {len(pts)}")
    if len(unique_pts) < len(pts):
        print(f"  ⚠ {len(pts) - len(unique_pts)} точек совпали после округления")

    write_points(POINTS_FILE, pts, precision=precision)

    pts_read = read_points(POINTS_FILE)
    print(f"Прочитано точек из файла: {len(pts_read)}")

    hull = run_quickhull(POINTS_FILE, np_count)
    print(f"Вершин оболочки: {len(hull)}")

    print("\nКоординаты точек выпуклой оболочки:")
    for i, (x, y) in enumerate(hull):
        if precision == 0:
            print(f"  [{i:2d}]  x = {int(x):+d}   y = {int(y):+d}")
        else:
            print(f"  [{i:2d}]  x = {x:+.{precision}f}   y = {y:+.{precision}f}")

    hull_sorted = sort_ccw(hull)
    hull_closed = np.vstack([hull_sorted, hull_sorted[0]]) if len(hull_sorted) > 0 else np.empty((0, 2))

    plt.figure(figsize=(9, 8))
    plt.scatter(pts_read[:, 0], pts_read[:, 1], s=12, alpha=0.5,
                c='steelblue', label='Точки')
    if len(hull_closed) > 0:
        plt.plot(hull_closed[:, 0], hull_closed[:, 1], 'r-',
                 linewidth=2, label='Выпуклая оболочка')
    if len(hull) > 0:
        plt.scatter(hull[:, 0], hull[:, 1], s=60, c='red',
                    zorder=5, label='Вершины оболочки')

    plt.xlabel('X')
    plt.ylabel('Y')
    title = f'Выпуклая оболочка ({n} точек, {len(hull)} вершин,)'
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()

    plt.savefig(HULL_PLOT, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nГрафик сохранён: {HULL_PLOT}")


if __name__ == "__main__":
    main()