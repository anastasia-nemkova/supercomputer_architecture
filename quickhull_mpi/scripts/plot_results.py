import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
SEQ_BIN = ROOT_DIR / "quickhull_seq"

def setup_style() -> None:
    plt.rcParams["figure.figsize"] = (8.5, 5.5)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.35
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["font.family"] = "DejaVu Sans"

def run_and_get_hull(N: int, dist: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    hull_file = RESULTS_DIR / "hull_temp.txt"
    pts_file = RESULTS_DIR / "points_temp.txt"
    cmd = [str(SEQ_BIN), "test", str(N), dist, str(seed), "--hull-out", str(hull_file), "--points-out", str(pts_file)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error running algorithm: {res.stderr}")
        return None, None

    try:
        pts = np.loadtxt(pts_file)
        hull_pts = np.loadtxt(hull_file)
    except ValueError:
        return None, None
        
    pts_file.unlink()
    hull_file.unlink()
    return pts, hull_pts

def plot_1_hull_visualization():
    """График 1: визуализация точек и оболочки для 3-х типов распределения"""
    print("Plot 1: Hull visualization...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    N = 1000
    seed = 42
    dists = ['uniform_disk', 'circle', 'square']
    
    for i, dist in enumerate(dists):
        ax = axes[i]
        pts, hull_pts = run_and_get_hull(N, dist, seed)
        if pts is None:
            ax.text(0.5, 0.5, 'Ошибка', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.4, c='blue', label='Точки')
            if hull_pts is not None and len(hull_pts) > 0:
                center = hull_pts.mean(axis=0)
                angles = np.arctan2(hull_pts[:, 1] - center[1], hull_pts[:, 0] - center[0])
                order = np.argsort(angles)
                hull_sorted = hull_pts[order]
                hull_sorted = np.vstack([hull_sorted, hull_sorted[0]]) 
                ax.plot(hull_sorted[:, 0], hull_sorted[:, 1], 'r-', linewidth=2, label='Оболочка')
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.set_title(f'Распределение: {dist} (N={N})', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
    plt.tight_layout()
    out_path = RESULTS_DIR / "plot_1_hull_visualization.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

def plot_2_seq_vs_mpi1():
    """График 2: seq vs MPI(1) для всех распределений на одном графике"""
    print("Plot 2: Sequential vs MPI(1) for all distributions...")
    seq = pd.read_csv(RESULTS_DIR / "bench_seq.csv")
    mpi = pd.read_csv(RESULTS_DIR / "bench_mpi.csv")
    
    # Последовательная версия (усреднённая по всем распределениям)
    seq_avg = seq.groupby('n')['time_sec'].mean().reset_index()
    
    # MPI(1) для каждого распределения
    mpi1 = mpi[mpi['np'] == 1]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Последовательная версия
    ax.plot(seq_avg['n'], seq_avg['time_sec'], 'k-', linewidth=2.5, markersize=8, 
            label='Последовательная версия', marker='o')
    
    # MPI(1) для каждого распределения
    dists = ['uniform_disk', 'circle', 'square']
    colors = ['blue', 'green', 'orange']
    markers = ['s', '^', 'D']
    
    for dist, color, marker in zip(dists, colors, markers):
        mpi1_dist = mpi1[mpi1['dist'] == dist]
        ax.plot(mpi1_dist['n'], mpi1_dist['time_sec'], linestyle='-', color=color, 
            linewidth=1.8, markersize=7, label=f'MPI(1) {dist}', marker=marker, alpha=0.8)
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Количество точек N', fontsize=12)
    ax.set_ylabel('Время (секунды)', fontsize=12)
    ax.set_title('Сравнение времени выполнения: последовательная vs MPI (1 процесс)', fontsize=14)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, which='both', ls=':', alpha=0.5)
    
    out_path = RESULTS_DIR / "plot_2_seq_vs_mpi1.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

def plot_3_speedup_by_procs(dist: str):
    """График 3: ускорение от числа процессов для конкретного dist"""
    print(f"Plot 3: Speedup vs number of processes for {dist}...")
    df = pd.read_csv(RESULTS_DIR / "summary_metrics.csv")
    df = df[df['dist'] == dist]
    
    all_n = sorted(df["n"].unique())
    if not all_n:
        return
        
    candidates = [1000, 10_000, 100_000, 1_000_000]
    selected_n = []
    for c in candidates:
        closest = min(all_n, key=lambda x: abs(x - c))
        if closest not in selected_n:
            selected_n.append(closest)

    procs = sorted(df["np"].unique())
    colors = ["red", "blue", "green", "purple"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(procs, procs, "k--", linewidth=1.6, marker="o", markersize=5, label="Идеальное ускорение S(p) = p")

    for idx, n_val in enumerate(selected_n):
        sub = df[df["n"] == n_val].sort_values("np")
        p_vals = sub["np"].to_numpy()
        s_vals = sub["speedup"].to_numpy()
        color = colors[idx % len(colors)]
        
        ax.plot(p_vals, s_vals, "o-", color=color, linewidth=1.8, markersize=6, label=f"Ускорение при N={n_val:,}")
        for pv, sv in zip(p_vals, s_vals):
            if pv > 1:
                ax.annotate(f"{sv:.2f}", xy=(pv, sv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9, color=color)

    max_ideal = max(procs)
    ax.set_title(f"Ускорение S(p) в зависимости от числа процессов — {dist}", fontsize=14)
    ax.set_xlabel("Число процессов MPI (p)", fontsize=12)
    ax.set_ylabel("Ускорение S(p)", fontsize=12)
    ax.set_xticks(procs)
    ax.set_ylim()
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)

    out_path = RESULTS_DIR / f"plot_3_speedup_by_procs_{dist}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path}")

def plot_4_speedup_by_N():
    """График 4: ускорение для p=8 от N для всех распределений на одном графике"""
    print("Plot 4: Speedup (p=8) vs N for all distributions...")
    summary = pd.read_csv(RESULTS_DIR / "summary_metrics.csv")
    data_p8 = summary[summary['np'] == 8]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    dists = ['uniform_disk', 'circle', 'square']
    colors = ['blue', 'green', 'orange']
    markers = ['o', 's', '^']
    
    for dist, color, marker in zip(dists, colors, markers):
        data_dist = data_p8[data_p8['dist'] == dist]
        Ns = sorted(data_dist['n'].unique())
        speedups = data_dist.set_index('n')['speedup'].reindex(Ns).values
        
        ax.plot(Ns, speedups, linestyle='-', color=color, linewidth=1.8, markersize=7, 
            label=f'{dist} (p=8)', marker=marker, alpha=0.8)
    
    ax.axhline(y=8, color='r', linestyle='--', label='Идеальное ускорение (8x)', alpha=0.5, linewidth=2)
    
    ax.set_xscale('log')
    ax.set_xlabel('Количество точек N', fontsize=12)
    ax.set_ylabel('Ускорение', fontsize=12)
    ax.set_title('Ускорение (8 процессов) в зависимости от размера задачи', fontsize=14)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, which='both', ls=':', alpha=0.5)
    
    out_path = RESULTS_DIR / "plot_4_speedup_by_N.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

def plot_5_memory_usage():
    """График 5: расход памяти (усреднённый по всем распределениям)"""
    print("Plot 5: Memory usage...")
    seq_csv = RESULTS_DIR / "bench_seq.csv"
    mpi_csv = RESULTS_DIR / "bench_mpi.csv"
    
    seq = pd.read_csv(seq_csv)
    mpi = pd.read_csv(mpi_csv)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    seq_avg = seq.groupby('n')['memory_mb'].mean().reset_index()
    Ns = sorted(seq_avg['n'].unique())
    
    seq_mem = seq_avg.set_index('n')['memory_mb'].reindex(Ns).values
    ax.plot(Ns, seq_mem, 'o-', label='Последовательная версия', linewidth=2, markersize=8)

    procs_list = [1, 2, 4, 8]
    colors = ['blue', 'green', 'orange', 'red']
    markers = ['s', '^', 'D', 'v']
    
    for p, color, marker in zip(procs_list, colors, markers):
        mpi_data = mpi[mpi['np'] == p]

        mpi_avg = mpi_data.groupby('n')['memory_mb'].mean().reset_index()
        mpi_mem = mpi_avg.set_index('n')['memory_mb'].reindex(Ns).values
        ax.plot(Ns, mpi_mem, f'{marker}-', label=f'MPI (p={p})', linewidth=2, 
                markersize=8, color=color, alpha=0.7)
    
    ax.set_xscale('log')
    ax.set_xlabel('Количество точек N', fontsize=12)
    ax.set_ylabel('Память (МБ)', fontsize=12)
    ax.set_title('Сравнение расхода памяти', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', ls=':', alpha=0.5)
    
    out_path = RESULTS_DIR / "plot_5_memory_usage.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    
    print("Generating plots...\n")
    plot_1_hull_visualization()
    plot_2_seq_vs_mpi1()
    
    dists = ['uniform_disk', 'circle', 'square']
    for dist in dists:
        print(f"\n--- Processing distribution: {dist} ---")
        plot_3_speedup_by_procs(dist)

    plot_4_speedup_by_N()
    plot_5_memory_usage()

    print(f"\nAll plots saved to {RESULTS_DIR}/")

if __name__ == "__main__":
    main()