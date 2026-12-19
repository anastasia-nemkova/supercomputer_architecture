from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
SUMMARY_CSV = RESULTS_DIR / "summary_metrics.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

L2_PER_CORE_MB = 4.0 / 8.0
L3_SHARED_MB = 16.0 



def setup_style() -> None:
    plt.rcParams["figure.figsize"] = (8.5, 5.5)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.35
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11


def plot_time_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Сравнение времени выполнения обычной реализации и MPI с 1 процессом."""
    df_p1 = df[df["np"] == 1].sort_values("n")
    if df_p1.empty:
        return

    n_vals = df_p1["n"].to_numpy()
    t_seq = df_p1["seq_time_sec"].to_numpy()
    t_mpi1 = df_p1["mpi_time_sec"].to_numpy()

    fig, ax = plt.subplots()
    ax.plot(n_vals, t_seq, "o--", color="blue", linewidth=1.8, markersize=6, label="Последовательная реализация")
    ax.plot(n_vals, t_mpi1, "o-", color="red", linewidth=1.8, markersize=6, label="MPI (np=1)")

    ax.set_title("Сравнение времени выполнения последовательной и MPI (np=1) версий")
    ax.set_xlabel("Размерность задачи N")
    ax.set_ylabel("Время выполнения, с")
    ax.set_xticks(n_vals)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Сохранён график: {out_path}")


def plot_speedup_vs_procs(df: pd.DataFrame, out_path: Path) -> None:
    """Ускорение S(p) в зависимости от числа процессов для выбранных размерностей N."""
    all_n = sorted(df["n"].unique())
    if not all_n:
        return

    candidates = [100, 500, 1000, 5000]
    selected_n = []
    for c in candidates:
        closest = min(all_n, key=lambda x: abs(x - c))
        if closest not in selected_n:
            selected_n.append(closest)

    procs = sorted(df["np"].unique())
    colors = ["red", "blue", "green", "purple"]

    fig, ax = plt.subplots()
    ax.plot(procs, procs, "k--", linewidth=1.6, marker="o", markersize=5, label="Идеальное ускорение S(p) = p")

    for idx, n_val in enumerate(selected_n):
        sub = df[df["n"] == n_val].sort_values("np")
        p_vals = sub["np"].to_numpy()
        s_vals = sub["speedup"].to_numpy()
        color = colors[idx % len(colors)]

        ax.plot(
            p_vals,
            s_vals,
            "o-",
            color=color,
            linewidth=1.8,
            markersize=6,
            label=f"Ускорение при N={n_val}",
        )
        for pv, sv in zip(p_vals, s_vals):
            if pv > 1:
                ax.annotate(
                    f"{sv:.2f}",
                    xy=(pv, sv),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=color,
                )

    max_ideal = max(procs)
    ax.set_title("Ускорение S(p) в зависимости от числа процессов")
    ax.set_xlabel("Число процессов MPI (p)")
    ax.set_ylabel("Ускорение S(p)")
    ax.set_xticks(procs)
    ax.set_ylim(bottom=0.8, top=max_ideal * 1.1)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Сохранён график: {out_path}")


def plot_speedup_vs_dim(df: pd.DataFrame, out_path: Path) -> None:
    """Ускорение S(p) для максимального числа процессов в зависимости от N."""
    procs = sorted(df["np"].unique())
    if not procs:
        return
    target_p = max(procs)

    sub = df[df["np"] == target_p].sort_values("n")
    if sub.empty:
        return

    all_n = sorted(sub["n"].unique())
    candidates = [100, 500, 1000, 2500, 5000]
    selected_n = []
    for c in candidates:
        closest = min(all_n, key=lambda x: abs(x - c))
        if closest not in selected_n:
            selected_n.append(closest)
    selected_n.sort()

    sub = sub[sub["n"].isin(selected_n)]
    n_vals = sub["n"].to_numpy()
    s_vals = sub["speedup"].to_numpy()

    fig, ax = plt.subplots()
    ax.axhline(
        y=target_p,
        color="black",
        linestyle="--",
        linewidth=1.6,
        label=f"Идеальное ускорение ({target_p}x)",
    )
    ax.plot(n_vals, s_vals, "o-", color="darkblue", linewidth=1.8,
            markersize=6, label="Реальное ускорение")

    for nv, sv in zip(n_vals, s_vals):
        ax.annotate(
            f"{sv:.2f}",
            xy=(nv, sv),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.set_title(f"Ускорение для {target_p} процессов в зависимости от размерности N")
    ax.set_xlabel("Размерность задачи N")
    ax.set_ylabel("Ускорение S(p)")
    ax.set_xticks(n_vals)
    ax.set_xticklabels([str(v) for v in n_vals])
    ax.set_ylim(bottom=0.0, top=target_p * 1.15)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Сохранён график: {out_path}")


def plot_memory_usage():
    """График: расход памяти в зависимости от N для SEQ и разных p."""
    print("Plot: Memory usage...")
    seq_csv = RESULTS_DIR / "bench_seq.csv"
    mpi_csv = RESULTS_DIR / "bench_mpi.csv"
    seq = pd.read_csv(seq_csv)
    mpi = pd.read_csv(mpi_csv)

    fig, ax = plt.subplots(figsize=(10, 6))

    seq_avg = seq.groupby('n')['memory_mb'].mean().reset_index()
    Ns = sorted(seq_avg['n'].unique())
    seq_mem = seq_avg.set_index('n')['memory_mb'].reindex(Ns).values
    ax.plot(Ns, seq_mem, 'o-', label='Последовательная версия',
            linewidth=2, markersize=8)

    procs_list = [1, 2, 4, 8]
    colors = ['blue', 'green', 'orange', 'red']
    markers = ['s', '^', 'D', 'v']
    for p, color, marker in zip(procs_list, colors, markers):
        mpi_data = mpi[mpi['np'] == p]
        mpi_avg = mpi_data.groupby('n')['memory_mb'].mean().reset_index()
        mpi_mem = mpi_avg.set_index('n')['memory_mb'].reindex(Ns).values
        ax.plot(Ns, mpi_mem, f'{marker}-', label=f'MPI (p={p})',
                linewidth=2, markersize=8, color=color, alpha=0.7)

    ax.set_xscale('log')
    ax.set_xlabel('Размерность задачи N', fontsize=12)
    ax.set_ylabel('Память (МБ)', fontsize=12)
    ax.set_title('Сравнение расхода памяти', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', ls=':', alpha=0.5)

    out_path = FIGURES_DIR / "plot_memory_usage.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


def main() -> None:
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not SUMMARY_CSV.exists():
        print(f"Файл {SUMMARY_CSV} не найден. Сначала запустите `python3 scripts/run_benchmarks.py`.")
        return

    df = pd.read_csv(SUMMARY_CSV)
    if df.empty:
        print(f"Файл {SUMMARY_CSV} пуст.")
        return

    plot_time_comparison(df, FIGURES_DIR / "fig1_time_comparison.png")
    plot_speedup_vs_procs(df, FIGURES_DIR / "fig2_speedup_vs_procs.png")
    plot_speedup_vs_dim(df, FIGURES_DIR / "fig3_speedup_vs_dim.png")
    plot_memory_usage()

    print(f"\nВсе графики сохранены в директорию: {FIGURES_DIR}")


if __name__ == "__main__":
    main()