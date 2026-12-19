#include <mpi.h>
#include <iostream>
#include "quickhull_core.hpp"

static MPI_Datatype MPI_POINT;

// Глобальные крайние точки по 8 направлениям
static void globalExtremes(const std::vector<Point>& pts, int rank, Point ext[DIRS]) {
    double val[DIRS];
    Point local[DIRS];
    findExtremes(pts, val, local);
    struct { double v; int r; } in[DIRS], out[DIRS];
    for (int k = 0; k < DIRS; ++k) in[k] = {val[k], rank};
    MPI_Allreduce(in, out, DIRS, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    for (int k = 0; k < DIRS; ++k)
        if (out[k].r != rank) local[k] = {0, 0};
    MPI_Allreduce(local, ext, 2 * DIRS, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

// Собирает локальные оболочки в rank 0
static void gatherHull(std::vector<Point>& hull, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    if (size == 1) return;
    const int mine = static_cast<int>(hull.size());
    std::vector<int> counts(size), displs(size);
    MPI_Gather(&mine, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    int total = 0;
    for (int i = 0; i < size; ++i) { 
        displs[i] = total; total += counts[i]; 
    }
    std::vector<Point> all(rank == 0 ? total : 0);
    MPI_Gatherv(hull.data(), mine, MPI_POINT, all.data(), counts.data(), displs.data(), MPI_POINT, 0, comm);
    if (rank == 0) {
        hull = quickhull(all);
    }
}

static std::vector<Point> scatterFile(const std::string& path, int rank, int size, long long& n) {
    std::vector<Point> all;
    n = 0;
    if (rank == 0) {
        try { all = readPoints(path); n = static_cast<long long>(all.size()); }
        catch (const std::exception&) { n = -1; }
    }
    MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    if (n < 0) throw std::runtime_error("Cannot open file: " + path);
    std::vector<int> counts(size), displs(size);
    for (int i = 0; i < size; ++i) {
        displs[i] = static_cast<int>(n * i / size);
        counts[i] = static_cast<int>(n * (i + 1) / size) - displs[i];
    }
    std::vector<Point> local(counts[rank]);
    MPI_Scatterv(all.data(), counts.data(), displs.data(), MPI_POINT,
                 local.data(), counts[rank], MPI_POINT, 0, MPI_COMM_WORLD);
    return local;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Type_contiguous(2, MPI_DOUBLE, &MPI_POINT);
    MPI_Type_commit(&MPI_POINT);
    int rc = 0;
    try {
        std::string hullOut;
        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--hull-out" && i + 1 < argc) hullOut = argv[++i];
            else args.push_back(argv[i]);
        }
        long long n = 0;
        std::vector<Point> pts;
        if (args.size() >= 4 && args[0] == "test") {
            n = std::stoll(args[1]);
            const long long lo = n * rank / size, hi = n * (rank + 1) / size;
            pts = generatePoints(lo, hi - lo, args[2], std::stoi(args[3]));
        } else if (args.size() >= 2 && args[0] == "file") {
            pts = scatterFile(args[1], rank, size, n);
        } else {
            throw std::runtime_error("usage: test <N> <dist> <seed> [csv] | file <path>");
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double t1 = MPI_Wtime();
        Point ext[DIRS];
        globalExtremes(pts, rank, ext);
        discardInterior(pts, ext);
        std::vector<Point> hull = quickhull(pts);
        gatherHull(hull, MPI_COMM_WORLD);
        const double mineSec = MPI_Wtime() - t1, mineMem = peakMemoryMB();

        double sec = 0, mem = 0; 
        MPI_Reduce(&mineSec, &sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&mineMem, &mem, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            std::cout << "N=" << n << " hull_size=" << hull.size() << " time_ms=" << sec * 1000
                      << " procs=" << size << " memory_mb=" << mem << "\n";
            writePoints(hullOut, hull);
            if (args[0] == "test" && args.size() >= 5) {
                std::ofstream csv(args[4], std::ios::app);
                csv << size << "," << n << "," << hull.size() << "," << sec << "," << mem << "\n";
            }
        }
    } catch (const std::exception& e) {
        if (rank == 0) std::cerr << "Error: " << e.what() << "\n";
        rc = 1;
    }
    MPI_Type_free(&MPI_POINT);
    MPI_Finalize();
    return rc;
}
