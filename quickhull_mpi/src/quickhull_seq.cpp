#include <chrono>
#include <iostream>
#include "quickhull_core.hpp"

int main(int argc, char** argv) {
    try {
        std::string hullOut, pointsOut;
        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--hull-out" && i + 1 < argc) hullOut = argv[++i];
            else if (a == "--points-out" && i + 1 < argc) pointsOut = argv[++i];
            else args.push_back(a);
        }
        std::vector<Point> pts;
        if (args.size() >= 4 && args[0] == "test")
            pts = generatePoints(0, std::stoll(args[1]), args[2], std::stoi(args[3]));
        else if (args.size() >= 2 && args[0] == "file")
            pts = readPoints(args[1]);
        else
            throw std::runtime_error("usage: test <N> <dist> <seed> [csv] | file <path>");
        const std::size_t n = pts.size();
        writePoints(pointsOut, pts);

        const auto t1 = std::chrono::steady_clock::now();
        double val[DIRS];
        Point ext[DIRS];
        findExtremes(pts, val, ext);
        discardInterior(pts, ext);
        const std::vector<Point> hull = quickhull(pts);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        const double mem = peakMemoryMB();

        std::cout << "N=" << n << " hull_size=" << hull.size() << " time_ms=" << sec * 1000
                  << " memory_mb=" << mem << "\n";
        writePoints(hullOut, hull);
        if (args[0] == "test" && args.size() >= 5) {
            std::ofstream csv(args[4], std::ios::app);
            csv << n << "," << hull.size() << "," << sec << "," << mem << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
