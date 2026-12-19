#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Point { double x, y; };

inline double cross(const Point& o, const Point& a, const Point& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}
inline bool lexLess(const Point& a, const Point& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// Генерация: точка i зависит только от (seed, i)
inline double uniform01(std::uint64_t k) {
    k += 0x9E3779B97F4A7C15ULL;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ULL;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBULL;
    k ^= k >> 31;
    return (k >> 11) * 0x1.0p-53;
}

inline std::vector<Point> generatePoints(long long first, long long count,
                                         const std::string& dist, int seed) {
    const bool square = dist == "square", disk = dist == "uniform_disk" || dist == "disk",
               circle = dist == "circle";
    if (!square && !disk && !circle) {
        throw std::runtime_error("Unknown distribution: " + dist);
    }
    const double TAU = 6.283185307179586;
    const std::uint64_t base = static_cast<std::uint64_t>(seed) << 40;
    std::vector<Point> pts(count);
    for (long long j = 0; j < count; ++j) {
        const std::uint64_t k = base + 3 * static_cast<std::uint64_t>(first + j);
        const double u = uniform01(k), v = uniform01(k + 1);
        if (square) {
            pts[j] = {2 * u - 1, 2 * v - 1};
            continue;
        }
        double r = std::sqrt(u);
        if (circle)  // преобразование Бокса-Мюллера, sigma = 0.01
            r = 1.0 + 0.01 * std::sqrt(-2 * std::log(1.0 - u)) * std::cos(TAU * uniform01(k + 2));
        pts[j] = {r * std::cos(TAU * v), r * std::sin(TAU * v)};
    }
    return pts;
}

inline std::vector<Point> readPoints(const std::string& filename) {
    std::ifstream in(filename);
    if (!in) throw std::runtime_error("Cannot open file: " + filename);
    std::vector<Point> pts;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        double a, b;
        if (iss >> a >> b) pts.push_back({a, b});
    }
    return pts;
}

//  Quickhull
inline void hullSide(Point* first, Point* last, Point P, Point Q, std::vector<Point>& out) {
    if (first == last) return;
    Point C = *first;
    double best = cross(P, Q, C);
    for (Point* it = first + 1; it != last; ++it) {
        const double d = cross(P, Q, *it);
        if (d < best || (d == best && lexLess(C, *it))) { best = d; C = *it; }
    }
    Point* m1 = std::partition(first, last, [&](const Point& p) { return cross(P, C, p) < 0; });
    Point* m2 = std::partition(m1, last, [&](const Point& p) { return cross(C, Q, p) < 0; });
    hullSide(first, m1, P, C, out);
    out.push_back(C);
    hullSide(m1, m2, C, Q, out);
}

// Вершины оболочки против часовой стрелки
inline std::vector<Point> quickhull(std::vector<Point>& pts) {
    std::vector<Point> out;
    if (pts.empty()) return out;
    const auto mm = std::minmax_element(pts.begin(), pts.end(), lexLess);
    const Point A = *mm.first, B = *mm.second;
    out.push_back(A);
    if (!lexLess(A, B)) return out; 
    Point* first = pts.data();
    Point* last = first + pts.size();
    Point* m1 = std::partition(first, last, [&](const Point& p) { return cross(A, B, p) < 0; });
    Point* m2 = std::partition(m1, last, [&](const Point& p) { return cross(B, A, p) < 0; });
    hullSide(first, m1, A, B, out);
    out.push_back(B);
    hullSide(m1, m2, B, A, out);
    return out;
}

// Фильтр Акла-Туссена
constexpr int DIRS = 8; 
inline void projections(const Point& p, double v[DIRS]) {
    v[0] = p.x;  
    v[1] = p.x + p.y;  
    v[2] = p.y;  
    v[3] = p.y - p.x;
    v[4] = -p.x; 
    v[5] = -p.x - p.y; 
    v[6] = -p.y; 
    v[7] = p.x - p.y;
}

inline void findExtremes(const std::vector<Point>& pts, double val[DIRS], Point ext[DIRS]) {
    for (int k = 0; k < DIRS; ++k) { val[k] = -HUGE_VAL; ext[k] = {0, 0}; }
    for (const Point& p : pts) {
        double v[DIRS];
        projections(p, v);
        for (int k = 0; k < DIRS; ++k)
            if (v[k] > val[k]) { val[k] = v[k]; ext[k] = p; }
    }
}

// Удаляет точки строго внутри восьмиугольника
inline void discardInterior(std::vector<Point>& pts, const Point ext[DIRS]) {
    std::vector<Point> poly;
    for (int k = 0; k < DIRS; ++k)
        if (poly.empty() || poly.back().x != ext[k].x || poly.back().y != ext[k].y)
            poly.push_back(ext[k]);
    if (poly.size() > 1 && poly.front().x == poly.back().x && poly.front().y == poly.back().y)
        poly.pop_back();
    if (poly.size() < 3) return;
    pts.erase(std::remove_if(pts.begin(), pts.end(), [&](const Point& p) {
        for (std::size_t i = 0; i < poly.size(); ++i)
            if (cross(poly[i], poly[(i + 1) % poly.size()], p) <= 0) return false;
        return true;
    }), pts.end());
}

// Пиковая память процесса
inline double peakMemoryMB() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmHWM:", 0) == 0) return std::stol(line.substr(6)) / 1024.0;
    return -1.0;
}

inline void writePoints(const std::string& path, const std::vector<Point>& pts) {
    if (path.empty()) return;
    std::ofstream out(path);
    out.precision(17);
    for (const Point& p : pts) out << p.x << " " << p.y << "\n";
}
