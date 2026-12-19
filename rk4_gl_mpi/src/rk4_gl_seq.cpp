#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gl4 {
constexpr double sq3 = 1.7320508075688772935;
constexpr double c1  = 0.5 - sq3 / 6.0;
constexpr double c2  = 0.5 + sq3 / 6.0;
constexpr double a11 = 0.25;
constexpr double a12 = 0.25 - sq3 / 6.0;
constexpr double a21 = 0.25 + sq3 / 6.0;
constexpr double a22 = 0.25;
constexpr double b1  = 0.5;
constexpr double b2  = 0.5;
}

inline double alpha_of(int i) {
    return 0.5 + 0.01 * static_cast<double>(i % 20);
}

inline double exact_component(int i, double t) {
    return static_cast<double>(i + 1) * std::exp(-alpha_of(i) * t);
}

struct Problem {
    int n = 0;
    int row_start = 0;
    int local_n = 0;
    bool is_test = false;
    double row_abs_max = 0.0;
    std::vector<double> A;
    std::vector<double> g;
    std::vector<double> y0;
};

void build_test_rows(Problem& p, int n, int row_start, int local_n) {
    p.n = n;
    p.row_start = row_start;
    p.local_n = local_n;
    p.is_test = true;
    p.A.assign(static_cast<std::size_t>(local_n) * n, 0.0);
    p.y0.resize(local_n);
    p.g.clear();

    const double far = 0.05 / static_cast<double>(n);
    double gmax = 0.0;

    for (int li = 0; li < local_n; ++li) {
        const int gi = row_start + li;
        double* row = p.A.data() + static_cast<std::size_t>(li) * n;
        double off_sum = 0.0;

        for (int j = 0; j < n; ++j) {
            if (j == gi) continue;
            const double v = (j == gi - 1 || j == gi + 1) ? 0.25 : far;
            row[j] = v;
            off_sum += std::fabs(v);
        }

        const double d = -(off_sum + 2.0);
        row[gi] = d;
        gmax = std::max(gmax, off_sum + std::fabs(d));
        p.y0[li] = static_cast<double>(gi + 1);
    }
    p.row_abs_max = gmax;
}

inline void matvec1(const double* A, int rows, int n, const double* x, double* y) {
    for (int i = 0; i < rows; ++i) {
        const double* row = A + static_cast<std::size_t>(i) * n;
        double s = 0.0;
        for (int j = 0; j < n; ++j) {
            s += row[j] * x[j];
        }
        y[i] = s;
    }
}

inline void matvec2(const double* A, int rows, int n,
                    const double* x1, const double* x2, double* y1, double* y2) {
    for (int i = 0; i < rows; ++i) {
        const double* row = A + static_cast<std::size_t>(i) * n;
        double s1 = 0.0;
        double s2 = 0.0;
        for (int j = 0; j < n; ++j) {
            const double a = row[j];
            s1 += a * x1[j];
            s2 += a * x2[j];
        }
        y1[i] = s1;
        y2[i] = s2;
    }
}

struct Comm {
    int rank = 0;
    int size = 1;

    void gather(const double* loc, int cnt, double* glob) const {
        std::copy(loc, loc + cnt, glob);
    }

    void gather_pair(const double* loc, int ln, double* g1, double* g2, double*) const {
        std::copy(loc, loc + ln, g1);
        std::copy(loc + ln, loc + 2 * ln, g2);
    }

    void sum(const double* in, double* out, int cnt) const {
        std::copy(in, in + cnt, out);
    }

    void max(const double* in, double* out, int cnt) const {
        std::copy(in, in + cnt, out);
    }
};

static double wall_time() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double peakMemoryMB() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("VmHWM:", 0) == 0) return std::stol(line.substr(6)) / 1024.0;
    return -1.0;
}

struct Workspace {
    int n = 0;
    int local_n = 0;
    int ld = 0;
    std::vector<double> glob1;
    std::vector<double> glob2;
    std::vector<double> pack;
    std::vector<double> av1;
    std::vector<double> av2;
    double lin[2] = {0.0, 0.0};
    double lout[2] = {0.0, 0.0};

    void init(int n_, int ln_) {
        n = n_;
        local_n = ln_;
        ld = 2 * ln_;
        glob1.assign(n, 0.0);
        glob2.assign(n, 0.0);
        pack.assign(2 * n, 0.0);
        av1.assign(local_n, 0.0);
        av2.assign(local_n, 0.0);
    }
};

struct Stats {
    int stage_iters = 0;
    bool converged = true;
};

static double choose_omega(const Problem& p, const Comm& comm, double tau, double& q_est) {
    double rho = 0.0;
    comm.max(&p.row_abs_max, &rho, 1);

    const double re = -tau * rho * 0.25;
    const double im = -tau * rho * gl4::sq3 / 12.0;
    const double den = (1.0 - re) * (1.0 - re) + im * im;

    double omega = (den > 1e-30) ? (1.0 - re) / den : 1.0;
    omega = std::min(1.0, std::max(0.3, omega));

    const double q1 = std::hypot(1.0 - omega + omega * re, omega * im);
    const double q2 = std::hypot(1.0 - omega + omega * re * 0.65, omega * im * 0.65);
    q_est = std::max(q1, q2);

    return omega;
}

static Stats solve_ode(const Problem& p, const Comm& comm, int steps, double T,
                       double eps, int max_iters, Workspace& ws,
                       std::vector<double>& y, double& omega_out, double& q_out) {
    const int n = p.n;
    const int ln = p.local_n;
    const int ld = 2 * ln;
    const double tau = T / static_cast<double>(steps);
    const double omega = choose_omega(p, comm, tau, q_out);
    omega_out = omega;
    const double tol = 0.1 * eps;

    y = p.y0;
    std::vector<double> yg(n, 0.0);
    std::vector<double> Ay(ln, 0.0);
    std::vector<double> g1(ln, 0.0);
    std::vector<double> g2(ln, 0.0);
    std::vector<double> ye1(n, 0.0);
    std::vector<double> ye2(n, 0.0);
    std::vector<double> Aye1(ln, 0.0);
    std::vector<double> Aye2(ln, 0.0);
    std::vector<double> K(ld, 0.0);
    std::vector<double> AK(ld, 0.0);

    Stats st;

    for (int s = 0; s < steps; ++s) {
        const double tn = static_cast<double>(s) * tau;

        comm.gather(y.data(), ln, yg.data());
        matvec1(p.A.data(), ln, n, yg.data(), Ay.data());

        if (p.is_test) {
            const double t1 = tn + gl4::c1 * tau;
            const double t2 = tn + gl4::c2 * tau;
            for (int j = 0; j < n; ++j) {
                ye1[j] = exact_component(j, t1);
                ye2[j] = exact_component(j, t2);
            }
            matvec2(p.A.data(), ln, n, ye1.data(), ye2.data(), Aye1.data(), Aye2.data());
            for (int li = 0; li < ln; ++li) {
                const int gi = p.row_start + li;
                g1[li] = -alpha_of(gi) * ye1[gi] - Aye1[li];
                g2[li] = -alpha_of(gi) * ye2[gi] - Aye2[li];
            }
        } else {
            std::copy(p.g.begin(), p.g.end(), g1.begin());
            std::copy(p.g.begin(), p.g.end(), g2.begin());
        }

        for (int li = 0; li < ln; ++li) {
            K[li] = Ay[li] + g1[li];
            K[ln + li] = Ay[li] + g2[li];
        }

        comm.gather_pair(K.data(), ln, ws.glob1.data(), ws.glob2.data(), ws.pack.data());
        matvec2(p.A.data(), ln, n, ws.glob1.data(), ws.glob2.data(), AK.data(), AK.data() + ln);

        bool ok = false;
        for (int it = 0; it < max_iters; ++it) {
            double dd = 0.0;
            double kk = 0.0;

            for (int li = 0; li < ln; ++li) {
                const double f1 = Ay[li] + tau * (gl4::a11 * AK[li] + gl4::a12 * AK[ln + li]) + g1[li];
                const double f2 = Ay[li] + tau * (gl4::a21 * AK[li] + gl4::a22 * AK[ln + li]) + g2[li];

                const double k1n = K[li] + omega * (f1 - K[li]);
                const double k2n = K[ln + li] + omega * (f2 - K[ln + li]);

                const double d1 = k1n - K[li];
                const double d2 = k2n - K[ln + li];

                dd += d1 * d1 + d2 * d2;
                kk += k1n * k1n + k2n * k2n;

                K[li] = k1n;
                K[ln + li] = k2n;
            }

            ++st.stage_iters;
            ws.lin[0] = dd;
            ws.lin[1] = kk;
            comm.sum(ws.lin, ws.lout, 2);

            if (std::sqrt(ws.lout[0]) <= tol * (1.0 + std::sqrt(ws.lout[1]))) {
                ok = true;
                break;
            }

            comm.gather_pair(K.data(), ln, ws.glob1.data(), ws.glob2.data(), ws.pack.data());
            matvec2(p.A.data(), ln, n, ws.glob1.data(), ws.glob2.data(), AK.data(), AK.data() + ln);
        }

        if (!ok) {
            st.converged = false;
        }

        for (int li = 0; li < ln; ++li) {
            y[li] += tau * (gl4::b1 * K[li] + gl4::b2 * K[ln + li]);
        }
    }

    return st;
}

static Problem load_file_problem(const std::string& mat_path,
                                 const std::string& rhs_path,
                                 const std::string& y0_path) {
    Problem p;
    p.is_test = false;

    std::ifstream f_rhs(rhs_path);
    if (!f_rhs) {
        throw std::runtime_error("Cannot open rhs file: " + rhs_path);
    }

    double val = 0.0;
    while (f_rhs >> val) {
        p.g.push_back(val);
    }

    const int n = static_cast<int>(p.g.size());
    if (n <= 0) {
        throw std::runtime_error("Empty rhs file: " + rhs_path);
    }

    std::ifstream f_y0(y0_path);
    if (!f_y0) {
        throw std::runtime_error("Cannot open y0 file: " + y0_path);
    }

    p.y0.resize(n);
    for (int i = 0; i < n; ++i) {
        if (!(f_y0 >> p.y0[i])) {
            throw std::runtime_error("y0 must contain N numbers");
        }
    }

    std::ifstream f_mat(mat_path);
    if (!f_mat) {
        throw std::runtime_error("Cannot open matrix file: " + mat_path);
    }

    p.A.resize(static_cast<std::size_t>(n) * n);
    for (std::size_t i = 0; i < p.A.size(); ++i) {
        if (!(f_mat >> p.A[i])) {
            throw std::runtime_error("matrix must contain N*N numbers");
        }
    }

    double extra = 0.0;
    if (f_mat >> extra) {
        throw std::runtime_error("matrix has more than N*N numbers");
    }

    p.n = n;
    p.row_start = 0;
    p.local_n = n;

    double gmax = 0.0;
    for (int i = 0; i < n; ++i) {
        const double* row = p.A.data() + static_cast<std::size_t>(i) * n;
        double s = 0.0;
        for (int j = 0; j < n; ++j) {
            s += std::fabs(row[j]);
        }
        gmax = std::max(gmax, s);
    }
    p.row_abs_max = gmax;

    return p;
}

static void print_usage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  " << prog << " test <N> <steps> <T> <eps> <max_iters> [out_csv]\n"
              << "  " << prog << " file <matrix.txt> <rhs.txt> <y0.txt> <steps> <T> <eps> <max_iters> [out_csv]\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string mode = argv[1];
    Problem p;
    int steps = 0;
    int max_iters = 50;
    double T = 1.0;
    double eps = 1e-8;
    std::string out_csv;

    try {
        if (mode == "test") {
            if (argc < 7) {
                throw std::runtime_error("Insufficient arguments for test mode");
            }
            const int n = std::stoi(argv[2]);
            steps = std::stoi(argv[3]);
            T = std::stod(argv[4]);
            eps = std::stod(argv[5]);
            max_iters = std::stoi(argv[6]);
            if (argc >= 8) {
                out_csv = argv[7];
            }
            if (n <= 0) {
                throw std::runtime_error("N must be positive");
            }
            build_test_rows(p, n, 0, n);
        } else if (mode == "file") {
            if (argc < 9) {
                throw std::runtime_error("Insufficient arguments for file mode");
            }
            p = load_file_problem(argv[2], argv[3], argv[4]);
            steps = std::stoi(argv[5]);
            T = std::stod(argv[6]);
            eps = std::stod(argv[7]);
            max_iters = std::stoi(argv[8]);
            if (argc >= 10) {
                out_csv = argv[9];
            }
        } else {
            throw std::runtime_error("Unknown mode: " + mode);
        }

        if (steps <= 0 || T <= 0.0 || eps <= 0.0) {
            throw std::runtime_error("steps, T, eps must be positive");
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    Comm comm;
    Workspace ws;
    ws.init(p.n, p.local_n);

    std::vector<double> y;
    double omega = 1.0;
    double q_est = 0.0;

    const double t0 = wall_time();
    const Stats st = solve_ode(p, comm, steps, T, eps, max_iters, ws, y, omega, q_est);
    const double elapsed = wall_time() - t0;
    const double mem = peakMemoryMB();

    double max_err = 0.0;
    if (p.is_test) {
        for (int li = 0; li < p.local_n; ++li) {
            max_err = std::max(max_err, std::fabs(y[li] - exact_component(p.row_start + li, T)));
        }
    }

    if (!out_csv.empty()) {
        std::ofstream f(out_csv);
        if (!f) {
            std::cerr << "Cannot write " << out_csv << "\n";
            return 1;
        }
        f << p.n << "," << steps << "," << T << ","
          << std::fixed << std::setprecision(8) << elapsed << ","
          << st.stage_iters << ","
          << std::scientific << std::setprecision(6) << max_err << ","
          << std::fixed << std::setprecision(2) << mem << "\n";
        return 0;
    }

    std::cout << "SEQ finished: N=" << p.n << ", steps=" << steps
              << ", time=" << std::fixed << std::setprecision(6) << elapsed << " s"
              << ", memory_mb=" << std::fixed << std::setprecision(2) << mem
              << ", omega=" << std::setprecision(4) << omega
              << ", q_est=" << q_est
              << ", stage_iters=" << st.stage_iters;

    if (p.is_test) {
        std::cout << ", max_abs_err=" << std::scientific << std::setprecision(3) << max_err;
    }
    std::cout << "\n";

    if (q_est > 0.9) {
        std::cout << "WARNING: простая итерация сходится медленно (q=" << q_est
                  << "), увеличьте steps или используйте метод Ньютона\n";
    }

    if (!st.converged) {
        std::cout << "WARNING: достигнут max_iters не на всех шагах\n";
    }

    if (p.is_test) {
        const int show = std::min(5, p.n);
        std::cout << "First " << show << " components at t=" << T << ":\n";
        for (int i = 0; i < show; ++i) {
            const double ye = exact_component(i, T);
            std::cout << "  y[" << i << "]: num = " << std::fixed << std::setprecision(10) << y[i]
                      << " | exact = " << ye
                      << " | err = " << std::scientific << std::setprecision(3) << std::fabs(y[i] - ye) << "\n";
        }
    } else if (p.n <= 20) {
        std::cout << "y(T) = [";
        for (int i = 0; i < p.n; ++i) {
            std::cout << std::fixed << std::setprecision(6) << y[i];
            if (i + 1 < p.n) {
                std::cout << ", ";
            }
        }
        std::cout << "]\n";
    }

    return 0;
}