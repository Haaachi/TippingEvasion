#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double D_A_STAR5 = 0.13080883509584;
constexpr double D_X_STAR5 = 0.11351194;
constexpr double D_C_STAR5 = 0.14870;
constexpr double D_R = 1.0;

// Fast, high-quality xoshiro256** PRNG + cached Box-Muller normal generator
struct FastRng {
    uint64_t s[4];
    bool has_spare = false;
    double spare = 0.0;

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit FastRng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(seed);
    }

    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline double normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1, u2;
        do {
            u1 = uniform01();
        } while (u1 <= 1e-15);
        u2 = uniform01();
        double mag = std::sqrt(-2.0 * std::log(u1));
        double ang = 6.28318530717958647692 * u2;
        spare = mag * std::sin(ang);
        has_spare = true;
        return mag * std::cos(ang);
    }
};

inline void star5_rhs(const std::array<double, 10>& y, double theta, double D_N,
                      std::array<double, 10>& f) {
    // Node 0 = hub (degree 4), nodes 1..4 = leaves (degree 1)
    const double N0 = y[0], R0 = y[5];
    double sumN_leaves = y[1] + y[2] + y[3] + y[4];
    double sumR_leaves = y[6] + y[7] + y[8] + y[9];

    double P0 = R0 * N0 * N0;
    f[0] = P0 - theta * N0 - D_N * (4.0 * N0 - sumN_leaves);
    f[5] = 2.0 - R0 - P0 - D_R * (4.0 * R0 - sumR_leaves);

    for (int i = 1; i < 5; ++i) {
        double Ni = y[i], Ri = y[5 + i];
        double Pi = Ri * Ni * Ni;
        f[i] = Pi - theta * Ni - D_N * (Ni - N0);
        f[5 + i] = 2.0 - Ri - Pi - D_R * (Ri - R0);
    }
}

struct TrajResult {
    int branch_1p08 = 0;   // 0=collapsed, 1=hub, 2=leaf, 3=other/multi
    int end_patch = -1;    // -1=collapsed prefold/never lived past 1.0, 0=hub, 1=leaf
    double theta_end = 0.0;
    bool survived_postfold = false;
};

TrajResult run_star5_sde(double D_N, double sigma, double ramp_rate, bool multiplicative,
                         uint64_t seed, double theta_start = 0.94, double theta_max = 1.75,
                         double dt = 0.005) {
    FastRng rng(seed);
    // Exact upper homogeneous equilibrium at theta_start (< 1)
    double n0 = (1.0 + std::sqrt(std::max(0.0, 1.0 - theta_start * theta_start))) / theta_start;
    double r0 = 2.0 / (1.0 + n0 * n0);

    std::array<double, 10> y, y_pred, f1, f2;
    for (int i = 0; i < 5; ++i) {
        y[i] = n0;
        y[5 + i] = r0;
    }

    // Small initial zero-mean relative perturbation (1e-5) so even ultra-low-noise runs break symmetry cleanly
    {
        auto perturb_block = [&](int off) {
            double u[5], mean = 0.0;
            for (int i = 0; i < 5; ++i) { u[i] = 2.0 * rng.uniform01() - 1.0; mean += u[i]; }
            mean /= 5.0;
            double mabs = 0.0;
            for (int i = 0; i < 5; ++i) { u[i] -= mean; mabs = std::max(mabs, std::abs(u[i])); }
            if (mabs > 0.0) {
                for (int i = 0; i < 5; ++i) y[off + i] *= (1.0 + 1e-5 * u[i] / mabs);
            }
        };
        perturb_block(0);
        perturb_block(5);
    }

    const double sqrt_dt = std::sqrt(dt);
    const double dtheta = ramp_rate * dt;
    double theta = theta_start;

    TrajResult res;
    bool recorded_1p08 = false;
    double last_active_theta = theta_start;
    int last_top_patch = -1;

    const int max_steps = static_cast<int>(std::ceil((theta_max - theta_start) / dtheta)) + 5;
    for (int step = 0; step < max_steps; ++step) {
        // Heun (RK2) for deterministic drift + Euler-Maruyama Wiener increment
        star5_rhs(y, theta, D_N, f1);
        double theta_next = theta + dtheta;
        for (int k = 0; k < 10; ++k) {
            double yp = y[k] + dt * f1[k];
            y_pred[k] = (yp > 0.0) ? yp : 0.0;
        }
        star5_rhs(y_pred, theta_next, D_N, f2);

        if (sigma > 0.0) {
            if (!multiplicative) {
                double s_amp = sigma * sqrt_dt;
                for (int k = 0; k < 10; ++k) {
                    double yn = y[k] + 0.5 * dt * (f1[k] + f2[k]) + s_amp * rng.normal();
                    y[k] = (yn > 0.0) ? yn : 0.0;
                }
            } else {
                double s_amp = sigma * sqrt_dt;
                for (int k = 0; k < 10; ++k) {
                    double yn = y[k] + 0.5 * dt * (f1[k] + f2[k]) + s_amp * y[k] * rng.normal();
                    y[k] = (yn > 0.0) ? yn : 0.0;
                }
            }
        } else {
            for (int k = 0; k < 10; ++k) {
                double yn = y[k] + 0.5 * dt * (f1[k] + f2[k]);
                y[k] = (yn > 0.0) ? yn : 0.0;
            }
        }
        theta = theta_next;

        // Sample diagnostics every 10 steps (Delta t = 0.05) to keep overhead near zero
        if ((step & 7) == 7) {
            double maxN = 0.0, sumN = 0.0;
            int top_p = 0;
            double top_prod = -1.0;
            for (int i = 0; i < 5; ++i) {
                sumN += y[i];
                if (y[i] > maxN) maxN = y[i];
                double prod = y[5 + i] * y[i] * y[i];
                if (prod > top_prod) { top_prod = prod; top_p = i; }
            }
            double meanN = 0.2 * sumN;

            if (!recorded_1p08 && theta >= 1.08) {
                recorded_1p08 = true;
                double maxLeaf = std::max({y[1], y[2], y[3], y[4]});
                if (maxN < 0.20) {
                    res.branch_1p08 = 0;
                } else if (y[0] > maxLeaf + 0.15 && y[0] > 0.30) {
                    res.branch_1p08 = 1;
                } else if (maxLeaf > y[0] + 0.15 && maxLeaf > 0.30) {
                    res.branch_1p08 = 2;
                } else {
                    res.branch_1p08 = 3;
                }
            }

            if (maxN >= 0.25) {
                last_active_theta = theta;
                last_top_patch = top_p;
            }
            if (meanN < 0.015 && maxN < 0.05) {
                break;
            }
        }
    }

    res.theta_end = last_active_theta;
    res.survived_postfold = (last_active_theta > 1.02);
    if (res.survived_postfold && last_top_patch >= 0) {
        res.end_patch = (last_top_patch == 0) ? 0 : 1;
    } else {
        res.end_patch = -1;
    }
    return res;
}

struct Task {
    std::string sweep;
    double ratio;
    double D_N;
    double sigma;
    double ramp_rate;
    bool multiplicative;
    int n_seeds;
    uint64_t seed_base;
};

struct Summary {
    Task task;
    double P_hub_end = 0.0;
    double P_leaf_end = 0.0;
    double P_collapsed_early = 0.0;
    double P_hub_1p08 = 0.0;
    double P_leaf_1p08 = 0.0;
    double P_leaf_to_hub = 0.0;
    double P_hub_to_leaf = 0.0;
    double mean_theta_end = 0.0;
    double std_theta_end = 0.0;
    double q25_theta_end = 0.0;
    double q50_theta_end = 0.0;
    double q75_theta_end = 0.0;
};

Summary evaluate_task(const Task& t) {
    Summary s;
    s.task = t;
    int n_hub_end = 0, n_leaf_end = 0, n_early = 0;
    int n_hub_08 = 0, n_leaf_08 = 0, n_l2h = 0, n_h2l = 0;
    std::vector<double> thetas;
    thetas.reserve(t.n_seeds);

    for (int k = 0; k < t.n_seeds; ++k) {
        TrajResult r = run_star5_sde(t.D_N, t.sigma, t.ramp_rate, t.multiplicative,
                                     t.seed_base + static_cast<uint64_t>(k) * 7919ULL);
        thetas.push_back(r.theta_end);
        if (r.end_patch == 0) n_hub_end++;
        else if (r.end_patch == 1) n_leaf_end++;
        else n_early++;

        if (r.branch_1p08 == 1) n_hub_08++;
        else if (r.branch_1p08 == 2) n_leaf_08++;

        if (r.branch_1p08 == 2 && r.end_patch == 0) n_l2h++;
        if (r.branch_1p08 == 1 && r.end_patch == 1) n_h2l++;
    }

    double invN = 1.0 / static_cast<double>(t.n_seeds);
    s.P_hub_end = n_hub_end * invN;
    s.P_leaf_end = n_leaf_end * invN;
    s.P_collapsed_early = n_early * invN;
    s.P_hub_1p08 = n_hub_08 * invN;
    s.P_leaf_1p08 = n_leaf_08 * invN;
    s.P_leaf_to_hub = n_l2h * invN;
    s.P_hub_to_leaf = n_h2l * invN;

    double mean = std::accumulate(thetas.begin(), thetas.end(), 0.0) * invN;
    double var = 0.0;
    for (double x : thetas) var += (x - mean) * (x - mean);
    s.mean_theta_end = mean;
    s.std_theta_end = std::sqrt(var * invN);
    std::sort(thetas.begin(), thetas.end());
    s.q25_theta_end = thetas[t.n_seeds / 4];
    s.q50_theta_end = thetas[t.n_seeds / 2];
    s.q75_theta_end = thetas[(3 * t.n_seeds) / 4];
    return s;
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<double> ratios = {
        0.75, 0.80, 0.84, 0.868, 0.90, 0.94, 0.97, 0.985, 0.992, 0.996,
        1.000, 1.004, 1.008, 1.015, 1.03, 1.06, 1.10, 1.137, 1.17, 1.21, 1.25
    };
    const int N_SEEDS = 60;

    std::vector<Task> tasks;
    uint64_t base_id = 100000ULL;

    // Sweep 1: Sustained additive white noise at slow ramp rate v = 2e-4
    const std::vector<double> sigmas_add = {1e-6, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2};
    for (double sig : sigmas_add) {
        for (double r : ratios) {
            tasks.push_back({"additive_noise", r, r * D_A_STAR5, sig, 2e-4, false, N_SEEDS, base_id});
            base_id += 1000000ULL;
        }
    }

    // Sweep 2: Finite ramp rate v at weak additive noise sigma = 1e-5
    const std::vector<double> ramp_rates = {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2};
    for (double v : ramp_rates) {
        for (double r : ratios) {
            tasks.push_back({"finite_ramp", r, r * D_A_STAR5, 1e-5, v, false, N_SEEDS, base_id});
            base_id += 1000000ULL;
        }
    }

    // Sweep 3: Sustained multiplicative noise at slow ramp rate v = 2e-4
    const std::vector<double> sigmas_mul = {1e-4, 1e-3, 3e-3, 1e-2, 3e-2};
    for (double sig : sigmas_mul) {
        for (double r : ratios) {
            tasks.push_back({"multiplicative_noise", r, r * D_A_STAR5, sig, 2e-4, true, N_SEEDS, base_id});
            base_id += 1000000ULL;
        }
    }

    const size_t total = tasks.size();
    std::vector<Summary> results(total);
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> done_cnt{0};

    unsigned int n_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::cout << "Launching " << total << " grid points (" << (total * N_SEEDS)
              << " SDE trajectories) on " << n_threads << " threads...\n" << std::flush;

    std::vector<std::thread> workers;
    for (unsigned int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= total) break;
                results[idx] = evaluate_task(tasks[idx]);
                size_t d = done_cnt.fetch_add(1) + 1;
                if (d % 42 == 0 || d == total) {
                    std::cout << "  Progress: " << d << " / " << total << "\n" << std::flush;
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    const std::string out_path = (argc > 1) ? std::string(argv[1]) : "data/derived/manuscript_theory/STAR5_NOISE_RAMP_ROBUSTNESS.json";
    std::ofstream fout(out_path);
    fout << std::fixed << std::setprecision(6);
    fout << "{\n"
         << "  \"meta\": {\n"
         << "    \"model\": \"quadratic_star5\",\n"
         << "    \"D_A\": " << std::setprecision(12) << D_A_STAR5 << ",\n"
         << "    \"D_X\": " << D_X_STAR5 << ",\n"
         << "    \"D_C\": " << D_C_STAR5 << ",\n"
         << "    \"dt\": 0.005,\n"
         << "    \"theta_start\": 0.94,\n"
         << "    \"theta_max\": 1.75,\n"
         << "    \"n_seeds\": " << N_SEEDS << "\n"
         << "  },\n"
         << "  \"records\": [\n";
    fout << std::setprecision(6);
    for (size_t i = 0; i < total; ++i) {
        const auto& s = results[i];
        fout << "    {"
             << "\"sweep\": \"" << s.task.sweep << "\", "
             << "\"ratio\": " << s.task.ratio << ", "
             << "\"D_N\": " << s.task.D_N << ", "
             << "\"sigma\": " << std::scientific << s.task.sigma << std::fixed << ", "
             << "\"ramp_rate\": " << std::scientific << s.task.ramp_rate << std::fixed << ", "
             << "\"multiplicative\": " << (s.task.multiplicative ? "true" : "false") << ", "
             << "\"P_hub_end\": " << s.P_hub_end << ", "
             << "\"P_leaf_end\": " << s.P_leaf_end << ", "
             << "\"P_collapsed_early\": " << s.P_collapsed_early << ", "
             << "\"P_hub_1p08\": " << s.P_hub_1p08 << ", "
             << "\"P_leaf_1p08\": " << s.P_leaf_1p08 << ", "
             << "\"P_leaf_to_hub\": " << s.P_leaf_to_hub << ", "
             << "\"P_hub_to_leaf\": " << s.P_hub_to_leaf << ", "
             << "\"mean_theta_end\": " << s.mean_theta_end << ", "
             << "\"std_theta_end\": " << s.std_theta_end << ", "
             << "\"q25_theta_end\": " << s.q25_theta_end << ", "
             << "\"q50_theta_end\": " << s.q50_theta_end << ", "
             << "\"q75_theta_end\": " << s.q75_theta_end
             << "}" << (i + 1 < total ? "," : "") << "\n";
    }
    fout << "  ]\n}\n";
    fout.close();
    std::cout << "DONE! Wrote " << out_path << "\n";
    return 0;
}
