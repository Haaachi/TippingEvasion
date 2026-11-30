#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

extern "C" {
void dgesv_(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv,
            double* b, const int* ldb, int* info);
void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a, const int* lda,
            double* wr, double* wi, double* vl, const int* ldvl, double* vr, const int* ldvr,
            double* work, const int* lwork, int* info);
}

using Vec = std::vector<double>;

namespace {

inline int idx_cm(int r, int c, int nrows) { return c * nrows + r; }

bool solve_linear(int n, const Vec& A_rowmajor, const Vec& b_in, Vec& x_out) {
    Vec A_cm(n * n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            A_cm[idx_cm(r, c, n)] = A_rowmajor[r * n + c];
    x_out = b_in;
    std::vector<int> ipiv(n);
    int nrhs = 1, info = 0;
    dgesv_(&n, &nrhs, A_cm.data(), &n, ipiv.data(), x_out.data(), &n, &info);
    return info == 0;
}

struct EigResult {
    bool ok = false;
    Vec wr, wi;
    std::vector<Vec> vl, vr;
};

EigResult eig_full(int n, const Vec& A_rowmajor) {
    EigResult res;
    Vec A_cm(n * n);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            A_cm[idx_cm(r, c, n)] = A_rowmajor[r * n + c];
    res.wr.assign(n, 0.0);
    res.wi.assign(n, 0.0);
    Vec VL(n * n), VR(n * n);
    int lwork = 8 * n, info = 0;
    Vec work(lwork);
    char jobvl = 'V', jobvr = 'V';
    dgeev_(&jobvl, &jobvr, &n, A_cm.data(), &n, res.wr.data(), res.wi.data(),
           VL.data(), &n, VR.data(), &n, work.data(), &lwork, &info);
    res.ok = (info == 0);
    res.vl.assign(n, Vec(n, 0.0));
    res.vr.assign(n, Vec(n, 0.0));
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            res.vl[k][i] = VL[idx_cm(i, k, n)];
            res.vr[k][i] = VR[idx_cm(i, k, n)];
        }
    }
    return res;
}

double max_norm(const Vec& v) {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}
double l2_norm(const Vec& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}
double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

enum class ModelKind { QUADRATIC_ALPHA, SAT_PER_CAPITA, SAT_TOTAL, SIS_TWO_FIELD };

struct StarParams {
    ModelKind kind = ModelKind::QUADRATIC_ALPHA;
    double alpha = 0.0;
    double a_sat = 1.0;
    double beta_sat = 0.5;
    double w_leaf = 0.0;
    double gamma_norm = 0.0;
    double D_R = 1.0;

    inline void local_react(double N, double R, double mu, double& fN, double& fR) const {
        if (kind == ModelKind::QUADRATIC_ALPHA) {
            double P = R * (alpha * N + N * N);
            fN = P - mu * N;
            fR = 2.0 - R - P;
        } else if (kind == ModelKind::SAT_PER_CAPITA) {
            double s = std::sqrt(1.0 + 2.0 * a_sat);
            double c = 0.25 * (1.0 + s) * (1.0 + s);
            double P = R * (c * N * N / (1.0 + a_sat * N));
            fN = P - mu * N;
            fR = 2.0 - R - P;
        } else if (kind == ModelKind::SAT_TOTAL) {
            double P = R * (N * N / (1.0 + beta_sat * N * N));
            fN = P - mu * N;
            fR = 2.0 - R - P;
        } else {
            double Lam = 2.0, d = 1.0, del = 0.1, gam = 0.1, beta = 2.0, a = 2.0;
            double tr = mu * N / (1.0 + a * N);
            double inf = beta * R * N;
            fN = inf - (d + del + gam) * N - tr;
            fR = Lam - d * R - inf + gam * N + tr;
        }
    }

    double mu_H() const {
        if (kind == ModelKind::QUADRATIC_ALPHA) return 2.0 / (2.0 - alpha);
        if (kind == ModelKind::SAT_PER_CAPITA) return 1.0;
        if (kind == ModelKind::SAT_TOTAL) return 1.0 / std::sqrt(1.0 + beta_sat);
        return 2.8 + 3.4 * 3.4 / (4.0 * 4.4);
    }

    bool homog_upper(double mu, double& N_out, double& R_out) const {
        if (kind == ModelKind::SIS_TWO_FIELD) {
            double disc = 3.4 * 3.4 - 4.0 * 4.4 * (mu - 2.8);
            if (disc < 0) return false;
            N_out = (3.4 + std::sqrt(disc)) / 8.8;
            R_out = 2.0 - 1.1 * N_out;
            return N_out > 0 && R_out > 0;
        }
        double N = 2.5 / std::max(mu, 0.1);
        for (int it = 0; it < 60; ++it) {
            double P_over_R = 0.0, dP_over_R = 0.0;
            if (kind == ModelKind::QUADRATIC_ALPHA) {
                P_over_R = alpha * N + N * N;
                dP_over_R = alpha + 2.0 * N;
            } else if (kind == ModelKind::SAT_PER_CAPITA) {
                double s = std::sqrt(1.0 + 2.0 * a_sat);
                double c = 0.25 * (1.0 + s) * (1.0 + s);
                double denom = 1.0 + a_sat * N;
                P_over_R = c * N * N / denom;
                dP_over_R = c * (2.0 * N * denom - a_sat * N * N) / (denom * denom);
            } else {
                double denom = 1.0 + beta_sat * N * N;
                P_over_R = N * N / denom;
                dP_over_R = 2.0 * N / (denom * denom);
            }
            double R = 2.0 / (1.0 + P_over_R);
            double dR = -2.0 * dP_over_R / ((1.0 + P_over_R) * (1.0 + P_over_R));
            double val = R * (P_over_R / N) - mu;
            double dval = dR * (P_over_R / N) + R * (dP_over_R * N - P_over_R) / (N * N);
            if (std::abs(val) < 1e-13) { N_out = N; R_out = R; return true; }
            if (std::abs(dval) < 1e-15) break;
            N = std::max(0.05, N - 0.8 * val / dval);
        }
        return false;
    }

    void rhs6(const Vec& x, double mu, double D_N, Vec& out) const {
        out.resize(6);
        double Nh = x[0], NH = x[1], NL = x[2], Rh = x[3], RH = x[4], RL = x[5];
        double fNh, fRh, fNH, fRH, fNL, fRL;
        local_react(Nh, Rh, mu, fNh, fRh);
        local_react(NH, RH, mu, fNH, fRH);
        local_react(NL, RL, mu, fNL, fRL);
        double kh = 4.0, kl = 1.0 + 3.0 * w_leaf;
        double ch = (1.0 - gamma_norm) + gamma_norm / kh;
        double cl = (1.0 - gamma_norm) + gamma_norm / kl;
        double LNh = 4.0 * Nh - 3.0 * NH - NL;
        double LNH = -Nh + (1.0 + w_leaf) * NH - w_leaf * NL;
        double LNL = -Nh - 3.0 * w_leaf * NH + (1.0 + 3.0 * w_leaf) * NL;
        double LRh = 4.0 * Rh - 3.0 * RH - RL;
        double LRH = -Rh + (1.0 + w_leaf) * RH - w_leaf * RL;
        double LRL = -Rh - 3.0 * w_leaf * RH + (1.0 + 3.0 * w_leaf) * RL;
        out[0] = fNh - D_N * ch * LNh;
        out[1] = fNH - D_N * cl * LNH;
        out[2] = fNL - D_N * cl * LNL;
        out[3] = fRh - D_R * LRh;
        out[4] = fRH - D_R * LRH;
        out[5] = fRL - D_R * LRL;
    }

    void rhs4(const Vec& x, double mu, double D_N, Vec& out) const {
        out.resize(4);
        double Nh = x[0], Nl = x[1], Rh = x[2], Rl = x[3];
        double fNh, fRh, fNl, fRl;
        local_react(Nh, Rh, mu, fNh, fRh);
        local_react(Nl, Rl, mu, fNl, fRl);
        double kh = 4.0, kl = 1.0 + 3.0 * w_leaf;
        double ch = (1.0 - gamma_norm) + gamma_norm / kh;
        double cl = (1.0 - gamma_norm) + gamma_norm / kl;
        out[0] = fNh - D_N * ch * 4.0 * (Nh - Nl);
        out[1] = fNl - D_N * cl * (Nl - Nh);
        out[2] = fRh - D_R * 4.0 * (Rh - Rl);
        out[3] = fRl - D_R * (Rl - Rh);
    }

    EigResult full10_eigs_from6(const Vec& x6, double mu, double D_N) const {
        Vec y(10);
        int mp[5] = {0, 1, 1, 1, 2};
        for (int i = 0; i < 5; ++i) {
            y[i] = x6[mp[i]];
            y[5 + i] = x6[3 + mp[i]];
        }
        auto eval10 = [&](const Vec& yy) {
            Vec res(10);
            double kh = 4.0, kl = 1.0 + 3.0 * w_leaf;
            for (int i = 0; i < 5; ++i) {
                double fN, fR;
                local_react(yy[i], yy[5 + i], mu, fN, fR);
                double LN = 0.0, LR = 0.0;
                if (i == 0) {
                    for (int j = 1; j < 5; ++j) { LN += (yy[0] - yy[j]); LR += (yy[5] - yy[5 + j]); }
                } else {
                    LN += (yy[i] - yy[0]);
                    LR += (yy[5 + i] - yy[5]);
                    for (int j = 1; j < 5; ++j) if (j != i) {
                        LN += w_leaf * (yy[i] - yy[j]);
                        LR += w_leaf * (yy[5 + i] - yy[5 + j]);
                    }
                }
                double ci = (1.0 - gamma_norm) + gamma_norm / ((i == 0) ? kh : kl);
                res[i] = fN - D_N * ci * LN;
                res[5 + i] = fR - D_R * LR;
            }
            return res;
        };
        Vec J(100, 0.0);
        double h = 1e-7;
        for (int j = 0; j < 10; ++j) {
            Vec yp = y, ym = y; yp[j] += h; ym[j] -= h;
            Vec fp = eval10(yp), fm = eval10(ym);
            for (int i = 0; i < 10; ++i) J[i * 10 + j] = (fp[i] - fm[i]) / (2.0 * h);
        }
        return eig_full(10, J);
    }

    double exact_DT_for_lambda(double lam) const {
        double muH = mu_H(), NH = 0, RH = 0;
        if (kind == ModelKind::SIS_TWO_FIELD) {
            NH = 17.0 / 44.0; RH = 2.0 - 1.1 * NH;
        } else {
            double best = 1e9;
            for (int k = 1; k < 20000; ++k) {
                double n = 0.0002 * k;
                double Por = (kind == ModelKind::QUADRATIC_ALPHA) ? (alpha * n + n * n)
                           : (kind == ModelKind::SAT_PER_CAPITA)
                                 ? (0.25 * std::pow(1.0 + std::sqrt(1.0 + 2.0 * a_sat), 2) * n * n / (1.0 + a_sat * n))
                                 : (n * n / (1.0 + beta_sat * n * n));
                double r = 2.0 / (1.0 + Por);
                double f0, g0, fNp, fRp, fNm, fRm;
                double h = 1e-6;
                local_react(n + h, r, muH, fNp, fRp);
                local_react(n - h, r, muH, fNm, fRm);
                double dfN = (fNp - fNm) / (2 * h), dgN = (fRp - fRm) / (2 * h);
                local_react(n, r + h, muH, fNp, fRp);
                local_react(n, r - h, muH, fNm, fRm);
                double dfR = (fNp - fNm) / (2 * h), dgR = (fRp - fRm) / (2 * h);
                local_react(n, r, muH, f0, g0);
                double score = std::abs(f0) + std::abs(dfN * dgR - dfR * dgN);
                if (score < best) { best = score; NH = n; RH = r; }
            }
        }
        double h = 1e-6, fNp, fNm, fRp, fRm;
        local_react(NH + h, RH, muH, fNp, fRp);
        local_react(NH - h, RH, muH, fNm, fRm);
        double f_N = (fNp - fNm) / (2 * h);
        local_react(NH, RH + h, muH, fNp, fRp);
        local_react(NH, RH - h, muH, fNm, fRm);
        double g_R = (fRp - fRm) / (2 * h);
        return (D_R * f_N) / (D_R * lam - g_R);
    }
};

Vec jac6(const StarParams& sp, const Vec& x, double mu, double D_N) {
    Vec J(36, 0.0);
    double h = 1e-7;
    Vec fp, fm, xp, xm;
    for (int j = 0; j < 6; ++j) {
        xp = x; xm = x; xp[j] += h; xm[j] -= h;
        sp.rhs6(xp, mu, D_N, fp); sp.rhs6(xm, mu, D_N, fm);
        for (int i = 0; i < 6; ++i) J[i * 6 + j] = (fp[i] - fm[i]) / (2.0 * h);
    }
    return J;
}

bool eval_bordered6(const StarParams& sp, const Vec& x, double mu, double D_N,
                    const Vec& p_ref, const Vec& q_ref, double& g1, double& g2) {
    Vec J = jac6(sp, x, mu, D_N);
    Vec M(49, 0.0);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) M[i * 7 + j] = J[i * 6 + j];
        M[i * 7 + 6] = p_ref[i]; M[6 * 7 + i] = q_ref[i];
    }
    Vec rhs1(7, 0.0); rhs1[6] = 1.0; Vec sol1;
    if (!solve_linear(7, M, rhs1, sol1)) return false;
    g1 = sol1[6];

    double h = 1e-7;
    Vec fp, fm; sp.rhs6(x, mu + h, D_N, fp); sp.rhs6(x, mu - h, D_N, fm);
    Vec rhs2(7, 0.0);
    for (int i = 0; i < 6; ++i) rhs2[i] = -(fp[i] - fm[i]) / (2.0 * h);
    Vec sol2;
    if (!solve_linear(7, M, rhs2, sol2)) return false;
    g2 = sol2[6];
    return true;
}

struct MorseReport {
    bool converged = false;
    double residual = 1e9;
    double D_A = 0, mu_A = 0;
    Vec x;
    double a_D = 0, A = 0, B = 0, C = 0, Hdet = 0, gap_coeff = 0;
    double max_other_re = 0;
};

MorseReport solve_morse6(const StarParams& sp, Vec x_init, double mu_init, double D_init) {
    MorseReport rep;
    Vec x = x_init;
    double mu = mu_init, D_N = D_init;

    auto refresh_refs = [&](Vec& p_ref, Vec& q_ref) {
        EigResult er = eig_full(6, jac6(sp, x, mu, D_N));
        int best = 0; double minabs = 1e99;
        for (int k = 0; k < 6; ++k) {
            double mag = std::hypot(er.wr[k], er.wi[k]);
            if (mag < minabs) { minabs = mag; best = k; }
        }
        q_ref = er.vr[best]; p_ref = er.vl[best];
        double qn = l2_norm(q_ref), pn = l2_norm(p_ref);
        for (double& v : q_ref) v /= qn;
        for (double& v : p_ref) v /= pn;
        if (dot(p_ref, q_ref) < 0) for (double& v : p_ref) v = -v;
    };
    Vec p_ref, q_ref;
    refresh_refs(p_ref, q_ref);

    auto eval_R = [&](const Vec& z) -> Vec {
        Vec xz(z.begin(), z.begin() + 6), F;
        sp.rhs6(xz, z[6], z[7], F);
        double g1 = 0, g2 = 0;
        if (!eval_bordered6(sp, xz, z[6], z[7], p_ref, q_ref, g1, g2)) return Vec(8, 1e9);
        Vec R(8); for (int i = 0; i < 6; ++i) R[i] = F[i];
        R[6] = g1; R[7] = g2;
        return R;
    };

    Vec z(8); for (int i = 0; i < 6; ++i) z[i] = x[i]; z[6] = mu; z[7] = D_N;
    for (int outer = 0; outer < 3; ++outer) {
        for (int it = 0; it < 30; ++it) {
            Vec R0 = eval_R(z);
            if (max_norm(R0) < 1e-13) break;
            Vec J8(64, 0.0); double h = 5e-6;
            for (int j = 0; j < 8; ++j) {
                Vec zp = z, zm = z; zp[j] += h; zm[j] -= h;
                Vec fp = eval_R(zp), fm = eval_R(zm);
                for (int i = 0; i < 8; ++i) J8[i * 8 + j] = (fp[i] - fm[i]) / (2.0 * h);
            }
            Vec negR(8); for (int i = 0; i < 8; ++i) negR[i] = -R0[i];
            Vec dz; if (!solve_linear(8, J8, negR, dz)) break;
            double lam = 1.0; bool accepted = false;
            for (int ls = 0; ls < 12; ++ls) {
                Vec z1(8); for (int i = 0; i < 8; ++i) z1[i] = z[i] + lam * dz[i];
                if (z1[7] <= -1e-6 || z1[0] <= 0 || z1[1] <= 0 || z1[2] <= 0) { lam *= 0.5; continue; }
                Vec R1 = eval_R(z1);
                if (l2_norm(R1) < l2_norm(R0) || max_norm(R1) < 1e-12) { z = z1; accepted = true; break; }
                lam *= 0.5;
            }
            if (!accepted) break;
        }
        for (int i = 0; i < 6; ++i) x[i] = z[i];
        mu = z[6]; D_N = z[7];
        refresh_refs(p_ref, q_ref);
    }

    rep.residual = max_norm(eval_R(z));
    rep.x = x; rep.mu_A = mu; rep.D_A = D_N;
    rep.converged = (rep.residual < 1e-8);

    Vec J6 = jac6(sp, x, mu, D_N);
    EigResult e6 = eig_full(6, J6);
    int b6 = 0; double m6 = 1e99;
    for (int k = 0; k < 6; ++k) {
        double mag = std::hypot(e6.wr[k], e6.wi[k]);
        if (mag < m6) { m6 = mag; b6 = k; }
    }
    Vec q = e6.vr[b6], p = e6.vl[b6];
    double qn = l2_norm(q); for (double& v : q) v /= qn;
    if (q[0] < 0) for (double& v : q) v = -v;
    double pq = dot(p, q); for (double& v : p) v /= pq;

    Vec M7(49, 0.0);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) M7[i * 7 + j] = J6[i * 6 + j];
        M7[i * 7 + 6] = q[i]; M7[6 * 7 + i] = p[i];
    }
    double h1 = 1e-7;
    Vec fp_mu, fm_mu, rhs_w(7, 0.0), sol_w;
    sp.rhs6(x, mu + h1, D_N, fp_mu); sp.rhs6(x, mu - h1, D_N, fm_mu);
    for (int i = 0; i < 6; ++i) rhs_w[i] = -(fp_mu[i] - fm_mu[i]) / (2.0 * h1);
    solve_linear(7, M7, rhs_w, sol_w);
    Vec w(sol_w.begin(), sol_w.begin() + 6);

    Vec fp_d, fm_d, F_D(6);
    sp.rhs6(x, mu, D_N + h1, fp_d); sp.rhs6(x, mu, D_N - h1, fm_d);
    for (int i = 0; i < 6; ++i) F_D[i] = (fp_d[i] - fm_d[i]) / (2.0 * h1);
    rep.a_D = dot(p, F_D);

    auto hess_xx = [&](const Vec& u, const Vec& v) {
        double h2 = 1e-4;
        Vec xpp(6), xpm(6), xmp(6), xmm(6), fpp, fpm, fmp, fmm, out(6);
        for (int i = 0; i < 6; ++i) {
            xpp[i] = x[i] + h2 * u[i] + h2 * v[i];
            xpm[i] = x[i] + h2 * u[i] - h2 * v[i];
            xmp[i] = x[i] - h2 * u[i] + h2 * v[i];
            xmm[i] = x[i] - h2 * u[i] - h2 * v[i];
        }
        sp.rhs6(xpp, mu, D_N, fpp); sp.rhs6(xpm, mu, D_N, fpm);
        sp.rhs6(xmp, mu, D_N, fmp); sp.rhs6(xmm, mu, D_N, fmm);
        for (int i = 0; i < 6; ++i) out[i] = (fpp[i] - fpm[i] - fmp[i] + fmm[i]) / (4.0 * h2 * h2);
        return out;
    };
    auto deriv_xmu = [&](const Vec& u) {
        double hx = 1e-5, hm = 1e-5;
        Vec xp(6), xm(6), fpp, fpm, fmp, fmm, out(6);
        for (int i = 0; i < 6; ++i) { xp[i] = x[i] + hx * u[i]; xm[i] = x[i] - hx * u[i]; }
        sp.rhs6(xp, mu + hm, D_N, fpp); sp.rhs6(xp, mu - hm, D_N, fpm);
        sp.rhs6(xm, mu + hm, D_N, fmp); sp.rhs6(xm, mu - hm, D_N, fmm);
        for (int i = 0; i < 6; ++i) out[i] = (fpp[i] - fpm[i] - fmp[i] + fmm[i]) / (4.0 * hx * hm);
        return out;
    };
    auto deriv_mumu = [&]() {
        double hm = 1e-5;
        Vec fp, f0, fm, out(6);
        sp.rhs6(x, mu + hm, D_N, fp); sp.rhs6(x, mu, D_N, f0); sp.rhs6(x, mu - hm, D_N, fm);
        for (int i = 0; i < 6; ++i) out[i] = (fp[i] - 2.0 * f0[i] + fm[i]) / (hm * hm);
        return out;
    };

    Vec hqq = hess_xx(q, q), hqw = hess_xx(q, w), xmu_q = deriv_xmu(q);
    Vec hww = hess_xx(w, w), xmu_w = deriv_xmu(w), fmumu = deriv_mumu();
    rep.A = dot(p, hqq);
    Vec Bv(6), Cv(6);
    for (int i = 0; i < 6; ++i) {
        Bv[i] = hqw[i] + xmu_q[i];
        Cv[i] = hww[i] + 2.0 * xmu_w[i] + fmumu[i];
    }
    rep.B = dot(p, Bv);
    rep.C = dot(p, Cv);
    rep.Hdet = rep.A * rep.C - rep.B * rep.B;
    double prod = 2.0 * rep.a_D * rep.A / (-rep.Hdet);
    rep.gap_coeff = (prod > 0) ? std::sqrt(prod) : 0.0;

    EigResult e10 = sp.full10_eigs_from6(x, mu, D_N);
    int b10 = 0; double m10 = 1e99;
    for (int k = 0; k < 10; ++k) {
        double mag = std::hypot(e10.wr[k], e10.wi[k]);
        if (mag < m10) { m10 = mag; b10 = k; }
    }
    rep.max_other_re = -1e99;
    for (int k = 0; k < 10; ++k) if (k != b10) rep.max_other_re = std::max(rep.max_other_re, e10.wr[k]);
    return rep;
}

bool solve_hub_fold(const StarParams& sp, Vec& x4, double& mu_fold, double D_N) {
    auto j4 = [&](const Vec& xx, double m) {
        Vec J(16); double h = 1e-7;
        for (int j = 0; j < 4; ++j) {
            Vec xp = xx, xm = xx, fp, fm; xp[j] += h; xm[j] -= h;
            sp.rhs4(xp, m, D_N, fp); sp.rhs4(xm, m, D_N, fm);
            for (int i = 0; i < 4; ++i) J[i * 4 + j] = (fp[i] - fm[i]) / (2.0 * h);
        }
        return J;
    };
    EigResult er = eig_full(4, j4(x4, mu_fold));
    int b = 0; double mn = 1e99;
    for (int k = 0; k < 4; ++k) { double mg = std::hypot(er.wr[k], er.wi[k]); if (mg < mn) { mn = mg; b = k; } }
    Vec qr = er.vr[b], pr = er.vl[b];
    double qn = l2_norm(qr), pn = l2_norm(pr);
    for (double& v : qr) v /= qn;
    for (double& v : pr) v /= pn;

    auto eval_R5 = [&](const Vec& z) {
        Vec xz(z.begin(), z.begin() + 4), F; sp.rhs4(xz, z[4], D_N, F);
        Vec J = j4(xz, z[4]), M(25, 0.0);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) M[i * 5 + j] = J[i * 4 + j];
            M[i * 5 + 4] = pr[i]; M[4 * 5 + i] = qr[i];
        }
        Vec rhs(5, 0.0); rhs[4] = 1.0; Vec sol;
        if (!solve_linear(5, M, rhs, sol)) return Vec(5, 1e9);
        Vec R(5); for (int i = 0; i < 4; ++i) R[i] = F[i]; R[4] = sol[4];
        return R;
    };
    Vec z(5); for (int i = 0; i < 4; ++i) z[i] = x4[i]; z[4] = mu_fold;
    for (int it = 0; it < 30; ++it) {
        Vec R0 = eval_R5(z);
        if (max_norm(R0) < 1e-12) break;
        Vec J5(25); double h = 1e-7;
        for (int j = 0; j < 5; ++j) {
            Vec zp = z, zm = z; zp[j] += h; zm[j] -= h;
            Vec fp = eval_R5(zp), fm = eval_R5(zm);
            for (int i = 0; i < 5; ++i) J5[i * 5 + j] = (fp[i] - fm[i]) / (2.0 * h);
        }
        Vec neg(5); for (int i = 0; i < 5; ++i) neg[i] = -R0[i];
        Vec dz; if (!solve_linear(5, J5, neg, dz)) return false;
        double lam = 1.0;
        for (int ls = 0; ls < 10; ++ls) {
            Vec z1(5); for (int i = 0; i < 5; ++i) z1[i] = z[i] + lam * dz[i];
            if (l2_norm(eval_R5(z1)) < l2_norm(R0)) { z = z1; break; }
            lam *= 0.5;
        }
    }
    for (int i = 0; i < 4; ++i) x4[i] = z[i];
    mu_fold = z[4];
    return max_norm(eval_R5(z)) < 1e-8;
}

bool solve_leaf_fold(const StarParams& sp, Vec& x6, double& mu_fold, double D_N) {
    EigResult er = eig_full(6, jac6(sp, x6, mu_fold, D_N));
    int b = 0; double mn = 1e99;
    for (int k = 0; k < 6; ++k) { double mg = std::hypot(er.wr[k], er.wi[k]); if (mg < mn) { mn = mg; b = k; } }
    Vec qr = er.vr[b], pr = er.vl[b];
    double qn = l2_norm(qr), pn = l2_norm(pr);
    for (double& v : qr) v /= qn;
    for (double& v : pr) v /= pn;

    auto eval_R7 = [&](const Vec& z) {
        Vec xz(z.begin(), z.begin() + 6), F; sp.rhs6(xz, z[6], D_N, F);
        Vec J = jac6(sp, xz, z[6], D_N), M(49, 0.0);
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) M[i * 7 + j] = J[i * 6 + j];
            M[i * 7 + 6] = pr[i]; M[6 * 7 + i] = qr[i];
        }
        Vec rhs(7, 0.0); rhs[6] = 1.0; Vec sol;
        if (!solve_linear(7, M, rhs, sol)) return Vec(7, 1e9);
        Vec R(7); for (int i = 0; i < 6; ++i) R[i] = F[i]; R[6] = sol[6];
        return R;
    };
    Vec z(7); for (int i = 0; i < 6; ++i) z[i] = x6[i]; z[6] = mu_fold;
    for (int it = 0; it < 30; ++it) {
        Vec R0 = eval_R7(z);
        if (max_norm(R0) < 1e-12) break;
        Vec J7(49); double h = 1e-7;
        for (int j = 0; j < 7; ++j) {
            Vec zp = z, zm = z; zp[j] += h; zm[j] -= h;
            Vec fp = eval_R7(zp), fm = eval_R7(zm);
            for (int i = 0; i < 7; ++i) J7[i * 7 + j] = (fp[i] - fm[i]) / (2.0 * h);
        }
        Vec neg(7); for (int i = 0; i < 7; ++i) neg[i] = -R0[i];
        Vec dz; if (!solve_linear(7, J7, neg, dz)) return false;
        double lam = 1.0;
        for (int ls = 0; ls < 10; ++ls) {
            Vec z1(7); for (int i = 0; i < 7; ++i) z1[i] = z[i] + lam * dz[i];
            if (l2_norm(eval_R7(z1)) < l2_norm(R0)) { z = z1; break; }
            lam *= 0.5;
        }
    }
    for (int i = 0; i < 6; ++i) x6[i] = z[i];
    mu_fold = z[6];
    return max_norm(eval_R7(z)) < 1e-8;
}

// Compute exact D_C on 5-patch star starting postfold (mu_hi = 1.04 * mu_H) to avoid homogeneous fallback
double compute_DC_postfold(const StarParams& sp, double& mu_C_out) {
    double dn0 = 0.005;
    double mu_hi = sp.mu_H() * 1.04;
    auto settle4 = [&](Vec x4, double mu, double dn) {
        for (int it = 0; it < 50; ++it) {
            Vec F; sp.rhs4(x4, mu, dn, F);
            if (max_norm(F) < 1e-11) break;
            Vec J(16); double h = 1e-7;
            for (int j = 0; j < 4; ++j) {
                Vec xp = x4, xm = x4, fp, fm; xp[j] += h; xm[j] -= h;
                sp.rhs4(xp, mu, dn, fp); sp.rhs4(xm, mu, dn, fm);
                for (int i = 0; i < 4; ++i) J[i * 4 + j] = (fp[i] - fm[i]) / (2 * h);
            }
            Vec neg(4); for (int i = 0; i < 4; ++i) neg[i] = -F[i];
            Vec dx; if (!solve_linear(4, J, neg, dx)) break;
            for (int i = 0; i < 4; ++i) x4[i] = std::max(1e-12, x4[i] + 0.8 * dx[i]);
        }
        return x4;
    };
    auto settle6 = [&](Vec x6, double mu, double dn) {
        for (int it = 0; it < 50; ++it) {
            Vec F; sp.rhs6(x6, mu, dn, F);
            if (max_norm(F) < 1e-11) break;
            Vec J = jac6(sp, x6, mu, dn), neg(6);
            for (int i = 0; i < 6; ++i) neg[i] = -F[i];
            Vec dx; if (!solve_linear(6, J, neg, dx)) break;
            for (int i = 0; i < 6; ++i) x6[i] = std::max(1e-12, x6[i] + 0.8 * dx[i]);
        }
        return x6;
    };

    Vec xh = settle4({2.0, 0.01, 0.5, 1.9}, mu_hi, dn0);
    Vec xl = settle6({0.01, 0.01, 1.5, 1.8, 1.9, 0.5}, mu_hi, dn0);
    double mh = mu_hi, ml = mu_hi;
    while (mh < mu_hi + 4.0) {
        Vec xt = settle4(xh, mh + 0.01, dn0); Vec F; sp.rhs4(xt, mh + 0.01, dn0, F);
        if (max_norm(F) < 1e-9 && xt[0] > xt[1] + 0.02) { xh = xt; mh += 0.01; } else break;
    }
    while (ml < mu_hi + 4.0) {
        Vec xt = settle6(xl, ml + 0.01, dn0); Vec F; sp.rhs6(xt, ml + 0.01, dn0, F);
        if (max_norm(F) < 1e-9 && xt[2] > xt[0] + 0.02) { xl = xt; ml += 0.01; } else break;
    }
    double hm = mh + 0.005, lm = ml + 0.005;
    if (!solve_hub_fold(sp, xh, hm, dn0) || !solve_leaf_fold(sp, xl, lm, dn0)) return -1.0;
    if (hm <= lm) { mu_C_out = hm; return 0.0; }

    double prev_d = dn0, ph = hm, pl = lm;
    Vec pxh = xh, pxl = xl;
    for (int step = 1; step <= 250; ++step) {
        double dn = dn0 + 0.002 * step;
        if (!solve_hub_fold(sp, xh, hm, dn) || !solve_leaf_fold(sp, xl, lm, dn)) break;
        if (hm <= lm) {
            double lo = prev_d, hi = dn;
            for (int bi = 0; bi < 36; ++bi) {
                double mid = 0.5 * (lo + hi);
                Vec xm1 = pxh, xm2 = pxl; double h1 = ph, l1 = pl;
                solve_hub_fold(sp, xm1, h1, mid); solve_leaf_fold(sp, xm2, l1, mid);
                if (h1 > l1) { lo = mid; pxh = xm1; pxl = xm2; ph = h1; pl = l1; } else hi = mid;
            }
            mu_C_out = 0.5 * (ph + pl);
            return 0.5 * (lo + hi);
        }
        prev_d = dn; ph = hm; pl = lm; pxh = xh; pxl = xl;
    }
    return -1.0;
}

struct NetGraph {
    int M = 0;
    std::vector<std::vector<std::pair<int, double>>> adj;
    Vec deg;
};

NetGraph make_star5(double w_leaf = 0.0) {
    NetGraph g; g.M = 5; g.adj.resize(5); g.deg.assign(5, 0.0);
    for (int j = 1; j < 5; ++j) { g.adj[0].push_back({j, 1.0}); g.adj[j].push_back({0, 1.0}); }
    if (w_leaf > 0.0) {
        for (int i = 1; i < 5; ++i)
            for (int j = i + 1; j < 5; ++j) { g.adj[i].push_back({j, w_leaf}); g.adj[j].push_back({i, w_leaf}); }
    }
    for (int i = 0; i < 5; ++i) for (auto& e : g.adj[i]) g.deg[i] += e.second;
    return g;
}

struct SimOutcome {
    bool ever_patterned = false;
    bool survived_past_homog = false;
    double last_living_mu = 0.0;
    int last_top_patch = -1;
};

SimOutcome simulate_forward_star5(const NetGraph& g, const StarParams& sp, double D_N,
                                  uint64_t seed, double mu_start, double mu_step, double eps_pert) {
    int M = g.M, Ndim = 2 * M;
    auto eval_F = [&](const Vec& y, double mu) {
        Vec F(Ndim);
        for (int i = 0; i < M; ++i) {
            double fN, fR;
            sp.local_react(y[i], y[M + i], mu, fN, fR);
            double LN = 0.0, LR = 0.0;
            for (auto& e : g.adj[i]) {
                int j = e.first; double w = e.second;
                LN += w * (y[i] - y[j]);
                LR += w * (y[M + i] - y[M + j]);
            }
            double ci = (sp.gamma_norm > 0.0 && g.deg[i] > 0.0) ? ((1.0 - sp.gamma_norm) + sp.gamma_norm / g.deg[i]) : 1.0;
            F[i] = fN - D_N * ci * LN;
            F[M + i] = fR - sp.D_R * LR;
        }
        return F;
    };
    auto jac_F = [&](const Vec& y, double mu) {
        Vec J(Ndim * Ndim, 0.0); double h = 1e-7;
        for (int i = 0; i < M; ++i) {
            double fp, gp, fm, gm;
            sp.local_react(y[i] + h, y[M + i], mu, fp, gp);
            sp.local_react(y[i] - h, y[M + i], mu, fm, gm);
            double dfN = (fp - fm) / (2 * h), dgN = (gp - gm) / (2 * h);
            sp.local_react(y[i], y[M + i] + h, mu, fp, gp);
            sp.local_react(y[i], y[M + i] - h, mu, fm, gm);
            double dfR = (fp - fm) / (2 * h), dgR = (gp - gm) / (2 * h);
            double ci = (sp.gamma_norm > 0.0 && g.deg[i] > 0.0) ? ((1.0 - sp.gamma_norm) + sp.gamma_norm / g.deg[i]) : 1.0;
            J[i * Ndim + i] = dfN - D_N * ci * g.deg[i];
            J[i * Ndim + (M + i)] = dfR;
            J[(M + i) * Ndim + i] = dgN;
            J[(M + i) * Ndim + (M + i)] = dgR - sp.D_R * g.deg[i];
            for (auto& e : g.adj[i]) {
                int j = e.first; double w = e.second;
                J[i * Ndim + j] += D_N * ci * w;
                J[(M + i) * Ndim + (M + j)] += sp.D_R * w;
            }
        }
        return J;
    };
    auto implicit_be = [&](Vec& y, double mu, double dt) -> bool {
        Vec y_cur = y;
        for (int it = 0; it < 15; ++it) {
            Vec F = eval_F(y_cur, mu), R(Ndim);
            for (int k = 0; k < Ndim; ++k) R[k] = y_cur[k] - dt * F[k] - y[k];
            if (max_norm(R) < 1e-11) { y = y_cur; return true; }
            Vec J = jac_F(y_cur, mu), A(Ndim * Ndim);
            for (int r = 0; r < Ndim; ++r)
                for (int c = 0; c < Ndim; ++c)
                    A[r * Ndim + c] = (r == c ? 1.0 : 0.0) - dt * J[r * Ndim + c];
            Vec negR(Ndim); for (int k = 0; k < Ndim; ++k) negR[k] = -R[k];
            Vec dy; if (!solve_linear(Ndim, A, negR, dy)) return false;
            for (int k = 0; k < Ndim; ++k) y_cur[k] += dy[k];
            if (max_norm(dy) < 1e-12) { y = y_cur; return true; }
        }
        y = y_cur;
        return true;
    };

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);
    auto perturb = [&](Vec& y) {
        auto perturb_block = [&](int off) {
            Vec u(M); double mean = 0.0;
            for (int i = 0; i < M; ++i) { u[i] = udist(rng); mean += u[i]; }
            mean /= M;
            double mabs = 0.0;
            for (int i = 0; i < M; ++i) { u[i] -= mean; mabs = std::max(mabs, std::abs(u[i])); }
            if (mabs > 0) for (int i = 0; i < M; ++i) y[off + i] = std::max(1e-15, y[off + i] * (1.0 + eps_pert * u[i] / mabs));
        };
        perturb_block(0); perturb_block(M);
    };

    double n0, r0; sp.homog_upper(mu_start, n0, r0);
    Vec y(Ndim); for (int i = 0; i < M; ++i) { y[i] = n0; y[M + i] = r0; }
    SimOutcome out;
    double muH = sp.mu_H(), mu = mu_start;

    for (int step = 0; step < 6000; ++step) {
        perturb(y);
        double dt = 0.02;
        for (int ts = 0; ts < 1200; ++ts) {
            Vec y_old = y;
            if (!implicit_be(y, mu, dt)) { dt *= 0.5; y = y_old; if (dt < 1e-5) break; continue; }
            for (double& v : y) if (v < 0) v = 0.0;
            double step_diff = 0.0;
            for (int k = 0; k < Ndim; ++k) step_diff = std::max(step_diff, std::abs(y[k] - y_old[k]));
            if (step_diff > 0.05 && dt > 0.01) { y = y_old; dt *= 0.5; continue; }
            if (max_norm(eval_F(y, mu)) < 1e-6) break;
            if (step_diff < 0.005) dt = std::min(dt * 1.4, 2.0);
        }
        for (int it = 0; it < 12; ++it) {
            Vec F = eval_F(y, mu); if (max_norm(F) < 1e-11) break;
            Vec J = jac_F(y, mu), negF(Ndim); for (int k = 0; k < Ndim; ++k) negF[k] = -F[k];
            Vec dy; if (!solve_linear(Ndim, J, negF, dy)) break;
            double lam = 1.0;
            for (int ls = 0; ls < 6; ++ls) {
                Vec yn(Ndim); bool ok = true;
                for (int k = 0; k < Ndim; ++k) { yn[k] = y[k] + lam * dy[k]; if (yn[k] < -1e-9) ok = false; }
                if (ok && l2_norm(eval_F(yn, mu)) < l2_norm(F)) { y = yn; break; }
                lam *= 0.5;
            }
        }
        for (double& v : y) if (v < 0) v = 0.0;
        double meanN = 0.0, minN = 1e99, maxN = -1e99;
        for (int i = 0; i < M; ++i) { meanN += y[i]; minN = std::min(minN, y[i]); maxN = std::max(maxN, y[i]); }
        meanN /= M;
        if (meanN < 1e-3) break;
        bool patterned = (maxN - minN) / meanN > 1e-3;
        if (patterned) out.ever_patterned = true;
        out.last_living_mu = mu;
        if (mu > muH + 1e-6) out.survived_past_homog = true;
        if (patterned) {
            int bp = 0; double bv = -1e99;
            for (int i = 0; i < M; ++i) {
                double sc = (sp.kind == ModelKind::QUADRATIC_ALPHA) ? (y[M + i] * (sp.alpha * y[i] + y[i] * y[i])) : y[i];
                if (sc > bv) { bv = sc; bp = i; }
            }
            out.last_top_patch = bp;
        } else {
            out.last_top_patch = -1;
        }
        mu += mu_step;
        if (mu > muH + 3.0) break;
    }
    return out;
}

double forward_hub_prob(const StarParams& sp, double dn, int nseeds, double mu_start, double mu_step, double& mean_end_out) {
    NetGraph g = make_star5(sp.w_leaf);
    int nhub = 0; double sum_mu = 0.0;
    for (int s = 0; s < nseeds; ++s) {
        SimOutcome o = simulate_forward_star5(g, sp, dn, 1000ULL + s, mu_start, mu_step, 1e-5);
        sum_mu += o.last_living_mu;
        if ((o.survived_past_homog || o.ever_patterned) && o.last_top_patch == 0) nhub++;
    }
    mean_end_out = sum_mu / nseeds;
    return static_cast<double>(nhub) / nseeds;
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::fixed << std::setprecision(6);
    std::ostringstream js;
    js << std::fixed << std::setprecision(9);
    js << "{\n";

    // =========================================================================
    // BENCHMARK & PANEL A: 4-MODEL CROSS-DOMAIN UNIVERSALITY ON 5-PATCH STAR
    // =========================================================================
    StarParams sp_quad;
    Vec x_quad = {1.48142484034652, 1.28230392487146, 0.24061713851545,
                  0.78468846540997, 0.76412092890767, 1.35317219313532};
    MorseReport mr_quad = solve_morse6(sp_quad, x_quad, 1.00014774790594, 0.13080883509584);

    // Model 1: Per-capita saturating (a = 1)
    Vec cx = mr_quad.x; double cmu = mr_quad.mu_A, cd = mr_quad.D_A;
    for (int k = 1; k <= 20; ++k) {
        StarParams sp; sp.kind = ModelKind::SAT_PER_CAPITA; sp.a_sat = 0.05 * k;
        MorseReport r = solve_morse6(sp, cx, cmu, cd); cx = r.x; cmu = r.mu_A; cd = r.D_A;
    }
    StarParams sp_sat1; sp_sat1.kind = ModelKind::SAT_PER_CAPITA; sp_sat1.a_sat = 1.0;
    MorseReport mr_sat1 = solve_morse6(sp_sat1, cx, cmu, cd);

    // Model 2: Total-production saturating (beta = 0.5)
    cx = mr_quad.x; cmu = mr_quad.mu_A; cd = mr_quad.D_A;
    for (int k = 1; k <= 20; ++k) {
        StarParams sp; sp.kind = ModelKind::SAT_TOTAL; sp.beta_sat = 0.025 * k;
        MorseReport r = solve_morse6(sp, cx, cmu, cd); cx = r.x; cmu = r.mu_A; cd = r.D_A;
    }
    StarParams sp_sat2; sp_sat2.kind = ModelKind::SAT_TOTAL; sp_sat2.beta_sat = 0.5;
    MorseReport mr_sat2 = solve_morse6(sp_sat2, cx, cmu, cd);

    // Model 3: Two-field SIS (settle 3-high-leaf branch at r=3.35, walk to fold at DI=0.1075, then polish)
    StarParams sp_sis; sp_sis.kind = ModelKind::SIS_TWO_FIELD;
    auto settle6_sis = [&](Vec x, double r, double d) {
        for (int it = 0; it < 60; ++it) {
            Vec F; sp_sis.rhs6(x, r, d, F);
            if (max_norm(F) < 1e-12) return x;
            Vec J = jac6(sp_sis, x, r, d), neg(6);
            for (int i = 0; i < 6; ++i) neg[i] = -F[i];
            Vec dx; if (!solve_linear(6, J, neg, dx)) break;
            for (int i = 0; i < 6; ++i) x[i] = std::max(1e-12, x[i] + 0.8 * dx[i]);
        }
        return x;
    };
    Vec x_sis_cur = settle6_sis({0.6837, 0.651, 0.090, 1.248, 1.284, 1.901}, 3.35, 0.1075);
    double r_sis_best = 3.3695; Vec x_sis_best = x_sis_cur; double best_m = 1e9;
    for (double rv = 3.35; rv <= 3.42; rv += 0.0005) {
        Vec xn = settle6_sis(x_sis_cur, rv, 0.1075);
        Vec F; sp_sis.rhs6(xn, rv, 0.1075, F);
        if (max_norm(F) > 1e-9 || max_norm([&]{ Vec d(6); for(int i=0;i<6;++i) d[i]=xn[i]-x_sis_cur[i]; return d; }()) > 0.15) break;
        x_sis_cur = xn;
        EigResult e = eig_full(6, jac6(sp_sis, x_sis_cur, rv, 0.1075));
        for (int k = 0; k < 6; ++k) {
            double mg = std::hypot(e.wr[k], e.wi[k]);
            if (mg < best_m) { best_m = mg; r_sis_best = rv; x_sis_best = x_sis_cur; }
        }
    }
    MorseReport mr_sis = solve_morse6(sp_sis, x_sis_best, r_sis_best, 0.1075);

    struct ModelEntry {
        std::string key;
        StarParams sp;
        MorseReport mr;
        double mu_start, mu_step;
    };
    std::vector<ModelEntry> models = {
        {"quadratic", sp_quad, mr_quad, 0.202, 0.0005},
        {"sat_per_capita", sp_sat1, mr_sat1, 0.300, 0.0005},
        {"sat_total", sp_sat2, mr_sat2, 0.300, 0.0005},
        {"two_field_sis", sp_sis, mr_sis, 2.500, 0.0020},
    };
    double ratios[] = {0.88, 0.93, 0.96, 0.98, 0.992, 1.008, 1.02, 1.05, 1.10, 1.16};

    std::cout << "=== PANEL A: 4-MODEL CROSS-DOMAIN COLLAPSE ===\n";
    js << "  \"models\": [\n";
    for (size_t mi = 0; mi < models.size(); ++mi) {
        auto& m = models[mi];
        double mu_c = 0.0, D_C = compute_DC_postfold(m.sp, mu_c);
        double D_T = m.sp.exact_DT_for_lambda(1.0);
        std::cout << m.key << ": D_A=" << m.mr.D_A << " mu_A=" << m.mr.mu_A
                  << " AC-B^2=" << m.mr.Hdet << " max_other_Re=" << m.mr.max_other_re
                  << " D_C=" << D_C << " D_T=" << D_T << " res=" << std::scientific << m.mr.residual << std::fixed << "\n";
        js << "    {\n"
           << "      \"name\": \"" << m.key << "\", \"res\": " << std::scientific << m.mr.residual << std::fixed
           << ", \"D_A\": " << m.mr.D_A << ", \"mu_A\": " << m.mr.mu_A << ", \"mu_H\": " << m.sp.mu_H()
           << ", \"a_D\": " << m.mr.a_D << ", \"A\": " << m.mr.A << ", \"B\": " << m.mr.B << ", \"C\": " << m.mr.C
           << ", \"Hdet\": " << m.mr.Hdet << ", \"gap_coeff\": " << m.mr.gap_coeff
           << ", \"max_other_Re\": " << m.mr.max_other_re << ", \"D_C\": " << D_C << ", \"D_T\": " << D_T
           << ",\n      \"collapse_curve\": [";
        for (int ri = 0; ri < 10; ++ri) {
            double r = ratios[ri], dn = r * m.mr.D_A, mend = 0.0;
            double ph = forward_hub_prob(m.sp, dn, 20, m.mu_start, m.mu_step, mend);
            std::cout << "  ratio=" << r << " (D_N=" << dn << ") -> P_hub=" << ph << " mean_end=" << mend << "\n";
            js << "{\"ratio\": " << r << ", \"DN\": " << dn << ", \"P_hub\": " << ph << ", \"mean_end\": " << mend << "}" << (ri<9?",":"");
        }
        js << "]\n    }" << (mi+1<models.size()?",":"") << "\n";
    }
    js << "  ],\n";

    // =========================================================================
    // PANEL B: ABLATION 1 — EMIGRATION ASYMMETRY (gamma: 0 -> 1, step 0.02)
    // =========================================================================
    std::cout << "\n=== PANEL B: ABLATION 1 (gamma: 0 -> 1) ===\n";
    js << "  \"ablation1_degree_norm\": {\n    \"curve\": [\n";
    cx = mr_quad.x; cmu = mr_quad.mu_A; cd = mr_quad.D_A;
    double da_g025 = 0, da_g050 = 0, da_g075 = 0;
    for (int k = 0; k <= 50; ++k) {
        double gv = 0.02 * k;
        StarParams sp; sp.gamma_norm = gv;
        MorseReport r = solve_morse6(sp, cx, cmu, cd);
        if (!r.converged) break;
        cx = r.x; cmu = r.mu_A; cd = r.D_A;
        double dct = 0, dc = compute_DC_postfold(sp, dct);
        if (k % 10 == 0 || k >= 44) {
            std::cout << "  gamma=" << gv << " D_A=" << r.D_A << " D_C=" << dc << " max_other_Re=" << r.max_other_re << "\n";
        }
        js << "      {\"gamma\": " << gv << ", \"D_A\": " << r.D_A << ", \"theta_A\": " << r.mu_A
           << ", \"Hdet\": " << r.Hdet << ", \"max_other_Re\": " << r.max_other_re << ", \"D_C\": " << dc << "}" << (k<50?",":"") << "\n";
    }
    // Check exact 0.25, 0.50, 0.75 points
    cx = mr_quad.x; cmu = mr_quad.mu_A; cd = mr_quad.D_A;
    for (int k = 1; k <= 75; ++k) {
        StarParams sp; sp.gamma_norm = 0.01 * k;
        MorseReport r = solve_morse6(sp, cx, cmu, cd);
        cx = r.x; cmu = r.mu_A; cd = r.D_A;
        if (k == 25) da_g025 = r.D_A;
        if (k == 50) da_g050 = r.D_A;
        if (k == 75) da_g075 = r.D_A;
    }
    js << "    ],\n    \"forward_checks\": [\n";
    std::vector<std::pair<double, double>> g_targets = {{0.0, mr_quad.D_A}, {0.25, da_g025}, {0.50, da_g050}, {0.75, da_g075}};
    for (size_t gi = 0; gi < g_targets.size(); ++gi) {
        double gv = g_targets[gi].first, da = g_targets[gi].second;
        StarParams sp; sp.gamma_norm = gv;
        double mlo = 0, mhi = 0;
        double dlo = (gv < 0.4) ? (0.98 * da) : ((gv < 0.6) ? 0.195 : 0.255);
        double dhi = (gv < 0.4) ? (1.02 * da) : ((gv < 0.6) ? 0.205 : 0.300);
        double plo = forward_hub_prob(sp, dlo, 20, 0.202, 0.0005, mlo);
        double phi = forward_hub_prob(sp, dhi, 20, 0.202, 0.0005, mhi);
        std::cout << "  gamma=" << gv << " predicted D_A=" << da << " P_hub(" << dlo << ")=" << plo << " P_hub(" << dhi << ")=" << phi << "\n";
        js << "      {\"gamma\": " << gv << ", \"D_A\": " << da << ", \"DN_lo\": " << dlo << ", \"P_lo\": " << plo
           << ", \"DN_hi\": " << dhi << ", \"P_hi\": " << phi << "}" << (gi+1<g_targets.size()?",":"") << "\n";
    }
    js << "    ]\n  },\n";

    // =========================================================================
    // PANEL C: ABLATION 2 — GRAPH HOMOGENIZATION (w: 0 -> 1, S5 -> K5)
    // =========================================================================
    std::cout << "\n=== PANEL C: ABLATION 2 (w: 0 -> 1, S5 -> K5) ===\n";
    js << "  \"ablation2_homogenize_graph\": [\n";
    cx = mr_quad.x; cmu = mr_quad.mu_A; cd = mr_quad.D_A;
    for (int k = 0; k <= 50; ++k) {
        double wv = 0.02 * k;
        StarParams sp; sp.w_leaf = wv;
        MorseReport r = solve_morse6(sp, cx, cmu, cd);
        if (!r.converged) break;
        cx = r.x; cmu = r.mu_A; cd = r.D_A;
        double dtw = sp.exact_DT_for_lambda(1.0 + 4.0 * wv);
        double dct = 0, dcw = (wv < 0.999) ? compute_DC_postfold(sp, dct) : 0.0;
        if (k % 10 == 0 || k == 49 || k == 50) {
            std::cout << "  w=" << wv << " dk=" << 3*(1-wv) << " D_A=" << r.D_A << " D_C=" << dcw
                      << " D_T=" << dtw << " max_other_Re=" << r.max_other_re << "\n";
        }
        js << "    {\"w\": " << wv << ", \"dk\": " << 3.0*(1.0-wv) << ", \"D_A\": " << r.D_A
           << ", \"D_C\": " << dcw << ", \"D_T\": " << dtw << ", \"theta_A\": " << r.mu_A
           << ", \"Hdet\": " << r.Hdet << ", \"max_other_Re\": " << r.max_other_re << "}" << (k<50?",":"") << "\n";
    }
    js << "  ],\n";

    // =========================================================================
    // PANEL D: ABLATION 3 — LOCAL FOLD BARRIER REMOVAL (alpha: 0 -> 1)
    // =========================================================================
    std::cout << "\n=== PANEL D: ABLATION 3 (alpha: 0 -> 0.935) ===\n";
    js << "  \"ablation3_fold_barrier\": [\n";
    cx = mr_quad.x; cmu = mr_quad.mu_A; cd = mr_quad.D_A;
    bool first_a3 = true;
    for (int k = 0; k <= 94; ++k) {
        double av = 0.01 * k;
        StarParams sp; sp.alpha = av;
        MorseReport r = solve_morse6(sp, cx, cmu, cd);
        if (!r.converged) break;
        cx = r.x; cmu = r.mu_A; cd = r.D_A;
        double dta = sp.exact_DT_for_lambda(1.0);
        double dct = 0, dca = (av <= 0.80) ? compute_DC_postfold(sp, dct) : -1.0;
        if (k % 10 == 0 || k >= 90) {
            std::cout << "  alpha=" << av << " NH=" << (1-av) << " D_A=" << r.D_A << " D_T=" << dta
                      << " D_C=" << dca << " Hdet=" << r.Hdet << " max_other_Re=" << r.max_other_re << "\n";
        }
        if (!first_a3) js << ",\n";
        js << "    {\"alpha\": " << av << ", \"N_H\": " << (1.0 - av) << ", \"theta_H\": " << sp.mu_H()
           << ", \"D_A\": " << r.D_A << ", \"theta_A\": " << r.mu_A << ", \"D_T\": " << dta
           << ", \"D_C\": " << dca << ", \"Hdet\": " << r.Hdet << ", \"max_other_Re\": " << r.max_other_re << "}";
        first_a3 = false;
    }
    js << "\n  ]\n}\n";

    const std::string out_path = (argc > 1) ? std::string(argv[1]) : "data/derived/manuscript_theory/MORSE_UNIVERSALITY_ABLATIONS.json";
    std::ofstream fout(out_path);
    fout << js.str();
    fout.close();
    std::cout << "\nDONE! Wrote " << out_path << "\n";
    return 0;
}
