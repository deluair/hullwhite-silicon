/*
 * hullwhite_c.c — Fair scalar C99 baseline (-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize)
 * Implements identical Hull-White (1990/1994) analytic ZBO/Jamshidian/Cap-Floor &
 * trinomial tree Arrow-Debreu + Bermudan swaption backward induction and hardening rules.
 */

#include "hw_common.h"

#define HW_INV_SQRT2 0.70710678118654752440084436210485

static inline double hw_phi(double x) {
    return 0.5 * erfc(-x * HW_INV_SQRT2);
}

static int validate_analytic_tasks(const uint8_t *base, uint32_t n_tasks, uint32_t k_max) {
    size_t stride = hw_analytic_task_stride(k_max);
    for (uint32_t t = 0; t < n_tasks; t++) {
        const uint8_t *p = base + (size_t)t * stride;
        const double *hdr_d = (const double *)p;
        if (!hw_check_f64_array_finite(hdr_d, 6)) return HW_ERR_NONFIN_IN;
        double a = hdr_d[0], sigma = hdr_d[1], T0 = hdr_d[2], P0 = hdr_d[3], K = hdr_d[4];
        uint32_t kind, n_legs;
        memcpy(&kind, p + 48, 4);
        memcpy(&n_legs, p + 52, 4);
        if (!(a > 0.0)) return HW_ERR_DOMAIN_A;
        if (!(sigma > 0.0)) return HW_ERR_DOMAIN_SIG;
        if (!(T0 > 0.0) || !(P0 > 0.0 && P0 <= 2.0)) return HW_ERR_DOMAIN_DF;
        if (kind > 5u || n_legs < 1u || n_legs > k_max) return HW_ERR_DOMAIN_DF;
        const double *T_pay = (const double *)(p + 64u);
        const double *P_pay = T_pay + k_max;
        const double *tau_pay = P_pay + k_max;
        if (!hw_check_f64_array_finite(T_pay, n_legs) ||
            !hw_check_f64_array_finite(P_pay, n_legs) ||
            !hw_check_f64_array_finite(tau_pay, n_legs)) {
            return HW_ERR_NONFIN_IN;
        }
        double prev_T = T0;
        for (uint32_t k = 0; k < n_legs; k++) {
            if (!(T_pay[k] > prev_T)) return HW_ERR_DOMAIN_DF;
            if (!(P_pay[k] > 0.0 && P_pay[k] <= 2.0)) return HW_ERR_DOMAIN_DF;
            if (!(tau_pay[k] > 0.0)) return HW_ERR_DOMAIN_DF;
            if ((kind == 4u || kind == 5u) && !(1.0 + K * tau_pay[k] > 0.0)) {
                return HW_ERR_DOMAIN_DF;
            }
            prev_T = T_pay[k];
        }
        if ((kind == 0u || kind == 1u) && !(K > 0.0)) return HW_ERR_DOMAIN_DF;
    }
    return HW_OK;
}

static int validate_tree_tasks(const uint8_t *base, uint32_t n_tasks, uint32_t max_steps) {
    size_t stride = hw_tree_task_stride(max_steps);
    size_t d_stride = hw_tree_dbl_stride(max_steps);
    for (uint32_t t = 0; t < n_tasks; t++) {
        const uint8_t *p = base + (size_t)t * stride;
        const double *hdr_d = (const double *)p;
        if (!hw_check_f64_array_finite(hdr_d, 5)) return HW_ERR_NONFIN_IN;
        double a = hdr_d[0], sigma = hdr_d[1], dt = hdr_d[2];
        uint32_t N, is_rec, n_ex;
        memcpy(&N, p + 40, 4);
        memcpy(&is_rec, p + 44, 4);
        memcpy(&n_ex, p + 48, 4);
        if (!(a > 0.0)) return HW_ERR_DOMAIN_A;
        if (!(sigma > 0.0)) return HW_ERR_DOMAIN_SIG;
        if (!(dt > 0.0)) return HW_ERR_DOMAIN_DF;
        if (N < 2u || N > max_steps || is_rec > 1u || n_ex < 1u || n_ex > 16u) {
            return HW_ERR_TREE_DOM;
        }
        const double *P_M = (const double *)(p + 64u);
        const double *cpn = P_M + d_stride;
        const uint8_t *ex_mask = (const uint8_t *)(cpn + d_stride);
        if (ex_mask[N] != 0u) return HW_ERR_TREE_DOM;
        uint32_t valid_ex = 0u;
        for (uint32_t m = 0; m < N; m++) {
            if (ex_mask[m] > 1u) return HW_ERR_TREE_DOM;
            valid_ex += (uint32_t)ex_mask[m];
        }
        if (valid_ex != n_ex) return HW_ERR_TREE_DOM;

        if (!hw_check_f64_array_finite(P_M, (size_t)N + 1u) ||
            !hw_check_f64_array_finite(cpn, (size_t)N + 1u)) {
            return HW_ERR_NONFIN_IN;
        }
        for (uint32_t m = 0; m <= N; m++) {
            if (!(P_M[m] > 0.0 && P_M[m] <= 2.0)) return HW_ERR_DOMAIN_DF;
        }
        double M = exp(-a * dt) - 1.0;
        if (!(M < 0.0)) return HW_ERR_TREE_DOM;
        double jmax_d = ceil(0.184 / (-M));
        if (!(jmax_d >= 1.0 && jmax_d <= (double)HW_MAX_JMAX)) return HW_ERR_TREE_DOM;
        int jmax = (int)jmax_d;
        for (int j = -jmax; j <= jmax; j++) {
            double jm = (double)j * M;
            double jm2 = jm * jm;
            double pu, pm, pd;
            if (j == -jmax) {
                pu = (1.0 / 6.0) + 0.5 * (jm2 - jm);
                pm = (-1.0 / 3.0) - jm2 + 2.0 * jm;
                pd = (7.0 / 6.0) + 0.5 * (jm2 - 3.0 * jm);
            } else if (j == jmax) {
                pu = (7.0 / 6.0) + 0.5 * (jm2 + 3.0 * jm);
                pm = (-1.0 / 3.0) - jm2 - 2.0 * jm;
                pd = (1.0 / 6.0) + 0.5 * (jm2 + jm);
            } else {
                pu = (1.0 / 6.0) + 0.5 * (jm2 + jm);
                pm = (2.0 / 3.0) - jm2;
                pd = (1.0 / 6.0) + 0.5 * (jm2 - jm);
            }
            if (!(pu >= 0.0 && pu <= 1.0 && pm >= 0.0 && pm <= 1.0 && pd >= 0.0 && pd <= 1.0)) {
                return HW_ERR_TREE_DOM;
            }
        }
    }
    return HW_OK;
}

static int solve_analytic_batch(const uint8_t *base, uint32_t n_tasks, uint32_t k_max, HWAnalyticOut *out) {
    size_t stride = hw_analytic_task_stride(k_max);
    double B[HW_MAX_COUPONS];
    double Atil[HW_MAX_COUPONS];
    double c_leg[HW_MAX_COUPONS];
    double sigp[HW_MAX_COUPONS];

    for (uint32_t t = 0; t < n_tasks; t++) {
        const uint8_t *p = base + (size_t)t * stride;
        const double *hdr_d = (const double *)p;
        double a = hdr_d[0], sigma = hdr_d[1], T0 = hdr_d[2], P0 = hdr_d[3];
        double K = hdr_d[4], notional = hdr_d[5];
        uint32_t kind, n_legs;
        memcpy(&kind, p + 48, 4);
        memcpy(&n_legs, p + 52, 4);
        const double *T_pay = (const double *)(p + 64u);
        const double *P_pay = T_pay + k_max;
        const double *tau_pay = P_pay + k_max;

        double inv_a = 1.0 / a;
        double one_m_e2aT0 = 1.0 - exp(-2.0 * a * T0);
        double sig_sqrt = sigma * sqrt(one_m_e2aT0 * 0.5 * inv_a);
        double var_fac = 0.25 * sigma * sigma * inv_a * one_m_e2aT0;

        /* Non-circular affine bond consistency check via 20-point Gauss-Hermite quadrature:
         * P_quad(0, T_last) = P0 * E^{Q^{T0}}[Atil(T0, T_last) * exp(-B(T0, T_last) * x_{T0})] */
        double T_last = T_pay[n_legs - 1u];
        double P_last = P_pay[n_legs - 1u];
        double B_last = (1.0 - exp(-a * (T_last - T0))) * inv_a;
        double s_last = B_last * sig_sqrt;
        double Atil_last = (P_last / P0) * exp(-0.5 * s_last * s_last);
        double gh_sum = 0.0;
        for (int q = 0; q < 10; q++) {
            double ep = exp(s_last * HW_GH20_Z[q]);
            gh_sum += HW_GH20_W[q] * (ep + 1.0 / ep);
        }
        double P_quad = P0 * Atil_last * gh_sum;
        double zcb_err = fabs(P_quad - P_last);

        if (kind == 0u || kind == 1u) {
            /* Exact Zero-Coupon Bond Call (0) or Put (1) */
            double S = T_pay[0], PS = P_pay[0];
            double B_ts = (1.0 - exp(-a * (S - T0))) * inv_a;
            double sp = sig_sqrt * B_ts;
            double h = log(PS / (P0 * K)) / sp + 0.5 * sp;
            double price;
            if (kind == 0u) {
                price = PS * hw_phi(h) - K * P0 * hw_phi(h - sp);
            } else {
                price = K * P0 * hw_phi(-h + sp) - PS * hw_phi(-h);
            }
            out[t].price = price * notional;
            out[t].r_star = h;
            out[t].pv_underlying = (PS - K * P0) * notional;
            out[t].zcb_fit_err = zcb_err;
        } else if (kind == 2u || kind == 3u) {
            /* Exact Jamshidian (1989) European Payer (2) or Receiver (3) Swaption */
            double ann = 0.0;
            for (uint32_t k = 0; k < n_legs; k++) {
                double bk = (1.0 - exp(-a * (T_pay[k] - T0))) * inv_a;
                B[k] = bk;
                Atil[k] = (P_pay[k] / P0) * exp(-var_fac * bk * bk);
                c_leg[k] = K * tau_pay[k] + ((k == n_legs - 1u) ? 1.0 : 0.0);
                sigp[k] = sig_sqrt * bk;
                ann += tau_pay[k] * P_pay[k];
            }

            /* Safeguarded bracketed Newton-Bisection (max 64 iters, |res| <= 1e-11) */
            double x_star = 0.0;
            double x_lo = 0.0, x_hi = 0.0;
            int has_lo = 0, has_hi = 0;
            int converged = 0;
            for (int it = 0; it < 64; it++) {
                double f = 0.0, df = 0.0;
                for (uint32_t k = 0; k < n_legs; k++) {
                    double term = c_leg[k] * Atil[k] * exp(-B[k] * x_star);
                    f += term;
                    df -= B[k] * term;
                }
                double diff = f - 1.0;
                int diff_fin = hw_is_finite_f64(diff);
                if (diff_fin && fabs(diff) <= 1e-15) {
                    converged = 1;
                    break;
                }
                if (diff > 0.0) {
                    if (!has_lo || x_star > x_lo) {
                        x_lo = x_star;
                        has_lo = 1;
                    }
                } else if (diff < 0.0) {
                    if (!has_hi || x_star < x_hi) {
                        x_hi = x_star;
                        has_hi = 1;
                    }
                } else {
                    /* diff is NaN (overflow * 0 coupon) */
                    if (has_hi && !has_lo && x_star < x_hi) {
                        x_lo = x_star;
                        has_lo = 1;
                    }
                    if (has_lo && has_hi) {
                        x_star = 0.5 * (x_lo + x_hi);
                        continue;
                    }
                    return HW_ERR_CONVERGENCE;
                }

                int use_newton = 0;
                double x_next = x_star;
                if (diff_fin && hw_is_finite_f64(df) && df != 0.0) {
                    double step = diff / df;
                    if (hw_is_finite_f64(step)) {
                        if (fabs(step) < 1e-14 && fabs(diff) <= 1e-11) {
                            x_star -= step;
                            converged = 1;
                            break;
                        }
                        if (!(has_lo && has_hi)) {
                            if (step > 0.5) step = 0.5;
                            if (step < -0.5) step = -0.5;
                        }
                        x_next = x_star - step;
                        if (has_lo && has_hi) {
                            if (x_next > x_lo && x_next < x_hi) use_newton = 1;
                        } else if (has_lo) {
                            if (x_next > x_lo) use_newton = 1;
                        } else {
                            if (x_next < x_hi) use_newton = 1;
                        }
                    }
                }

                if (use_newton) {
                    x_star = x_next;
                } else if (has_lo && has_hi) {
                    x_star = 0.5 * (x_lo + x_hi);
                } else if (has_lo) {
                    x_star = x_lo + 0.5;
                } else {
                    x_star = x_hi - 0.5;
                }
            }
            if (!converged) {
                double f = 0.0;
                for (uint32_t k = 0; k < n_legs; k++) {
                    f += c_leg[k] * Atil[k] * exp(-B[k] * x_star);
                }
                double final_res = f - 1.0;
                if (!(hw_is_finite_f64(x_star) && hw_is_finite_f64(final_res) && fabs(final_res) <= 1e-11)) {
                    return HW_ERR_CONVERGENCE;
                }
            }

            double total = 0.0;
            for (uint32_t k = 0; k < n_legs; k++) {
                double Xk = Atil[k] * exp(-B[k] * x_star);
                double sp = sigp[k];
                double h = log(P_pay[k] / (P0 * Xk)) / sp + 0.5 * sp;
                double z;
                if (kind == 2u) {
                    z = Xk * P0 * hw_phi(-h + sp) - P_pay[k] * hw_phi(-h);
                } else {
                    z = P_pay[k] * hw_phi(h) - Xk * P0 * hw_phi(h - sp);
                }
                total += c_leg[k] * z;
            }
            double pv_payer = (P0 - P_last) - K * ann;
            out[t].price = total * notional;
            out[t].r_star = x_star;
            out[t].pv_underlying = ((kind == 2u) ? pv_payer : -pv_payer) * notional;
            out[t].zcb_fit_err = zcb_err;
        } else {
            /* Exact Analytic Cap (4) or Floor (5) */
            double total = 0.0;
            double ann = 0.0;
            double T_prev = T0, P_prev = P0;
            for (uint32_t k = 0; k < n_legs; k++) {
                double Tk = T_pay[k], Pk = P_pay[k], tau = tau_pay[k];
                double bk = (1.0 - exp(-a * (Tk - T_prev))) * inv_a;
                double sp = sigma * sqrt((1.0 - exp(-2.0 * a * T_prev)) * 0.5 * inv_a) * bk;
                double one_plus = 1.0 + K * tau;
                double Xk = 1.0 / one_plus;
                double h = log(Pk / (P_prev * Xk)) / sp + 0.5 * sp;
                double opt;
                if (kind == 4u) {
                    opt = one_plus * (Xk * P_prev * hw_phi(-h + sp) - Pk * hw_phi(-h));
                } else {
                    opt = one_plus * (Pk * hw_phi(h) - Xk * P_prev * hw_phi(h - sp));
                }
                total += opt;
                ann += tau * Pk;
                T_prev = Tk;
                P_prev = Pk;
            }
            double pv_payer = (P0 - P_last) - K * ann;
            out[t].price = total * notional;
            out[t].r_star = 0.0;
            out[t].pv_underlying = ((kind == 4u) ? pv_payer : -pv_payer) * notional;
            out[t].zcb_fit_err = zcb_err;
        }
    }
    return HW_OK;
}

typedef struct {
    double dpu[2 * HW_MAX_JMAX + 4];
    double dpm[2 * HW_MAX_JMAX + 4];
    double dpd[2 * HW_MAX_JMAX + 4];
    double df_j[2 * HW_MAX_JMAX + 4];
    double q0[2 * HW_MAX_JMAX + 4];
    double q1[2 * HW_MAX_JMAX + 4];
    double v0[2 * HW_MAX_JMAX + 4];
    double v1[2 * HW_MAX_JMAX + 4];
    double b0[2 * HW_MAX_JMAX + 4];
    double b1[2 * HW_MAX_JMAX + 4];
    double df_alpha[HW_MAX_STEPS + 2];
} HWTreeWork;

static void solve_tree_batch(
    const uint8_t *base,
    uint32_t n_tasks,
    uint32_t max_steps,
    HWTreeWork *wk,
    HWTreeOut *out
) {
    size_t stride = hw_tree_task_stride(max_steps);
    size_t d_stride = hw_tree_dbl_stride(max_steps);

    for (uint32_t t = 0; t < n_tasks; t++) {
        const uint8_t *p = base + (size_t)t * stride;
        const double *hdr_d = (const double *)p;
        double a = hdr_d[0], sigma = hdr_d[1], dt = hdr_d[2], notional = hdr_d[4];
        uint32_t N, is_rec;
        memcpy(&N, p + 40, 4);
        memcpy(&is_rec, p + 44, 4);
        const double *P_M = (const double *)(p + 64u);
        const double *cpn = P_M + d_stride;
        const uint8_t *ex_mask = (const uint8_t *)(cpn + d_stride);

        double M = exp(-a * dt) - 1.0;
        double V = (sigma * sigma / (2.0 * a)) * (1.0 - exp(-2.0 * a * dt));
        double dR = sqrt(3.0 * V);
        int jmax = (int)ceil(0.184 / (-M));
        int W = 2 * jmax + 1;

        double min_prob = 1.0;
        for (int idx = 0; idx < W; idx++) {
            int j = idx - jmax;
            double jm = (double)j * M;
            double jm2 = jm * jm;
            double pu, pm, pd;
            if (idx == 0) {
                pu = (1.0 / 6.0) + 0.5 * (jm2 - jm);
                pm = (-1.0 / 3.0) - jm2 + 2.0 * jm;
                pd = (7.0 / 6.0) + 0.5 * (jm2 - 3.0 * jm);
            } else if (idx == W - 1) {
                pu = (7.0 / 6.0) + 0.5 * (jm2 + 3.0 * jm);
                pm = (-1.0 / 3.0) - jm2 - 2.0 * jm;
                pd = (1.0 / 6.0) + 0.5 * (jm2 + jm);
            } else {
                pu = (1.0 / 6.0) + 0.5 * (jm2 + jm);
                pm = (2.0 / 3.0) - jm2;
                pd = (1.0 / 6.0) + 0.5 * (jm2 - jm);
            }
            if (pu < min_prob) min_prob = pu;
            if (pm < min_prob) min_prob = pm;
            if (pd < min_prob) min_prob = pd;
            double dfj = exp(-(double)j * dR * dt);
            wk->df_j[idx] = dfj;
            wk->dpu[idx] = pu * dfj;
            wk->dpm[idx] = pm * dfj;
            wk->dpd[idx] = pd * dfj;
        }

        /* Stage 2: Arrow-Debreu forward induction */
        double *Qcur = wk->q0;
        double *Qnext = wk->q1;
        for (int i = 0; i < W; i++) Qcur[i] = 0.0;
        Qcur[jmax] = 1.0;
        double max_zcb_err = 0.0;

        for (uint32_t m = 0; m < N; m++) {
            int lim = ((int)m < jmax) ? (int)m : jmax;
            int lo = jmax - lim;
            int hi = jmax + lim;
            double sm = 0.0;
            for (int idx = lo; idx <= hi; idx++) {
                sm += Qcur[idx] * wk->df_j[idx];
            }
            double dfa = P_M[m + 1u] / sm;
            wk->df_alpha[m] = dfa;

            int lim_n = ((int)(m + 1u) < jmax) ? (int)(m + 1u) : jmax;
            int lo_n = jmax - lim_n;
            int hi_n = jmax + lim_n;
            for (int idx = lo_n; idx <= hi_n; idx++) Qnext[idx] = 0.0;

            for (int idx = lo; idx <= hi; idx++) {
                double w = Qcur[idx] * dfa;
                if (idx == 0) {
                    Qnext[2] += w * wk->dpu[0];
                    Qnext[1] += w * wk->dpm[0];
                    Qnext[0] += w * wk->dpd[0];
                } else if (idx == W - 1) {
                    Qnext[W - 1] += w * wk->dpu[W - 1];
                    Qnext[W - 2] += w * wk->dpm[W - 1];
                    Qnext[W - 3] += w * wk->dpd[W - 1];
                } else {
                    Qnext[idx + 1] += w * wk->dpu[idx];
                    Qnext[idx]     += w * wk->dpm[idx];
                    Qnext[idx - 1] += w * wk->dpd[idx];
                }
            }
            double zsum = 0.0;
            for (int idx = lo_n; idx <= hi_n; idx++) zsum += Qnext[idx];
            double zerr = fabs(zsum - P_M[m + 1u]);
            if (zerr > max_zcb_err) max_zcb_err = zerr;

            double *tmp = Qcur; Qcur = Qnext; Qnext = tmp;
        }

        /* Stage 3: Backward induction for Bermudan/European swaption */
        double *Vcur = wk->v0;
        double *Vnew = wk->v1;
        double *Bcur = wk->b0;
        double *Bnew = wk->b1;
        int limN = ((int)N < jmax) ? (int)N : jmax;
        double b_term = 1.0 + cpn[N];
        for (int idx = jmax - limN; idx <= jmax + limN; idx++) {
            Vcur[idx] = 0.0;
            Bcur[idx] = b_term;
        }

        double ex_bounds_rev[16];
        int ex_recorded = 0;

        for (int m = (int)N - 1; m >= 0; m--) {
            int lim = (m < jmax) ? m : jmax;
            int lo = jmax - lim;
            int hi = jmax + lim;
            double dfa = wk->df_alpha[m];

            int ilo = (lo == 0) ? 1 : lo;
            int ihi = (hi == W - 1) ? (W - 2) : hi;
            for (int idx = ilo; idx <= ihi; idx++) {
                Vnew[idx] = dfa * (wk->dpu[idx] * Vcur[idx + 1] + wk->dpm[idx] * Vcur[idx] + wk->dpd[idx] * Vcur[idx - 1]);
                Bnew[idx] = dfa * (wk->dpu[idx] * Bcur[idx + 1] + wk->dpm[idx] * Bcur[idx] + wk->dpd[idx] * Bcur[idx - 1]);
            }
            if (lo == 0) {
                Vnew[0] = dfa * (wk->dpu[0] * Vcur[2] + wk->dpm[0] * Vcur[1] + wk->dpd[0] * Vcur[0]);
                Bnew[0] = dfa * (wk->dpu[0] * Bcur[2] + wk->dpm[0] * Bcur[1] + wk->dpd[0] * Bcur[0]);
            }
            if (hi == W - 1) {
                Vnew[W - 1] = dfa * (wk->dpu[W - 1] * Vcur[W - 1] + wk->dpm[W - 1] * Vcur[W - 2] + wk->dpd[W - 1] * Vcur[W - 3]);
                Bnew[W - 1] = dfa * (wk->dpu[W - 1] * Bcur[W - 1] + wk->dpm[W - 1] * Bcur[W - 2] + wk->dpd[W - 1] * Bcur[W - 3]);
            }

            if (ex_mask[m]) {
                int cross_idx = -1;
                double d_curr = 0.0;
                if (is_rec == 0u) {
                    for (int idx = lo; idx <= hi; idx++) {
                        double intr = 1.0 - Bnew[idx];
                        double vcont = Vnew[idx];
                        if (intr > vcont) {
                            if (cross_idx < 0) {
                                cross_idx = idx;
                                d_curr = intr - vcont;
                            }
                            Vnew[idx] = intr;
                        }
                    }
                } else {
                    for (int idx = lo; idx <= hi; idx++) {
                        double intr = Bnew[idx] - 1.0;
                        double vcont = Vnew[idx];
                        if (intr > vcont) {
                            cross_idx = idx;
                            d_curr = intr - vcont;
                            Vnew[idx] = intr;
                        }
                    }
                }
                if (ex_recorded < 16) {
                    double r_star = 0.0;
                    if (cross_idx >= 0) {
                        double alpha_m = -log(dfa) / dt;
                        double j_star = (double)(cross_idx - jmax);
                        if (is_rec == 0u && cross_idx > lo) {
                            double d_prev = (1.0 - Bnew[cross_idx - 1]) - Vnew[cross_idx - 1];
                            double frac = (-d_prev) / (d_curr - d_prev);
                            j_star = (double)(cross_idx - 1 - jmax) + frac;
                        } else if (is_rec == 1u && cross_idx < hi) {
                            double d_next = (Bnew[cross_idx + 1] - 1.0) - Vnew[cross_idx + 1];
                            double frac = d_curr / (d_curr - d_next);
                            j_star = (double)(cross_idx - jmax) + frac;
                        }
                        r_star = alpha_m + j_star * dR;
                    }
                    ex_bounds_rev[ex_recorded++] = r_star;
                }
            }

            if (m > 0 && cpn[m] != 0.0) {
                double c_add = cpn[m];
                for (int idx = lo; idx <= hi; idx++) {
                    Bnew[idx] += c_add;
                }
            }

            double *tv = Vcur; Vcur = Vnew; Vnew = tv;
            double *tb = Bcur; Bcur = Bnew; Bnew = tb;
        }

        out[t].price = Vcur[jmax] * notional;
        out[t].swap_pv0 = (is_rec ? (Bcur[jmax] - 1.0) : (1.0 - Bcur[jmax])) * notional;
        out[t].max_zcb_err = max_zcb_err;
        out[t].min_prob = min_prob;
        out[t].j_max_f64 = (double)jmax;
        out[t].alpha_0 = -log(wk->df_alpha[0]) / dt;
        out[t].ex_count_f64 = (double)ex_recorded;
        for (int k = 0; k < 16; k++) out[t].ex_boundary[k] = 0.0;
        for (int k = 0; k < ex_recorded; k++) {
            out[t].ex_boundary[k] = ex_bounds_rev[ex_recorded - 1 - k];
        }
        out[t].r_star_first = (ex_recorded > 0) ? out[t].ex_boundary[0] : 0.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return HW_ERR_ARGC;

    int in_fd = open(argv[1], O_RDONLY, 0);
    if (in_fd < 0) return HW_ERR_OPEN_IN;

    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) {
        close(in_fd);
        return HW_ERR_READ_IN;
    }
    if (st_in.st_size < 64 || (uint64_t)st_in.st_size > HW_MAX_FILE_BYTES) {
        close(in_fd);
        return HW_ERR_READ_IN;
    }
    size_t in_size = (size_t)st_in.st_size;
    uint8_t *in_buf = (uint8_t *)mmap(NULL, in_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) {
        close(in_fd);
        return HW_ERR_MMAP;
    }
    if (hw_read_all(in_fd, in_buf, in_size) != 0) {
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_READ_IN;
    }

    HWInputHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    uint64_t out_payload_bytes = 0;
    int rc = hw_validate_header(&hdr, in_size, &out_payload_bytes);
    if (rc != HW_OK) {
        munmap(in_buf, in_size);
        close(in_fd);
        return rc;
    }

    const uint8_t *payload = in_buf + 64u;
    if (hdr.mode == HW_MODE_PROBE) {
        if (!hw_check_f64_array_finite((const double *)payload, hdr.n_analytic)) {
            munmap(in_buf, in_size);
            close(in_fd);
            return HW_ERR_NONFIN_IN;
        }
    } else {
        if (hdr.mode == HW_MODE_ANALYTIC || hdr.mode == HW_MODE_COMBINED) {
            rc = validate_analytic_tasks(payload, hdr.n_analytic, hdr.max_coupons);
            if (rc != HW_OK) {
                munmap(in_buf, in_size);
                close(in_fd);
                return rc;
            }
        }
        if (hdr.mode == HW_MODE_TREE || hdr.mode == HW_MODE_COMBINED) {
            size_t off = (hdr.mode == HW_MODE_COMBINED)
                ? (size_t)hdr.n_analytic * hw_analytic_task_stride(hdr.max_coupons)
                : 0u;
            rc = validate_tree_tasks(payload + off, hdr.n_trees, hdr.max_steps);
            if (rc != HW_OK) {
                munmap(in_buf, in_size);
                close(in_fd);
                return rc;
            }
        }
    }

    size_t out_total = 64u + (size_t)out_payload_bytes;
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_MMAP;
    }
    HWTreeWork *wk = NULL;
    if (hdr.mode == HW_MODE_TREE || hdr.mode == HW_MODE_COMBINED) {
        wk = (HWTreeWork *)mmap(NULL, sizeof(HWTreeWork), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (wk == MAP_FAILED) {
            munmap(out_buf, out_total);
            munmap(in_buf, in_size);
            close(in_fd);
            return HW_ERR_MMAP;
        }
    }

    /* Matched 4 KiB page-stride pre-touch before CNTVCT_EL0 timing */
    hw_pretouch_pages(out_buf, out_total);
    if (wk) hw_pretouch_pages((uint8_t *)wk, sizeof(HWTreeWork));

    uint64_t t0 = hw_read_cntvct();
    int solve_rc = HW_OK;
    for (uint32_t r = 0; r < hdr.reps; r++) {
        if (hdr.mode == HW_MODE_PROBE) {
            const double *x = (const double *)payload;
            double *y = (double *)(out_buf + 64u);
            for (uint32_t i = 0; i < hdr.n_analytic; i++) {
                if (hdr.flags == 0u) y[i] = log(x[i]);
                else if (hdr.flags == 1u) y[i] = exp(x[i]);
                else if (hdr.flags == 2u) y[i] = erfc(x[i]);
                else y[i] = hw_phi(x[i]);
            }
        } else if (hdr.mode == HW_MODE_ANALYTIC) {
            solve_rc = solve_analytic_batch(payload, hdr.n_analytic, hdr.max_coupons, (HWAnalyticOut *)(out_buf + 64u));
            if (solve_rc != HW_OK) break;
        } else if (hdr.mode == HW_MODE_TREE) {
            solve_tree_batch(payload, hdr.n_trees, hdr.max_steps, wk, (HWTreeOut *)(out_buf + 64u));
        } else {
            size_t a_in_bytes = (size_t)hdr.n_analytic * hw_analytic_task_stride(hdr.max_coupons);
            size_t a_out_bytes = (size_t)hdr.n_analytic * sizeof(HWAnalyticOut);
            solve_rc = solve_analytic_batch(payload, hdr.n_analytic, hdr.max_coupons, (HWAnalyticOut *)(out_buf + 64u));
            if (solve_rc != HW_OK) break;
            solve_tree_batch(payload + a_in_bytes, hdr.n_trees, hdr.max_steps, wk, (HWTreeOut *)(out_buf + 64u + a_out_bytes));
        }
    }
    uint64_t t1 = hw_read_cntvct();

    if (solve_rc != HW_OK) {
        if (wk) munmap(wk, sizeof(HWTreeWork));
        munmap(out_buf, out_total);
        munmap(in_buf, in_size);
        close(in_fd);
        return solve_rc;
    }

    /* Post-compute output finiteness guard */
    if (!hw_check_f64_array_finite((const double *)(out_buf + 64u), (size_t)(out_payload_bytes / sizeof(double)))) {
        if (wk) munmap(wk, sizeof(HWTreeWork));
        munmap(out_buf, out_total);
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_NONFIN_OUT;
    }

    HWOutputHeader ohdr;
    memset(&ohdr, 0, sizeof(ohdr));
    ohdr.magic = HW_MAGIC_OUT;
    ohdr.version = HW_VERSION;
    ohdr.mode = hdr.mode;
    ohdr.n_analytic = hdr.n_analytic;
    ohdr.n_trees = hdr.n_trees;
    ohdr.reps = hdr.reps;
    ohdr.elapsed_ticks = t1 - t0;
    ohdr.cntfrq_hz = hw_read_cntfrq();
    ohdr.payload_bytes = out_payload_bytes;
    memcpy(out_buf, &ohdr, sizeof(ohdr));

    /* TOCTOU-free aliasing guard: open WITHOUT O_TRUNC, fstat, compare (st_dev, st_ino), THEN ftruncate */
    int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        if (wk) munmap(wk, sizeof(HWTreeWork));
        munmap(out_buf, out_total);
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_OUTPUT_IO;
    }
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        if (wk) munmap(wk, sizeof(HWTreeWork));
        munmap(out_buf, out_total);
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_OUTPUT_IO;
    }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(out_fd);
        if (wk) munmap(wk, sizeof(HWTreeWork));
        munmap(out_buf, out_total);
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_ALIAS;
    }
    if (ftruncate(out_fd, 0) != 0 || hw_write_all(out_fd, out_buf, out_total) != 0) {
        close(out_fd);
        if (wk) munmap(wk, sizeof(HWTreeWork));
        munmap(out_buf, out_total);
        munmap(in_buf, in_size);
        close(in_fd);
        return HW_ERR_OUTPUT_IO;
    }
    int close_rc = close(out_fd);
    if (wk) munmap(wk, sizeof(HWTreeWork));
    munmap(out_buf, out_total);
    munmap(in_buf, in_size);
    int in_close_rc = close(in_fd);
    if (close_rc != 0) return HW_ERR_OUTPUT_IO;
    return (in_close_rc == 0) ? HW_OK : HW_ERR_READ_IN;
}
