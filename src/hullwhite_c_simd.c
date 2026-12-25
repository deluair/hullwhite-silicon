/*
 * hullwhite_c_simd.c — Fair, algorithmically matched -O3 -mcpu=native NEON-C baseline (<arm_neon.h>)
 * Uses identical algorithms & kernels to dist/hullwhite_arm64:
 *   - Identical 2-wide NEON polynomial transcendentals (hw_exp_2d, hw_ln_2d, hw_erfc_2d, hw_phi_2d)
 *   - Identical 20-point Gauss-Hermite affine consistency check & safeguarded Newton-Bisection
 *   - Identical Stage-1 vectorized df_j/probabilities, Stage-2 fused 4-node NEON gather (single pass),
 *     Stage-3 8-node (4-way) unrolled sliding-window backward induction, scalar early-exercise
 *     crossing with sub-grid linear interpolation, NEON coupon add, and matched 4 KiB page pre-touch.
 */

#include <arm_neon.h>
#include "hw_common.h"

#define HW_INV_SQRT2 0.70710678118654752440084436210485
#define HW_SQRT2     1.4142135623730950488016887242097
#define HW_PHI_TAIL  5.6568542494923805952067548968388  /* 4 * sqrt(2) */

/* ---------------------------------------------------------------------------
 * 1. Matched 2-Wide NEON Transcendental Kernels (Identical to build_arm64.py)
 * --------------------------------------------------------------------------- */

static inline float64x2_t hw_u64x2_to_f64(uint64_t bits) {
    return vreinterpretq_f64_u64(vdupq_n_u64(bits));
}

static inline float64x2_t hw_exp_2d(float64x2_t x) {
    const float64x2_t c_lo = vdupq_n_f64(-745.1332191019412);
    const float64x2_t c_hi = vdupq_n_f64(709.782712893384);
    uint64x2_t m_under = vcgtq_f64(c_lo, x);
    uint64x2_t m_over  = vcgtq_f64(x, c_hi);
    x = vminq_f64(vmaxq_f64(x, c_lo), c_hi);

    float64x2_t n = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(1.44269504088896340736)));
    const float64x2_t ln2_hi = hw_u64x2_to_f64(0x3FE62E42FEE00000ull);
    const float64x2_t ln2_lo = hw_u64x2_to_f64(0x3DEA39EF35793C76ull);
    float64x2_t r = vfmsq_f64(vfmsq_f64(x, n, ln2_hi), n, ln2_lo);

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t p01 = vaddq_f64(vdupq_n_f64(1.0), r);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 2.0), vdupq_n_f64(1.0 / 6.0), r);
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), vdupq_n_f64(1.0 / 120.0), r);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), vdupq_n_f64(1.0 / 5040.0), r);
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), vdupq_n_f64(1.0 / 362880.0), r);
    float64x2_t p1011 = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), vdupq_n_f64(1.0 / 39916800.0), r);
    float64x2_t p1213 = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), vdupq_n_f64(1.0 / 6227020800.0), r);

    float64x2_t q0 = vfmaq_f64(p01, p23, r2);
    float64x2_t q1 = vfmaq_f64(p45, p67, r2);
    float64x2_t q2 = vfmaq_f64(p89, p1011, r2);
    float64x2_t t0 = vfmaq_f64(q0, q1, r4);
    float64x2_t t1 = vfmaq_f64(q2, p1213, r4);
    float64x2_t y  = vfmaq_f64(t0, t1, r8);

    int64x2_t ni = vcvtq_s64_f64(n);
    int64x2_t k1 = vshrq_n_s64(ni, 1);
    int64x2_t k2 = vsubq_s64(ni, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    y = vmulq_f64(vmulq_f64(y, s1), s2);

    y = vbslq_f64(m_under, vdupq_n_f64(0.0), y);
    y = vbslq_f64(m_over, hw_u64x2_to_f64(0x7FF0000000000000ull), y);
    return y;
}

static inline float64x2_t hw_ln_2d(float64x2_t x_orig) {
    float64x2_t x = x_orig;
    uint64x2_t m_sub = vcgtq_f64(vdupq_n_f64(0x1p-500), x);
    float64x2_t scale = vbslq_f64(m_sub, vdupq_n_f64(0x1p54), vdupq_n_f64(1.0));
    x = vmulq_f64(x, scale);

    int64x2_t k_adj = vbslq_s64(m_sub, vdupq_n_s64(-54), vdupq_n_s64(0));
    uint64x2_t xb = vreinterpretq_u64_f64(x);
    int64x2_t k = vaddq_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xb, 52)), vdupq_n_s64(1023)), k_adj);

    uint64x2_t mb = vorrq_u64(vandq_u64(xb, vdupq_n_u64(0x000FFFFFFFFFFFFFull)),
                              vdupq_n_u64(0x3FF0000000000000ull));
    float64x2_t m = vreinterpretq_f64_u64(mb);

    uint64x2_t m_hi = vcgtq_f64(m, vdupq_n_f64(HW_SQRT2));
    m = vbslq_f64(m_hi, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    k = vaddq_s64(k, vbslq_s64(m_hi, vdupq_n_s64(1), vdupq_n_s64(0)));
    float64x2_t kf = vcvtq_f64_s64(k);

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(z, z);
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t s4 = vmulq_f64(s2, s2);
    float64x2_t s8 = vmulq_f64(s4, s4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), vdupq_n_f64(1.0 / 5.0), s);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), vdupq_n_f64(1.0 / 9.0), s);
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), vdupq_n_f64(1.0 / 13.0), s);
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), vdupq_n_f64(1.0 / 17.0), s);
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 19.0), vdupq_n_f64(1.0 / 21.0), s);

    float64x2_t q0 = vfmaq_f64(p01, p23, s2);
    float64x2_t q1 = vfmaq_f64(p45, p67, s2);
    float64x2_t p  = vfmaq_f64(vfmaq_f64(q0, q1, s4), p89, s8);

    float64x2_t z2 = vaddq_f64(z, z);
    float64x2_t poly = vfmaq_f64(z2, vmulq_f64(z2, s), p);
    const float64x2_t ln2_hi = hw_u64x2_to_f64(0x3FE62E42FEE00000ull);
    const float64x2_t ln2_lo = hw_u64x2_to_f64(0x3DEA39EF35793C76ull);
    float64x2_t res = vfmaq_f64(vfmaq_f64(poly, kf, ln2_lo), kf, ln2_hi);

    /* IEEE-754 domain guard: x > 0 -> ln(x); x == 0 -> -Inf; x < 0 or NaN -> qNaN */
    float64x2_t zero = vdupq_n_f64(0.0);
    uint64x2_t m_ge0 = vcgeq_f64(x_orig, zero);
    uint64x2_t m_gt0 = vcgtq_f64(x_orig, zero);
    float64x2_t bad = vbslq_f64(m_ge0, hw_u64x2_to_f64(0xFFF0000000000000ull),
                                       hw_u64x2_to_f64(0x7FF8000000000000ull));
    return vbslq_f64(m_gt0, res, bad);
}

static inline float64x2_t hw_erfc_r1(float64x2_t x, float64x2_t y) {
    static const double A[5] = {
        3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
        3.20937758913846947e03, 1.85777706184603153e-1
    };
    static const double B[4] = {
        2.36012909523441209e01, 2.44024637934444173e02,
        1.28261652607737228e03, 2.84423683343917062e03
    };
    float64x2_t ysq = vmulq_f64(y, y);
    float64x2_t num = vmulq_f64(vdupq_n_f64(A[4]), ysq);
    float64x2_t den = ysq;
    for (int i = 0; i < 3; i++) {
        num = vmulq_f64(vaddq_f64(num, vdupq_n_f64(A[i])), ysq);
        den = vmulq_f64(vaddq_f64(den, vdupq_n_f64(B[i])), ysq);
    }
    num = vaddq_f64(num, vdupq_n_f64(A[3]));
    den = vaddq_f64(den, vdupq_n_f64(B[3]));
    return vfmsq_f64(vdupq_n_f64(1.0), x, vdivq_f64(num, den));
}

static inline float64x2_t hw_erfc_r2_rat(float64x2_t y) {
    float64x2_t y2 = vmulq_f64(y, y);
    float64x2_t y4 = vmulq_f64(y2, y2);
    float64x2_t y8 = vmulq_f64(y4, y4);

    float64x2_t n01 = vfmaq_f64(vdupq_n_f64(1.23033935479799725e03), vdupq_n_f64(2.05107837782607147e03), y);
    float64x2_t n23 = vfmaq_f64(vdupq_n_f64(1.71204761263407058e03), vdupq_n_f64(8.81952221241769090e02), y);
    float64x2_t n45 = vfmaq_f64(vdupq_n_f64(2.98635138197400131e02), vdupq_n_f64(6.61191906371416295e01), y);
    float64x2_t n67 = vfmaq_f64(vdupq_n_f64(8.88314979438837594e00), vdupq_n_f64(5.64188496988670089e-1), y);
    float64x2_t num = vfmaq_f64(vfmaq_f64(vfmaq_f64(n01, n23, y2), vfmaq_f64(n45, n67, y2), y4),
                                vdupq_n_f64(2.15311535474403846e-8), y8);

    float64x2_t d01 = vfmaq_f64(vdupq_n_f64(1.23033935480374942e03), vdupq_n_f64(3.43936767414372164e03), y);
    float64x2_t d23 = vfmaq_f64(vdupq_n_f64(4.36261909014324716e03), vdupq_n_f64(3.29079923573345963e03), y);
    float64x2_t d45 = vfmaq_f64(vdupq_n_f64(1.62138957456669019e03), vdupq_n_f64(5.37181101862009858e02), y);
    float64x2_t d67 = vfmaq_f64(vdupq_n_f64(1.17693950891312499e02), vdupq_n_f64(1.57449261107098347e01), y);
    float64x2_t den = vaddq_f64(vfmaq_f64(vfmaq_f64(d01, d23, y2), vfmaq_f64(d45, d67, y2), y4), y8);
    return vdivq_f64(num, den);
}

static inline float64x2_t hw_erfc_r2(float64x2_t y) {
    float64x2_t rat = hw_erfc_r2_rat(y);
    float64x2_t y_hi = vmulq_f64(vrndmq_f64(vmulq_f64(y, vdupq_n_f64(16.0))), vdupq_n_f64(1.0 / 16.0));
    float64x2_t rem = vmulq_f64(vsubq_f64(y, y_hi), vaddq_f64(y, y_hi));
    return vmulq_f64(vmulq_f64(rat, hw_exp_2d(vnegq_f64(vmulq_f64(y_hi, y_hi)))), hw_exp_2d(vnegq_f64(rem)));
}

static inline float64x2_t hw_erfc_r3_rat(float64x2_t y_safe) {
    static const double P[6] = {
        3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
        1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2
    };
    static const double Q[5] = {
        2.56852019228982242e00, 1.87295284992346047e00, 5.27905102951428412e-1,
        6.05183413124413191e-2, 2.33520497626869185e-3
    };
    float64x2_t ysq = vdivq_f64(vdupq_n_f64(1.0), vmulq_f64(y_safe, y_safe));
    float64x2_t num = vmulq_f64(vdupq_n_f64(P[5]), ysq);
    float64x2_t den = ysq;
    for (int i = 0; i < 4; i++) {
        num = vmulq_f64(vaddq_f64(num, vdupq_n_f64(P[i])), ysq);
        den = vmulq_f64(vaddq_f64(den, vdupq_n_f64(Q[i])), ysq);
    }
    num = vaddq_f64(num, vdupq_n_f64(P[4]));
    den = vaddq_f64(den, vdupq_n_f64(Q[4]));
    float64x2_t diff = vsubq_f64(vdupq_n_f64(0.56418958354775628695), vmulq_f64(ysq, vdivq_f64(num, den)));
    return vdivq_f64(diff, y_safe);
}

static inline float64x2_t hw_erfc_r3(float64x2_t y) {
    float64x2_t y_safe = vmaxq_f64(y, vdupq_n_f64(4.0));
    float64x2_t rat = hw_erfc_r3_rat(y_safe);
    float64x2_t y_hi = vmulq_f64(vrndmq_f64(vmulq_f64(y_safe, vdupq_n_f64(16.0))), vdupq_n_f64(1.0 / 16.0));
    float64x2_t rem = vmulq_f64(vsubq_f64(y_safe, y_hi), vaddq_f64(y_safe, y_hi));
    float64x2_t res = vmulq_f64(vmulq_f64(rat, hw_exp_2d(vnegq_f64(vmulq_f64(y_hi, y_hi)))), hw_exp_2d(vnegq_f64(rem)));
    uint64x2_t m_z = vcgeq_f64(y, vdupq_n_f64(27.3));
    return vbslq_f64(m_z, vdupq_n_f64(0.0), res);
}

static inline float64x2_t hw_erfc_2d(float64x2_t x) {
    float64x2_t y = vabsq_f64(x);
    uint64x2_t m_r1 = vcgeq_f64(vdupq_n_f64(0.46875), y);
    uint64_t r1_0 = vgetq_lane_u64(m_r1, 0), r1_1 = vgetq_lane_u64(m_r1, 1);
    if (r1_0 & r1_1) {
        return hw_erfc_r1(x, y);
    }
    uint64x2_t m_r12 = vcgeq_f64(vdupq_n_f64(4.0), y);
    uint64_t r12_0 = vgetq_lane_u64(m_r12, 0), r12_1 = vgetq_lane_u64(m_r12, 1);
    uint64x2_t m_neg = vcltzq_f64(x);
    float64x2_t two = vdupq_n_f64(2.0);
    if (r12_0 & r12_1) {
        float64x2_t r2 = hw_erfc_r2(y);
        r2 = vbslq_f64(m_neg, vsubq_f64(two, r2), r2);
        if (!(r1_0 | r1_1)) return r2;
        return vbslq_f64(m_r1, hw_erfc_r1(x, y), r2);
    }
    if (!(r12_0 | r12_1)) {
        float64x2_t r3 = hw_erfc_r3(y);
        return vbslq_f64(m_neg, vsubq_f64(two, r3), r3);
    }
    float64x2_t r1 = hw_erfc_r1(x, y);
    float64x2_t r2 = hw_erfc_r2(y);
    float64x2_t r3 = hw_erfc_r3(y);
    r2 = vbslq_f64(m_neg, vsubq_f64(two, r2), r2);
    r3 = vbslq_f64(m_neg, vsubq_f64(two, r3), r3);
    return vbslq_f64(m_r1, r1, vbslq_f64(m_r12, r2, r3));
}

static inline float64x2_t hw_phi_2d(float64x2_t x) {
    float64x2_t ax = vabsq_f64(x);
    uint64x2_t m_ge15 = vcgeq_f64(ax, vdupq_n_f64(1.5));
    uint64_t g0 = vgetq_lane_u64(m_ge15, 0), g1 = vgetq_lane_u64(m_ge15, 1);
    if (!(g0 | g1)) {
        return vmulq_f64(vdupq_n_f64(0.5), hw_erfc_2d(vmulq_f64(vnegq_f64(x), vdupq_n_f64(HW_INV_SQRT2))));
    }
    float64x2_t central = vdupq_n_f64(0.0);
    if (!(g0 & g1)) {
        central = vmulq_f64(vdupq_n_f64(0.5), hw_erfc_2d(vmulq_f64(vnegq_f64(x), vdupq_n_f64(HW_INV_SQRT2))));
    }
    float64x2_t y = vmulq_f64(ax, vdupq_n_f64(HW_INV_SQRT2));
    uint64x2_t m_r3 = vcgeq_f64(ax, vdupq_n_f64(HW_PHI_TAIL));
    uint64_t t0 = vgetq_lane_u64(m_r3, 0), t1 = vgetq_lane_u64(m_r3, 1);
    float64x2_t rat;
    if (!(t0 | t1)) {
        rat = hw_erfc_r2_rat(y);
    } else if (t0 & t1) {
        rat = hw_erfc_r3_rat(vmaxq_f64(y, vdupq_n_f64(4.0)));
    } else {
        float64x2_t r2 = hw_erfc_r2_rat(y);
        float64x2_t r3 = hw_erfc_r3_rat(vmaxq_f64(y, vdupq_n_f64(4.0)));
        rat = vbslq_f64(m_r3, r3, r2);
    }
    float64x2_t x_hi = vmulq_f64(vrndmq_f64(vmulq_f64(ax, vdupq_n_f64(16.0))), vdupq_n_f64(1.0 / 16.0));
    float64x2_t rem = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(vsubq_f64(ax, x_hi), vaddq_f64(ax, x_hi)));
    float64x2_t e1 = hw_exp_2d(vnegq_f64(vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(x_hi, x_hi))));
    float64x2_t e2 = hw_exp_2d(vnegq_f64(rem));
    float64x2_t res = vmulq_f64(vmulq_f64(vmulq_f64(vdupq_n_f64(0.5), rat), e1), e2);
    res = vbslq_f64(vcgeq_f64(ax, vdupq_n_f64(38.6)), vdupq_n_f64(0.0), res);
    uint64x2_t m_pos = vcgtq_f64(x, vdupq_n_f64(0.0));
    res = vbslq_f64(m_pos, vsubq_f64(vdupq_n_f64(1.0), res), res);
    return (g0 & g1) ? res : vbslq_f64(m_ge15, res, central);
}

static inline double hw_exp_s(double x) { return vgetq_lane_f64(hw_exp_2d(vdupq_n_f64(x)), 0); }
static inline double hw_ln_s(double x)  { return vgetq_lane_f64(hw_ln_2d(vdupq_n_f64(x)), 0); }

/* ---------------------------------------------------------------------------
 * 2. Strict Validation (Identical to Scalar-C & ARM64)
 * --------------------------------------------------------------------------- */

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
        double M = hw_exp_s(-a * dt) - 1.0;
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

/* ---------------------------------------------------------------------------
 * 3. Matched 2-Wide NEON Analytic Kernel (ZBO, Jamshidian, Cap/Floor)
 * --------------------------------------------------------------------------- */

static int solve_analytic_batch(
    const uint8_t *restrict base,
    uint32_t n_tasks,
    uint32_t k_max,
    HWAnalyticOut *restrict out
) {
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
        double T_last = T_pay[n_legs - 1u];
        double P_last = P_pay[n_legs - 1u];
        float64x2_t e_init = hw_exp_2d((float64x2_t){ -2.0 * a * T0, -a * (T_last - T0) });
        double one_m_e2aT0 = 1.0 - vgetq_lane_f64(e_init, 0);
        double sig_sqrt = sigma * sqrt(one_m_e2aT0 * 0.5 * inv_a);
        double var_fac = 0.5 * sig_sqrt * sig_sqrt;

        /* Non-circular 20-point Gauss-Hermite expectation check (5 NEON pairs) */
        double B_last = (1.0 - vgetq_lane_f64(e_init, 1)) * inv_a;
        double s_last = B_last * sig_sqrt;
        double Atil_last = (P_last / P0) * hw_exp_s(-0.5 * s_last * s_last);
        float64x2_t vs = vdupq_n_f64(s_last);
        float64x2_t vgh = vdupq_n_f64(0.0);
        float64x2_t vone = vdupq_n_f64(1.0);
        for (int q = 0; q < 10; q += 2) {
            float64x2_t ep = hw_exp_2d(vmulq_f64(vs, vld1q_f64(HW_GH20_Z + q)));
            vgh = vfmaq_f64(vgh, vaddq_f64(ep, vdivq_f64(vone, ep)), vld1q_f64(HW_GH20_W + q));
        }
        double zcb_err = fabs(P0 * Atil_last * vaddvq_f64(vgh) - P_last);

        if (kind == 0u || kind == 1u) {
            double S = T_pay[0], PS = P_pay[0];
            double B_ts = (1.0 - hw_exp_s(-a * (S - T0))) * inv_a;
            double sp = sig_sqrt * B_ts;
            double h = hw_ln_s(PS / (P0 * K)) / sp + 0.5 * sp;
            float64x2_t args = (kind == 0u) ? (float64x2_t){ h, h - sp } : (float64x2_t){ -h + sp, -h };
            float64x2_t phis = hw_phi_2d(args);
            double price = (kind == 0u)
                ? (PS * vgetq_lane_f64(phis, 0) - K * P0 * vgetq_lane_f64(phis, 1))
                : (K * P0 * vgetq_lane_f64(phis, 0) - PS * vgetq_lane_f64(phis, 1));
            out[t].price = price * notional;
            out[t].r_star = h;
            out[t].pv_underlying = (PS - K * P0) * notional;
            out[t].zcb_fit_err = zcb_err;
        } else if (kind == 2u || kind == 3u) {
            float64x2_t vann = vdupq_n_f64(0.0);
            float64x2_t vT0 = vdupq_n_f64(T0);
            float64x2_t vneg_a = vdupq_n_f64(-a);
            float64x2_t vinv_a = vdupq_n_f64(inv_a);
            float64x2_t vneg_vf = vdupq_n_f64(-var_fac);
            float64x2_t vP0 = vdupq_n_f64(P0);
            float64x2_t vK = vdupq_n_f64(K);
            float64x2_t vsig_sq = vdupq_n_f64(sig_sqrt);
            uint32_t k = 0;
            for (; k + 1u < n_legs; k += 2u) {
                float64x2_t dt_v = vsubq_f64(vld1q_f64(T_pay + k), vT0);
                float64x2_t bk = vmulq_f64(vsubq_f64(vone, hw_exp_2d(vmulq_f64(dt_v, vneg_a))), vinv_a);
                vst1q_f64(B + k, bk);
                float64x2_t pk = vld1q_f64(P_pay + k);
                float64x2_t at = vmulq_f64(vdivq_f64(pk, vP0), hw_exp_2d(vmulq_f64(vmulq_f64(bk, bk), vneg_vf)));
                vst1q_f64(Atil + k, at);
                float64x2_t tauk = vld1q_f64(tau_pay + k);
                vann = vfmaq_f64(vann, tauk, pk);
                vst1q_f64(c_leg + k, vmulq_f64(tauk, vK));
                vst1q_f64(sigp + k, vmulq_f64(bk, vsig_sq));
            }
            double ann = vaddvq_f64(vann);
            if (k < n_legs) {
                double bk = (1.0 - hw_exp_s(-a * (T_pay[k] - T0))) * inv_a;
                B[k] = bk;
                Atil[k] = (P_pay[k] / P0) * hw_exp_s(-var_fac * bk * bk);
                c_leg[k] = K * tau_pay[k];
                sigp[k] = sig_sqrt * bk;
                ann += tau_pay[k] * P_pay[k];
            }
            c_leg[n_legs - 1u] += 1.0;

            /* Vectorized safeguarded bracketed Newton-Bisection (max 64 iters, |res| <= 1e-11) */
            double x_star = 0.0;
            double x_lo = 0.0, x_hi = 0.0;
            int has_lo = 0, has_hi = 0;
            int converged = 0;
            for (int it = 0; it < 64; it++) {
                float64x2_t vf = vdupq_n_f64(0.0);
                float64x2_t vdf = vdupq_n_f64(0.0);
                float64x2_t vneg_x = vdupq_n_f64(-x_star);
                uint32_t j = 0;
                for (; j + 1u < n_legs; j += 2u) {
                    float64x2_t bj = vld1q_f64(B + j);
                    float64x2_t term = vmulq_f64(vmulq_f64(vld1q_f64(c_leg + j), vld1q_f64(Atil + j)),
                                                 hw_exp_2d(vmulq_f64(bj, vneg_x)));
                    vf = vaddq_f64(vf, term);
                    vdf = vfmsq_f64(vdf, bj, term);
                }
                double f = vaddvq_f64(vf);
                double df = vaddvq_f64(vdf);
                if (j < n_legs) {
                    double term = c_leg[j] * Atil[j] * hw_exp_s(-B[j] * x_star);
                    f += term;
                    df -= B[j] * term;
                }
                double diff = f - 1.0;
                int diff_fin = hw_is_finite_f64(diff);
                if (diff_fin && fabs(diff) <= 1e-15) {
                    converged = 1;
                    break;
                }
                if (diff > 0.0) {
                    if (!has_lo || x_star > x_lo) { x_lo = x_star; has_lo = 1; }
                } else if (diff < 0.0) {
                    if (!has_hi || x_star < x_hi) { x_hi = x_star; has_hi = 1; }
                } else {
                    if (has_hi && !has_lo && x_star < x_hi) { x_lo = x_star; has_lo = 1; }
                    if (has_lo && has_hi) { x_star = 0.5 * (x_lo + x_hi); continue; }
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
                if (use_newton) x_star = x_next;
                else if (has_lo && has_hi) x_star = 0.5 * (x_lo + x_hi);
                else if (has_lo) x_star = x_lo + 0.5;
                else x_star = x_hi - 0.5;
            }
            if (!converged) {
                double f = 0.0;
                for (uint32_t j = 0; j < n_legs; j++) {
                    f += c_leg[j] * Atil[j] * hw_exp_s(-B[j] * x_star);
                }
                double final_res = f - 1.0;
                if (!(hw_is_finite_f64(x_star) && hw_is_finite_f64(final_res) && fabs(final_res) <= 1e-11)) {
                    return HW_ERR_CONVERGENCE;
                }
            }

            float64x2_t vtot = vdupq_n_f64(0.0);
            float64x2_t vneg_xs = vdupq_n_f64(-x_star);
            float64x2_t vhalf = vdupq_n_f64(0.5);
            uint32_t j = 0;
            for (; j + 1u < n_legs; j += 2u) {
                float64x2_t xk = vmulq_f64(vld1q_f64(Atil + j), hw_exp_2d(vmulq_f64(vld1q_f64(B + j), vneg_xs)));
                float64x2_t sp = vld1q_f64(sigp + j);
                float64x2_t pk = vld1q_f64(P_pay + j);
                float64x2_t xkp0 = vmulq_f64(xk, vP0);
                float64x2_t h = vfmaq_f64(vdivq_f64(hw_ln_2d(vdivq_f64(pk, xkp0)), sp), vhalf, sp);
                float64x2_t z;
                if (kind == 2u) {
                    float64x2_t p1 = hw_phi_2d(vsubq_f64(sp, h));
                    float64x2_t p2 = hw_phi_2d(vnegq_f64(h));
                    z = vfmsq_f64(vmulq_f64(xkp0, p1), pk, p2);
                } else {
                    float64x2_t p1 = hw_phi_2d(h);
                    float64x2_t p2 = hw_phi_2d(vsubq_f64(h, sp));
                    z = vfmsq_f64(vmulq_f64(pk, p1), xkp0, p2);
                }
                vtot = vfmaq_f64(vtot, vld1q_f64(c_leg + j), z);
            }
            double total = vaddvq_f64(vtot);
            if (j < n_legs) {
                double Xk = Atil[j] * hw_exp_s(-B[j] * x_star);
                double sp = sigp[j];
                double h = hw_ln_s(P_pay[j] / (P0 * Xk)) / sp + 0.5 * sp;
                float64x2_t args = (kind == 2u) ? (float64x2_t){ -h + sp, -h } : (float64x2_t){ h, h - sp };
                float64x2_t phis = hw_phi_2d(args);
                double z = (kind == 2u)
                    ? (Xk * P0 * vgetq_lane_f64(phis, 0) - P_pay[j] * vgetq_lane_f64(phis, 1))
                    : (P_pay[j] * vgetq_lane_f64(phis, 0) - Xk * P0 * vgetq_lane_f64(phis, 1));
                total += c_leg[j] * z;
            }
            double pv_payer = (P0 - P_last) - K * ann;
            out[t].price = total * notional;
            out[t].r_star = x_star;
            out[t].pv_underlying = ((kind == 2u) ? pv_payer : -pv_payer) * notional;
            out[t].zcb_fit_err = zcb_err;
        } else {
            double total = 0.0;
            double ann = 0.0;
            double T_prev = T0, P_prev = P0;
            for (uint32_t k = 0; k < n_legs; k++) {
                double Tk = T_pay[k], Pk = P_pay[k], tau = tau_pay[k];
                float64x2_t ec = hw_exp_2d((float64x2_t){ -a * (Tk - T_prev), -2.0 * a * T_prev });
                double bk = (1.0 - vgetq_lane_f64(ec, 0)) * inv_a;
                double sp = sigma * sqrt((1.0 - vgetq_lane_f64(ec, 1)) * 0.5 * inv_a) * bk;
                double one_plus = 1.0 + K * tau;
                double h = hw_ln_s(Pk * one_plus / P_prev) / sp + 0.5 * sp;
                float64x2_t args = (kind == 4u) ? (float64x2_t){ -h + sp, -h } : (float64x2_t){ h, h - sp };
                float64x2_t phis = hw_phi_2d(args);
                double opt = (kind == 4u)
                    ? (P_prev * vgetq_lane_f64(phis, 0) - one_plus * Pk * vgetq_lane_f64(phis, 1))
                    : (one_plus * Pk * vgetq_lane_f64(phis, 0) - P_prev * vgetq_lane_f64(phis, 1));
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

/* ---------------------------------------------------------------------------
 * 4. Matched Trinomial Tree Kernel:
 *    - Padded workspace (4-double left & right pad, identical to build_arm64.py)
 *    - Stage 1: vectorized hw_exp_2d + NEON probabilities
 *    - Stage 2: fused 4-node NEON gather (vextq_f64 sliding window) + fused zsum/S_m
 *    - Stage 3: 8-node (4-way) unrolled NEON sliding-window backward induction
 * --------------------------------------------------------------------------- */

#define WK_PAD 4
#define WK_LEN (2 * HW_MAX_JMAX + 16)

typedef struct {
    double dpu_raw[WK_LEN];
    double dpm_raw[WK_LEN];
    double dpd_raw[WK_LEN];
    double df_j_raw[WK_LEN];
    double q0_raw[WK_LEN];
    double q1_raw[WK_LEN];
    double v0_raw[WK_LEN];
    double v1_raw[WK_LEN];
    double b0_raw[WK_LEN];
    double b1_raw[WK_LEN];
    double df_alpha[HW_MAX_STEPS + 2];
} HWTreeWork;

static void solve_tree_batch(
    const uint8_t *restrict base,
    uint32_t n_tasks,
    uint32_t max_steps,
    HWTreeWork *restrict wk,
    HWTreeOut *restrict out
) {
    size_t stride = hw_tree_task_stride(max_steps);
    size_t d_stride = hw_tree_dbl_stride(max_steps);

    double *restrict dpu = wk->dpu_raw + WK_PAD;
    double *restrict dpm = wk->dpm_raw + WK_PAD;
    double *restrict dpd = wk->dpd_raw + WK_PAD;
    double *restrict df_j = wk->df_j_raw + WK_PAD;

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

        float64x2_t e_dt = hw_exp_2d((float64x2_t){ -a * dt, -2.0 * a * dt });
        double M = vgetq_lane_f64(e_dt, 0) - 1.0;
        double V = (sigma * sigma / (2.0 * a)) * (1.0 - vgetq_lane_f64(e_dt, 1));
        double dR = sqrt(3.0 * V);
        int jmax = (int)ceil(0.184 / (-M));
        int W = 2 * jmax + 1;

        /* Zero 2-double left & right pads for dpu, dpm, dpd, df_j */
        float64x2_t vzero = vdupq_n_f64(0.0);
        vst1q_f64(dpu - 2, vzero); vst1q_f64(dpu + W, vzero);
        vst1q_f64(dpm - 2, vzero); vst1q_f64(dpm + W, vzero);
        vst1q_f64(dpd - 2, vzero); vst1q_f64(dpd + W, vzero);
        vst1q_f64(df_j - 2, vzero); vst1q_f64(df_j + W, vzero);

        /* Stage 1: Vectorized df_j = exp(-j * dR * dt) + NEON interior probabilities */
        float64x2_t vneg_drdt = vdupq_n_f64(-dR * dt);
        for (int idx = 0; idx < W; idx += 2) {
            int j0 = idx - jmax;
            float64x2_t vj = { (double)j0, (double)(j0 + 1) };
            vst1q_f64(df_j + idx, hw_exp_2d(vmulq_f64(vj, vneg_drdt)));
        }

        float64x2_t v1_6 = vdupq_n_f64(1.0 / 6.0);
        float64x2_t v2_3 = vdupq_n_f64(2.0 / 3.0);
        float64x2_t vhalf = vdupq_n_f64(0.5);
        float64x2_t vM = vdupq_n_f64(M);
        float64x2_t vmin_p = vdupq_n_f64(1.0);
        int idx_s1 = 1;
        for (; idx_s1 + 1 < W - 1; idx_s1 += 2) {
            int j0 = idx_s1 - jmax;
            float64x2_t vj = { (double)j0, (double)(j0 + 1) };
            float64x2_t jm = vmulq_f64(vj, vM);
            float64x2_t jm2 = vmulq_f64(jm, jm);
            float64x2_t pu = vfmaq_f64(v1_6, vaddq_f64(jm2, jm), vhalf);
            float64x2_t pm = vsubq_f64(v2_3, jm2);
            float64x2_t pd = vfmaq_f64(v1_6, vsubq_f64(jm2, jm), vhalf);
            vmin_p = vminq_f64(vmin_p, vminq_f64(pu, vminq_f64(pm, pd)));
            float64x2_t dfv = vld1q_f64(df_j + idx_s1);
            vst1q_f64(dpu + idx_s1, vmulq_f64(pu, dfv));
            vst1q_f64(dpm + idx_s1, vmulq_f64(pm, dfv));
            vst1q_f64(dpd + idx_s1, vmulq_f64(pd, dfv));
        }
        double min_prob = fmin(vgetq_lane_f64(vmin_p, 0), vgetq_lane_f64(vmin_p, 1));
        if (idx_s1 < W - 1) {
            double jm = (double)(idx_s1 - jmax) * M;
            double jm2 = jm * jm;
            double pu = (1.0 / 6.0) + 0.5 * (jm2 + jm);
            double pm = (2.0 / 3.0) - jm2;
            double pd = (1.0 / 6.0) + 0.5 * (jm2 - jm);
            if (pu < min_prob) min_prob = pu;
            if (pm < min_prob) min_prob = pm;
            if (pd < min_prob) min_prob = pd;
            double dfv = df_j[idx_s1];
            dpu[idx_s1] = pu * dfv;
            dpm[idx_s1] = pm * dfv;
            dpd[idx_s1] = pd * dfv;
        }
        /* Boundary idx = 0 (j = -jmax) and idx = W - 1 (j = +jmax) */
        {
            double jm = (double)(-jmax) * M, jm2 = jm * jm;
            double pu = (1.0 / 6.0) + 0.5 * (jm2 - jm);
            double pm = (-1.0 / 3.0) - jm2 + 2.0 * jm;
            double pd = (7.0 / 6.0) + 0.5 * (jm2 - 3.0 * jm);
            if (pu < min_prob) min_prob = pu;
            if (pm < min_prob) min_prob = pm;
            if (pd < min_prob) min_prob = pd;
            double dfv = df_j[0];
            dpu[0] = pu * dfv; dpm[0] = pm * dfv; dpd[0] = pd * dfv;
        }
        {
            double jm = (double)jmax * M, jm2 = jm * jm;
            double pu = (7.0 / 6.0) + 0.5 * (jm2 + 3.0 * jm);
            double pm = (-1.0 / 3.0) - jm2 - 2.0 * jm;
            double pd = (1.0 / 6.0) + 0.5 * (jm2 + jm);
            if (pu < min_prob) min_prob = pu;
            if (pm < min_prob) min_prob = pm;
            if (pd < min_prob) min_prob = pd;
            double dfv = df_j[W - 1];
            dpu[W - 1] = pu * dfv; dpm[W - 1] = pm * dfv; dpd[W - 1] = pd * dfv;
        }

        /* Stage 2: Fused 4-Node NEON Gather + Single-Pass zsum & S_{m+1} */
        double *Qcur = wk->q0_raw + WK_PAD;
        double *Qnext = wk->q1_raw + WK_PAD;
        memset(Qcur - 2, 0, (size_t)(W + 4) * sizeof(double));
        memset(Qnext - 2, 0, (size_t)(W + 4) * sizeof(double));
        Qcur[jmax] = 1.0;
        double sm = 1.0;
        double max_zcb_err = 0.0;

        for (uint32_t m = 0; m < N; m++) {
            double dfa = P_M[m + 1u] / sm;
            wk->df_alpha[m] = dfa;
            float64x2_t vdfa = vdupq_n_f64(dfa);

            int lim_n = ((int)(m + 1u) < jmax) ? (int)(m + 1u) : jmax;
            int lo_n = jmax - lim_n;
            int hi_n = jmax + lim_n;

            double q_bot_saved = 0.0, q_top_saved = 0.0;
            int hit_bound = ((int)m >= jmax);
            if (hit_bound) {
                q_bot_saved = Qcur[0];
                q_top_saved = Qcur[W - 1];
                Qcur[W - 1] = 0.0;
            }

            float64x2_t vzsum = vdupq_n_f64(0.0);
            float64x2_t vsm_next0 = vdupq_n_f64(0.0);
            float64x2_t vsm_next1 = vdupq_n_f64(0.0);
            int idx = lo_n;
            float64x2_t q_prev = hit_bound ? vzero : vld1q_f64(Qcur + idx - 1);
            for (; idx + 3 <= hi_n; idx += 4) {
                float64x2_t q_mid1 = vld1q_f64(Qcur + idx + 1);
                float64x2_t q_hi   = vld1q_f64(Qcur + idx + 3);
                float64x2_t q_c0   = vextq_f64(q_prev, q_mid1, 1);
                float64x2_t q_c1   = vextq_f64(q_mid1, q_hi, 1);

                float64x2_t n0 = vmulq_f64(q_prev, vld1q_f64(dpu + idx - 1));
                n0 = vfmaq_f64(n0, q_c0, vld1q_f64(dpm + idx));
                n0 = vfmaq_f64(n0, q_mid1, vld1q_f64(dpd + idx + 1));
                n0 = vmulq_f64(n0, vdfa);

                float64x2_t n1 = vmulq_f64(q_mid1, vld1q_f64(dpu + idx + 1));
                n1 = vfmaq_f64(n1, q_c1, vld1q_f64(dpm + idx + 2));
                n1 = vfmaq_f64(n1, q_hi, vld1q_f64(dpd + idx + 3));
                n1 = vmulq_f64(n1, vdfa);

                vst1q_f64(Qnext + idx, n0);
                vst1q_f64(Qnext + idx + 2, n1);
                vzsum = vaddq_f64(vzsum, vaddq_f64(n0, n1));
                vsm_next0 = vfmaq_f64(vsm_next0, n0, vld1q_f64(df_j + idx));
                vsm_next1 = vfmaq_f64(vsm_next1, n1, vld1q_f64(df_j + idx + 2));
                q_prev = q_hi;
            }
            if (idx + 1 <= hi_n) {
                float64x2_t q_mid1 = vld1q_f64(Qcur + idx + 1);
                float64x2_t q_c0   = vextq_f64(q_prev, q_mid1, 1);
                float64x2_t n0 = vmulq_f64(q_prev, vld1q_f64(dpu + idx - 1));
                n0 = vfmaq_f64(n0, q_c0, vld1q_f64(dpm + idx));
                n0 = vfmaq_f64(n0, q_mid1, vld1q_f64(dpd + idx + 1));
                n0 = vmulq_f64(n0, vdfa);
                vst1q_f64(Qnext + idx, n0);
                vzsum = vaddq_f64(vzsum, n0);
                vsm_next0 = vfmaq_f64(vsm_next0, n0, vld1q_f64(df_j + idx));
                idx += 2;
            }
            double zsum = vaddvq_f64(vzsum);
            double sm_next = vaddvq_f64(vaddq_f64(vsm_next0, vsm_next1));
            if (idx <= hi_n) {
                double qv = dfa * (Qcur[idx - 1] * dpu[idx - 1] + Qcur[idx] * dpm[idx] + Qcur[idx + 1] * dpd[idx + 1]);
                Qnext[idx] = qv;
                zsum += qv;
                sm_next += qv * df_j[idx];
            }

            if (hit_bound) {
                double w0 = q_bot_saved * dfa;
                double c2 = w0 * dpu[0], c1 = w0 * dpm[0], c0 = w0 * dpd[0];
                Qnext[2] += c2; Qnext[1] += c1; Qnext[0] += c0;
                zsum += c2 + c1 + c0;
                sm_next += c2 * df_j[2] + c1 * df_j[1] + c0 * df_j[0];

                double wW = q_top_saved * dfa;
                double t0 = wW * dpu[W - 1], t1 = wW * dpm[W - 1], t2 = wW * dpd[W - 1];
                Qnext[W - 1] += t0; Qnext[W - 2] += t1; Qnext[W - 3] += t2;
                zsum += t0 + t1 + t2;
                sm_next += t0 * df_j[W - 1] + t1 * df_j[W - 2] + t2 * df_j[W - 3];
            }

            double zerr = fabs(zsum - P_M[m + 1u]);
            if (zerr > max_zcb_err) max_zcb_err = zerr;
            sm = sm_next;

            double *tmp = Qcur; Qcur = Qnext; Qnext = tmp;
        }

        /* Stage 3: 8-Node (4-Way) Unrolled NEON Sliding-Window Backward Induction */
        double *Vcur = wk->v0_raw + WK_PAD;
        double *Vnew = wk->v1_raw + WK_PAD;
        double *Bcur = wk->b0_raw + WK_PAD;
        double *Bnew = wk->b1_raw + WK_PAD;
        int limN = ((int)N < jmax) ? (int)N : jmax;
        double b_term = 1.0 + cpn[N];
        float64x2_t vbterm = vdupq_n_f64(b_term);
        for (int idx = jmax - limN; idx <= jmax + limN; idx += 2) {
            vst1q_f64(Vcur + idx, vzero);
            vst1q_f64(Bcur + idx, vbterm);
        }

        double ex_bounds_rev[16];
        int ex_recorded = 0;

        for (int m = (int)N - 1; m >= 0; m--) {
            int lim = (m < jmax) ? m : jmax;
            int lo = jmax - lim;
            int hi = jmax + lim;
            double dfa = wk->df_alpha[m];
            float64x2_t vdfa = vdupq_n_f64(dfa);

            int ilo = (lo == 0) ? 1 : lo;
            int ihi = (hi == W - 1) ? (W - 2) : hi;
            int idx = ilo;
            if (idx + 7 <= ihi) {
                float64x2_t vc0 = vld1q_f64(Vcur + idx - 1);
                float64x2_t bc0 = vld1q_f64(Bcur + idx - 1);
                for (; idx + 7 <= ihi; idx += 8) {
                    float64x2_t v1 = vld1q_f64(Vcur + idx + 1);
                    float64x2_t v2 = vld1q_f64(Vcur + idx + 3);
                    float64x2_t v3 = vld1q_f64(Vcur + idx + 5);
                    float64x2_t v4 = vld1q_f64(Vcur + idx + 7);
                    float64x2_t vm0 = vextq_f64(vc0, v1, 1);
                    float64x2_t vm1 = vextq_f64(v1, v2, 1);
                    float64x2_t vm2 = vextq_f64(v2, v3, 1);
                    float64x2_t vm3 = vextq_f64(v3, v4, 1);

                    float64x2_t pu0 = vld1q_f64(dpu + idx);
                    float64x2_t pu1 = vld1q_f64(dpu + idx + 2);
                    float64x2_t pu2 = vld1q_f64(dpu + idx + 4);
                    float64x2_t pu3 = vld1q_f64(dpu + idx + 6);

                    float64x2_t va0 = vmulq_f64(v1, pu0);
                    float64x2_t va1 = vmulq_f64(v2, pu1);
                    float64x2_t va2 = vmulq_f64(v3, pu2);
                    float64x2_t va3 = vmulq_f64(v4, pu3);

                    float64x2_t b1 = vld1q_f64(Bcur + idx + 1);
                    float64x2_t b2 = vld1q_f64(Bcur + idx + 3);
                    float64x2_t b3 = vld1q_f64(Bcur + idx + 5);
                    float64x2_t b4 = vld1q_f64(Bcur + idx + 7);

                    float64x2_t ba0 = vmulq_f64(b1, pu0);
                    float64x2_t ba1 = vmulq_f64(b2, pu1);
                    float64x2_t ba2 = vmulq_f64(b3, pu2);
                    float64x2_t ba3 = vmulq_f64(b4, pu3);

                    float64x2_t pm0 = vld1q_f64(dpm + idx);
                    float64x2_t pm1 = vld1q_f64(dpm + idx + 2);
                    float64x2_t pm2 = vld1q_f64(dpm + idx + 4);
                    float64x2_t pm3 = vld1q_f64(dpm + idx + 6);

                    va0 = vfmaq_f64(va0, vm0, pm0);
                    va1 = vfmaq_f64(va1, vm1, pm1);
                    va2 = vfmaq_f64(va2, vm2, pm2);
                    va3 = vfmaq_f64(va3, vm3, pm3);

                    float64x2_t bm0 = vextq_f64(bc0, b1, 1);
                    float64x2_t bm1 = vextq_f64(b1, b2, 1);
                    float64x2_t bm2 = vextq_f64(b2, b3, 1);
                    float64x2_t bm3 = vextq_f64(b3, b4, 1);

                    ba0 = vfmaq_f64(ba0, bm0, pm0);
                    ba1 = vfmaq_f64(ba1, bm1, pm1);
                    ba2 = vfmaq_f64(ba2, bm2, pm2);
                    ba3 = vfmaq_f64(ba3, bm3, pm3);

                    float64x2_t pd0 = vld1q_f64(dpd + idx);
                    float64x2_t pd1 = vld1q_f64(dpd + idx + 2);
                    float64x2_t pd2 = vld1q_f64(dpd + idx + 4);
                    float64x2_t pd3 = vld1q_f64(dpd + idx + 6);

                    va0 = vmulq_f64(vfmaq_f64(va0, vc0, pd0), vdfa);
                    va1 = vmulq_f64(vfmaq_f64(va1, v1, pd1), vdfa);
                    va2 = vmulq_f64(vfmaq_f64(va2, v2, pd2), vdfa);
                    va3 = vmulq_f64(vfmaq_f64(va3, v3, pd3), vdfa);
                    vst1q_f64(Vnew + idx, va0);
                    vst1q_f64(Vnew + idx + 2, va1);
                    vst1q_f64(Vnew + idx + 4, va2);
                    vst1q_f64(Vnew + idx + 6, va3);

                    ba0 = vmulq_f64(vfmaq_f64(ba0, bc0, pd0), vdfa);
                    ba1 = vmulq_f64(vfmaq_f64(ba1, b1, pd1), vdfa);
                    ba2 = vmulq_f64(vfmaq_f64(ba2, b2, pd2), vdfa);
                    ba3 = vmulq_f64(vfmaq_f64(ba3, b3, pd3), vdfa);
                    vst1q_f64(Bnew + idx, ba0);
                    vst1q_f64(Bnew + idx + 2, ba1);
                    vst1q_f64(Bnew + idx + 4, ba2);
                    vst1q_f64(Bnew + idx + 6, ba3);

                    vc0 = v4;
                    bc0 = b4;
                }
            }
            for (; idx + 1 <= ihi; idx += 2) {
                float64x2_t v0 = vld1q_f64(Vcur + idx - 1);
                float64x2_t v2 = vld1q_f64(Vcur + idx + 1);
                float64x2_t v1 = vextq_f64(v0, v2, 1);
                float64x2_t pu = vld1q_f64(dpu + idx);
                float64x2_t pm = vld1q_f64(dpm + idx);
                float64x2_t pd = vld1q_f64(dpd + idx);
                vst1q_f64(Vnew + idx, vmulq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(v2, pu), v1, pm), v0, pd), vdfa));

                float64x2_t b0 = vld1q_f64(Bcur + idx - 1);
                float64x2_t b2 = vld1q_f64(Bcur + idx + 1);
                float64x2_t b1 = vextq_f64(b0, b2, 1);
                vst1q_f64(Bnew + idx, vmulq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(b2, pu), b1, pm), b0, pd), vdfa));
            }
            if (idx <= ihi) {
                Vnew[idx] = dfa * (dpu[idx] * Vcur[idx + 1] + dpm[idx] * Vcur[idx] + dpd[idx] * Vcur[idx - 1]);
                Bnew[idx] = dfa * (dpu[idx] * Bcur[idx + 1] + dpm[idx] * Bcur[idx] + dpd[idx] * Bcur[idx - 1]);
            }
            if (lo == 0) {
                Vnew[0] = dfa * (dpu[0] * Vcur[2] + dpm[0] * Vcur[1] + dpd[0] * Vcur[0]);
                Bnew[0] = dfa * (dpu[0] * Bcur[2] + dpm[0] * Bcur[1] + dpd[0] * Bcur[0]);
            }
            if (hi == W - 1) {
                Vnew[W - 1] = dfa * (dpu[W - 1] * Vcur[W - 1] + dpm[W - 1] * Vcur[W - 2] + dpd[W - 1] * Vcur[W - 3]);
                Bnew[W - 1] = dfa * (dpu[W - 1] * Bcur[W - 1] + dpm[W - 1] * Bcur[W - 2] + dpd[W - 1] * Bcur[W - 3]);
            }

            if (ex_mask[m]) {
                int cross_idx = -1;
                double d_curr = 0.0;
                if (is_rec == 0u) {
                    for (int k = lo; k <= hi; k++) {
                        double intr = 1.0 - Bnew[k];
                        double vcont = Vnew[k];
                        if (intr > vcont) {
                            if (cross_idx < 0) {
                                cross_idx = k;
                                d_curr = intr - vcont;
                            }
                            Vnew[k] = intr;
                        }
                    }
                } else {
                    for (int k = lo; k <= hi; k++) {
                        double intr = Bnew[k] - 1.0;
                        double vcont = Vnew[k];
                        if (intr > vcont) {
                            cross_idx = k;
                            d_curr = intr - vcont;
                            Vnew[k] = intr;
                        }
                    }
                }
                if (ex_recorded < 16) {
                    double r_star = 0.0;
                    if (cross_idx >= 0) {
                        double alpha_m = -hw_ln_s(dfa) / dt;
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
                float64x2_t vc = vdupq_n_f64(cpn[m]);
                int k = lo;
                for (; k + 1 <= hi; k += 2) {
                    vst1q_f64(Bnew + k, vaddq_f64(vld1q_f64(Bnew + k), vc));
                }
                if (k <= hi) Bnew[k] += cpn[m];
            }

            double *tv = Vcur; Vcur = Vnew; Vnew = tv;
            double *tb = Bcur; Bcur = Bnew; Bnew = tb;
        }

        out[t].price = Vcur[jmax] * notional;
        out[t].swap_pv0 = (is_rec ? (Bcur[jmax] - 1.0) : (1.0 - Bcur[jmax])) * notional;
        out[t].max_zcb_err = max_zcb_err;
        out[t].min_prob = min_prob;
        out[t].j_max_f64 = (double)jmax;
        out[t].alpha_0 = -hw_ln_s(wk->df_alpha[0]) / dt;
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
            uint32_t i = 0;
            for (; i + 1u < hdr.n_analytic; i += 2u) {
                float64x2_t vx = vld1q_f64(x + i);
                float64x2_t vy;
                if (hdr.flags == 0u) vy = hw_ln_2d(vx);
                else if (hdr.flags == 1u) vy = hw_exp_2d(vx);
                else if (hdr.flags == 2u) vy = hw_erfc_2d(vx);
                else vy = hw_phi_2d(vx);
                vst1q_f64(y + i, vy);
            }
            if (i < hdr.n_analytic) {
                float64x2_t vx = vdupq_n_f64(x[i]);
                float64x2_t vy;
                if (hdr.flags == 0u) vy = hw_ln_2d(vx);
                else if (hdr.flags == 1u) vy = hw_exp_2d(vx);
                else if (hdr.flags == 2u) vy = hw_erfc_2d(vx);
                else vy = hw_phi_2d(vx);
                y[i] = vgetq_lane_f64(vy, 0);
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
