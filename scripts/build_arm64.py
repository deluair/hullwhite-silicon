#!/usr/bin/env python3
"""Emit standalone Apple Silicon ARM64+NEON Mach-O kernel dist/hullwhite_arm64.

Zero libc/libm imports (empty nm -u, empty otool -L), <= 65,536 B, ad-hoc codesigned.
Implements:
  1. Subnormal-safe 2-wide NEON transcendentals (_ln_2d, _exp_2d, _erfc_2d, _phi_2d)
     plus direct Math Probe (mode=99) for ULP verification against mpmath.
  2. Exact Hull-White (1990) Analytic ZCB, ZBC/ZBP, Jamshidian (1989) European
     Swaptions, and Caps/Floors (2-wide NEON across legs & Phi pairs).
  3. Exact Hull-White (1994) Trinomial Tree Stage-1/Stage-2 Arrow-Debreu calibration
     (flipped to zero-conflict NEON sliding-window gather + fused S_m/zsum) and
     Stage-3 4-way (8-node) LDP + EXT.16B Bermudan/European backward induction.
  4. All 8 zero-rework hardening rules (private MAP_ANON input copy, TOCTOU-free
     aliasing guard via open(NO O_TRUNC) + fstat64 + (st_dev, st_ino) + ftruncate +
     SYS_CLOSE rc check, IEEE-754 0x7FF input & output finiteness guards).
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from arm64_asm import FP, LR, SP, XZR, Asm

# macOS ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0
O_WRONLY_CREAT = 0x201  # O_WRONLY | O_CREAT (NO O_TRUNC!)
PROT_RW = 0x3
MAP_PRIV_ANON = 0x1002

# struct stat64 offsets on macOS ARM64 (verified against SDK)
STAT_OFF_DEV = 0
STAT_OFF_INO = 8
STAT_OFF_SIZE = 96

# Protocol constants (matched identically to src/hw_common.h)
HW_MAGIC_IN = 0x46315748
HW_MAGIC_OUT = 0x4F315748
HW_VERSION = 1
HW_MODE_ANALYTIC = 1
HW_MODE_TREE = 2
HW_MODE_COMBINED = 3
HW_MODE_PROBE = 99
HW_MAX_FILE_BYTES = 64 * 1024 * 1024
HW_MAX_COUPONS = 64
HW_MAX_STEPS = 1024
HW_MAX_JMAX = 2048
HW_MAX_REPS = 10000

# Exit codes
HW_OK = 0
HW_ERR_ARGC = 2
HW_ERR_OPEN_IN = 3
HW_ERR_READ_IN = 4
HW_ERR_HEADER = 5
HW_ERR_DOMAIN_A = 6
HW_ERR_DOMAIN_SIG = 7
HW_ERR_DOMAIN_DF = 8
HW_ERR_TREE_DOM = 9
HW_ERR_NONFIN_IN = 10
HW_ERR_MMAP = 11
HW_ERR_ALIAS = 12
HW_ERR_OUTPUT_IO = 13
HW_ERR_NONFIN_OUT = 14
HW_ERR_CONVERGENCE = 15

# Workspace layout for HWTreeWork (mmap'd MAP_PRIVATE | MAP_ANON, 512 KiB)
# Each array has 4112 doubles = 32896 bytes (aligned to 64B, with 4-double pad before & after!)
# Base index 0 is at +32 bytes from array start so idx = -1, -2 and idx = W, W+1 are safely zero-padded!
WK_STRIDE_BYTES = 32896  # 4112 * 8
WK_PAD_OFFSET = 32       # 4 doubles of left padding
WK_OFF_DPU = 0 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_DPM = 1 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_DPD = 2 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_DFJ = 3 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_Q0 = 4 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_Q1 = 5 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_V0 = 6 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_V1 = 7 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_B0 = 8 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_B1 = 9 * WK_STRIDE_BYTES + WK_PAD_OFFSET
WK_OFF_DFALPHA = 10 * WK_STRIDE_BYTES  # 1026 * 8 = 8208 bytes
WK_OFF_ANALYTIC_SCRATCH = 10 * WK_STRIDE_BYTES + 16384  # 4 arrays * 64 * 8 = 2048 B
WK_TOTAL_BYTES = 512 * 1024

C_BASE = 28  # x28 always holds __const base pointer


class Consts:
    """Register all 16-byte duplicated constants into __const."""

    def __init__(self, a: Asm) -> None:
        self.a = a
        # Contiguous ldp_q pairs MUST stay at the top of __const (off <= 1008 B)!
        self.p_exp_lo_hi = a.const_f64x2_pair(-745.1332191019412, 709.782712893384)
        self.p_ln2_hi_lo = a.const_u64x2_pair(0x3FE62E42FEE00000, 0x3DEA39EF35793C76)
        self.p_inv_fact = [
            a.const_f64x2_pair(1.0 / math.factorial(k), 1.0 / math.factorial(k + 1))
            for k in range(2, 14, 2)
        ]
        self.p_ln_odd = [
            a.const_f64x2_pair(1.0 / d, 1.0 / (d + 2))
            for d in (3, 7, 11, 15, 19)
        ]
        self.p_2p54_one = a.const_f64x2_pair(2.0**54, 1.0)
        self.p_mant_exp1 = a.const_u64x2_pair(0x000FFFFFFFFFFFFF, 0x3FF0000000000000)
        self.p_sqrt2_half = a.const_f64x2_pair(math.sqrt(2.0), 0.5)
        self.p_neginf_qnan = a.const_u64x2_pair(0xFFF0000000000000, 0x7FF8000000000000)

        c_vals = [
            5.64188496988670089e-1,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-8,
        ]
        d_vals = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ]
        self.p_cody_c = [
            a.const_f64x2_pair(c_vals[7], c_vals[6]),
            a.const_f64x2_pair(c_vals[5], c_vals[4]),
            a.const_f64x2_pair(c_vals[3], c_vals[2]),
            a.const_f64x2_pair(c_vals[1], c_vals[0]),
        ]
        self.p_cody_d = [
            a.const_f64x2_pair(d_vals[7], d_vals[6]),
            a.const_f64x2_pair(d_vals[5], d_vals[4]),
            a.const_f64x2_pair(d_vals[3], d_vals[2]),
            a.const_f64x2_pair(d_vals[1], d_vals[0]),
        ]

        self.zero = a.const_f64x2(0.0)
        self.one = a.const_f64x2(1.0)
        self.two = a.const_f64x2(2.0)
        self.three = a.const_f64x2(3.0)
        self.half = a.const_f64x2(0.5)
        self.quarter = a.const_f64x2(0.25)
        self.neg_one = a.const_f64x2(-1.0)
        self.neg_two = a.const_f64x2(-2.0)
        self.inf = a.const_u64x2(0x7FF0000000000000)
        self.neg_inf = a.const_u64x2(0xFFF0000000000000)
        self.qnan = a.const_u64x2(0x7FF8000000000000)
        self.u64_zero = a.const_u64x2(0)
        self.u64_one = a.const_u64x2(1)
        self.u64_1023 = a.const_u64x2(1023)
        self.i64_neg54 = a.const_u64x2((-54) & 0xFFFFFFFFFFFFFFFF)
        self.mant_mask = a.const_u64x2(0x000FFFFFFFFFFFFF)
        self.exp_one_bits = a.const_u64x2(0x3FF0000000000000)

        # _ln_2d
        self.c_2m500 = a.const_f64x2(2.0**-500)
        self.c_2p54 = a.const_f64x2(2.0**54)
        self.sqrt2 = a.const_f64x2(math.sqrt(2.0))
        self.ln2_hi = a.const_u64x2(0x3FE62E42FEE00000)
        self.ln2_lo = a.const_u64x2(0x3DEA39EF35793C76)

        # _exp_2d
        self.exp_lo = a.const_f64x2(-745.1332191019412)
        self.exp_hi = a.const_f64x2(709.782712893384)
        self.inv_ln2 = a.const_f64x2(1.44269504088896340736)

        # _erfc_2d & _phi_2d (Cody 1969 exact double coefficients)
        self.c_046875 = a.const_f64x2(0.46875)
        self.c_4_0 = a.const_f64x2(4.0)
        self.c_1_5 = a.const_f64x2(1.5)
        self.c_27_3 = a.const_f64x2(27.3)
        self.c_phi_tail = a.const_f64x2(4.0 * math.sqrt(2.0))
        self.c_38_6 = a.const_f64x2(38.6)
        self.c_16_0 = a.const_f64x2(16.0)
        self.c_inv16 = a.const_f64x2(1.0 / 16.0)
        self.sqrpi = a.const_f64x2(0.56418958354775628695)
        self.inv_sqrt2 = a.const_f64x2(0.70710678118654752440084436210485)

        a_vals = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-1,
        ]
        b_vals = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ]
        p_vals = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ]
        q_vals = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ]
        self.cody_a = [a.const_f64x2(v) for v in a_vals]
        self.cody_b = [a.const_f64x2(v) for v in b_vals]
        self.cody_c8 = a.const_f64x2(c_vals[8])
        self.cody_p = [a.const_f64x2(v) for v in p_vals]
        self.cody_q = [a.const_f64x2(v) for v in q_vals]

        # Hull-White tree & Newton constants
        self.c_0184 = a.const_f64x2(0.184)
        self.c_1_6 = a.const_f64x2(1.0 / 6.0)
        self.c_2_3 = a.const_f64x2(2.0 / 3.0)
        self.c_neg1_3 = a.const_f64x2(-1.0 / 3.0)
        self.c_7_6 = a.const_f64x2(7.0 / 6.0)
        self.c_1e_14 = a.const_f64x2(1e-14)
        self.c_1e_15 = a.const_f64x2(1e-15)
        self.c_1e_11 = a.const_f64x2(1e-11)
        self.c_neg_half = a.const_f64x2(-0.5)
        self.c_2048 = a.const_f64x2(2048.0)

        # 20-point Gauss-Hermite positive nodes & normalized N(0, 1) weights (5 .2d pairs)
        gh_z_vals = [
            0.34696415708135597,
            1.0429453488027509,
            1.7452473208141268,
            2.4586636111723679,
            3.1890148165533896,
            3.9439673506573163,
            4.7345813340460552,
            5.5787388058932015,
            6.5105901570136542,
            7.6190485416797582,
        ]
        gh_w_vals = [
            0.26079306344955477,
            0.16173933398400003,
            0.061506372063976959,
            0.013997837447100996,
            0.0018301031310804924,
            0.00012882627996192942,
            4.4021210902308646e-06,
            6.127490259982928e-08,
            2.4820623623151797e-10,
            1.2578006724379264e-13,
        ]
        self.gh_z = [a.const_f64x2(gh_z_vals[2 * i], gh_z_vals[2 * i + 1]) for i in range(5)]
        self.gh_w = [a.const_f64x2(gh_w_vals[2 * i], gh_w_vals[2 * i + 1]) for i in range(5)]


def emit_add_large(a: Asm, rd: int, rn: int, val: int, tmp: int = 15) -> None:
    if val == 0:
        if rd != rn:
            a.mov_reg(rd, rn)
        return
    if 0 < val < 4096:
        a.add_imm(rd, rn, val)
    elif (val & 0xFFF) == 0 and (val >> 12) < 4096:
        a.add_imm(rd, rn, val >> 12, shift12=True)
    else:
        a.mov_imm64(tmp, val)
        a.add_reg(rd, rn, tmp)


def emit_ld_const(a: Asm, vt: int, off: int) -> None:
    a.ldr_q(vt, C_BASE, off)


def emit_ldp_const(a: Asm, vt1: int, vt2: int, off: int) -> None:
    assert 0 <= off <= 1008 and off % 16 == 0, f"ldp_q const offset out of range: {off}"
    a.ldp_q(vt1, vt2, C_BASE, off)


def emit_ld_const_d(a: Asm, vt: int, off: int) -> None:
    a.ldr_d(vt, C_BASE, off)


# ---------------------------------------------------------------------------
# 1. Subnormal-Safe 2-Wide NEON Transcendentals: _ln_2d, _exp_2d, _erfc_2d, _phi_2d
# ---------------------------------------------------------------------------


def emit_exp_2d(a: Asm, c: Consts) -> None:
    """v0.2d = exp(v0.2d). Estrin-parallel degree-13 + split-k. Pure NEON, preserves GPRs, v8..v15, v21..v31."""
    a.label("_exp_2d")
    emit_ldp_const(a, 1, 2, c.p_exp_lo_hi)
    a.fcmgt_2d(16, 1, 0)  # v16 = (x < -745.1332)
    a.fcmgt_2d(17, 0, 2)  # v17 = (x > 709.7827)
    a.fmax_2d(0, 0, 1)
    a.fmin_2d(0, 0, 2)

    emit_ld_const(a, 3, c.inv_ln2)
    a.fmul_2d(4, 0, 3)
    a.frintn_2d(4, 4)     # v4 = n (f64x2)

    emit_ldp_const(a, 5, 6, c.p_ln2_hi_lo)
    a.mov_16b(18, 0)
    a.fmls_2d(18, 4, 5)
    a.fmls_2d(18, 4, 6)   # v18 = r

    # 4-level Estrin parallel polynomial (r2=v19, r4=v20, r8=v3) using ldp_q pairs
    a.fmul_2d(19, 18, 18)  # r2
    a.fmul_2d(20, 19, 19)  # r4

    emit_ld_const(a, 0, c.one)
    a.fadd_2d(0, 0, 18)                 # p01 = 1 + r
    emit_ldp_const(a, 1, 7, c.p_inv_fact[0])
    a.fmla_2d(1, 7, 18)                 # p23
    emit_ldp_const(a, 2, 7, c.p_inv_fact[1])
    a.fmla_2d(2, 7, 18)                 # p45
    emit_ldp_const(a, 3, 7, c.p_inv_fact[2])
    a.fmla_2d(3, 7, 18)                 # p67
    emit_ldp_const(a, 5, 7, c.p_inv_fact[3])
    a.fmla_2d(5, 7, 18)                 # p89
    emit_ldp_const(a, 6, 7, c.p_inv_fact[4])
    a.fmla_2d(6, 7, 18)                 # p1011
    a.fmla_2d(0, 1, 19)                 # q0 = p01 + r2*p23
    a.fmla_2d(2, 3, 19)                 # q1 = p45 + r2*p67
    a.fmla_2d(5, 6, 19)                 # q2 = p89 + r2*p1011
    emit_ldp_const(a, 7, 1, c.p_inv_fact[5])
    a.fmla_2d(7, 1, 18)                 # p1213 = c12 + r*c13
    a.fmul_2d(3, 20, 20)                # r8 = r4 * r4
    a.fmla_2d(0, 2, 20)                 # t0 = q0 + r4*q1
    a.fmla_2d(5, 7, 20)                 # t1 = q2 + r4*p1213
    a.fmla_2d(0, 5, 3)                  # y = t0 + r8*t1 (in v0!)

    # Split-k scaling: k1 = n >> 1, k2 = n - k1
    a.fcvtzs_2d(4, 4)
    a.sshr_2d_imm(5, 4, 1)
    a.sub_2d(6, 4, 5)
    emit_ld_const(a, 20, c.u64_1023)
    a.add_2d(5, 5, 20)
    a.shl_2d_imm(5, 5, 52)
    a.add_2d(6, 6, 20)
    a.shl_2d_imm(6, 6, 52)

    a.fmul_2d(0, 0, 5)
    a.fmul_2d(0, 0, 6)

    # Apply underflow / overflow masks (zero-latency movi.2d #0)
    a.movi_2d_zero(1)
    a.bsl_16b(16, 1, 0)
    a.mov_16b(0, 16)
    emit_ld_const(a, 2, c.inf)
    a.bsl_16b(17, 2, 0)
    a.mov_16b(0, 17)
    a.ret()


def emit_ln_2d(a: Asm, c: Consts) -> None:
    """v0.2d = ln(v0.2d). Branchless 2^54 subnormal-safe + IEEE-754 x<=0 guard (-Inf/NaN).
    Schedules fdiv_2d ahead of k extraction to hide divide latency; uses ldp_q & movi.2d #0.
    Pure NEON, preserves GPRs & v8..v15, v21..v31.
    """
    a.label("_ln_2d")
    a.mov_16b(20, 0)       # save original x for x <= 0 domain guard
    emit_ld_const(a, 1, c.c_2m500)
    a.fcmgt_2d(16, 1, 0)   # mask_sub = (x < 2^-500)
    emit_ldp_const(a, 2, 3, c.p_2p54_one)
    a.mov_16b(17, 16)
    a.bsl_16b(17, 2, 3)    # scale = mask_sub ? 2^54 : 1.0
    a.fmul_2d(0, 0, 17)    # v0 = x_scaled

    # Extract mantissa m in [sqrt(0.5), sqrt(2)] and launch fdiv_2d EARLY
    emit_ldp_const(a, 5, 6, c.p_mant_exp1)
    a.and_16b(1, 0, 5)
    a.orr_16b(1, 1, 6)     # m in [1, 2)

    emit_ldp_const(a, 2, 6, c.p_sqrt2_half)
    a.fcmgt_2d(18, 1, 2)   # v18 = mask_hi = (m > sqrt(2))
    a.fmul_2d(5, 1, 6)
    a.mov_16b(17, 18)
    a.bsl_16b(17, 5, 1)
    a.mov_16b(1, 17)

    # z = (m - 1) / (m + 1) — v3 still holds 1.0!
    a.fsub_2d(5, 1, 3)
    a.fadd_2d(6, 1, 3)
    a.fdiv_2d(5, 5, 6)     # v5 = z (runs in parallel with exponent k extraction below!)

    # Compute k = exp_raw - 1023 + k_adj + (m > sqrt(2) ? 1 : 0) in shadow of fdiv_2d
    emit_ld_const(a, 2, c.i64_neg54)
    a.movi_2d_zero(3)
    a.bsl_16b(16, 2, 3)    # k_adj = mask_sub ? -54 : 0
    a.ushr_2d_imm(4, 0, 52)
    emit_ld_const(a, 6, c.u64_1023)
    a.sub_2d(4, 4, 6)
    a.add_2d(4, 4, 16)     # exp_raw - 1023 + k_adj
    emit_ld_const(a, 3, c.u64_one)
    a.movi_2d_zero(6)
    a.bsl_16b(18, 3, 6)
    a.add_2d(4, 4, 18)
    a.scvtf_2d(4, 4)       # v4 = k as f64x2

    a.fmul_2d(6, 5, 5)     # v6 = s = z^2
    a.fmul_2d(16, 6, 6)    # s2
    a.fmul_2d(17, 16, 16)  # s4

    # Estrin parallel evaluation of odd Taylor series in s (v6) via 5 ldp_q loads
    emit_ldp_const(a, 0, 7, c.p_ln_odd[0])
    a.fmla_2d(0, 7, 6)      # p01
    emit_ldp_const(a, 1, 7, c.p_ln_odd[1])
    a.fmla_2d(1, 7, 6)      # p23
    emit_ldp_const(a, 2, 7, c.p_ln_odd[2])
    a.fmla_2d(2, 7, 6)      # p45
    emit_ldp_const(a, 3, 7, c.p_ln_odd[3])
    a.fmla_2d(3, 7, 6)      # p67
    emit_ldp_const(a, 19, 7, c.p_ln_odd[4])
    a.fmla_2d(19, 7, 6)     # p89
    a.fmla_2d(0, 1, 16)     # q0 = p01 + s2*p23
    a.fmla_2d(2, 3, 16)     # q1 = p45 + s2*p67
    a.fmul_2d(1, 17, 17)    # s8
    a.fmla_2d(0, 2, 17)     # t0 = q0 + s4*q1
    a.fmla_2d(0, 19, 1)     # p = t0 + s8*p89

    a.fadd_2d(18, 5, 5)       # 2*z
    a.fmul_2d(19, 18, 6)      # 2*z*s
    a.fmla_2d(18, 19, 0)      # poly = 2*z + (2*z*s)*p

    emit_ldp_const(a, 2, 1, c.p_ln2_hi_lo)
    a.fmla_2d(18, 4, 1)
    a.fmla_2d(18, 4, 2)

    # IEEE-754 domain guard: x > 0 -> ln(x); x == 0 -> -Inf; x < 0 or NaN -> qNaN
    a.movi_2d_zero(1)
    a.fcmge_2d(2, 20, 1)   # v2 = (x >= 0.0)
    a.fcmgt_2d(3, 20, 1)   # v3 = (x > 0.0)
    emit_ldp_const(a, 4, 5, c.p_neginf_qnan)
    a.bsl_16b(2, 4, 5)     # (x >= 0) ? -Inf : qNaN
    a.bsl_16b(3, 18, 2)    # (x > 0) ? ln(x) : ((x == 0) ? -Inf : qNaN)
    a.mov_16b(0, 3)
    a.ret()


def _emit_erfc_r1_eval(a: Asm, c: Consts, x_reg: int, y_reg: int, dst: int) -> None:
    """Compute erfc(x) in Region 1 (|x| <= 0.46875): 1 - x * P1(y^2) / Q1(y^2)."""
    a.fmul_2d(1, y_reg, y_reg)  # v1 = ysq
    emit_ld_const(a, 2, c.cody_a[4])
    a.fmul_2d(2, 2, 1)  # xnum = A[4] * ysq
    a.mov_16b(3, 1)     # xden = ysq
    for i in range(3):
        emit_ld_const(a, 4, c.cody_a[i])
        emit_ld_const(a, 5, c.cody_b[i])
        a.fadd_2d(2, 2, 4)
        a.fmul_2d(2, 2, 1)
        a.fadd_2d(3, 3, 5)
        a.fmul_2d(3, 3, 1)
    emit_ld_const(a, 4, c.cody_a[3])
    emit_ld_const(a, 5, c.cody_b[3])
    a.fadd_2d(2, 2, 4)
    a.fadd_2d(3, 3, 5)
    a.fdiv_2d(2, 2, 3)
    emit_ld_const(a, dst, c.one)
    a.fmls_2d(dst, x_reg, 2)


def _emit_erfc_r2_rational(a: Asm, c: Consts, y_reg: int, dst: int) -> None:
    """Compute Cody R2 rational num(y)/den(y) into dst via Estrin + ldp_q. Clobbers v0..v7, v21..v23."""
    a.fmul_2d(21, y_reg, y_reg)  # v21 = y2
    a.fmul_2d(22, 21, 21)        # v22 = y4
    a.fmul_2d(23, 22, 22)        # v23 = y8

    emit_ldp_const(a, 0, 7, c.p_cody_c[0])
    a.fmla_2d(0, 7, y_reg)       # n01
    emit_ldp_const(a, 1, 7, c.p_cody_c[1])
    a.fmla_2d(1, 7, y_reg)       # n23
    emit_ldp_const(a, 2, 7, c.p_cody_c[2])
    a.fmla_2d(2, 7, y_reg)       # n45
    emit_ldp_const(a, 3, 7, c.p_cody_c[3])
    a.fmla_2d(3, 7, y_reg)       # n67
    a.fmla_2d(0, 1, 21)          # n03
    a.fmla_2d(2, 3, 21)          # n47
    emit_ld_const(a, 7, c.cody_c8)
    a.fmla_2d(0, 2, 22)          # n07
    a.fmla_2d(0, 7, 23)          # num in v0

    emit_ldp_const(a, 4, 7, c.p_cody_d[0])
    a.fmla_2d(4, 7, y_reg)       # d01
    emit_ldp_const(a, 1, 7, c.p_cody_d[1])
    a.fmla_2d(1, 7, y_reg)       # d23
    emit_ldp_const(a, 2, 7, c.p_cody_d[2])
    a.fmla_2d(2, 7, y_reg)       # d45
    emit_ldp_const(a, 3, 7, c.p_cody_d[3])
    a.fmla_2d(3, 7, y_reg)       # d67
    a.fmla_2d(4, 1, 21)          # d03
    a.fmla_2d(2, 3, 21)          # d47
    a.fmla_2d(4, 2, 22)          # d07
    a.fadd_2d(4, 4, 23)          # den in v4

    a.fdiv_2d(dst, 0, 4)         # num / den


def _emit_erfc_r2_eval(a: Asm, c: Consts, y_reg: int, dst: int) -> None:
    """Compute unsigned erfc(y) in Region 2 (0.46875 < y <= 4.0) via Estrin + Cody split-y^2."""
    _emit_erfc_r2_rational(a, c, y_reg, 22)  # v22 = num/den (preserved across _exp_2d)

    # Cody (1969) exact split y_hi = floor(y*16)/16 to eliminate y^2 rounding amplification
    emit_ld_const(a, 4, c.c_16_0)
    emit_ld_const(a, 5, c.c_inv16)
    a.fmul_2d(6, y_reg, 4)
    a.frintm_2d(6, 6)
    a.fmul_2d(6, 6, 5)           # y_hi
    a.fsub_2d(7, y_reg, 6)       # y - y_hi
    a.fadd_2d(1, y_reg, 6)       # y + y_hi
    a.fmul_2d(23, 7, 1)          # v23 = (y - y_hi)*(y + y_hi)

    a.fmul_2d(0, 6, 6)
    a.fneg_2d(0, 0)
    a.bl("_exp_2d")
    a.fmul_2d(22, 22, 0)

    a.fneg_2d(0, 23)
    a.bl("_exp_2d")
    a.fmul_2d(dst, 22, 0)


def _emit_erfc_r3_rational(a: Asm, c: Consts, y_safe: int, dst: int) -> None:
    """Compute (SQRPI - (1/y^2) * P3(1/y^2) / Q3(1/y^2)) / y_safe into dst."""
    emit_ld_const(a, 1, c.one)
    a.fmul_2d(2, y_safe, y_safe)
    a.fdiv_2d(1, 1, 2)  # v1 = ysq = 1 / y^2
    emit_ld_const(a, 2, c.cody_p[5])
    a.fmul_2d(2, 2, 1)
    a.mov_16b(3, 1)
    for i in range(4):
        emit_ld_const(a, 4, c.cody_p[i])
        emit_ld_const(a, 5, c.cody_q[i])
        a.fadd_2d(2, 2, 4)
        a.fmul_2d(2, 2, 1)
        a.fadd_2d(3, 3, 5)
        a.fmul_2d(3, 3, 1)
    emit_ld_const(a, 4, c.cody_p[4])
    emit_ld_const(a, 5, c.cody_q[4])
    a.fadd_2d(2, 2, 4)
    a.fadd_2d(3, 3, 5)
    a.fdiv_2d(2, 2, 3)
    a.fmul_2d(2, 2, 1)
    emit_ld_const(a, 4, c.sqrpi)
    a.fsub_2d(2, 4, 2)
    a.fdiv_2d(dst, 2, y_safe)


def _emit_erfc_r3_eval(a: Asm, c: Consts, y_reg: int, dst: int) -> None:
    """Compute unsigned erfc(y) in Region 3 (y > 4.0). Uses v0..v7, v21..v23."""
    emit_ld_const(a, 6, c.c_4_0)
    a.fmax_2d(21, y_reg, 6)  # y_safe >= 4.0 (prevents div-by-0 on mixed lanes)
    _emit_erfc_r3_rational(a, c, 21, 22)

    emit_ld_const(a, 4, c.c_16_0)
    emit_ld_const(a, 5, c.c_inv16)
    a.fmul_2d(6, 21, 4)
    a.frintm_2d(6, 6)
    a.fmul_2d(6, 6, 5)
    a.fsub_2d(7, 21, 6)
    a.fadd_2d(1, 21, 6)
    a.fmul_2d(23, 7, 1)

    a.fmul_2d(0, 6, 6)
    a.fneg_2d(0, 0)
    a.bl("_exp_2d")
    a.fmul_2d(22, 22, 0)

    a.fneg_2d(0, 23)
    a.bl("_exp_2d")
    a.fmul_2d(22, 22, 0)

    # Zero out y >= 27.3
    emit_ld_const(a, 1, c.c_27_3)
    a.fcmge_2d(2, y_reg, 1)
    a.movi_2d_zero(3)
    a.bsl_16b(2, 3, 22)
    a.mov_16b(dst, 2)


def emit_erfc_2d(a: Asm, c: Consts) -> None:
    """v0.2d = erfc(v0.2d). Preserves v8..v15 and callee-saved GPRs."""
    a.label("_erfc_2d")
    a.stp_x(FP, LR, SP, -16, "pre")
    a.mov_16b(24, 0)           # v24 = x
    a.fabs_2d(25, 0)           # v25 = y = |x|

    emit_ld_const(a, 1, c.c_046875)
    a.fcmge_2d(26, 1, 25)      # v26 = mask_r1 (y <= 0.46875)
    a.umov_x_d(0, 26, 0)
    a.umov_x_d(1, 26, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "_erfc_r1_only")

    emit_ld_const(a, 2, c.c_4_0)
    a.fcmge_2d(27, 2, 25)      # v27 = mask_r12 (y <= 4.0)
    a.orr_reg(3, 0, 1)         # x3 != 0 iff at least one lane in R1
    a.umov_x_d(0, 27, 0)
    a.umov_x_d(1, 27, 1)
    a.and_reg(2, 0, 1)
    a.cbz(2, "_erfc_has_r3")   # at least one lane > 4.0

    # Both lanes <= 4.0! If x3 == 0 -> pure R2; else fast R1+R2 mixed (NO R3!)
    a.cbz(3, "_erfc_r2_only")
    _emit_erfc_r1_eval(a, c, 24, 25, 29)
    _emit_erfc_r2_eval(a, c, 25, 30)
    a.fcmlt_zero_2d(1, 24)
    emit_ld_const(a, 2, c.two)
    a.fsub_2d(3, 2, 30)
    a.bsl_16b(1, 3, 30)
    a.bsl_16b(26, 29, 1)
    a.mov_16b(0, 26)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()

    a.label("_erfc_has_r3")
    a.orr_reg(2, 0, 1)
    a.cbz(2, "_erfc_r3_only")

    # Full 3-region mixed fallback (rare: one lane <= 4.0 and one lane > 4.0)
    a.label("_erfc_mixed")
    _emit_erfc_r1_eval(a, c, 24, 25, 29)
    _emit_erfc_r2_eval(a, c, 25, 30)
    _emit_erfc_r3_eval(a, c, 25, 31)
    # Apply x < 0 -> 2 - res to R2 and R3 before blending with R1
    a.fcmlt_zero_2d(1, 24)
    emit_ld_const(a, 2, c.two)
    a.fsub_2d(3, 2, 30)
    a.mov_16b(4, 1)
    a.bsl_16b(4, 3, 30)
    a.mov_16b(30, 4)

    a.fsub_2d(3, 2, 31)
    a.mov_16b(4, 1)
    a.bsl_16b(4, 3, 31)
    a.mov_16b(31, 4)

    # Select R2 if y <= 4.0 else R3
    a.bsl_16b(27, 30, 31)
    # Select R1 if y <= 0.46875 else (R2/R3)
    a.bsl_16b(26, 29, 27)
    a.mov_16b(0, 26)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()

    a.label("_erfc_r1_only")
    _emit_erfc_r1_eval(a, c, 24, 25, 0)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()

    a.label("_erfc_r2_only")
    _emit_erfc_r2_eval(a, c, 25, 0)
    a.fcmlt_zero_2d(1, 24)
    emit_ld_const(a, 2, c.two)
    a.fsub_2d(3, 2, 0)
    a.bsl_16b(1, 3, 0)
    a.mov_16b(0, 1)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()

    a.label("_erfc_r3_only")
    _emit_erfc_r3_eval(a, c, 25, 0)
    a.fcmlt_zero_2d(1, 24)
    emit_ld_const(a, 2, c.two)
    a.fsub_2d(3, 2, 0)
    a.bsl_16b(1, 3, 0)
    a.mov_16b(0, 1)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()


def emit_phi_2d(a: Asm, c: Consts) -> None:
    """v0.2d = Phi(v0.2d) = 0.5 * erfc(-x / sqrt(2)) with seamless exact -0.5*x^2 split.
    - |x| < 1.5: direct 0.5 * erfc(-x / sqrt(2)) (< 2 ULP, 0/1 exp calls)
    - 1.5 <= |x| < 4*sqrt(2): Cody R2 rational + exact -0.5*x_hi^2 split (zero INV_SQRT2 amplification)
    - |x| >= 4*sqrt(2): Cody R3 rational + exact -0.5*x_hi^2 split (exact alignment at 4*sqrt(2))
    """
    a.label("_phi_2d")
    a.stp_x(FP, LR, SP, -16, "pre")
    a.fabs_2d(1, 0)
    emit_ld_const(a, 2, c.c_1_5)
    a.fcmge_2d(3, 1, 2)  # any lane |x| >= 1.5?
    a.umov_x_d(0, 3, 0)
    a.umov_x_d(1, 3, 1)
    a.orr_reg(2, 0, 1)
    a.cbnz(2, "_phi_split_exp")

    # Fast path (central region |x| < 1.5): zero INV_SQRT2 amplification
    emit_ld_const(a, 1, c.inv_sqrt2)
    a.fneg_2d(0, 0)
    a.fmul_2d(0, 0, 1)
    a.bl("_erfc_2d")
    emit_ld_const(a, 1, c.half)
    a.fmul_2d(0, 0, 1)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()

    # Exact -0.5 * x^2 split path for |x| >= 1.5 (seamless across R2/R3 boundary 4*sqrt(2)!)
    a.label("_phi_split_exp")
    # Stack frame (48 B): [0]=x, [16]=|x|, [32]=mask_ge15
    a.stp_q(0, 1, SP, -48, "pre")
    a.str_q(3, SP, 32)
    a.and_reg(4, 0, 1)   # x4 != 0 iff BOTH lanes >= 1.5
    a.cbnz(4, "_phi_no_central")

    # Mixed vector with one lane < 1.5: evaluate standard 0.5*erfc(-x/sqrt(2)) into v29
    emit_ld_const(a, 2, c.inv_sqrt2)
    a.fneg_2d(0, 0)
    a.fmul_2d(0, 0, 2)
    a.bl("_erfc_2d")
    emit_ld_const(a, 2, c.half)
    a.fmul_2d(29, 0, 2)

    a.label("_phi_no_central")
    a.ldp_q(24, 25, SP, 0)       # v24 = x, v25 = |x|
    emit_ld_const(a, 2, c.inv_sqrt2)
    a.fmul_2d(26, 25, 2)         # v26 = y = |x| / sqrt(2)

    # Test which lanes are in R3 (|x| >= 4*sqrt(2), guaranteeing y >= 4.0!)
    emit_ld_const(a, 3, c.c_phi_tail)
    a.fcmge_2d(27, 25, 3)        # v27 = mask_r3 (|x| >= 4*sqrt(2))
    a.umov_x_d(0, 27, 0)
    a.umov_x_d(1, 27, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "_phi_r2_rat_only")
    a.and_reg(3, 0, 1)
    a.cbnz(3, "_phi_r3_rat_only")

    # Mixed R2 + R3: compute both rationals and blend via mask_r3 (v27)
    _emit_erfc_r2_rational(a, c, 26, 28)   # v28 = R2(y)
    emit_ld_const(a, 3, c.c_4_0)
    a.fmax_2d(21, 26, 3)                   # y_safe >= 4.0 (clamps ONLY the inactive R2 lane!)
    _emit_erfc_r3_rational(a, c, 21, 22)   # v22 = R3(y_safe)
    a.mov_16b(3, 27)
    a.bsl_16b(3, 22, 28)
    a.mov_16b(22, 3)                       # v22 = blended rational
    a.b("_phi_apply_exp")

    a.label("_phi_r2_rat_only")
    _emit_erfc_r2_rational(a, c, 26, 22)
    a.b("_phi_apply_exp")

    a.label("_phi_r3_rat_only")
    emit_ld_const(a, 3, c.c_4_0)
    a.fmax_2d(21, 26, 3)
    _emit_erfc_r3_rational(a, c, 21, 22)

    a.label("_phi_apply_exp")
    emit_ld_const(a, 2, c.half)
    a.fmul_2d(22, 22, 2)                   # 0.5 * rat

    # Exact split of -0.5 * |x|^2 using x_hi = floor(|x|*16)/16
    emit_ld_const(a, 4, c.c_16_0)
    emit_ld_const(a, 5, c.c_inv16)
    a.fmul_2d(6, 25, 4)
    a.frintm_2d(6, 6)
    a.fmul_2d(6, 6, 5)                     # x_hi
    a.fsub_2d(7, 25, 6)
    a.fadd_2d(1, 25, 6)
    a.fmul_2d(23, 7, 1)
    emit_ld_const(a, 2, c.half)
    a.fmul_2d(23, 23, 2)                   # 0.5*(|x|-x_hi)*(|x|+x_hi)

    a.fmul_2d(0, 6, 6)
    a.fmul_2d(0, 0, 2)
    a.fneg_2d(0, 0)
    a.bl("_exp_2d")
    a.fmul_2d(22, 22, 0)

    a.fneg_2d(0, 23)
    a.bl("_exp_2d")
    a.fmul_2d(22, 22, 0)

    # Clamp |x| >= 38.6 to 0.0
    emit_ld_const(a, 1, c.c_38_6)
    a.fcmge_2d(2, 25, 1)
    a.movi_2d_zero(3)
    a.bsl_16b(2, 3, 22)
    # If x > 0: 1.0 - res; else res
    a.movi_2d_zero(4)
    a.fcmgt_2d(5, 24, 4)
    emit_ld_const(a, 6, c.one)
    a.fsub_2d(7, 6, 2)
    a.bsl_16b(5, 7, 2)                     # v5 = exact split-exp Phi

    a.ldr_q(3, SP, 32)                     # mask_ge15
    a.bsl_16b(3, 5, 29)
    a.mov_16b(0, 3)
    a.add_imm(SP, SP, 48)
    a.ldp_x(FP, LR, SP, 16, "post")
    a.ret()


# ---------------------------------------------------------------------------
# 2. Validation & Finiteness Helpers
# ---------------------------------------------------------------------------


def emit_check_finite_array(a: Asm) -> None:
    """x0 = const double *arr, x1 = count. Returns x0 = 1 if all finite, 0 if any NaN/Inf."""
    a.label("_check_finite")
    a.movz(2, 0x7FF, 0)
    a.lsl_imm(2, 2, 52)  # x2 = 0x7FF0000000000000
    a.cbz(1, "_cf_ok")
    a.label("_cf_loop")
    a.ldr_x(3, 0, 0)
    a.add_imm(0, 0, 8)
    a.and_reg(3, 3, 2)
    a.cmp_reg(3, 2)
    a.b_cond("eq", "_cf_bad")
    a.subs_imm(1, 1, 1)
    a.b_cond("ne", "_cf_loop")
    a.label("_cf_ok")
    a.movz(0, 1, 0)
    a.ret()
    a.label("_cf_bad")
    a.movz(0, 0, 0)
    a.ret()


def emit_validate_analytic(a: Asm, c: Consts) -> None:
    """Validate analytic tasks. x0=base, x1=n_tasks, x2=k_max -> x0=rc."""
    a.label("_val_analytic")
    a.stp_x(FP, LR, SP, -64, "pre")
    a.stp_x(19, 20, SP, 16)
    a.stp_x(21, 22, SP, 32)
    a.stp_x(23, 24, SP, 48)

    a.mov_reg(19, 0)  # ptr
    a.mov_reg(20, 1)  # n_tasks
    a.mov_reg(21, 2)  # k_max
    # stride = 64 + 24 * k_max
    a.movz(3, 24, 0)
    a.madd(22, 21, 3, XZR)
    a.add_imm(22, 22, 64)

    a.label("_va_loop")
    a.cbz(20, "_va_ok")
    # Check 6 header doubles finite
    a.mov_reg(0, 19)
    a.movz(1, 6, 0)
    a.bl("_check_finite")
    a.cbz(0, "_va_err_nonfin")

    emit_ld_const_d(a, 5, c.zero)
    emit_ld_const_d(a, 6, c.two)
    a.ldr_d(0, 19, 0)   # a
    a.fcmp_d(0, 5)
    a.b_cond("le", "_va_err_a")
    a.ldr_d(1, 19, 8)   # sigma
    a.fcmp_d(1, 5)
    a.b_cond("le", "_va_err_sig")
    a.ldr_d(2, 19, 16)  # T0
    a.fcmp_d(2, 5)
    a.b_cond("le", "_va_err_df")
    a.ldr_d(3, 19, 24)  # P0
    a.fcmp_d(3, 5)
    a.b_cond("le", "_va_err_df")
    a.fcmp_d(3, 6)
    a.b_cond("gt", "_va_err_df")

    a.ldr_w(23, 19, 48)  # kind
    a.ldr_w(24, 19, 52)  # n_legs
    a.cmp_imm(23, 5)
    a.b_cond("hi", "_va_err_df")
    a.cbz(24, "_va_err_df")
    a.cmp_reg(24, 21)
    a.b_cond("hi", "_va_err_df")

    # If kind == 0 or 1, require K_strike > 0
    a.cmp_imm(23, 1)
    a.b_cond("hi", "_va_chk_legs_fin")
    a.ldr_d(4, 19, 32)
    a.fcmp_d(4, 5)
    a.b_cond("le", "_va_err_df")

    a.label("_va_chk_legs_fin")
    # T_pay at ptr+64, P_pay at ptr+64+8*k_max, tau_pay at ptr+64+16*k_max
    a.add_imm(0, 19, 64)
    a.mov_reg(1, 24)
    a.bl("_check_finite")
    a.cbz(0, "_va_err_nonfin")

    a.add_imm(0, 19, 64)
    a.add_reg(0, 0, 21, lsl=3)
    a.mov_reg(1, 24)
    a.bl("_check_finite")
    a.cbz(0, "_va_err_nonfin")

    a.add_imm(0, 19, 64)
    a.add_reg(0, 0, 21, lsl=4)
    a.mov_reg(1, 24)
    a.bl("_check_finite")
    a.cbz(0, "_va_err_nonfin")

    # Domain loop over legs
    emit_ld_const_d(a, 5, c.zero)
    emit_ld_const_d(a, 6, c.two)
    emit_ld_const_d(a, 4, c.one)
    a.ldr_d(3, 19, 32)  # K
    a.ldr_d(7, 19, 16)  # prev_T = T0
    a.add_imm(4, 19, 64)          # T_pay
    a.add_reg(5, 4, 21, lsl=3)    # P_pay
    a.add_reg(6, 5, 21, lsl=3)    # tau_pay
    a.movz(7, 0, 0)
    a.label("_va_leg_loop")
    a.ldr_d_reg(0, 4, 7)
    a.fcmp_d(0, 7)
    a.b_cond("le", "_va_err_df")
    a.fmov_d(7, 0)
    a.ldr_d_reg(1, 5, 7)
    a.fcmp_d(1, 5)
    a.b_cond("le", "_va_err_df")
    a.fcmp_d(1, 6)
    a.b_cond("gt", "_va_err_df")
    a.ldr_d_reg(2, 6, 7)
    a.fcmp_d(2, 5)
    a.b_cond("le", "_va_err_df")
    # For Cap (4) / Floor (5), require 1 + K*tau > 0
    a.cmp_imm(23, 4)
    a.b_cond("lo", "_va_leg_next")
    a.fmadd_d(0, 3, 2, 4)
    a.fcmp_d(0, 5)
    a.b_cond("le", "_va_err_df")
    a.label("_va_leg_next")
    a.add_imm(7, 7, 1)
    a.cmp_reg(7, 24)
    a.b_cond("lo", "_va_leg_loop")

    a.add_reg(19, 19, 22)
    a.subs_imm(20, 20, 1)
    a.b_cond("ne", "_va_loop")

    a.label("_va_ok")
    a.movz(0, HW_OK, 0)
    a.b("_va_exit")
    a.label("_va_err_a")
    a.movz(0, HW_ERR_DOMAIN_A, 0)
    a.b("_va_exit")
    a.label("_va_err_sig")
    a.movz(0, HW_ERR_DOMAIN_SIG, 0)
    a.b("_va_exit")
    a.label("_va_err_df")
    a.movz(0, HW_ERR_DOMAIN_DF, 0)
    a.b("_va_exit")
    a.label("_va_err_nonfin")
    a.movz(0, HW_ERR_NONFIN_IN, 0)
    a.label("_va_exit")
    a.ldp_x(23, 24, SP, 48)
    a.ldp_x(21, 22, SP, 32)
    a.ldp_x(19, 20, SP, 16)
    a.ldp_x(FP, LR, SP, 64, "post")
    a.ret()


def emit_validate_tree(a: Asm, c: Consts) -> None:
    """Validate tree tasks (domain + exact branching probabilities in [0,1]).
    x0=base, x1=n_tasks, x2=max_steps -> x0=rc.
    """
    a.label("_val_tree")
    a.stp_x(FP, LR, SP, -80, "pre")
    a.stp_x(19, 20, SP, 16)
    a.stp_x(21, 22, SP, 32)
    a.stp_x(23, 24, SP, 48)
    a.stp_x(25, 26, SP, 64)

    a.mov_reg(19, 0)  # ptr
    a.mov_reg(20, 1)  # n_tasks
    a.mov_reg(21, 2)  # max_steps
    # d_stride = ((max_steps + 1) + 1) & ~1
    a.add_imm(23, 21, 2)
    a.movz(3, 1, 0)
    a.lsr_imm(23, 23, 1)
    a.lsl_imm(23, 23, 1)  # x23 = d_stride
    # mask_bytes = ((max_steps + 1) + 15) & ~15
    a.add_imm(4, 21, 16)
    a.lsr_imm(4, 4, 4)
    a.lsl_imm(4, 4, 4)
    # stride = 64 + 16 * d_stride + mask_bytes
    a.add_imm(22, 4, 64)
    a.add_reg(22, 22, 23, lsl=4)  # x22 = task_stride

    a.label("_vt_loop")
    a.cbz(20, "_vt_ok")
    a.mov_reg(0, 19)
    a.movz(1, 5, 0)
    a.bl("_check_finite")
    a.cbz(0, "_vt_err_nonfin")

    emit_ld_const_d(a, 5, c.zero)
    emit_ld_const_d(a, 6, c.two)
    a.ldr_d(0, 19, 0)   # a
    a.fcmp_d(0, 5)
    a.b_cond("le", "_vt_err_a")
    a.ldr_d(1, 19, 8)   # sigma
    a.fcmp_d(1, 5)
    a.b_cond("le", "_vt_err_sig")
    a.ldr_d(2, 19, 16)  # dt
    a.fcmp_d(2, 5)
    a.b_cond("le", "_vt_err_df")

    a.ldr_w(24, 19, 40)  # N
    a.ldr_w(25, 19, 44)  # is_receiver
    a.ldr_w(26, 19, 48)  # n_ex
    a.cmp_imm(24, 2)
    a.b_cond("lo", "_vt_err_tree")
    a.cmp_reg(24, 21)
    a.b_cond("hi", "_vt_err_tree")
    a.cmp_imm(25, 1)
    a.b_cond("hi", "_vt_err_tree")
    a.cbz(26, "_vt_err_tree")
    a.cmp_imm(26, 16)
    a.b_cond("hi", "_vt_err_tree")

    # Strict exercise schedule validation:
    # ex_mask[N] must be 0 (no maturity-only exercise), ex_mask[0..N-1] in {0,1}, count == n_ex
    a.add_imm(4, 19, 64)
    a.add_reg(4, 4, 23, lsl=4)  # x4 = ex_mask
    a.ldrb_reg(5, 4, 24)        # ex_mask[N]
    a.cbnz(5, "_vt_err_tree")
    a.movz(5, 0, 0)             # m = 0
    a.movz(7, 0, 0)             # valid_ex = 0
    a.label("_vt_ex_loop")
    a.ldrb_reg(6, 4, 5)
    a.cmp_imm(6, 1)
    a.b_cond("hi", "_vt_err_tree")
    a.add_reg(7, 7, 6)
    a.add_imm(5, 5, 1)
    a.cmp_reg(5, 24)
    a.b_cond("lo", "_vt_ex_loop")
    a.cmp_reg(7, 26)
    a.b_cond("ne", "_vt_err_tree")

    # Check P_M[0..N] and cpn[0..N] finite
    a.add_imm(0, 19, 64)
    a.add_imm(1, 24, 1)
    a.bl("_check_finite")
    a.cbz(0, "_vt_err_nonfin")

    a.add_imm(0, 19, 64)
    a.add_reg(0, 0, 23, lsl=3)
    a.add_imm(1, 24, 1)
    a.bl("_check_finite")
    a.cbz(0, "_vt_err_nonfin")

    # Check 0 < P_M[m] <= 2.0
    emit_ld_const_d(a, 5, c.zero)
    emit_ld_const_d(a, 6, c.two)
    a.add_imm(4, 19, 64)
    a.movz(5, 0, 0)
    a.label("_vt_pm_loop")
    a.ldr_d_reg(0, 4, 5)
    a.fcmp_d(0, 5)
    a.b_cond("le", "_vt_err_df")
    a.fcmp_d(0, 6)
    a.b_cond("gt", "_vt_err_df")
    a.add_imm(5, 5, 1)
    a.cmp_reg(5, 24)
    a.b_cond("ls", "_vt_pm_loop")

    # Compute M = exp(-a*dt) - 1, check jmax in [1, 2048] and all probs in [0, 1]
    a.ldr_d(0, 19, 0)
    a.ldr_d(1, 19, 16)
    a.fmul_d(0, 0, 1)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(8, 0, 1)  # d8 = M (< 0)
    emit_ld_const_d(a, 5, c.zero)
    a.fcmp_d(8, 5)
    a.b_cond("ge", "_vt_err_tree")

    emit_ld_const_d(a, 2, c.c_0184)
    a.fneg_d(3, 8)     # -M
    a.fdiv_d(2, 2, 3)  # 0.184 / (-M)
    a.frintp_d(2, 2)   # ceil
    emit_ld_const_d(a, 4, c.c_2048)
    a.fcmp_d(2, 1)     # >= 1.0?
    a.b_cond("lt", "_vt_err_tree")
    a.fcmp_d(2, 4)     # <= 2048.0?
    a.b_cond("gt", "_vt_err_tree")
    a.fcvtzs_x_d(4, 2)  # x4 = jmax

    # Check interior max |j*M| for j = jmax - 1 -> pm = 2/3 - jm^2 >= 0
    # AND top/bottom boundary at j = jmax -> pu, pm, pd in [0, 1]
    # To match C identically, loop j = -jmax .. +jmax
    a.neg(5, 4)  # x5 = j = -jmax
    emit_ld_const_d(a, 9, c.c_1_6)
    emit_ld_const_d(a, 10, c.c_2_3)
    emit_ld_const_d(a, 11, c.c_neg1_3)
    emit_ld_const_d(a, 12, c.c_7_6)
    emit_ld_const_d(a, 13, c.half)
    emit_ld_const_d(a, 14, c.zero)
    emit_ld_const_d(a, 15, c.one)
    emit_ld_const_d(a, 6, c.two)
    emit_ld_const_d(a, 7, c.three)
    a.neg(6, 4)  # x6 = -jmax

    a.label("_vt_prob_loop")
    a.scvtf_d_x(0, 5)
    a.fmul_d(0, 0, 8)   # jm
    a.fmul_d(1, 0, 0)   # jm2
    a.cmp_reg(5, 6)
    a.b_cond("eq", "_vt_p_bot")
    a.cmp_reg(5, 4)
    a.b_cond("eq", "_vt_p_top")
    # Interior: pu = 1/6 + 0.5*(jm2 + jm), pm = 2/3 - jm2, pd = 1/6 + 0.5*(jm2 - jm)
    a.fadd_d(2, 1, 0)
    a.fmadd_d(2, 2, 13, 9)   # pu
    a.fsub_d(3, 10, 1)       # pm
    a.fsub_d(4, 1, 0)
    a.fmadd_d(4, 4, 13, 9)   # pd
    a.b("_vt_p_chk")

    a.label("_vt_p_bot")
    a.fsub_d(2, 1, 0)
    a.fmadd_d(2, 2, 13, 9)   # pu
    a.fsub_d(3, 11, 1)
    a.fmadd_d(3, 6, 0, 3)    # pm = -1/3 - jm2 + 2*jm
    a.fmsub_d(4, 7, 0, 1)    # jm2 - 3*jm
    a.fmadd_d(4, 4, 13, 12)  # pd = 7/6 + 0.5*(jm2 - 3*jm)
    a.b("_vt_p_chk")

    a.label("_vt_p_top")
    a.fmadd_d(2, 7, 0, 1)    # jm2 + 3*jm
    a.fmadd_d(2, 2, 13, 12)  # pu
    a.fsub_d(3, 11, 1)
    a.fmsub_d(3, 6, 0, 3)    # pm = -1/3 - jm2 - 2*jm
    a.fadd_d(4, 1, 0)
    a.fmadd_d(4, 4, 13, 9)   # pd

    a.label("_vt_p_chk")
    for r in (2, 3, 4):
        a.fcmp_d(r, 14)
        a.b_cond("lt", "_vt_err_tree")
        a.fcmp_d(r, 15)
        a.b_cond("gt", "_vt_err_tree")
    a.add_imm(5, 5, 1)
    a.cmp_reg(5, 4)
    a.b_cond("le", "_vt_prob_loop")

    a.add_reg(19, 19, 22)
    a.subs_imm(20, 20, 1)
    a.b_cond("ne", "_vt_loop")

    a.label("_vt_ok")
    a.movz(0, HW_OK, 0)
    a.b("_vt_exit")
    a.label("_vt_err_a")
    a.movz(0, HW_ERR_DOMAIN_A, 0)
    a.b("_vt_exit")
    a.label("_vt_err_sig")
    a.movz(0, HW_ERR_DOMAIN_SIG, 0)
    a.b("_vt_exit")
    a.label("_vt_err_df")
    a.movz(0, HW_ERR_DOMAIN_DF, 0)
    a.b("_vt_exit")
    a.label("_vt_err_tree")
    a.movz(0, HW_ERR_TREE_DOM, 0)
    a.b("_vt_exit")
    a.label("_vt_err_nonfin")
    a.movz(0, HW_ERR_NONFIN_IN, 0)
    a.label("_vt_exit")
    a.ldp_x(25, 26, SP, 64)
    a.ldp_x(23, 24, SP, 48)
    a.ldp_x(21, 22, SP, 32)
    a.ldp_x(19, 20, SP, 16)
    a.ldp_x(FP, LR, SP, 80, "post")
    a.ret()


# ---------------------------------------------------------------------------
# 3. Kernel A: Vectorized Analytic Hull-White 1F (ZBO, Jamshidian Swaption, Cap/Floor)
# ---------------------------------------------------------------------------


def emit_solve_analytic_batch_clean(a: Asm, c: Consts) -> None:
    """Clean, bug-free NEON .2d analytic solver (ZBO, Jamshidian Swaption, Cap/Floor)."""
    a.label("_solve_analytic")
    a.stp_x(FP, LR, SP, -96, "pre")
    a.stp_x(19, 20, SP, 16)
    a.stp_x(21, 22, SP, 32)
    a.stp_x(23, 24, SP, 48)
    a.stp_x(25, 26, SP, 64)
    a.str_x(27, SP, 80)
    a.stp_q(8, 9, SP, -128, "pre")
    a.stp_q(10, 11, SP, 32)
    a.stp_q(12, 13, SP, 64)
    a.stp_q(14, 15, SP, 96)

    a.mov_reg(19, 0)  # in_ptr
    a.mov_reg(20, 1)  # n_tasks
    a.mov_reg(21, 2)  # k_max
    a.mov_reg(22, 3)  # out_ptr
    a.mov_reg(23, 4)  # scratch_base
    a.movz(5, 24, 0)
    a.madd(24, 21, 5, XZR)
    a.add_imm(24, 24, 64)

    a.label("_sa_task_loop")
    a.cbz(20, "_sa_done")

    a.ldr_d(8, 19, 0)    # a
    a.ldr_d(9, 19, 8)    # sigma
    a.ldr_d(10, 19, 16)  # T0
    a.ldr_d(11, 19, 24)  # P0
    a.ldr_d(12, 19, 32)  # K
    a.ldr_d(13, 19, 40)  # notional
    a.ldr_w(25, 19, 48)  # kind
    a.ldr_w(26, 19, 52)  # n_legs
    a.add_imm(27, 19, 64)  # T_pay

    emit_ld_const_d(a, 0, c.one)
    a.fdiv_d(14, 0, 8)  # v14[0] = inv_a

    # Compute [-2*a*T0, -a*(T_last - T0)] in one _exp_2d call
    a.sub_imm(5, 26, 1)
    a.ldr_d_reg(1, 27, 5)  # T_last
    a.fsub_d(1, 1, 10)     # T_last - T0
    emit_ld_const_d(a, 2, c.neg_two)
    a.fmul_d(0, 2, 8)
    a.fmul_d(0, 0, 10)
    a.fneg_d(3, 8)
    a.fmul_d(3, 3, 1)
    a.ins_d_lane(0, 1, 3, 0)
    a.bl("_exp_2d")

    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(2, 1, 0)
    emit_ld_const_d(a, 3, c.half)
    a.fmul_d(4, 2, 3)
    a.fmul_d(4, 4, 14)
    a.fsqrt_d(4, 4)
    a.fmul_d(15, 9, 4)   # v15[0] = sig_sqrt
    a.fmul_d(5, 15, 15)
    a.fmul_d(5, 5, 3)
    a.ins_d_lane(15, 1, 5, 0)  # v15[1] = var_fac

    # Non-circular affine bond consistency check via 20-point Gauss-Hermite quadrature:
    # P_quad(0, T_last) = P0 * E^{Q^{T0}}[Atil(T0, T_last) * exp(-B(T0, T_last) * x_{T0})]
    # where s = B(T0, T_last) * sig_sqrt, Atil_last = (P_last / P0) * exp(-0.5 * s^2)
    a.ins_d_lane(6, 0, 0, 1)
    a.fsub_d(6, 1, 6)
    a.fmul_d(24, 6, 14)    # B_last = (1 - exp(-a*(T_last - T0))) / a
    a.fmul_d(24, 24, 15)   # s = B_last * sig_sqrt
    a.add_reg(6, 27, 21, lsl=3)
    a.sub_imm(5, 26, 1)
    a.ldr_d_reg(28, 6, 5)  # d28 = P_last
    a.ins_d_lane(14, 1, 28, 0)  # v14[1] = P_last

    # Compute Atil_last = (P_last / P0) * exp(-0.5 * s^2) into d29
    a.fmul_d(0, 24, 24)
    emit_ld_const_d(a, 3, c.half)
    a.fmul_d(0, 0, 3)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    a.fdiv_d(1, 28, 11)    # P_last / P0
    a.fmul_d(29, 1, 0)     # d29 = Atil_last

    # Evaluate sum_{i=0..9} w_i * (exp(+s*z_i) + exp(-s*z_i)) using 5 NEON .2d pairs
    a.dup_2d_lane(25, 24, 0)   # v25 = [s, s]
    a.movi_2d_zero(26)
    emit_ld_const(a, 27, c.one)
    for p_idx in range(5):
        emit_ld_const(a, 1, c.gh_z[p_idx])
        a.fmul_2d(0, 25, 1)
        a.bl("_exp_2d")
        a.fdiv_2d(1, 27, 0)
        a.fadd_2d(0, 0, 1)
        emit_ld_const(a, 2, c.gh_w[p_idx])
        a.fmla_2d(26, 0, 2)
    a.faddp_d(26, 26)          # d26 = E_GH[exp(-s * Z)]
    a.fmul_d(0, 11, 29)        # P0 * Atil_last
    a.fmul_d(0, 0, 26)         # P_quad
    a.fsub_d(0, 0, 28)         # P_quad - P_last
    a.fabs_d(0, 0)
    a.str_d(0, 22, 24)         # out[t].zcb_fit_err

    a.cmp_imm(25, 1)
    a.b_cond("ls", "_sa_zbo")
    a.cmp_imm(25, 3)
    a.b_cond("ls", "_sa_swaption")
    a.b("_sa_capfloor")

    # --- ZBC (0) / ZBP (1) ---
    a.label("_sa_zbo")
    a.ldr_d(0, 27, 0)
    a.add_reg(6, 27, 21, lsl=3)
    a.ldr_d(24, 6, 0)  # PS
    a.fsub_d(0, 0, 10)
    a.fmul_d(0, 0, 8)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(0, 1, 0)
    a.fmul_d(0, 0, 14)
    a.fmul_d(25, 0, 15)  # sp
    a.fmul_d(1, 11, 12)
    a.fdiv_d(0, 24, 1)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_ln_2d")
    a.fdiv_d(0, 0, 25)
    emit_ld_const_d(a, 2, c.half)
    a.fmadd_d(26, 2, 25, 0)  # h

    a.cbnz(25, "_sa_zbp_args")
    a.fmov_d(0, 26)
    a.fsub_d(1, 26, 25)
    a.ins_d_lane(0, 1, 1, 0)
    a.b("_sa_zbo_phi")
    a.label("_sa_zbp_args")
    a.fsub_d(0, 25, 26)
    a.fneg_d(1, 26)
    a.ins_d_lane(0, 1, 1, 0)

    a.label("_sa_zbo_phi")
    a.stp_d(24, 26, SP, -16, "pre")
    a.bl("_phi_2d")
    a.ldp_d(24, 26, SP, 16, "post")
    a.ins_d_lane(1, 0, 0, 1)
    a.fmul_d(2, 11, 12)
    a.cbnz(25, "_sa_zbp_comb")
    a.fmul_d(3, 24, 0)
    a.fmsub_d(3, 2, 1, 3)
    a.b("_sa_zbo_store")
    a.label("_sa_zbp_comb")
    a.fmul_d(3, 2, 0)
    a.fmsub_d(3, 24, 1, 3)
    a.label("_sa_zbo_store")
    a.fmul_d(3, 3, 13)
    a.str_d(3, 22, 0)
    a.str_d(26, 22, 8)
    a.fsub_d(4, 24, 2)
    a.fmul_d(4, 4, 13)
    a.str_d(4, 22, 16)
    a.b("_sa_next")

    # --- Jamshidian (1989) Swaption (kind 2=Payer, 3=Receiver) ---
    a.label("_sa_swaption")
    a.movi_2d_zero(24)
    a.add_reg(9, 27, 21, lsl=3)   # P_pay
    a.add_reg(10, 9, 21, lsl=3)   # tau_pay
    a.movz(11, 0, 0)
    a.sub_imm(12, 26, 1)          # n_legs - 1
    a.cmp_reg(11, 12)
    a.b_cond("hs", "_sa_sw_prep_tail")
    a.mov_reg(14, 23)             # &scratch[k]
    a.mov_reg(15, 27)             # &T_pay[k]
    a.mov_reg(16, 9)              # &P_pay[k]
    a.mov_reg(17, 10)             # &tau_pay[k]

    a.label("_sa_sw_prep")
    a.ldr_q(0, 15, 0)
    a.dup_2d_lane(1, 10, 0)
    a.fsub_2d(0, 0, 1)
    a.dup_2d_lane(2, 8, 0)
    a.fmul_2d(0, 0, 2)
    a.fneg_2d(0, 0)
    a.bl("_exp_2d")
    emit_ld_const(a, 1, c.one)
    a.fsub_2d(0, 1, 0)
    a.dup_2d_lane(2, 14, 0)
    a.fmul_2d(25, 0, 2)
    a.str_q(25, 14, 0)

    a.fmul_2d(0, 25, 25)
    a.dup_2d_lane(1, 15, 1)
    a.fmul_2d(0, 0, 1)
    a.fneg_2d(0, 0)
    a.bl("_exp_2d")
    a.ldr_q(1, 16, 0)
    a.dup_2d_lane(2, 11, 0)
    a.fdiv_2d(3, 1, 2)
    a.fmul_2d(0, 3, 0)
    a.str_q(0, 14, 512)

    a.ldr_q(2, 17, 0)
    a.fmla_2d(24, 2, 1)
    a.dup_2d_lane(3, 12, 0)
    a.fmul_2d(2, 2, 3)
    a.str_q(2, 14, 1024)

    a.dup_2d_lane(3, 15, 0)
    a.fmul_2d(2, 25, 3)
    a.str_q(2, 14, 1536)

    a.add_imm(14, 14, 16)
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.add_imm(17, 17, 16)
    a.add_imm(11, 11, 2)
    a.cmp_reg(11, 12)
    a.b_cond("lo", "_sa_sw_prep")

    a.label("_sa_sw_prep_tail")
    a.faddp_d(24, 24)
    a.cmp_reg(11, 26)
    a.b_cond("hs", "_sa_sw_prep_done")
    a.lsl_imm(13, 11, 3)
    a.ldr_d_reg(0, 27, 11)
    a.fsub_d(0, 0, 10)
    a.fmul_d(0, 0, 8)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(0, 1, 0)
    a.fmul_d(25, 0, 14)
    a.add_reg(14, 23, 13)
    a.str_d(25, 14, 0)

    a.fmul_d(0, 25, 25)
    a.ins_d_lane(1, 0, 15, 1)
    a.fmul_d(0, 0, 1)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    a.ldr_d_reg(1, 9, 11)
    a.fdiv_d(2, 1, 11)
    a.fmul_d(0, 2, 0)
    a.add_reg(14, 23, 13)
    a.str_d(0, 14, 512)

    a.ldr_d_reg(2, 10, 11)
    a.fmul_d(3, 2, 1)
    a.fadd_d(24, 24, 3)
    a.fmul_d(2, 2, 12)
    a.str_d(2, 14, 1024)

    a.fmul_d(2, 25, 15)
    a.str_d(2, 14, 1536)

    a.label("_sa_sw_prep_done")
    a.sub_imm(5, 26, 1)
    a.lsl_imm(13, 5, 3)
    a.add_reg(14, 23, 13)
    a.ldr_d(0, 14, 1024)
    emit_ld_const_d(a, 1, c.one)
    a.fadd_d(0, 0, 1)
    a.str_d(0, 14, 1024)

    a.sub_imm(SP, SP, 128)  # [0]=ann, [8]=x_star, [16]=vtot(16B), [32]=Xk, [48]=arg2, [64]=P_pay, [80]=phi1, [96]=vneg_xs, [112]=vP0
    a.str_d(24, SP, 0)

    # Safeguarded bracketed Newton-Bisection (max 64 iters, enforces |sum c_k P(r*) - 1| <= 1e-11)
    # Registers preserved across _exp_2d:
    #   d24 = x_star, d29 = x_lo (diff >= 0), d30 = x_hi (diff <= 0)
    #   x9  = has_lo, x10 = has_hi, x12 = remaining_iters (64), x15 = converged (0/1)
    a.movi_2d_zero(24)
    a.movi_2d_zero(29)
    a.movi_2d_zero(30)
    a.movz(9, 0, 0)
    a.movz(10, 0, 0)
    a.movz(15, 0, 0)
    a.movz(12, 64, 0)

    a.label("_sa_nr_iter")
    a.movi_2d_zero(25)
    a.movi_2d_zero(26)
    a.fneg_d(27, 24)
    a.dup_2d_lane(27, 27, 0)   # v27 = [-x_star, -x_star]
    a.movz(11, 0, 0)
    a.mov_reg(14, 23)          # running &scratch[j] (preserved across _exp_2d!)
    a.sub_imm(13, 26, 1)       # n_legs - 1
    a.cmp_reg(11, 13)
    a.b_cond("hs", "_sa_nr_tail")

    a.label("_sa_nr_leg")
    a.ldr_q(1, 14, 0)
    a.fmul_2d(0, 1, 27)
    a.mov_16b(28, 1)
    a.bl("_exp_2d")
    a.ldr_q(2, 14, 512)
    a.ldr_q(3, 14, 1024)
    a.fmul_2d(0, 0, 2)
    a.fmul_2d(0, 0, 3)
    a.fadd_2d(25, 25, 0)
    a.fmls_2d(26, 28, 0)
    a.add_imm(14, 14, 16)
    a.add_imm(11, 11, 2)
    a.cmp_reg(11, 13)
    a.b_cond("lo", "_sa_nr_leg")

    a.label("_sa_nr_tail")
    a.faddp_d(25, 25)
    a.faddp_d(26, 26)
    a.cmp_reg(11, 26)
    a.b_cond("hs", "_sa_nr_upd")
    a.ldr_d(1, 14, 0)
    a.fmul_d(0, 1, 27)
    a.dup_2d_lane(0, 0, 0)
    a.fmov_d(28, 1)
    a.bl("_exp_2d")
    a.ldr_d(2, 14, 512)
    a.ldr_d(3, 14, 1024)
    a.fmul_d(0, 0, 2)
    a.fmul_d(0, 0, 3)
    a.fadd_d(25, 25, 0)
    a.fmsub_d(26, 28, 0, 26)

    a.label("_sa_nr_upd")
    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(25, 25, 1)     # d25 = diff = f - 1.0

    # Check if diff is finite (exp_bits != 0x7FF) -> x6 = 1 if finite, 0 otherwise
    a.movz(1, 0x7FF, 0)
    a.lsl_imm(1, 1, 52)     # x1 = 0x7FF0000000000000
    a.fmov_x_d(0, 25)
    a.and_reg(0, 0, 1)
    a.cmp_reg(0, 1)
    a.movz(6, 0, 0)
    a.movz(7, 1, 0)
    a.csel(6, 7, 6, "ne")   # x6 = diff_is_finite

    # Early exact convergence: diff_is_finite && |diff| <= 1e-15
    a.cbz(6, "_sa_nr_bracket")
    a.fabs_d(2, 25)
    emit_ld_const_d(a, 3, c.c_1e_15)
    a.fcmp_d(2, 3)
    a.b_cond("gt", "_sa_nr_bracket")
    a.movz(15, 1, 0)
    a.b("_sa_nr_done")

    # Update bracket [x_lo, x_hi] where diff(x_lo) >= 0, diff(x_hi) <= 0
    a.label("_sa_nr_bracket")
    a.fcmp_d_zero(25)
    a.b_cond("gt", "_sa_nr_upd_lo")
    a.b_cond("lt", "_sa_nr_upd_hi")
    # diff is NaN (exact 0.0 already returned above): handle overflow-induced 0*Inf gracefully
    a.cbz(10, "_sa_nr_nan_chk_both")
    a.cbnz(9, "_sa_nr_nan_chk_both")
    a.fcmp_d(24, 30)
    a.b_cond("ge", "_sa_nr_nan_chk_both")
    a.fmov_d(29, 24)
    a.movz(9, 1, 0)
    a.label("_sa_nr_nan_chk_both")
    a.and_reg(0, 9, 10)
    a.cbz(0, "_sa_nr_fail")
    a.fadd_d(24, 29, 30)
    emit_ld_const_d(a, 2, c.half)
    a.fmul_d(24, 24, 2)
    a.b("_sa_nr_next")

    a.label("_sa_nr_upd_lo")
    a.cbz(9, "_sa_nr_set_lo")
    a.fcmp_d(24, 29)
    a.b_cond("le", "_sa_nr_try_newton")
    a.label("_sa_nr_set_lo")
    a.fmov_d(29, 24)
    a.movz(9, 1, 0)
    a.b("_sa_nr_try_newton")

    a.label("_sa_nr_upd_hi")
    a.cbz(10, "_sa_nr_set_hi")
    a.fcmp_d(24, 30)
    a.b_cond("ge", "_sa_nr_try_newton")
    a.label("_sa_nr_set_hi")
    a.fmov_d(30, 24)
    a.movz(10, 1, 0)

    # Try safeguarded Newton step if diff & df are finite and df != 0
    a.label("_sa_nr_try_newton")
    a.cbz(6, "_sa_nr_fallback")       # diff must be finite
    a.fmov_x_d(0, 26)
    a.and_reg(0, 0, 1)
    a.cmp_reg(0, 1)
    a.b_cond("eq", "_sa_nr_fallback") # df must be finite
    a.fcmp_d_zero(26)
    a.b_cond("eq", "_sa_nr_fallback") # df != 0

    a.fdiv_d(0, 25, 26)               # d0 = step = diff / df
    a.fmov_x_d(2, 0)
    a.and_reg(2, 2, 1)
    a.cmp_reg(2, 1)
    a.b_cond("eq", "_sa_nr_fallback") # step must be finite

    # Converged if |step| < 1e-14 AND |diff| <= 1e-11
    a.fabs_d(2, 0)
    emit_ld_const_d(a, 3, c.c_1e_14)
    a.fcmp_d(2, 3)
    a.b_cond("ge", "_sa_nr_clamp_step")
    a.fabs_d(2, 25)
    emit_ld_const_d(a, 3, c.c_1e_11)
    a.fcmp_d(2, 3)
    a.b_cond("gt", "_sa_nr_clamp_step")
    a.fsub_d(24, 24, 0)
    a.movz(15, 1, 0)
    a.b("_sa_nr_done")

    # If unbracketed (!(has_lo && has_hi)), clamp step to [-0.5, +0.5] to avoid overflow leaps
    a.label("_sa_nr_clamp_step")
    a.and_reg(3, 9, 10)
    a.cbnz(3, "_sa_nr_cand")
    emit_ld_const_d(a, 2, c.half)
    emit_ld_const_d(a, 3, c.c_neg_half)
    a.fmin_d(0, 0, 2)
    a.fmax_d(0, 0, 3)

    a.label("_sa_nr_cand")
    a.fsub_d(1, 24, 0)                # d1 = x_next = x_star - step
    # Verify x_next is strictly inside current bracket / search direction
    a.cbz(9, "_sa_nr_chk_hi_only")
    a.fcmp_d(1, 29)
    a.b_cond("le", "_sa_nr_fallback")
    a.cbz(10, "_sa_nr_accept")
    a.fcmp_d(1, 30)
    a.b_cond("ge", "_sa_nr_fallback")
    a.b("_sa_nr_accept")

    a.label("_sa_nr_chk_hi_only")
    a.fcmp_d(1, 30)
    a.b_cond("ge", "_sa_nr_fallback")

    a.label("_sa_nr_accept")
    a.fmov_d(24, 1)
    a.b("_sa_nr_next")

    # Fallback: bisect if bracketed, else expand by +/- 0.5
    a.label("_sa_nr_fallback")
    a.and_reg(3, 9, 10)
    a.cbz(3, "_sa_nr_expand")
    a.fadd_d(24, 29, 30)
    emit_ld_const_d(a, 2, c.half)
    a.fmul_d(24, 24, 2)
    a.b("_sa_nr_next")

    a.label("_sa_nr_expand")
    emit_ld_const_d(a, 2, c.half)
    a.cbz(9, "_sa_nr_exp_left")
    a.fadd_d(24, 29, 2)               # x_lo + 0.5
    a.b("_sa_nr_next")
    a.label("_sa_nr_exp_left")
    a.fsub_d(24, 30, 2)               # x_hi - 0.5

    a.label("_sa_nr_next")
    a.subs_imm(12, 12, 1)
    a.b_cond("ne", "_sa_nr_iter")

    # Final verification if loop exited without setting converged (x15 == 0)
    a.label("_sa_nr_done")
    a.cbnz(15, "_sa_nr_ok")
    # Evaluate f(x_star) one final time to verify |f - 1| <= 1e-11
    emit_ld_const_d(a, 25, c.zero)
    a.movz(11, 0, 0)
    a.label("_sa_nr_fchk_loop")
    a.cmp_reg(11, 26)
    a.b_cond("hs", "_sa_nr_fchk_eval")
    a.lsl_imm(14, 11, 3)
    a.add_reg(14, 23, 14)
    a.ldr_d(1, 14, 0)
    a.fmul_d(0, 1, 24)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    a.lsl_imm(14, 11, 3)
    a.add_reg(14, 23, 14)
    a.ldr_d(2, 14, 512)
    a.ldr_d(3, 14, 1024)
    a.fmul_d(0, 0, 2)
    a.fmul_d(0, 0, 3)
    a.fadd_d(25, 25, 0)
    a.add_imm(11, 11, 1)
    a.b("_sa_nr_fchk_loop")

    a.label("_sa_nr_fchk_eval")
    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(25, 25, 1)
    a.movz(1, 0x7FF, 0)
    a.lsl_imm(1, 1, 52)
    a.fmov_x_d(0, 24)
    a.and_reg(0, 0, 1)
    a.cmp_reg(0, 1)
    a.b_cond("eq", "_sa_nr_fail")
    a.fmov_x_d(0, 25)
    a.and_reg(0, 0, 1)
    a.cmp_reg(0, 1)
    a.b_cond("eq", "_sa_nr_fail")
    a.fabs_d(25, 25)
    emit_ld_const_d(a, 2, c.c_1e_11)
    a.fcmp_d(25, 2)
    a.b_cond("le", "_sa_nr_ok")

    a.label("_sa_nr_fail")
    a.add_imm(SP, SP, 128)
    a.movz(0, HW_ERR_CONVERGENCE, 0)
    a.b("_sa_epilogue")

    a.label("_sa_nr_ok")
    a.str_d(24, SP, 8)
    a.fneg_d(0, 24)
    a.dup_2d_lane(0, 0, 0)
    a.str_q(0, SP, 96)       # vneg_xs = [-x_star, -x_star]
    a.dup_2d_lane(0, 11, 0)
    a.str_q(0, SP, 112)      # vP0 = [P0, P0]
    a.movi_2d_zero(0)
    a.str_q(0, SP, 16)       # vtot = [0.0, 0.0]
    a.add_reg(9, 27, 21, lsl=3)
    a.movz(11, 0, 0)
    a.mov_reg(14, 23)        # running &scratch[j]
    a.mov_reg(15, 9)         # running &P_pay[j]
    a.sub_imm(13, 26, 1)     # n_legs - 1
    a.cmp_reg(11, 13)
    a.b_cond("hs", "_sa_zsum_tail")

    a.label("_sa_zsum_loop")
    a.ldr_q(1, 14, 0)
    a.ldr_q(2, SP, 96)       # [-x_star, -x_star]
    a.fmul_2d(0, 1, 2)
    a.bl("_exp_2d")
    a.ldr_q(1, 14, 512)
    a.fmul_2d(0, 0, 1)       # Xk
    a.str_q(0, SP, 32)
    a.ldr_q(2, 14, 1536)     # sigp
    a.str_q(2, SP, 48)
    a.ldr_q(3, 15, 0)        # P_pay
    a.str_q(3, SP, 64)
    a.ldr_q(4, SP, 112)      # vP0
    a.fmul_2d(0, 0, 4)
    a.fdiv_2d(0, 3, 0)
    a.bl("_ln_2d")
    a.ldr_q(1, SP, 48)       # sigp
    a.fdiv_2d(0, 0, 1)
    emit_ld_const(a, 2, c.half)
    a.fmla_2d(0, 2, 1)       # h

    a.cmp_imm(25, 2)
    a.b_cond("ne", "_sa_sw_rec_2")
    # Payer: arg1 = -h + sp, arg2 = -h
    a.fneg_2d(3, 0)
    a.str_q(3, SP, 48)       # arg2 = -h
    a.fsub_2d(0, 1, 0)       # arg1 = -h + sp
    a.bl("_phi_2d")
    a.str_q(0, SP, 80)       # phi1
    a.ldr_q(0, SP, 48)
    a.bl("_phi_2d")          # phi2
    a.ldr_q(1, SP, 32)       # Xk
    a.ldr_q(2, SP, 112)      # vP0
    a.fmul_2d(1, 1, 2)
    a.ldr_q(2, SP, 80)
    a.fmul_2d(1, 1, 2)
    a.ldr_q(3, SP, 64)       # P_pay
    a.fmls_2d(1, 3, 0)       # z
    a.b("_sa_sw_acc_2")

    a.label("_sa_sw_rec_2")
    # Receiver: arg1 = h, arg2 = h - sp
    a.fsub_2d(3, 0, 1)
    a.str_q(3, SP, 48)       # arg2 = h - sp
    a.bl("_phi_2d")
    a.str_q(0, SP, 80)       # phi1 = Phi(h)
    a.ldr_q(0, SP, 48)
    a.bl("_phi_2d")          # phi2 = Phi(h - sp)
    a.ldr_q(3, SP, 64)       # P_pay
    a.ldr_q(2, SP, 80)
    a.fmul_2d(1, 3, 2)       # P_pay * Phi(h)
    a.ldr_q(4, SP, 32)       # Xk
    a.ldr_q(5, SP, 112)      # vP0
    a.fmul_2d(4, 4, 5)
    a.fmls_2d(1, 4, 0)       # z = P_pay*Phi(h) - Xk*P0*Phi(h-sp)

    a.label("_sa_sw_acc_2")
    a.ldr_q(2, 14, 1024)     # c_leg
    a.ldr_q(0, SP, 16)       # vtot
    a.fmla_2d(0, 1, 2)
    a.str_q(0, SP, 16)
    a.add_imm(14, 14, 16)
    a.add_imm(15, 15, 16)
    a.add_imm(11, 11, 2)
    a.cmp_reg(11, 13)
    a.b_cond("lo", "_sa_zsum_loop")

    # Odd trailing leg: reduce vtot, then pack BOTH phi arguments into ONE _phi_2d call!
    a.label("_sa_zsum_tail")
    a.ldr_q(0, SP, 16)
    a.faddp_d(0, 0)
    a.str_d(0, SP, 16)
    a.cmp_reg(11, 26)
    a.b_cond("hs", "_sa_sw_store")
    a.ldr_d(1, 14, 0)
    a.ldr_d(2, SP, 8)
    a.fmul_d(0, 1, 2)
    a.fneg_d(0, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_exp_2d")
    a.ldr_d(1, 14, 512)
    a.fmul_d(0, 0, 1)        # Xk
    a.str_d(0, SP, 32)
    a.ldr_d(2, 14, 1536)     # sp
    a.str_d(2, SP, 48)
    a.ldr_d(3, 15, 0)        # P_pay
    a.str_d(3, SP, 64)
    a.fmul_d(0, 0, 11)
    a.fdiv_d(0, 3, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_ln_2d")
    a.ldr_d(1, SP, 48)       # sp
    a.fdiv_d(0, 0, 1)
    emit_ld_const_d(a, 2, c.half)
    a.fmadd_d(0, 2, 1, 0)    # h
    a.cmp_imm(25, 2)
    a.b_cond("ne", "_sa_sw_rec_1")
    a.fsub_d(3, 1, 0)        # -h + sp
    a.fneg_d(4, 0)           # -h
    a.fmov_d(0, 3)
    a.ins_d_lane(0, 1, 4, 0)
    a.bl("_phi_2d")
    a.ins_d_lane(1, 0, 0, 1)
    a.ldr_d(2, SP, 32)
    a.fmul_d(2, 2, 11)
    a.fmul_d(2, 2, 0)
    a.ldr_d(3, SP, 64)
    a.fmsub_d(2, 3, 1, 2)
    a.b("_sa_sw_acc_1")
    a.label("_sa_sw_rec_1")
    a.fsub_d(4, 0, 1)        # h - sp
    a.ins_d_lane(0, 1, 4, 0)
    a.bl("_phi_2d")
    a.ins_d_lane(1, 0, 0, 1)
    a.ldr_d(3, SP, 64)
    a.fmul_d(2, 3, 0)
    a.ldr_d(4, SP, 32)
    a.fmul_d(4, 4, 11)
    a.fmsub_d(2, 4, 1, 2)
    a.label("_sa_sw_acc_1")
    a.ldr_d(3, 14, 1024)
    a.ldr_d(0, SP, 16)
    a.fmadd_d(0, 2, 3, 0)
    a.str_d(0, SP, 16)

    a.label("_sa_sw_store")
    a.ldr_d(0, SP, 16)       # total
    a.fmul_d(0, 0, 13)
    a.str_d(0, 22, 0)        # price
    a.ldr_d(1, SP, 8)        # x_star
    a.str_d(1, 22, 8)
    a.ldr_d(2, SP, 0)        # ann
    a.ins_d_lane(3, 0, 14, 1)  # P_last
    a.fsub_d(4, 11, 3)       # P0 - P_last
    a.fmsub_d(4, 12, 2, 4)   # pv_payer = (P0 - P_last) - K*ann
    a.cmp_imm(25, 2)
    a.b_cond("eq", "_sa_sw_pv_ok")
    a.fneg_d(4, 4)
    a.label("_sa_sw_pv_ok")
    a.fmul_d(4, 4, 13)
    a.str_d(4, 22, 16)
    a.add_imm(SP, SP, 128)
    a.b("_sa_next")

    # --- Analytic Cap (4) / Floor (5): pack both Phi args per caplet into 1 _phi_2d call ---
    a.label("_sa_capfloor")
    a.sub_imm(SP, SP, 64)  # [0]=total, [8]=ann, [16]=T_prev, [24]=P_prev, [32]=sp, [40]=one_plus, [48]=Pk
    a.movi_2d_zero(0)
    a.str_q(0, SP, 0)
    a.str_d(10, SP, 16)  # T_prev = T0
    a.str_d(11, SP, 24)  # P_prev = P0
    a.add_reg(9, 27, 21, lsl=3)   # P_pay
    a.add_reg(10, 9, 21, lsl=3)   # tau_pay
    a.movz(11, 0, 0)

    a.label("_sa_cf_loop")
    a.ldr_d_reg(1, 27, 11)  # Tk
    a.ldr_d(2, SP, 16)      # T_prev
    # Compute [-a*(Tk - T_prev), -2*a*T_prev] in ONE _exp_2d call!
    a.fsub_d(0, 1, 2)
    a.fmul_d(0, 0, 8)
    a.fneg_d(0, 0)
    emit_ld_const_d(a, 3, c.neg_two)
    a.fmul_d(4, 3, 8)
    a.fmul_d(4, 4, 2)
    a.ins_d_lane(0, 1, 4, 0)
    a.bl("_exp_2d")

    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(2, 1, 0)
    a.fmul_d(2, 2, 14)      # bk
    a.ins_d_lane(3, 0, 0, 1)
    a.fsub_d(3, 1, 3)
    emit_ld_const_d(a, 4, c.half)
    a.fmul_d(3, 3, 4)
    a.fmul_d(3, 3, 14)
    a.fsqrt_d(3, 3)
    a.fmul_d(3, 3, 9)
    a.fmul_d(3, 3, 2)       # sp
    a.str_d(3, SP, 32)

    a.ldr_d_reg(4, 10, 11)  # tau
    a.ldr_d_reg(5, 9, 11)   # Pk
    a.str_d(5, SP, 48)
    a.ldr_d(6, SP, 8)       # ann
    a.fmadd_d(6, 4, 5, 6)
    a.str_d(6, SP, 8)

    a.fmadd_d(6, 12, 4, 1)  # one_plus = 1 + K*tau
    a.str_d(6, SP, 40)
    # Pk / (P_prev * (1/one_plus)) = Pk * one_plus / P_prev
    a.ldr_d(7, SP, 24)      # P_prev
    a.fmul_d(0, 5, 6)
    a.fdiv_d(0, 0, 7)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_ln_2d")
    a.ldr_d(1, SP, 32)      # sp
    a.fdiv_d(0, 0, 1)
    emit_ld_const_d(a, 2, c.half)
    a.fmadd_d(0, 2, 1, 0)   # h

    a.cmp_imm(25, 4)
    a.b_cond("ne", "_sa_flr_1")
    # Caplet: [-h + sp, -h] -> P_prev*Phi(-h+sp) - one_plus*Pk*Phi(-h)
    a.fsub_d(3, 1, 0)
    a.fneg_d(4, 0)
    a.fmov_d(0, 3)
    a.ins_d_lane(0, 1, 4, 0)
    a.bl("_phi_2d")
    a.ins_d_lane(1, 0, 0, 1)
    a.ldr_d(2, SP, 24)      # P_prev
    a.fmul_d(2, 2, 0)       # (one_plus * Xk = 1) * P_prev * Phi(-h+sp)
    a.ldr_d(3, SP, 40)      # one_plus
    a.ldr_d(4, SP, 48)      # Pk
    a.fmul_d(3, 3, 4)
    a.fmsub_d(2, 3, 1, 2)
    a.b("_sa_cf_acc")

    a.label("_sa_flr_1")
    # Floorlet: [h, h - sp] -> one_plus*Pk*Phi(h) - P_prev*Phi(h-sp)
    a.fsub_d(4, 0, 1)
    a.ins_d_lane(0, 1, 4, 0)
    a.bl("_phi_2d")
    a.ins_d_lane(1, 0, 0, 1)
    a.ldr_d(3, SP, 40)
    a.ldr_d(4, SP, 48)
    a.fmul_d(3, 3, 4)
    a.fmul_d(2, 3, 0)
    a.ldr_d(5, SP, 24)
    a.fmsub_d(2, 5, 1, 2)

    a.label("_sa_cf_acc")
    a.ldr_d(0, SP, 0)
    a.fadd_d(0, 0, 2)
    a.str_d(0, SP, 0)
    a.ldr_d_reg(1, 27, 11)  # Tk
    a.ldr_d(5, SP, 48)      # Pk
    a.str_d(1, SP, 16)
    a.str_d(5, SP, 24)
    a.add_imm(11, 11, 1)
    a.cmp_reg(11, 26)
    a.b_cond("lo", "_sa_cf_loop")

    a.label("_sa_cf_store")
    a.ldr_d(0, SP, 0)
    a.fmul_d(0, 0, 13)
    a.str_d(0, 22, 0)
    emit_ld_const_d(a, 1, c.zero)
    a.str_d(1, 22, 8)
    a.ldr_d(2, SP, 8)       # ann
    a.ins_d_lane(3, 0, 14, 1)
    a.fsub_d(4, 11, 3)
    a.fmsub_d(4, 12, 2, 4)
    a.cmp_imm(25, 4)
    a.b_cond("eq", "_sa_cf_pv_ok")
    a.fneg_d(4, 4)
    a.label("_sa_cf_pv_ok")
    a.fmul_d(4, 4, 13)
    a.str_d(4, 22, 16)
    a.add_imm(SP, SP, 64)

    a.label("_sa_next")
    a.add_reg(19, 19, 24)
    a.add_imm(22, 22, 32)
    a.subs_imm(20, 20, 1)
    a.b_cond("ne", "_sa_task_loop")

    a.label("_sa_done")
    a.movz(0, HW_OK, 0)
    a.label("_sa_epilogue")
    a.ldp_q(14, 15, SP, 96)
    a.ldp_q(12, 13, SP, 64)
    a.ldp_q(10, 11, SP, 32)
    a.ldp_q(8, 9, SP, 128, "post")
    a.ldr_x(27, SP, 80)
    a.ldp_x(25, 26, SP, 64)
    a.ldp_x(23, 24, SP, 48)
    a.ldp_x(21, 22, SP, 32)
    a.ldp_x(19, 20, SP, 16)
    a.ldp_x(FP, LR, SP, 96, "post")
    a.ret()


# ---------------------------------------------------------------------------
# 4. Kernel B: Hull-White (1994) Trinomial Tree + Bermudan Backward Induction
#    Stage 2: Zero-conflict NEON sliding-window GATHER + fused S_m / zsum
#    Stage 3: 4-way (8-node) LDP + EXT.16B NEON sliding-window backward sweep
# ---------------------------------------------------------------------------


def emit_solve_tree_batch(a: Asm, c: Consts) -> None:
    """Solve Hull-White (1994) trinomial tree & Bermudan swaption batch.
    x0 = base_in, x1 = n_tasks, x2 = max_steps, x3 = wk_base, x4 = out_ptr.
    """
    a.label("_solve_tree")
    a.stp_x(FP, LR, SP, -96, "pre")
    a.stp_x(19, 20, SP, 16)
    a.stp_x(21, 22, SP, 32)
    a.stp_x(23, 24, SP, 48)
    a.stp_x(25, 26, SP, 64)
    a.str_x(27, SP, 80)
    a.stp_q(8, 9, SP, -128, "pre")
    a.stp_q(10, 11, SP, 32)
    a.stp_q(12, 13, SP, 64)
    a.stp_q(14, 15, SP, 96)
    # Local stack frame: 256 bytes
    # [0]=task_stride, [8]=d_stride, [16]=P_M, [24]=cpn, [32]=ex_mask,
    # [40]=N, [48]=is_rec, [56]=jmax, [64]=W, [72]=min_prob, [80]=max_zcb_err,
    # [88]=ex_recorded, [96]=dt, [104]=dR, [112]=notional, [128..255]=ex_bounds_rev[16]
    a.sub_imm(SP, SP, 256)

    a.mov_reg(19, 0)  # in_ptr
    a.mov_reg(20, 1)  # n_tasks
    a.mov_reg(21, 3)  # wk_base
    a.mov_reg(22, 4)  # out_ptr

    # Compute d_stride & task_stride
    a.add_imm(5, 2, 2)
    a.lsr_imm(5, 5, 1)
    a.lsl_imm(5, 5, 1)  # d_stride
    a.str_x(5, SP, 8)
    a.add_imm(6, 2, 16)
    a.lsr_imm(6, 6, 4)
    a.lsl_imm(6, 6, 4)  # mask_bytes
    a.add_imm(6, 6, 64)
    a.add_reg(6, 6, 5, lsl=4)  # task_stride
    a.str_x(6, SP, 0)

    a.label("_st_task_loop")
    a.cbz(20, "_st_done")

    a.ldr_d(8, 19, 0)    # a
    a.ldr_d(9, 19, 8)    # sigma
    a.ldr_d(10, 19, 16)  # dt
    a.ldr_d(11, 19, 32)  # notional
    a.str_d(10, SP, 96)
    a.str_d(11, SP, 112)
    a.ldr_w(5, 19, 40)   # N
    a.ldr_w(6, 19, 44)   # is_rec
    a.str_x(5, SP, 40)
    a.str_x(6, SP, 48)

    a.ldr_x(7, SP, 8)    # d_stride
    a.add_imm(8, 19, 64)            # P_M
    a.add_reg(9, 8, 7, lsl=3)       # cpn
    a.add_reg(10, 9, 7, lsl=3)      # ex_mask
    a.str_x(8, SP, 16)
    a.str_x(9, SP, 24)
    a.str_x(10, SP, 32)

    # Compute [-a*dt, -2*a*dt] in ONE _exp_2d call!
    a.fmul_d(0, 8, 10)
    a.fneg_d(0, 0)
    a.fadd_d(1, 0, 0)
    a.ins_d_lane(0, 1, 1, 0)
    a.bl("_exp_2d")
    emit_ld_const_d(a, 1, c.one)
    a.fsub_d(12, 0, 1)  # d12 = M = exp(-a*dt) - 1
    a.ins_d_lane(2, 0, 0, 1)
    a.fsub_d(2, 1, 2)   # 1 - exp(-2*a*dt)
    a.fmul_d(3, 9, 9)   # sigma^2
    emit_ld_const_d(a, 4, c.two)
    a.fmul_d(4, 4, 8)   # 2*a
    a.fdiv_d(3, 3, 4)
    a.fmul_d(3, 3, 2)   # V
    emit_ld_const_d(a, 4, c.three)
    a.fmul_d(3, 3, 4)
    a.fsqrt_d(13, 3)    # d13 = dR = sqrt(3*V)
    a.str_d(13, SP, 104)

    emit_ld_const_d(a, 2, c.c_0184)
    a.fneg_d(3, 12)
    a.fdiv_d(2, 2, 3)
    a.frintp_d(2, 2)
    a.fcvtzs_x_d(23, 2)  # x23 = jmax
    a.lsl_imm(24, 23, 1)
    a.add_imm(24, 24, 1)  # x24 = W = 2*jmax + 1
    a.str_x(23, SP, 56)
    a.str_x(24, SP, 64)

    # Stage 1: Compute dpu, dpm, dpd, df_j in NEON .2d (with vectorized _exp_2d!)
    # Workspace pointers: x25=dpu, x26=dpm, x27=dpd, x12=df_j
    emit_add_large(a, 25, 21, WK_OFF_DPU)
    emit_add_large(a, 26, 21, WK_OFF_DPM)
    emit_add_large(a, 27, 21, WK_OFF_DPD)
    emit_add_large(a, 12, 21, WK_OFF_DFJ)

    # Zero left/right 2-double pads of dpu, dpm, dpd, df_j
    a.movi_2d_zero(0)
    for base_r in (25, 26, 27, 12):
        a.stur_q(0, base_r, -16)
        a.add_reg(5, base_r, 24, lsl=3)
        a.stur_q(0, 5, 0)

    # d14 = -dR * dt, d15 = min_prob = 1.0
    a.fmul_d(14, 13, 10)
    a.fneg_d(14, 14)
    emit_ld_const_d(a, 15, c.one)

    # Vectorize interior & boundary df_j = exp(j * (-dR*dt)) in pairs (idx = 0, 2, ...; 1-branch!)
    a.movz(5, 0, 0)  # idx = 0 (W >= 3 so always >= 1 iter)
    a.dup_2d_lane(28, 14, 0)   # v28 = [-dR*dt, -dR*dt] (preserved across _exp_2d!)
    a.label("_st_s1_dfj")
    a.sub_reg(6, 5, 23)        # j0 = idx - jmax
    a.add_imm(7, 6, 1)         # j1 = j0 + 1
    a.scvtf_d_x(0, 6)
    a.scvtf_d_x(1, 7)
    a.ins_d_lane(0, 1, 1, 0)
    a.fmul_2d(0, 0, 28)
    a.bl("_exp_2d")
    a.add_reg(8, 12, 5, lsl=3)
    a.str_q(0, 8, 0)
    a.add_imm(5, 5, 2)
    a.cmp_reg(5, 24)
    a.b_cond("lo", "_st_s1_dfj")

    # Compute pu, pm, pd, min_prob, and dpu/dpm/dpd = p * df_j
    # Vectorize interior idx = 1 .. W-2 in .2d (1-branch!), then boundary idx = 0 and W-1!
    a.label("_st_s1_probs")
    emit_ld_const(a, 24, c.c_1_6)
    emit_ld_const(a, 25, c.c_2_3)
    emit_ld_const(a, 26, c.half)
    a.dup_2d_lane(27, 12, 0)   # [M, M]
    emit_ld_const(a, 28, c.one)  # min_prob_vec = [1.0, 1.0]

    a.movz(5, 1, 0)
    a.sub_imm(6, 24, 1)  # W - 1
    a.sub_imm(7, 6, 1)   # W - 2 (loop while idx < W - 2, i.e. idx + 1 < W - 1)
    a.cmp_reg(5, 7)
    a.b_cond("hs", "_st_s1_int_tail")
    a.label("_st_s1_int")
    a.sub_reg(8, 5, 23)
    a.add_imm(9, 8, 1)
    a.scvtf_d_x(0, 8)
    a.scvtf_d_x(1, 9)
    a.ins_d_lane(0, 1, 1, 0)
    a.fmul_2d(0, 0, 27)        # jm
    a.fmul_2d(1, 0, 0)         # jm2
    a.fadd_2d(2, 1, 0)
    a.mov_16b(3, 24)
    a.fmla_2d(3, 2, 26)        # pu
    a.fsub_2d(4, 25, 1)        # pm
    a.fsub_2d(2, 1, 0)
    a.mov_16b(5, 24)
    a.fmla_2d(5, 2, 26)        # pd
    a.fmin_2d(28, 28, 3)
    a.fmin_2d(28, 28, 4)
    a.fmin_2d(28, 28, 5)
    a.add_reg(10, 12, 5, lsl=3)
    a.ldr_q(6, 10, 0)          # df_j
    a.fmul_2d(3, 3, 6)
    a.fmul_2d(4, 4, 6)
    a.fmul_2d(5, 5, 6)
    a.add_reg(10, 25, 5, lsl=3)
    a.str_q(3, 10, 0)
    a.add_reg(10, 26, 5, lsl=3)
    a.str_q(4, 10, 0)
    a.add_reg(10, 27, 5, lsl=3)
    a.str_q(5, 10, 0)
    a.add_imm(5, 5, 2)
    a.cmp_reg(5, 7)
    a.b_cond("lo", "_st_s1_int")

    a.label("_st_s1_int_tail")
    a.cmp_reg(5, 6)
    a.b_cond("hs", "_st_s1_bounds")
    a.sub_reg(8, 5, 23)
    a.scvtf_d_x(0, 8)
    a.fmul_d(0, 0, 12)
    a.fmul_d(1, 0, 0)
    a.fadd_d(2, 1, 0)
    a.fmadd_d(3, 2, 26, 24)
    a.fsub_d(4, 25, 1)
    a.fsub_d(2, 1, 0)
    a.fmadd_d(5, 2, 26, 24)
    a.fmin_d(15, 15, 3)
    a.fmin_d(15, 15, 4)
    a.fmin_d(15, 15, 5)
    a.ldr_d_reg(6, 12, 5)
    a.fmul_d(3, 3, 6)
    a.fmul_d(4, 4, 6)
    a.fmul_d(5, 5, 6)
    a.str_d_reg(3, 25, 5)
    a.str_d_reg(4, 26, 5)
    a.str_d_reg(5, 27, 5)

    # Boundary idx = 0 (j = -jmax) and idx = W - 1 (j = +jmax)
    a.label("_st_s1_bounds")
    a.ins_d_lane(0, 0, 28, 1)
    a.fmin_d(15, 15, 28)
    a.fmin_d(15, 15, 0)

    emit_ld_const_d(a, 16, c.c_neg1_3)
    emit_ld_const_d(a, 17, c.c_7_6)
    emit_ld_const_d(a, 18, c.two)
    emit_ld_const_d(a, 19, c.three)

    # idx = 0 (j = -jmax)
    a.neg(8, 23)
    a.scvtf_d_x(0, 8)
    a.fmul_d(0, 0, 12)
    a.fmul_d(1, 0, 0)
    a.fsub_d(2, 1, 0)
    a.fmadd_d(3, 2, 26, 24)   # pu
    a.fsub_d(4, 16, 1)
    a.fmadd_d(4, 18, 0, 4)    # pm = -1/3 - jm2 + 2*jm
    a.fmsub_d(5, 19, 0, 1)    # jm2 - 3*jm
    a.fmadd_d(5, 5, 26, 17)   # pd = 7/6 + 0.5*(jm2 - 3*jm)
    a.fmin_d(15, 15, 3)
    a.fmin_d(15, 15, 4)
    a.fmin_d(15, 15, 5)
    a.ldr_d(6, 12, 0)
    a.fmul_d(3, 3, 6)
    a.fmul_d(4, 4, 6)
    a.fmul_d(5, 5, 6)
    a.str_d(3, 25, 0)
    a.str_d(4, 26, 0)
    a.str_d(5, 27, 0)

    # idx = W - 1 (j = +jmax)
    a.scvtf_d_x(0, 23)
    a.fmul_d(0, 0, 12)
    a.fmul_d(1, 0, 0)
    a.fmadd_d(3, 19, 0, 1)
    a.fmadd_d(3, 3, 26, 17)   # pu
    a.fsub_d(4, 16, 1)
    a.fmsub_d(4, 18, 0, 4)    # pm = -1/3 - jm2 - 2*jm
    a.fadd_d(5, 1, 0)
    a.fmadd_d(5, 5, 26, 24)   # pd
    a.fmin_d(15, 15, 3)
    a.fmin_d(15, 15, 4)
    a.fmin_d(15, 15, 5)
    a.ldr_d_reg(6, 12, 6)     # x6 = W - 1
    a.fmul_d(3, 3, 6)
    a.fmul_d(4, 4, 6)
    a.fmul_d(5, 5, 6)
    a.str_d_reg(3, 25, 6)
    a.str_d_reg(4, 26, 6)
    a.str_d_reg(5, 27, 6)
    a.str_d(15, SP, 72)       # save min_prob

    # -----------------------------------------------------------------------
    # Stage 2: Arrow-Debreu Forward Induction (Zero-Conflict NEON GATHER + Fused S_m/zsum!)
    # -----------------------------------------------------------------------
    emit_add_large(a, 8, 21, WK_OFF_Q0)       # x8 = Qcur
    emit_add_large(a, 9, 21, WK_OFF_Q1)       # x9 = Qnext
    emit_add_large(a, 10, 21, WK_OFF_DFALPHA) # x10 = df_alpha

    # Zero Qcur[-2..W+1] and Qnext[-2..W+1] once via 32B stp_q + movi.2d #0 (1-branch!)
    a.movi_2d_zero(0)
    a.stur_q(0, 8, -16)
    a.stur_q(0, 9, -16)
    a.mov_reg(5, 8)
    a.mov_reg(6, 9)
    a.add_imm(7, 24, 2)
    a.label("_st_s2_zero")
    a.stp_q(0, 0, 5, 32, "post")
    a.stp_q(0, 0, 6, 32, "post")
    a.subs_imm(7, 7, 4)
    a.b_cond("gt", "_st_s2_zero")

    emit_ld_const_d(a, 1, c.one)
    a.str_d_reg(1, 8, 23)     # Qcur[jmax] = 1.0
    a.fmov_d(14, 1)           # d14 = S_m (at m=0: Qcur[jmax]*df_j[jmax] = 1.0 * 1.0 = 1.0!)
    a.movi_2d_zero(15)        # d15 = max_zcb_err = 0.0

    a.movz(11, 0, 0)          # x11 = m = 0
    a.ldr_x(13, SP, 40)       # x13 = N
    a.ldr_x(14, SP, 16)       # x14 = P_M

    a.label("_st_s2_m_loop")
    # dfa = P_M[m+1] / S_m
    a.add_imm(5, 11, 1)
    a.ldr_d_reg(0, 14, 5)     # d0 = P_M[m+1]
    a.fdiv_d(1, 0, 14)        # d1 = dfa
    a.str_d_reg(1, 10, 11)    # df_alpha[m] = dfa
    a.dup_2d_lane(31, 1, 0)   # v31 = [dfa, dfa]

    # lim_n = min(m+1, jmax), lo_n = jmax - lim_n, hi_n = jmax + lim_n
    a.cmp_reg(5, 23)
    a.csel(6, 5, 23, "lo")    # x6 = lim_n
    a.sub_reg(7, 23, 6)       # x7 = lo_n
    a.add_reg(15, 23, 6)      # x15 = hi_n

    # Setup running byte pointers BEFORE branch so both paths share them cleanly
    a.mov_reg(4, 7)           # idx = lo_n
    a.lsl_imm(3, 4, 3)        # idx * 8
    a.add_reg(0, 8, 3)
    a.sub_imm(0, 0, 8)        # x0  = &Qcur[idx - 1]
    a.add_reg(1, 9, 3)        # x1  = &Qnext[idx]
    a.add_reg(2, 25, 3)
    a.sub_imm(2, 2, 8)        # x2  = &dpu[idx - 1]
    a.add_reg(6, 26, 3)       # x6  = &dpm[idx]
    a.add_reg(7, 27, 3)
    a.add_imm(7, 7, 8)        # x7  = &dpd[idx + 1]
    a.add_reg(16, 12, 3)      # x16 = &df_j[idx]

    # If m >= jmax: save Qcur[0] (d29) & Qcur[W-1] (d30), zero Qcur[W-1], and set
    # v16 = [0, 0] directly (avoiding str_d Qcur[0] -> ldr_q [Qcur[-1], Qcur[0]] STL stall!).
    a.cmp_reg(11, 23)
    a.b_cond("lo", "_st_s2_no_bnd")
    a.ldr_d(29, 8, 0)
    a.sub_imm(5, 24, 1)
    a.ldr_d_reg(30, 8, 5)
    a.movi_2d_zero(16)
    a.str_d_reg(16, 8, 5)
    a.b("_st_s2_gather_prep")

    a.label("_st_s2_no_bnd")
    a.ldr_q(16, 0, 0)         # v16 = [Qcur[idx-1], Qcur[idx]]

    a.label("_st_s2_gather_prep")
    # Vectorized gather over idx = lo_n .. hi_n!
    # Qnext[idx] = dfa * (Qcur[idx-1]*dpu[idx-1] + Qcur[idx]*dpm[idx] + Qcur[idx+1]*dpd[idx+1])
    # Simultaneously accumulate vzsum (v27) and dual-accumulator vsm_next (v28, v14) in ONE pass!
    a.movi_2d_zero(27)        # vzsum
    a.movi_2d_zero(28)        # vsm_next_0
    a.movi_2d_zero(14)        # vsm_next_1 (breaks 2-FMA serial dependency!)

    a.sub_imm(3, 15, 3)       # x3 = hi_n - 3 (signed; loop while idx <= x3)
    a.cmp_reg(4, 3)
    a.b_cond("gt", "_st_s2_vec2")

    # 1-branch 4-node NEON sliding-window gather!
    a.label("_st_s2_vec4")
    # Sliding window over Qcur[idx-1 .. idx+4]:
    # v16 = [Q[i-1], Q[i]] (already loaded!)
    # Load v17 = [Q[i+1], Q[i+2]], v18 = [Q[i+3], Q[i+4]] in ONE ldp!
    a.ldp_q(17, 18, 0, 16)
    a.ext_16b(19, 16, 17, 8)  # [Q[i],   Q[i+1]]
    a.ext_16b(20, 17, 18, 8)  # [Q[i+2], Q[i+3]]

    # Load dpu[i-1..i+2], dpm[i..i+3], dpd[i+1..i+4] via 3 post-index LDPs!
    a.ldp_q(21, 22, 2, 32, "post")     # dpu[i-1..i], dpu[i+1..i+2]
    a.ldp_q(23, 24, 6, 32, "post")     # dpm[i..i+1], dpm[i+2..i+3]
    a.ldp_q(25, 26, 7, 32, "post")     # dpd[i+1..i+2], dpd[i+3..i+4]

    # Lane 0 (nodes i, i+1):
    a.fmul_2d(4, 16, 21)      # Q[i-1..i] * dpu[i-1..i]
    a.fmla_2d(4, 19, 23)      # + Q[i..i+1] * dpm[i..i+1]
    a.fmla_2d(4, 17, 25)      # + Q[i+1..i+2] * dpd[i+1..i+2]
    a.fmul_2d(4, 4, 31)       # * dfa

    # Lane 1 (nodes i+2, i+3):
    a.fmul_2d(5, 17, 22)      # Q[i+1..i+2] * dpu[i+1..i+2]
    a.fmla_2d(5, 20, 24)      # + Q[i+2..i+3] * dpm[i+2..i+3]
    a.fmla_2d(5, 18, 26)      # + Q[i+3..i+4] * dpd[i+3..i+4]
    a.fmul_2d(5, 5, 31)       # * dfa

    a.stp_q(4, 5, 1, 32, "post")
    a.fadd_2d(3, 4, 5)
    a.fadd_2d(27, 27, 3)
    a.ldp_q(6, 7, 16, 32, "post")      # df_j[i..i+3]
    a.fmla_2d(28, 4, 6)
    a.fmla_2d(14, 5, 7)

    a.mov_16b(16, 18)         # carry [Q[i+3], Q[i+4]] -> next [Q[i'-1], Q[i']]!
    a.add_imm(0, 0, 32)
    a.add_imm(4, 4, 4)
    a.cmp_reg(4, 3)
    a.b_cond("le", "_st_s2_vec4")

    # Single 2-node NEON tail (no loop needed: at most 3 nodes remain after vec4!)
    a.label("_st_s2_vec2")
    a.add_imm(5, 4, 1)
    a.cmp_reg(5, 15)
    a.b_cond("gt", "_st_s2_reduce")
    a.ldr_q(17, 0, 16)        # [Q[i+1], Q[i+2]]
    a.ext_16b(19, 16, 17, 8)  # [Q[i],   Q[i+1]]
    a.ldr_q_post(21, 2, 16)   # dpu[i-1..i]
    a.ldr_q_post(23, 6, 16)   # dpm[i..i+1]
    a.ldr_q_post(25, 7, 16)   # dpd[i+1..i+2]
    a.fmul_2d(4, 16, 21)
    a.fmla_2d(4, 19, 23)
    a.fmla_2d(4, 17, 25)
    a.fmul_2d(4, 4, 31)
    a.str_q_post(4, 1, 16)
    a.fadd_2d(27, 27, 4)
    a.ldr_q_post(6, 16, 16)   # df_j[i..i+1]
    a.fmla_2d(28, 4, 6)
    a.add_imm(0, 0, 16)
    a.add_imm(4, 4, 2)

    # Horizontal-reduce vzsum (v27) and vsm_next (v28 + v14) + straight-line 0/1 scalar node!
    a.label("_st_s2_reduce")
    a.fadd_2d(28, 28, 14)
    a.faddp_d(27, 27)
    a.faddp_d(28, 28)
    a.cmp_reg(4, 15)
    a.b_cond("gt", "_st_s2_bound_fix")
    a.ldr_d(4, 0, 0)          # Qcur[idx-1]
    a.ldr_d(5, 0, 8)          # Qcur[idx]
    a.ldr_d(6, 0, 16)         # Qcur[idx+1]
    a.ldr_d(7, 2, 0)          # dpu[idx-1]
    a.fmul_d(4, 4, 7)
    a.ldr_d(7, 6, 0)          # dpm[idx]
    a.fmadd_d(4, 5, 7, 4)
    a.ldr_d(7, 7, 0)          # dpd[idx+1]
    a.fmadd_d(4, 6, 7, 4)
    a.fmul_d(4, 4, 31)
    a.str_d(4, 1, 0)
    a.fadd_d(27, 27, 4)
    a.ldr_d(7, 16, 0)         # df_j[idx]
    a.fmadd_d(28, 4, 7, 28)

    # Boundary fixup if m >= jmax: add contributions from saved Qcur[0] (d29) and Qcur[W-1] (d30).
    # Computes bot_sm/top_sm & bot_z/top_z in parallel with d27/d28 (cutting 6 serial FMAs on the
    # sm -> fdiv critical path to 1 fadd) and writes Qnext[1..2] & Qnext[W-3..W-2] as paired stp_d.
    a.label("_st_s2_bound_fix")
    a.cmp_reg(11, 23)
    a.b_cond("lo", "_st_s2_step_done")

    # Bottom boundary k = 0: w0 = Qcur[0] * dfa
    a.fmul_d(4, 29, 31)       # d4 = w0
    a.ldr_d(5, 25, 0)         # dpu[0]
    a.ldr_d(6, 26, 0)         # dpm[0]
    a.ldr_d(7, 27, 0)         # dpd[0]
    a.fmul_d(5, 4, 5)         # d5 = c2 (-> idx 2)
    a.fmul_d(6, 4, 6)         # d6 = c1 (-> idx 1)
    a.fmul_d(7, 4, 7)         # d7 = c0 (-> idx 0)

    a.ldp_d(16, 17, 9, 0)     # Qnext[0], Qnext[1]
    a.ldr_d(18, 9, 16)        # Qnext[2]
    a.fadd_d(16, 16, 7)
    a.fadd_d(17, 17, 6)
    a.fadd_d(18, 18, 5)
    a.str_d(16, 9, 0)
    a.stp_d(17, 18, 9, 8)     # paired 16B store to Qnext[1..2] (matches step m+1 ldr_q!)

    a.fadd_d(19, 5, 6)
    a.fadd_d(19, 19, 7)       # d19 = bot_z

    a.ldp_d(20, 21, 12, 0)    # df_j[0], df_j[1]
    a.ldr_d(22, 12, 16)       # df_j[2]
    a.fmul_d(20, 7, 20)
    a.fmadd_d(20, 6, 21, 20)
    a.fmadd_d(20, 5, 22, 20)  # d20 = bot_sm

    # Top boundary k = W - 1: wW = Qcur[W-1] * dfa
    a.sub_imm(3, 24, 1)       # W - 1
    a.sub_imm(4, 24, 3)       # W - 3 (>= 0 since W >= 3)
    a.add_reg(5, 9, 4, lsl=3) # &Qnext[W-3]
    a.add_reg(6, 12, 4, lsl=3)# &df_j[W-3]
    a.fmul_d(0, 30, 31)       # d0 = wW
    a.ldr_d_reg(1, 25, 3)     # dpu[W-1]
    a.ldr_d_reg(2, 26, 3)     # dpm[W-1]
    a.ldr_d_reg(3, 27, 3)     # dpd[W-1]
    a.fmul_d(1, 0, 1)         # d1 = t0 (-> W-1)
    a.fmul_d(2, 0, 2)         # d2 = t1 (-> W-2)
    a.fmul_d(3, 0, 3)         # d3 = t2 (-> W-3)

    a.ldp_d(16, 17, 5, 0)     # Qnext[W-3], Qnext[W-2]
    a.ldr_d(18, 5, 16)        # Qnext[W-1]
    a.fadd_d(16, 16, 3)
    a.fadd_d(17, 17, 2)
    a.fadd_d(18, 18, 1)
    a.stp_d(16, 17, 5, 0)     # paired 16B store to Qnext[W-3..W-2]
    a.str_d(18, 5, 16)

    a.fadd_d(21, 1, 2)
    a.fadd_d(21, 21, 3)       # d21 = top_z
    a.fadd_d(19, 19, 21)
    a.fadd_d(27, 27, 19)      # single fadd onto zsum

    a.ldp_d(22, 23, 6, 0)     # df_j[W-3], df_j[W-2]
    a.ldr_d(24, 6, 16)        # df_j[W-1]
    a.fmul_d(22, 3, 22)
    a.fmadd_d(22, 2, 23, 22)
    a.fmadd_d(22, 1, 24, 22)  # d22 = top_sm
    a.fadd_d(20, 20, 22)
    a.fadd_d(28, 28, 20)      # single fadd onto sm_next!

    a.label("_st_s2_step_done")
    # Update max_zcb_err = max(max_zcb_err, |zsum - P_M[m+1]|)
    a.add_imm(5, 11, 1)
    a.ldr_d_reg(0, 14, 5)
    a.fsub_d(0, 27, 0)
    a.fabs_d(0, 0)
    a.fmax_d(15, 15, 0)
    a.fmov_d(14, 28)          # S_{m+1} ready with ZERO extra pass!

    # Swap Qcur (x8) and Qnext (x9)
    a.mov_reg(3, 8)
    a.mov_reg(8, 9)
    a.mov_reg(9, 3)

    a.add_imm(11, 11, 1)
    a.cmp_reg(11, 13)
    a.b_cond("lo", "_st_s2_m_loop")

    a.str_d(15, SP, 80)       # save max_zcb_err

    # -----------------------------------------------------------------------
    # Stage 3: Backward Induction — 4-way (8-node) LDP + EXT.16B Sliding Window!
    # -----------------------------------------------------------------------
    emit_add_large(a, 8, 21, WK_OFF_V0)   # x8 = Vcur
    emit_add_large(a, 9, 21, WK_OFF_V1)   # x9 = Vnew
    emit_add_large(a, 11, 21, WK_OFF_B0)  # x11 = Bcur
    emit_add_large(a, 12, 21, WK_OFF_B1)  # x12 = Bnew
    # Note: x10 = df_alpha, x23 = jmax, x24 = W, x25 = dpu, x26 = dpm, x27 = dpd

    # Init m = N: Vcur[lo..hi] = 0.0, Bcur[lo..hi] = 1.0 + cpn[N]
    a.ldr_x(13, SP, 40)       # N
    a.ldr_x(14, SP, 24)       # cpn
    a.ldr_d_reg(1, 14, 13)    # cpn[N]
    emit_ld_const_d(a, 2, c.one)
    a.fadd_d(1, 1, 2)
    a.dup_2d_lane(1, 1, 0)    # [b_term, b_term]
    a.movi_2d_zero(0)
    a.cmp_reg(13, 23)
    a.csel(5, 13, 23, "lo")   # limN
    a.sub_reg(6, 23, 5)       # loN
    a.add_reg(7, 23, 5)       # hiN
    a.mov_reg(4, 6)
    a.label("_st_s3_init")
    a.add_reg(3, 8, 4, lsl=3)
    a.str_q(0, 3, 0)
    a.add_reg(3, 11, 4, lsl=3)
    a.str_q(1, 3, 0)
    a.add_imm(4, 4, 2)
    a.cmp_reg(4, 7)
    a.b_cond("ls", "_st_s3_init")

    a.str_x(XZR, SP, 88)      # ex_recorded = 0
    a.sub_imm(13, 13, 1)      # m = N - 1

    a.label("_st_s3_m_loop")
    # lim = min(m, jmax), lo = jmax - lim, hi = jmax + lim
    a.cmp_reg(13, 23)
    a.csel(5, 13, 23, "lo")
    a.sub_reg(6, 23, 5)       # x6 = lo
    a.add_reg(7, 23, 5)       # x7 = hi
    a.ldr_d_reg(0, 10, 13)    # dfa = df_alpha[m]
    a.dup_2d_lane(31, 0, 0)   # v31 = [dfa, dfa]

    # Interior range: ilo = max(lo, 1), ihi = min(hi, W - 2)
    a.movz(3, 1, 0)
    a.cmp_reg(6, 3)
    a.csel(14, 6, 3, "hi")    # x14 = ilo
    a.sub_imm(3, 24, 2)       # W - 2
    a.cmp_reg(7, 3)
    a.csel(15, 7, 3, "lo")    # x15 = ihi

    # Shift x0 = &Vcur[idx - 1], x1 = &Bcur[idx - 1] and init running dpu/dpm/dpd pointers
    # so vec8, vec2, and sc1 ALL share them with zero per-iter address math!
    a.lsl_imm(3, 14, 3)
    a.add_reg(0, 8, 3)
    a.sub_imm(0, 0, 8)        # &Vcur[idx - 1]
    a.add_reg(1, 11, 3)
    a.sub_imm(1, 1, 8)        # &Bcur[idx - 1]
    a.add_reg(2, 9, 3)        # &Vnew[idx]
    a.add_reg(4, 12, 3)       # &Bnew[idx]
    a.mov_reg(5, 14)          # x5 = idx = ilo
    a.add_reg(14, 25, 3)      # x14 = &dpu[idx]
    a.add_reg(16, 26, 3)      # x16 = &dpm[idx]
    a.add_reg(17, 27, 3)      # x17 = &dpd[idx]

    # If fewer than 2 interior nodes (e.g. m == 0), go straight to scalar node
    a.add_imm(3, 5, 1)
    a.cmp_reg(3, 15)
    a.b_cond("gt", "_st_s3_sc1")

    # Prime sliding window carry registers ONCE for BOTH vec8 and vec2:
    # v0 = [Vcur[idx-1], Vcur[idx]], v8 = [Bcur[idx-1], Bcur[idx]]
    a.ldr_q(0, 0, 0)
    a.ldr_q(8, 1, 0)

    # Check if at least 8 interior nodes exist (idx <= ihi - 7)
    a.sub_imm(3, 15, 7)
    a.cmp_reg(5, 3)
    a.b_cond("gt", "_st_s3_vec2_chk")

    a.label("_st_s3_vec8")
    # Load 4 non-overlapping Q vectors of Vcur (8 doubles: idx+1 .. idx+8) via 2 LDPs!
    a.ldp_q(1, 2, 0, 16)      # v1=[V[i+1],V[i+2]], v2=[V[i+3],V[i+4]]
    a.ldp_q(3, 4, 0, 48)      # v3=[V[i+5],V[i+6]], v4=[V[i+7],V[i+8]]
    # Synthesize 4 middle pairs via single-cycle zero-load EXT.16B!
    a.ext_16b(5, 0, 1, 8)     # [V[i],   V[i+1]]
    a.ext_16b(6, 1, 2, 8)     # [V[i+2], V[i+3]]
    a.ext_16b(7, 2, 3, 8)     # [V[i+4], V[i+5]]
    a.ext_16b(16, 3, 4, 8)    # [V[i+6], V[i+7]]

    # Load dpu[i..i+7] (2 parallel offset LDPs, zero pointer-update chain!) and start V accumulators
    a.ldp_q(21, 22, 14, 0)    # dpu[i..i+3]
    a.ldp_q(23, 24, 14, 32)   # dpu[i+4..i+7]
    a.add_imm(14, 14, 64)
    a.fmul_2d(17, 1, 21)      # V0 = dpu0 * V_up0
    a.fmul_2d(18, 2, 22)      # V1 = dpu1 * V_up1
    a.fmul_2d(19, 3, 23)      # V2 = dpu2 * V_up2
    a.fmul_2d(20, 4, 24)      # V3 = dpu3 * V_up3

    # Load Bcur[idx+1 .. idx+8] and start B accumulators in v25..v28 while dpu is STILL in v21..v24!
    a.ldp_q(9, 10, 1, 16)     # v9=[B[i+1],B[i+2]], v10=[B[i+3],B[i+4]]
    a.ldp_q(11, 12, 1, 48)    # v11=[B[i+5],B[i+6]], v12=[B[i+7],B[i+8]]
    a.fmul_2d(25, 9, 21)      # B0 = dpu0 * B_up0
    a.fmul_2d(26, 10, 22)     # B1 = dpu1 * B_up1
    a.fmul_2d(27, 11, 23)     # B2 = dpu2 * B_up2
    a.fmul_2d(28, 12, 24)     # B3 = dpu3 * B_up3

    # Load dpm[i..i+7] into v21..v24 and FMA into BOTH V and B!
    a.ldp_q(21, 22, 16, 0)
    a.ldp_q(23, 24, 16, 32)
    a.add_imm(16, 16, 64)
    a.fmla_2d(17, 5, 21)
    a.fmla_2d(18, 6, 22)
    a.fmla_2d(19, 7, 23)
    a.fmla_2d(20, 16, 24)
    # Synthesize B middle pairs using v5, v6, v7, v16 (now free!)
    a.ext_16b(5, 8, 9, 8)
    a.ext_16b(6, 9, 10, 8)
    a.ext_16b(7, 10, 11, 8)
    a.ext_16b(16, 11, 12, 8)
    a.fmla_2d(25, 5, 21)
    a.fmla_2d(26, 6, 22)
    a.fmla_2d(27, 7, 23)
    a.fmla_2d(28, 16, 24)

    # Load dpd[i..i+7] into v21..v24 and FMA into BOTH V and B!
    a.ldp_q(21, 22, 17, 0)
    a.ldp_q(23, 24, 17, 32)
    a.add_imm(17, 17, 64)
    a.fmla_2d(17, 0, 21)
    a.fmla_2d(18, 1, 22)
    a.fmla_2d(19, 2, 23)
    a.fmla_2d(20, 3, 24)
    a.fmla_2d(25, 8, 21)
    a.fmla_2d(26, 9, 22)
    a.fmla_2d(27, 10, 23)
    a.fmla_2d(28, 11, 24)

    # Scale by dfa (v31) and store 8 Vnew + 8 Bnew via parallel offset STPs!
    a.fmul_2d(17, 17, 31)
    a.fmul_2d(18, 18, 31)
    a.fmul_2d(19, 19, 31)
    a.fmul_2d(20, 20, 31)
    a.stp_q(17, 18, 2, 0)
    a.stp_q(19, 20, 2, 32)
    a.add_imm(2, 2, 64)

    a.fmul_2d(25, 25, 31)
    a.fmul_2d(26, 26, 31)
    a.fmul_2d(27, 27, 31)
    a.fmul_2d(28, 28, 31)
    a.stp_q(25, 26, 4, 0)
    a.stp_q(27, 28, 4, 32)
    a.add_imm(4, 4, 64)

    # Carry v4 -> v0, v12 -> v8 for next 8-node window (or 2-node tail)!
    a.mov_16b(0, 4)
    a.mov_16b(8, 12)
    a.add_imm(0, 0, 64)
    a.add_imm(1, 1, 64)
    a.add_imm(5, 5, 8)
    a.cmp_reg(5, 3)
    a.b_cond("le", "_st_s3_vec8")

    # 1-branch 2-node NEON tail reusing carried v0/v8 & advancing x14/x16/x17 pointers!
    a.label("_st_s3_vec2_chk")
    a.sub_imm(3, 15, 1)       # x3 = ihi - 1 (loop while idx <= x3)
    a.cmp_reg(5, 3)
    a.b_cond("gt", "_st_s3_sc1")
    a.label("_st_s3_vec2")
    a.ldr_q(2, 0, 16)         # v2 = [V[i+1], V[i+2]]
    a.ext_16b(1, 0, 2, 8)     # v1 = [V[i],   V[i+1]]
    a.ldr_q_post(3, 14, 16)   # dpu[i..i+1]
    a.ldr_q_post(4, 16, 16)   # dpm[i..i+1]
    a.ldr_q_post(5, 17, 16)   # dpd[i..i+1]
    a.fmul_2d(6, 2, 3)
    a.fmla_2d(6, 1, 4)
    a.fmla_2d(6, 0, 5)
    a.fmul_2d(6, 6, 31)
    a.str_q_post(6, 2, 16)
    a.mov_16b(0, 2)

    a.ldr_q(10, 1, 16)        # v10 = [B[i+1], B[i+2]]
    a.ext_16b(9, 8, 10, 8)    # v9  = [B[i],   B[i+1]]
    a.fmul_2d(6, 10, 3)
    a.fmla_2d(6, 9, 4)
    a.fmla_2d(6, 8, 5)
    a.fmul_2d(6, 6, 31)
    a.str_q_post(6, 4, 16)
    a.mov_16b(8, 10)

    a.add_imm(0, 0, 16)
    a.add_imm(1, 1, 16)
    a.add_imm(5, 5, 2)
    a.cmp_reg(5, 3)
    a.b_cond("le", "_st_s3_vec2")

    # Final 0 or 1 interior scalar node (x0 = &Vcur[idx-1], x1 = &Bcur[idx-1], x14/16/17 = dpu/m/d)
    a.label("_st_s3_sc1")
    a.cmp_reg(5, 15)
    a.b_cond("gt", "_st_s3_bounds")
    a.ldr_d(0, 0, 0)
    a.ldr_d(1, 0, 8)
    a.ldr_d(2, 0, 16)
    a.ldr_d(3, 14, 0)
    a.ldr_d(4, 16, 0)
    a.ldr_d(5, 17, 0)
    a.fmul_d(6, 2, 3)
    a.fmadd_d(6, 1, 4, 6)
    a.fmadd_d(6, 0, 5, 6)
    a.fmul_d(6, 6, 31)
    a.str_d(6, 2, 0)

    a.ldr_d(0, 1, 0)
    a.ldr_d(1, 1, 8)
    a.ldr_d(2, 1, 16)
    a.fmul_d(6, 2, 3)
    a.fmadd_d(6, 1, 4, 6)
    a.fmadd_d(6, 0, 5, 6)
    a.fmul_d(6, 6, 31)
    a.str_d(6, 4, 0)

    # Boundary nodes idx = 0 and idx = W - 1 (when lo == 0 / hi == W - 1)
    a.label("_st_s3_bounds")
    a.cbnz(6, "_st_s3_ex_chk")
    # idx = 0: children 2, 1, 0
    a.ldr_d(0, 25, 0)
    a.ldr_d(1, 26, 0)
    a.ldr_d(2, 27, 0)
    a.ldr_d(3, 8, 16)
    a.ldr_d(4, 8, 8)
    a.ldr_d(5, 8, 0)
    a.fmul_d(3, 3, 0)
    a.fmadd_d(3, 4, 1, 3)
    a.fmadd_d(3, 5, 2, 3)
    a.fmul_d(3, 3, 31)
    a.str_d(3, 9, 0)

    a.ldr_d(3, 11, 16)
    a.ldr_d(4, 11, 8)
    a.ldr_d(5, 11, 0)
    a.fmul_d(3, 3, 0)
    a.fmadd_d(3, 4, 1, 3)
    a.fmadd_d(3, 5, 2, 3)
    a.fmul_d(3, 3, 31)
    a.str_d(3, 12, 0)

    # idx = W - 1: children W-1, W-2, W-3
    a.sub_imm(3, 24, 1)
    a.sub_imm(4, 24, 2)
    a.sub_imm(5, 24, 3)
    a.ldr_d_reg(0, 25, 3)
    a.ldr_d_reg(1, 26, 3)
    a.ldr_d_reg(2, 27, 3)
    a.ldr_d_reg(16, 8, 3)
    a.ldr_d_reg(17, 8, 4)
    a.ldr_d_reg(18, 8, 5)
    a.fmul_d(16, 16, 0)
    a.fmadd_d(16, 17, 1, 16)
    a.fmadd_d(16, 18, 2, 16)
    a.fmul_d(16, 16, 31)
    a.str_d_reg(16, 9, 3)

    a.ldr_d_reg(16, 11, 3)
    a.ldr_d_reg(17, 11, 4)
    a.ldr_d_reg(18, 11, 5)
    a.fmul_d(16, 16, 0)
    a.fmadd_d(16, 17, 1, 16)
    a.fmadd_d(16, 18, 2, 16)
    a.fmul_d(16, 16, 31)
    a.str_d_reg(16, 12, 3)

    # Check exercise date ex_mask[m]
    a.label("_st_s3_ex_chk")
    a.ldr_x(14, SP, 32)       # ex_mask
    a.ldrb_reg(3, 14, 13)
    a.cbz(3, "_st_s3_cpn_chk")

    a.ldr_x(15, SP, 48)       # is_rec
    emit_ld_const_d(a, 1, c.one)
    a.movn(4, 0, 0)           # cross_idx = -1
    a.mov_reg(5, 6)           # idx = lo
    a.cbnz(15, "_st_s3_ex_rec")

    # Payer exercise: intr = 1.0 - Bnew[idx], record FIRST crossing & surplus d_curr = intr - V_cont
    a.label("_st_s3_ex_pay")
    a.ldr_d_reg(2, 12, 5)     # Bnew[idx]
    a.fsub_d(2, 1, 2)         # intr
    a.ldr_d_reg(3, 9, 5)      # Vnew[idx]
    a.fcmp_d(2, 3)
    a.b_cond("le", "_st_s3_ex_pay_n")
    a.str_d_reg(2, 9, 5)
    a.tbnz(4, 63, "_st_s3_ex_pay_set")
    a.b("_st_s3_ex_pay_n")
    a.label("_st_s3_ex_pay_set")
    a.mov_reg(4, 5)
    a.fsub_d(16, 2, 3)        # d_curr = intr - V_cont > 0
    a.label("_st_s3_ex_pay_n")
    a.add_imm(5, 5, 1)
    a.cmp_reg(5, 7)
    a.b_cond("ls", "_st_s3_ex_pay")
    a.b("_st_s3_ex_rec_bd")

    # Receiver exercise: intr = Bnew[idx] - 1.0, record LAST crossing & surplus d_curr = intr - V_cont
    a.label("_st_s3_ex_rec")
    a.ldr_d_reg(2, 12, 5)
    a.fsub_d(2, 2, 1)
    a.ldr_d_reg(3, 9, 5)
    a.fcmp_d(2, 3)
    a.b_cond("le", "_st_s3_ex_rec_n")
    a.str_d_reg(2, 9, 5)
    a.mov_reg(4, 5)
    a.fsub_d(16, 2, 3)        # d_curr = intr - V_cont > 0
    a.label("_st_s3_ex_rec_n")
    a.add_imm(5, 5, 1)
    a.cmp_reg(5, 7)
    a.b_cond("ls", "_st_s3_ex_rec")

    a.label("_st_s3_ex_rec_bd")
    a.ldr_x(3, SP, 88)        # ex_recorded
    a.cmp_imm(3, 16)
    a.b_cond("hs", "_st_s3_cpn_chk")
    # Sub-grid linearly interpolated early-exercise boundary r*(t_m) between exercising & continuing nodes
    a.tbnz(4, 63, "_st_s3_ex_zero")
    a.str_d(16, SP, 120)      # preserve d_curr across _ln_2d
    a.fmov_d(0, 31)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_ln_2d")
    a.fneg_d(0, 0)
    a.ldr_d(1, SP, 96)        # dt
    a.fdiv_d(0, 0, 1)         # d0 = alpha_m
    a.ldr_d(4, SP, 120)       # d4 = d_curr > 0
    emit_ld_const_d(a, 1, c.one)
    a.ldr_x(15, SP, 48)       # is_rec
    a.cbnz(15, "_st_s3_ex_interp_rec")

    # Payer: crossing between cross_idx - 1 (continue) and cross_idx (exercise)
    a.cmp_reg(4, 6)
    a.b_cond("le", "_st_s3_ex_no_interp")
    a.sub_imm(5, 4, 1)
    a.ldr_d_reg(5, 12, 5)     # Bnew[cross_idx - 1]
    a.fsub_d(5, 1, 5)         # intr_prev = 1 - Bnew
    a.ldr_d_reg(6, 9, 5)      # V_cont_prev = Vnew[cross_idx - 1]
    a.fsub_d(5, 5, 6)         # d_prev <= 0
    a.fsub_d(6, 4, 5)         # denom = d_curr - d_prev > 0
    a.fneg_d(7, 5)            # -d_prev >= 0
    a.fdiv_d(7, 7, 6)         # frac in [0, 1)
    a.sub_reg(5, 5, 23)       # (cross_idx - 1) - jmax
    a.scvtf_d_x(2, 5)
    a.fadd_d(2, 2, 7)         # j_star
    a.b("_st_s3_ex_calc_r")

    # Receiver: crossing between cross_idx (exercise) and cross_idx + 1 (continue)
    a.label("_st_s3_ex_interp_rec")
    a.cmp_reg(4, 7)
    a.b_cond("ge", "_st_s3_ex_no_interp")
    a.add_imm(5, 4, 1)
    a.ldr_d_reg(5, 12, 5)     # Bnew[cross_idx + 1]
    a.fsub_d(5, 5, 1)         # intr_next = Bnew - 1
    a.ldr_d_reg(6, 9, 5)      # V_cont_next = Vnew[cross_idx + 1]
    a.fsub_d(5, 5, 6)         # d_next <= 0
    a.fsub_d(6, 4, 5)         # denom = d_curr - d_next > 0
    a.fdiv_d(7, 4, 6)         # frac = d_curr / denom in (0, 1]
    a.sub_reg(5, 4, 23)       # cross_idx - jmax
    a.scvtf_d_x(2, 5)
    a.fadd_d(2, 2, 7)         # j_star
    a.b("_st_s3_ex_calc_r")

    a.label("_st_s3_ex_no_interp")
    a.sub_reg(5, 4, 23)       # cross_idx - jmax
    a.scvtf_d_x(2, 5)

    a.label("_st_s3_ex_calc_r")
    a.ldr_d(3, SP, 104)       # dR
    a.fmadd_d(0, 2, 3, 0)
    a.b("_st_s3_ex_store")
    a.label("_st_s3_ex_zero")
    emit_ld_const_d(a, 0, c.zero)
    a.label("_st_s3_ex_store")
    a.ldr_x(3, SP, 88)
    a.add_imm(5, SP, 128)
    a.str_d_reg(0, 5, 3)
    a.add_imm(3, 3, 1)
    a.str_x(3, SP, 88)

    # Check coupon payment: if m > 0 && cpn[m] != 0.0 -> Bnew[lo..hi] += cpn[m] (1-branch NEON .2d!)
    a.label("_st_s3_cpn_chk")
    a.cbz(13, "_st_s3_swap")
    a.ldr_x(14, SP, 24)       # cpn
    a.ldr_d_reg(0, 14, 13)
    a.fcmp_d_zero(0)
    a.b_cond("eq", "_st_s3_swap")
    a.dup_2d_lane(0, 0, 0)
    a.mov_reg(5, 6)
    a.add_reg(4, 12, 5, lsl=3)
    a.sub_imm(3, 7, 1)        # hi - 1 (hi >= jmax >= 1)
    a.cmp_reg(5, 3)
    a.b_cond("gt", "_st_s3_cpn_s")
    a.label("_st_s3_cpn_v")
    a.ldr_q(1, 4, 0)
    a.fadd_2d(1, 1, 0)
    a.str_q_post(1, 4, 16)
    a.add_imm(5, 5, 2)
    a.cmp_reg(5, 3)
    a.b_cond("le", "_st_s3_cpn_v")
    a.label("_st_s3_cpn_s")
    a.cmp_reg(5, 7)
    a.b_cond("gt", "_st_s3_swap")
    a.ldr_d(1, 4, 0)
    a.fadd_d(1, 1, 0)
    a.str_d(1, 4, 0)

    # Swap (Vcur, Vnew) and (Bcur, Bnew)
    a.label("_st_s3_swap")
    a.mov_reg(3, 8)
    a.mov_reg(8, 9)
    a.mov_reg(9, 3)
    a.mov_reg(3, 11)
    a.mov_reg(11, 12)
    a.mov_reg(12, 3)

    a.subs_imm(13, 13, 1)
    a.b_cond("ge", "_st_s3_m_loop")

    # Store HWTreeOut (192 bytes)
    a.ldr_d(14, SP, 112)      # notional
    a.ldr_d_reg(0, 8, 23)     # Vcur[jmax]
    a.fmul_d(0, 0, 14)
    a.str_d(0, 22, 0)         # price

    a.ldr_d_reg(1, 11, 23)    # Bcur[jmax]
    emit_ld_const_d(a, 2, c.one)
    a.ldr_x(3, SP, 48)        # is_rec
    a.cbnz(3, "_st_out_rec_pv")
    a.fsub_d(1, 2, 1)
    a.b("_st_out_pv_done")
    a.label("_st_out_rec_pv")
    a.fsub_d(1, 1, 2)
    a.label("_st_out_pv_done")
    a.fmul_d(1, 1, 14)
    a.str_d(1, 22, 8)         # swap_pv0

    a.ldr_d(0, SP, 80)
    a.str_d(0, 22, 16)        # max_zcb_err
    a.ldr_d(0, SP, 72)
    a.str_d(0, 22, 24)        # min_prob
    a.scvtf_d_x(0, 23)
    a.str_d(0, 22, 32)        # j_max_f64

    # alpha_0 = -ln(df_alpha[0]) / dt
    a.ldr_d(0, 10, 0)
    a.dup_2d_lane(0, 0, 0)
    a.bl("_ln_2d")
    a.fneg_d(0, 0)
    a.ldr_d(1, SP, 96)
    a.fdiv_d(0, 0, 1)
    a.str_d(0, 22, 40)        # alpha_0

    a.ldr_x(5, SP, 88)        # ex_recorded
    a.scvtf_d_x(0, 5)
    a.str_d(0, 22, 48)        # ex_count_f64

    # Zero ex_boundary[0..15] at out_ptr+64..184
    emit_ld_const(a, 0, c.zero)
    for off in range(64, 192, 16):
        a.str_q(0, 22, off)

    # Reverse ex_bounds_rev into chronological ex_boundary[0..ex_recorded-1]
    a.cbz(5, "_st_out_rstar0")
    a.add_imm(6, SP, 128)
    a.add_imm(7, 22, 64)
    a.movz(3, 0, 0)
    a.label("_st_out_ex_rev")
    a.sub_reg(4, 5, 3)
    a.sub_imm(4, 4, 1)
    a.ldr_d_reg(0, 6, 4)
    a.str_d_reg(0, 7, 3)
    a.add_imm(3, 3, 1)
    a.cmp_reg(3, 5)
    a.b_cond("lo", "_st_out_ex_rev")
    a.ldr_d(0, 22, 64)
    a.b("_st_out_rstar_store")
    a.label("_st_out_rstar0")
    emit_ld_const_d(a, 0, c.zero)
    a.label("_st_out_rstar_store")
    a.str_d(0, 22, 56)        # r_star_first

    a.ldr_x(6, SP, 0)         # task_stride
    a.add_reg(19, 19, 6)
    a.add_imm(22, 22, 192)
    a.subs_imm(20, 20, 1)
    a.b_cond("ne", "_st_task_loop")

    a.label("_st_done")
    a.add_imm(SP, SP, 256)
    a.ldp_q(14, 15, SP, 96)
    a.ldp_q(12, 13, SP, 64)
    a.ldp_q(10, 11, SP, 32)
    a.ldp_q(8, 9, SP, 128, "post")
    a.ldr_x(27, SP, 80)
    a.ldp_x(25, 26, SP, 64)
    a.ldp_x(23, 24, SP, 48)
    a.ldp_x(21, 22, SP, 32)
    a.ldp_x(19, 20, SP, 16)
    a.ldp_x(FP, LR, SP, 96, "post")
    a.ret()


# ---------------------------------------------------------------------------
# 5. Entry Point (_start): Hardened Syscalls, Private Copy, TOCTOU Aliasing Guard
# ---------------------------------------------------------------------------


def emit_entry(a: Asm, c: Consts) -> None:
    """LC_MAIN entry: x0 = argc, x1 = argv."""
    a.label("_start")
    a.adr_const_base(C_BASE)

    # Frame (512 bytes):
    # [0..159]:   struct stat64 st_in
    # [160..319]: struct stat64 st_out
    # [320]:      argv[1] (in_path)
    # [328]:      argv[2] (out_path)
    # [336]:      in_fd
    # [344]:      in_size
    # [352]:      in_buf
    # [360]:      out_total
    # [368]:      out_buf
    # [376]:      wk_buf
    # [384]:      out_payload_bytes
    # [392]:      t0
    # [400]:      t1
    # [408]:      out_fd
    a.sub_imm(SP, SP, 512)

    a.cmp_imm(0, 3)
    a.b_cond("ne", "_exit_argc")
    a.ldr_x(2, 1, 8)
    a.ldr_x(3, 1, 16)
    a.str_x(2, SP, 320)
    a.str_x(3, SP, 328)

    # open(in_path, O_RDONLY, 0)
    a.mov_reg(0, 2)
    a.movz(1, O_RDONLY, 0)
    a.movz(2, 0, 0)
    a.movz(16, SYS_OPEN, 0)
    a.svc()
    a.b_cond("cs", "_exit_open_in")
    a.str_x(0, SP, 336)  # in_fd

    # fstat64(in_fd, &st_in)
    a.mov_from_sp(1)
    a.movz(16, SYS_FSTAT64, 0)
    a.svc()
    a.b_cond("cs", "_exit_read_in")

    a.ldr_x(2, SP, STAT_OFF_SIZE)  # st_in.st_size
    a.cmp_imm(2, 64)
    a.b_cond("lt", "_exit_read_in")
    a.mov_imm64(3, HW_MAX_FILE_BYTES)
    a.cmp_reg(2, 3)
    a.b_cond("hi", "_exit_read_in")
    a.str_x(2, SP, 344)  # in_size

    # mmap(NULL, in_size, PROT_RW, MAP_PRIV_ANON, -1, 0) — Private Input Copy!
    a.movz(0, 0, 0)
    a.mov_reg(1, 2)
    a.movz(2, PROT_RW, 0)
    a.movz(3, MAP_PRIV_ANON, 0)
    a.movn(4, 0, 0)
    a.movz(5, 0, 0)
    a.movz(16, SYS_MMAP, 0)
    a.svc()
    a.b_cond("cs", "_exit_mmap")
    a.str_x(0, SP, 352)  # in_buf

    # read() loop into private MAP_ANON buffer
    a.mov_reg(19, 0)         # dst
    a.ldr_x(20, SP, 344)     # remaining
    a.ldr_x(21, SP, 336)     # in_fd
    a.label("_read_loop")
    a.cbz(20, "_read_done")
    a.mov_reg(0, 21)
    a.mov_reg(1, 19)
    a.mov_reg(2, 20)
    a.movz(16, SYS_READ, 0)
    a.svc()
    a.b_cond("cs", "_exit_read_in")
    a.cbz(0, "_exit_read_in")
    a.add_reg(19, 19, 0)
    a.sub_reg(20, 20, 0)
    a.b("_read_loop")

    a.label("_read_done")
    # Validate 64-byte HWInputHeader from private in_buf (x19)
    a.ldr_x(19, SP, 352)
    a.ldr_w(0, 19, 0)  # magic
    a.mov_imm64(1, HW_MAGIC_IN)
    a.cmp_reg(0, 1)
    a.b_cond("ne", "_exit_header")
    a.ldr_w(0, 19, 4)  # version
    a.cmp_imm(0, HW_VERSION)
    a.b_cond("ne", "_exit_header")
    a.ldr_w(20, 19, 8)   # mode
    a.ldr_w(21, 19, 12)  # flags
    a.ldr_w(22, 19, 16)  # n_analytic
    a.ldr_w(23, 19, 20)  # n_trees
    a.ldr_w(24, 19, 24)  # max_coupons
    a.ldr_w(25, 19, 28)  # max_steps
    a.ldr_w(26, 19, 32)  # reps
    a.ldr_w(0, 19, 36)   # reserved0
    a.cbnz(0, "_exit_header")
    a.ldr_x(0, 19, 48)   # reserved1
    a.cbnz(0, "_exit_header")
    a.ldr_x(0, 19, 56)   # reserved2
    a.cbnz(0, "_exit_header")

    a.cbz(26, "_exit_header")
    a.mov_imm64(1, HW_MAX_REPS)
    a.cmp_reg(26, 1)
    a.b_cond("hi", "_exit_header")

    # Compute expected_in (x2) and expected_out (x3) by mode
    a.cmp_imm(20, HW_MODE_PROBE)
    a.b_cond("eq", "_hdr_probe")
    a.cmp_imm(20, HW_MODE_ANALYTIC)
    a.b_cond("eq", "_hdr_analytic")
    a.cmp_imm(20, HW_MODE_TREE)
    a.b_cond("eq", "_hdr_tree")
    a.cmp_imm(20, HW_MODE_COMBINED)
    a.b_cond("eq", "_hdr_combined")
    a.b("_exit_header")

    a.label("_hdr_probe")
    a.cmp_imm(21, 3)
    a.b_cond("hi", "_exit_header")
    a.cbz(22, "_exit_header")
    a.mov_imm64(1, 65536)
    a.cmp_reg(22, 1)
    a.b_cond("hi", "_exit_header")
    a.cbnz(23, "_exit_header")
    a.lsl_imm(2, 22, 3)
    a.mov_reg(3, 2)
    a.b("_hdr_chk_sizes")

    a.label("_hdr_analytic")
    a.cbnz(21, "_exit_header")
    a.cbz(22, "_exit_header")
    a.cbnz(23, "_exit_header")
    a.cmp_imm(24, 2)
    a.b_cond("lo", "_exit_header")
    a.cmp_imm(24, HW_MAX_COUPONS)
    a.b_cond("hi", "_exit_header")
    a.tbnz(24, 0, "_exit_header")
    a.movz(5, 24, 0)
    a.madd(5, 24, 5, XZR)
    a.add_imm(5, 5, 64)
    a.mul(2, 22, 5)
    a.lsl_imm(3, 22, 5)  # 32 * n_analytic
    a.b("_hdr_chk_sizes")

    a.label("_hdr_tree")
    a.cbnz(21, "_exit_header")
    a.cbnz(22, "_exit_header")
    a.cbz(23, "_exit_header")
    a.cmp_imm(25, 2)
    a.b_cond("lo", "_exit_header")
    a.cmp_imm(25, HW_MAX_STEPS)
    a.b_cond("hi", "_exit_header")
    # tree_stride = 64 + 16*d_stride + mask_bytes
    a.add_imm(5, 25, 2)
    a.lsr_imm(5, 5, 1)
    a.lsl_imm(5, 5, 1)
    a.add_imm(6, 25, 16)
    a.lsr_imm(6, 6, 4)
    a.lsl_imm(6, 6, 4)
    a.add_imm(6, 6, 64)
    a.add_reg(6, 6, 5, lsl=4)
    a.mul(2, 23, 6)
    a.movz(5, 192, 0)
    a.mul(3, 23, 5)
    a.b("_hdr_chk_sizes")

    a.label("_hdr_combined")
    a.cbnz(21, "_exit_header")
    a.cbz(22, "_exit_header")
    a.cbz(23, "_exit_header")
    a.cmp_imm(24, 2)
    a.b_cond("lo", "_exit_header")
    a.cmp_imm(24, HW_MAX_COUPONS)
    a.b_cond("hi", "_exit_header")
    a.tbnz(24, 0, "_exit_header")
    a.cmp_imm(25, 2)
    a.b_cond("lo", "_exit_header")
    a.cmp_imm(25, HW_MAX_STEPS)
    a.b_cond("hi", "_exit_header")
    a.movz(5, 24, 0)
    a.madd(5, 24, 5, XZR)
    a.add_imm(5, 5, 64)
    a.mul(2, 22, 5)
    a.add_imm(5, 25, 2)
    a.lsr_imm(5, 5, 1)
    a.lsl_imm(5, 5, 1)
    a.add_imm(6, 25, 16)
    a.lsr_imm(6, 6, 4)
    a.lsl_imm(6, 6, 4)
    a.add_imm(6, 6, 64)
    a.add_reg(6, 6, 5, lsl=4)
    a.madd(2, 23, 6, 2)
    a.lsl_imm(3, 22, 5)
    a.movz(5, 192, 0)
    a.madd(3, 23, 5, 3)

    a.label("_hdr_chk_sizes")
    a.ldr_x(4, 19, 40)  # payload_bytes
    a.cmp_reg(4, 2)
    a.b_cond("ne", "_exit_header")
    a.add_imm(4, 2, 64)
    a.ldr_x(5, SP, 344)  # in_size
    a.cmp_reg(5, 4)
    a.b_cond("ne", "_exit_header")
    a.str_x(3, SP, 384)  # out_payload_bytes
    a.add_imm(4, 3, 64)
    a.str_x(4, SP, 360)  # out_total

    # Validate payload inputs (IEEE-754 0x7FF + domain rules)
    a.cmp_imm(20, HW_MODE_PROBE)
    a.b_cond("ne", "_val_nonprobe")
    a.add_imm(0, 19, 64)
    a.mov_reg(1, 22)
    a.bl("_check_finite")
    a.cbz(0, "_exit_nonfin_in")
    a.b("_alloc_buffers")

    a.label("_val_nonprobe")
    a.cmp_imm(20, HW_MODE_TREE)
    a.b_cond("eq", "_val_do_tree")
    a.add_imm(0, 19, 64)
    a.mov_reg(1, 22)
    a.mov_reg(2, 24)
    a.bl("_val_analytic")
    a.cbnz(0, "_exit_code_x0")
    a.cmp_imm(20, HW_MODE_ANALYTIC)
    a.b_cond("eq", "_alloc_buffers")

    a.label("_val_do_tree")
    a.add_imm(0, 19, 64)
    a.cmp_imm(20, HW_MODE_COMBINED)
    a.b_cond("ne", "_val_tree_call")
    a.movz(5, 24, 0)
    a.madd(5, 24, 5, XZR)
    a.add_imm(5, 5, 64)
    a.madd(0, 22, 5, 0)
    a.label("_val_tree_call")
    a.mov_reg(1, 23)
    a.mov_reg(2, 25)
    a.bl("_val_tree")
    a.cbnz(0, "_exit_code_x0")

    # Allocate out_buf and workspace (512 KiB) via MAP_PRIVATE | MAP_ANON
    a.label("_alloc_buffers")
    a.movz(0, 0, 0)
    a.ldr_x(1, SP, 360)
    a.movz(2, PROT_RW, 0)
    a.movz(3, MAP_PRIV_ANON, 0)
    a.movn(4, 0, 0)
    a.movz(5, 0, 0)
    a.movz(16, SYS_MMAP, 0)
    a.svc()
    a.b_cond("cs", "_exit_mmap")
    a.str_x(0, SP, 368)  # out_buf

    a.movz(0, 0, 0)
    a.mov_imm64(1, WK_TOTAL_BYTES)
    a.movz(2, PROT_RW, 0)
    a.movz(3, MAP_PRIV_ANON, 0)
    a.movn(4, 0, 0)
    a.movz(5, 0, 0)
    a.movz(16, SYS_MMAP, 0)
    a.svc()
    a.b_cond("cs", "_exit_mmap")
    a.str_x(0, SP, 376)  # wk_buf

    # Pre-touch out_buf & wk_buf pages before CNTVCT_EL0 (identical to C baselines!)
    a.ldr_x(1, SP, 368)
    a.ldr_x(2, SP, 360)
    a.movz(3, 0, 0)
    a.label("_touch_out")
    a.str_x(XZR, 1, 0)
    a.add_imm(1, 1, 1, shift12=True)
    a.add_imm(3, 3, 1, shift12=True)
    a.cmp_reg(3, 2)
    a.b_cond("lo", "_touch_out")

    a.ldr_x(1, SP, 376)
    a.mov_imm64(2, WK_TOTAL_BYTES)
    a.movz(3, 0, 0)
    a.label("_touch_wk")
    a.str_x(XZR, 1, 0)
    a.add_imm(1, 1, 1, shift12=True)
    a.add_imm(3, 3, 1, shift12=True)
    a.cmp_reg(3, 2)
    a.b_cond("lo", "_touch_wk")

    # Timed compute region: ISB + MRS CNTVCT_EL0
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, SP, 392)

    a.mov_reg(27, 26)  # rep_counter = reps
    a.label("_rep_loop")
    a.cmp_imm(20, HW_MODE_PROBE)
    a.b_cond("eq", "_run_probe")
    a.cmp_imm(20, HW_MODE_ANALYTIC)
    a.b_cond("eq", "_run_analytic")
    a.cmp_imm(20, HW_MODE_TREE)
    a.b_cond("eq", "_run_tree")

    # Combined mode (3)
    a.add_imm(0, 19, 64)
    a.mov_reg(1, 22)
    a.mov_reg(2, 24)
    a.ldr_x(3, SP, 368)
    a.add_imm(3, 3, 64)
    a.ldr_x(4, SP, 376)
    emit_add_large(a, 4, 4, WK_OFF_ANALYTIC_SCRATCH)
    a.bl("_solve_analytic")
    a.cbnz(0, "_exit_code_x0")

    a.add_imm(0, 19, 64)
    a.movz(5, 24, 0)
    a.madd(5, 24, 5, XZR)
    a.add_imm(5, 5, 64)
    a.madd(0, 22, 5, 0)
    a.mov_reg(1, 23)
    a.mov_reg(2, 25)
    a.ldr_x(3, SP, 376)
    a.ldr_x(4, SP, 368)
    a.add_imm(4, 4, 64)
    a.add_reg(4, 4, 22, lsl=5)
    a.bl("_solve_tree")
    a.b("_rep_next")

    a.label("_run_analytic")
    a.add_imm(0, 19, 64)
    a.mov_reg(1, 22)
    a.mov_reg(2, 24)
    a.ldr_x(3, SP, 368)
    a.add_imm(3, 3, 64)
    a.ldr_x(4, SP, 376)
    emit_add_large(a, 4, 4, WK_OFF_ANALYTIC_SCRATCH)
    a.bl("_solve_analytic")
    a.cbnz(0, "_exit_code_x0")
    a.b("_rep_next")

    a.label("_run_tree")
    a.add_imm(0, 19, 64)
    a.mov_reg(1, 23)
    a.mov_reg(2, 25)
    a.ldr_x(3, SP, 376)
    a.ldr_x(4, SP, 368)
    a.add_imm(4, 4, 64)
    a.bl("_solve_tree")
    a.b("_rep_next")

    # Direct Math Probe (mode=99): flags 0=_ln_2d, 1=_exp_2d, 2=_erfc_2d, 3=_phi_2d
    a.label("_run_probe")
    a.add_imm(9, 19, 64)
    a.ldr_x(10, SP, 368)
    a.add_imm(10, 10, 64)
    a.movz(11, 0, 0)
    a.sub_imm(12, 22, 1)      # n_analytic - 1
    a.cmp_reg(11, 12)
    a.b_cond("hs", "_probe_v1")
    a.label("_probe_v2")
    a.ldr_q_post(0, 9, 16)
    a.cmp_imm(21, 0)
    a.b_cond("eq", "_pr_ln")
    a.cmp_imm(21, 1)
    a.b_cond("eq", "_pr_exp")
    a.cmp_imm(21, 2)
    a.b_cond("eq", "_pr_erfc")
    a.bl("_phi_2d")
    a.b("_pr_st2")
    a.label("_pr_ln")
    a.bl("_ln_2d")
    a.b("_pr_st2")
    a.label("_pr_exp")
    a.bl("_exp_2d")
    a.b("_pr_st2")
    a.label("_pr_erfc")
    a.bl("_erfc_2d")
    a.label("_pr_st2")
    a.str_q_post(0, 10, 16)
    a.add_imm(11, 11, 2)
    a.cmp_reg(11, 12)
    a.b_cond("lo", "_probe_v2")

    a.label("_probe_v1")
    a.cmp_reg(11, 22)
    a.b_cond("hs", "_rep_next")
    a.ldr_d(0, 9, 0)
    a.dup_2d_lane(0, 0, 0)
    a.cmp_imm(21, 0)
    a.b_cond("eq", "_pr1_ln")
    a.cmp_imm(21, 1)
    a.b_cond("eq", "_pr1_exp")
    a.cmp_imm(21, 2)
    a.b_cond("eq", "_pr1_erfc")
    a.bl("_phi_2d")
    a.b("_pr1_st")
    a.label("_pr1_ln")
    a.bl("_ln_2d")
    a.b("_pr1_st")
    a.label("_pr1_exp")
    a.bl("_exp_2d")
    a.b("_pr1_st")
    a.label("_pr1_erfc")
    a.bl("_erfc_2d")
    a.label("_pr1_st")
    a.str_d(0, 10, 0)

    a.label("_rep_next")
    a.subs_imm(27, 27, 1)
    a.b_cond("ne", "_rep_loop")

    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, SP, 400)

    # Post-compute output finiteness guard (IEEE-754 0x7FF on EVERY output double!)
    a.ldr_x(0, SP, 368)
    a.add_imm(0, 0, 64)
    a.ldr_x(1, SP, 384)
    a.lsr_imm(1, 1, 3)  # out_payload_bytes / 8
    a.bl("_check_finite")
    a.cbz(0, "_exit_nonfin_out")

    # Populate 64-byte HWOutputHeader
    a.ldr_x(9, SP, 368)
    a.mov_imm64(0, HW_MAGIC_OUT)
    a.str_w(0, 9, 0)
    a.movz(0, HW_VERSION, 0)
    a.str_w(0, 9, 4)
    a.str_w(20, 9, 8)
    a.str_w(22, 9, 12)
    a.str_w(23, 9, 16)
    a.str_w(26, 9, 20)
    a.ldr_x(0, SP, 392)
    a.ldr_x(1, SP, 400)
    a.sub_reg(1, 1, 0)
    a.str_x(1, 9, 24)
    a.mrs_cntfrq(2)
    a.str_x(2, 9, 32)
    a.ldr_x(3, SP, 384)
    a.str_x(3, 9, 40)
    a.str_x(XZR, 9, 48)
    a.str_x(XZR, 9, 56)

    # TOCTOU-Free Aliasing Guard:
    # 1. open(out_path, O_WRONLY | O_CREAT, 0644) — NO O_TRUNC!
    a.ldr_x(0, SP, 328)
    a.movz(1, O_WRONLY_CREAT, 0)
    a.movz(2, 0o644, 0)
    a.movz(16, SYS_OPEN, 0)
    a.svc()
    a.b_cond("cs", "_exit_out_io")
    a.str_x(0, SP, 408)  # out_fd

    # 2. fstat64(out_fd, &st_out) fail-closed
    a.add_imm(1, SP, 160)
    a.movz(16, SYS_FSTAT64, 0)
    a.svc()
    a.b_cond("cs", "_exit_out_io_close")

    # 3. Compare (st_in.st_dev, st_in.st_ino) vs (st_out.st_dev, st_out.st_ino)
    a.ldr_w(2, SP, STAT_OFF_DEV)
    a.ldr_w(3, SP, 160 + STAT_OFF_DEV)
    a.cmp_reg(2, 3, is64=False)
    a.b_cond("ne", "_alias_ok")
    a.ldr_x(2, SP, STAT_OFF_INO)
    a.ldr_x(3, SP, 160 + STAT_OFF_INO)
    a.cmp_reg(2, 3)
    a.b_cond("eq", "_exit_alias")

    # 4. ONLY AFTER aliasing check passes: ftruncate(out_fd, 0)
    a.label("_alias_ok")
    a.ldr_x(0, SP, 408)
    a.movz(1, 0, 0)
    a.movz(16, SYS_FTRUNCATE, 0)
    a.svc()
    a.b_cond("cs", "_exit_out_io_close")

    # 5. Short-write-safe write() loop
    a.ldr_x(19, SP, 368)
    a.ldr_x(20, SP, 360)
    a.ldr_x(21, SP, 408)
    a.label("_write_loop")
    a.cbz(20, "_write_done")
    a.mov_reg(0, 21)
    a.mov_reg(1, 19)
    a.mov_reg(2, 20)
    a.movz(16, SYS_WRITE, 0)
    a.svc()
    a.b_cond("cs", "_exit_out_io_close")
    a.cbz(0, "_exit_out_io_close")
    a.add_reg(19, 19, 0)
    a.sub_reg(20, 20, 0)
    a.b("_write_loop")

    # 6. Check SYS_CLOSE return code on out_fd!
    a.label("_write_done")
    a.ldr_x(0, SP, 408)
    a.movz(16, SYS_CLOSE, 0)
    a.svc()
    a.b_cond("cs", "_exit_out_io")
    a.cbnz(0, "_exit_out_io")

    a.ldr_x(0, SP, 336)
    a.movz(16, SYS_CLOSE, 0)
    a.svc()
    a.b_cond("cs", "_exit_read_in")
    a.cbnz(0, "_exit_read_in")

    a.movz(0, HW_OK, 0)
    a.movz(16, SYS_EXIT, 0)
    a.svc()

    # Error exit stubs
    for lbl, code in [
        ("_exit_argc", HW_ERR_ARGC),
        ("_exit_open_in", HW_ERR_OPEN_IN),
        ("_exit_read_in", HW_ERR_READ_IN),
        ("_exit_header", HW_ERR_HEADER),
        ("_exit_nonfin_in", HW_ERR_NONFIN_IN),
        ("_exit_mmap", HW_ERR_MMAP),
        ("_exit_out_io", HW_ERR_OUTPUT_IO),
        ("_exit_nonfin_out", HW_ERR_NONFIN_OUT),
    ]:
        a.label(lbl)
        a.movz(0, code, 0)
        a.movz(16, SYS_EXIT, 0)
        a.svc()

    a.label("_exit_alias")
    a.ldr_x(0, SP, 408)
    a.movz(16, SYS_CLOSE, 0)
    a.svc()
    a.movz(0, HW_ERR_ALIAS, 0)
    a.movz(16, SYS_EXIT, 0)
    a.svc()

    a.label("_exit_out_io_close")
    a.ldr_x(0, SP, 408)
    a.movz(16, SYS_CLOSE, 0)
    a.svc()
    a.movz(0, HW_ERR_OUTPUT_IO, 0)
    a.movz(16, SYS_EXIT, 0)
    a.svc()

    a.label("_exit_code_x0")
    a.movz(16, SYS_EXIT, 0)
    a.svc()


def build() -> dict[str, int]:
    a = Asm()
    c = Consts(a)
    # Entry point MUST be at offset 0 of __text!
    emit_entry(a, c)
    emit_check_finite_array(a)
    emit_exp_2d(a, c)
    emit_ln_2d(a, c)
    emit_erfc_2d(a, c)
    emit_phi_2d(a, c)
    emit_validate_analytic(a, c)
    emit_validate_tree(a, c)
    emit_solve_analytic_batch_clean(a, c)
    emit_solve_tree_batch(a, c)

    out_path = ROOT / "dist" / "hullwhite_arm64"
    stats = a.link_and_emit_macho(out_path)

    # Audit disassembly right after build (including operand-aware sp / xzr / wzr hygiene)
    dis = subprocess.run(
        ["objdump", "-d", str(out_path)], capture_output=True, text=True, check=True
    ).stdout
    lines = dis.splitlines()
    neon_count = sum(1 for ln in lines if (".2d" in ln or ".16b" in ln))
    bad_udf = [ln for ln in lines if "\tudf" in ln or "<unknown>" in ln]
    bad_x18 = [ln for ln in lines if re.search(r"\b[xw]18\b", ln)]
    bad_r31: list[str] = []
    insn_re = re.compile(r"^[0-9a-f]+:\s+[0-9a-f]{8}\s+(\S+)\s*(.*)$")
    sp_base_ops = {"ldr", "str", "ldp", "stp", "ldur", "stur", "ldrb", "strb"}
    sp_arith_ops = {"add", "sub", "mov"}
    zr_store_ops = {"str", "stp", "stur", "strb"}
    for ln in lines:
        m = insn_re.match(ln.strip())
        if not m:
            continue
        op, operands = m.group(1).lower(), m.group(2).lower()
        if re.search(r"\bsp\b", operands):
            if op in sp_arith_ops:
                continue
            # For loads/stores, sp is valid ONLY as memory base operand [sp...], never as data reg
            if op in sp_base_ops and "[sp" in operands:
                pre_bracket = operands.split("[", 1)[0]
                if not re.search(r"\bsp\b", pre_bracket):
                    continue
            bad_r31.append(ln)
        if re.search(r"\b[xw]zr\b", operands):
            if "[xzr" in operands or "[wzr" in operands:
                bad_r31.append(ln)
            elif op in zr_store_ops:
                pre_bracket = operands.split("[", 1)[0]
                if not re.search(r"\b[xw]zr\b", pre_bracket):
                    bad_r31.append(ln)
            elif op not in {"madd", "msub", "cmp", "cmn", "tst", "mov", "csel", "orr"}:
                bad_r31.append(ln)
    if bad_udf:
        raise RuntimeError(f"Invalid instruction in disassembly: {bad_udf[:5]}")
    if bad_x18:
        raise RuntimeError(f"Forbidden x18 register in disassembly: {bad_x18[:5]}")
    if bad_r31:
        raise RuntimeError(f"Invalid SP/XZR/WZR operand usage: {bad_r31[:5]}")
    if stats["file_bytes"] > 65536:
        raise RuntimeError(f"Binary too large: {stats['file_bytes']} > 65536 B")

    stats["neon_instructions"] = neon_count
    print(
        f"Built {out_path.name}: {stats['file_bytes']} B "
        f"({stats['instructions']} insns, {stats['text_bytes']} B __text, "
        f"{stats['const_bytes']} B __const, {neon_count} NEON .2d/.16b insns)"
    )
    return stats


if __name__ == "__main__":
    build()
