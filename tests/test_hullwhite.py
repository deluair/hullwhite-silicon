"""Comprehensive test suite for hullwhite-silicon.

Covers:
  - Fail-closed exact-set data manifest verification & mutual exclusion CLI rules
  - Mach-O / codesign / disassembly / size / zero-import / zero-x18 binary invariants
  - Direct Math Probe ULP audits against 80-digit mpmath (_ln_2d, _exp_2d, _erfc_2d, _phi_2d)
  - Exact exit-code verification across all 3 binaries (rc=2..14, aliasing, NaN/Inf, domain guards)
  - Independent scipy/mpmath reference checks for ZCB, ZBC/ZBP, Jamshidian swaptions, Caps/Floors
  - Hull-White (1994) Stage-2 ZCB exactness (< 1e-14), European tree-to-Jamshidian convergence,
    Bermudan >= max(European co-terminal) bounds, and 3-way binary parity (< 1e-10).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import pytest
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from hw_protocol import (
    BIN_ARM64,
    BIN_C,
    BIN_C_SIMD,
    HW_MODE_ANALYTIC,
    HW_MODE_COMBINED,
    HW_MODE_PROBE,
    HW_MODE_TREE,
    load_regimes,
    pack_analytic_from_curve,
    pack_analytic_task,
    pack_header,
    pack_tree_from_curve,
    pack_tree_task,
    run_binary,
)

ALL_BINS = [BIN_ARM64, BIN_C, BIN_C_SIMD]


def _ref_phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _ref_zbo(
    a: float,
    sig: float,
    t0: float,
    s: float,
    p0: float,
    ps: float,
    strike: float,
    is_put: bool,
) -> float:
    b = (1.0 - math.exp(-a * (s - t0))) / a
    sp = sig * math.sqrt((1.0 - math.exp(-2.0 * a * t0)) / (2.0 * a)) * b
    h = math.log(ps / (p0 * strike)) / sp + 0.5 * sp
    if is_put:
        return strike * p0 * _ref_phi(-h + sp) - ps * _ref_phi(-h)
    return ps * _ref_phi(h) - strike * p0 * _ref_phi(h - sp)


def _ref_jamshidian(
    a: float,
    sig: float,
    t0: float,
    p0: float,
    t_pay: list[float],
    p_pay: list[float],
    tau_pay: list[float],
    k_swap: float,
    is_receiver: bool,
) -> float:
    var_fac = (sig * sig / (4.0 * a)) * (1.0 - math.exp(-2.0 * a * t0))
    bs = [(1.0 - math.exp(-a * (t - t0))) / a for t in t_pay]
    atils = [(p / p0) * math.exp(-var_fac * b * b) for p, b in zip(p_pay, bs, strict=True)]
    cs = [k_swap * tau for tau in tau_pay]
    cs[-1] += 1.0

    def g(x: float) -> float:
        return sum(c * at * math.exp(-b * x) for c, at, b in zip(cs, atils, bs, strict=True)) - 1.0

    x_star = brentq(g, -2.0, 2.0, xtol=1e-15, rtol=1e-15)
    total = 0.0
    for c, at, b, t, p in zip(cs, atils, bs, t_pay, p_pay, strict=True):
        xk = at * math.exp(-b * x_star)
        total += c * _ref_zbo(a, sig, t0, t, p0, p, xk, is_put=not is_receiver)
    return total


def _ulp_err(got: float, exact_mp: mp.mpf) -> float:
    ef = float(exact_mp)
    if ef == 0.0:
        return 0.0 if got == 0.0 else float("inf")
    return float(abs(mp.mpf(got) - exact_mp) / mp.mpf(math.ulp(ef)))


def _run_rc(args: list[str]) -> int:
    return subprocess.run(args, check=False, capture_output=True).returncode


# ---------------------------------------------------------------------------
# 1. Data Manifest & CLI Hygiene Tests
# ---------------------------------------------------------------------------


def test_fetch_data_verify_passes_and_is_read_only() -> None:
    script = ROOT / "scripts" / "fetch_data.py"
    before = {p.name: p.stat().st_mtime_ns for p in (ROOT / "data").iterdir()}
    ok = subprocess.run(
        [sys.executable, str(script), "--verify"], check=False, capture_output=True, text=True
    )
    after = {p.name: p.stat().st_mtime_ns for p in (ROOT / "data").iterdir()}
    assert ok.returncode == 0, ok.stderr
    assert "PASS:" in ok.stdout
    assert before == after


def test_fetch_data_mutual_exclusion() -> None:
    script = ROOT / "scripts" / "fetch_data.py"
    for flag in ("--download", "--refresh"):
        assert _run_rc([sys.executable, str(script), "--verify", flag]) != 0


def test_fetch_data_verify_fail_closed_exact_set(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "fetch_data.py", tmp_path / "scripts" / "fetch_data.py")
    shutil.copytree(ROOT / "data", tmp_path / "data")
    script = tmp_path / "scripts" / "fetch_data.py"

    assert _run_rc([sys.executable, str(script), "--verify"]) == 0

    rogue = tmp_path / "data" / "extra_unexpected.csv"
    rogue.write_text("rogue\n", encoding="utf-8")
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    rogue.unlink()

    regimes_p = tmp_path / "data" / "regimes.json"
    orig = regimes_p.read_bytes()
    regimes_p.write_bytes(orig + b" ")
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    regimes_p.write_bytes(orig)

    (tmp_path / "data" / "fred_h15_sofr_regimes.csv").unlink()
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1


# ---------------------------------------------------------------------------
# 2. Mach-O, Codesign, Disassembly & Size Invariants
# ---------------------------------------------------------------------------


def test_arm64_binary_size_zero_imports_and_codesign() -> None:
    assert BIN_ARM64.is_file()
    assert BIN_ARM64.stat().st_size <= 65536

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == ""

    ot = subprocess.run(["otool", "-L", str(BIN_ARM64)], check=True, capture_output=True, text=True)
    deps = [ln.strip() for ln in ot.stdout.splitlines()[1:] if ln.strip()]
    assert deps == []

    cs = subprocess.run(
        ["codesign", "-vvv", str(BIN_ARM64)], check=False, capture_output=True, text=True
    )
    assert cs.returncode == 0, cs.stderr


def test_arm64_disassembly_clean_and_neon_heavy() -> None:
    dis = subprocess.run(
        ["objdump", "-d", str(BIN_ARM64)], check=True, capture_output=True, text=True
    ).stdout
    lines = dis.splitlines()
    assert not any("\tudf" in ln or "<unknown>" in ln for ln in lines)
    assert not any(re.search(r"\b[xw]18\b", ln) for ln in lines)
    neon_count = sum(1 for ln in lines if (".2d" in ln or ".16b" in ln))
    assert neon_count >= 400


# ---------------------------------------------------------------------------
# 3. Direct Math Probe ULP Audits Against 80-Digit mpmath
# ---------------------------------------------------------------------------


def test_math_probe_ln_2d_subnormal_safe() -> None:
    mp.mp.dps = 80
    xs = [
        5e-324,
        1e-320,
        2.2250738585072014e-308,
        1e-200,
        1e-50,
        0.5,
        0.7071067811865475,
        0.9999999,
        1.0,
        1.0000001,
        1.414213562373095,
        2.0,
        math.e,
        1e100,
        1e308,
    ]
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 0, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(BIN_ARM64, raw_in)["values"]
    worst = max(_ulp_err(y, mp.log(mp.mpf(x))) for x, y in zip(xs, vals, strict=True))
    assert worst <= 2.0, f"_ln_2d max ULP {worst:.3f} > 2.0"


def test_math_probe_exp_2d_split_k_subnormal_safe() -> None:
    mp.mp.dps = 80
    xs = [
        -745.13,
        -744.0,
        -709.0,
        -708.396,
        -100.0,
        -10.0,
        -1.0,
        -1e-9,
        0.0,
        1e-9,
        0.34657359,
        1.0,
        10.0,
        100.0,
        709.0,
        709.7827,
    ]
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 1, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(BIN_ARM64, raw_in)["values"]
    worst = max(_ulp_err(y, mp.exp(mp.mpf(x))) for x, y in zip(xs, vals, strict=True))
    assert worst <= 2.0, f"_exp_2d max ULP {worst:.3f} > 2.0"


def test_math_probe_erfc_2d_all_regions_and_mixed_lanes() -> None:
    mp.mp.dps = 80
    xs = [
        -10.0,
        -4.5,
        -4.0,
        -2.0,
        -0.5,
        -0.46875,
        -0.1,
        0.0,
        0.1,
        0.46875,
        0.5,
        1.0,
        2.0,
        3.99,
        4.0,
        4.01,
        6.0,
        10.0,
        20.0,
        26.0,
        # Mixed-region lane pairs (R1+R2, R2+R3, R1+R3)
        0.2,
        1.5,
        2.5,
        6.0,
        0.1,
        8.0,
    ]
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 2, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(BIN_ARM64, raw_in)["values"]
    worst = max(_ulp_err(y, mp.erfc(mp.mpf(x))) for x, y in zip(xs, vals, strict=True))
    assert worst <= 4.0, f"_erfc_2d max ULP {worst:.3f} > 4.0"


def test_math_probe_phi_2d_deep_tail() -> None:
    mp.mp.dps = 80
    xs = [-35.0, -20.0, -8.0, -5.66, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 8.0, -10.0, 0.25]
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 3, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(BIN_ARM64, raw_in)["values"]
    worst = max(
        _ulp_err(y, mp.mpf("0.5") * mp.erfc(-mp.mpf(x) / mp.sqrt(2)))
        for x, y in zip(xs, vals, strict=True)
    )
    assert worst <= 12.0, f"_phi_2d max ULP {worst:.3f} > 12.0"


# ---------------------------------------------------------------------------
# 4. Exact Exit-Code & Hardening Tests Across All 3 Binaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_codes_cli_and_header(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "out.bin"

    # rc=2: wrong argc
    assert _run_rc([str(binary)]) == 2
    assert _run_rc([str(binary), "only_one"]) == 2
    assert _run_rc([str(binary), "a", "b", "c"]) == 2

    # rc=3: missing input
    assert _run_rc([str(binary), str(tmp_path / "missing.bin"), str(out_p)]) == 3

    # rc=4: truncated (< 64 B)
    short_p = tmp_path / "short.bin"
    short_p.write_bytes(b"HW1F" + b"\x00" * 16)
    assert _run_rc([str(binary), str(short_p), str(out_p)]) == 4

    # rc=5: bad magic / bad mode / odd max_coupons / payload mismatch
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"XXXX" + b"\x00" * 60)
    assert _run_rc([str(binary), str(bad_magic), str(out_p)]) == 5

    bad_mode = tmp_path / "bad_mode.bin"
    bad_mode.write_bytes(pack_header(77, 0, 1, 0, 32, 0, 1, 0))
    assert _run_rc([str(binary), str(bad_mode), str(out_p)]) == 5

    odd_k = tmp_path / "odd_k.bin"
    odd_k.write_bytes(
        pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 31, 0, 1, 64 + 24 * 31) + b"\x00" * (64 + 24 * 31)
    )
    assert _run_rc([str(binary), str(odd_k), str(out_p)]) == 5


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_codes_domain_and_finiteness(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "out.bin"

    # rc=6: a <= 0 (analytic & tree)
    bad_a = pack_analytic_task(0.0, 0.01, 1.0, 0.95, 0.80, 1.0, 0, [2.0], [0.90], [1.0], k_max=4)
    p_a = tmp_path / "bad_a.bin"
    p_a.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 4, 0, 1, len(bad_a)) + bad_a)
    assert _run_rc([str(binary), str(p_a), str(out_p)]) == 6

    bad_at = pack_tree_task(
        -0.05, 0.01, 0.1, 0.04, 1.0, 10, 0, [0.99**m for m in range(11)], [0.0] * 11, [5], 16
    )
    p_at = tmp_path / "bad_at.bin"
    p_at.write_bytes(pack_header(HW_MODE_TREE, 0, 0, 1, 0, 16, 1, len(bad_at)) + bad_at)
    assert _run_rc([str(binary), str(p_at), str(out_p)]) == 6

    # rc=7: sigma <= 0
    bad_sig = pack_analytic_task(0.05, -0.01, 1.0, 0.95, 0.80, 1.0, 0, [2.0], [0.90], [1.0], k_max=4)
    p_s = tmp_path / "bad_sig.bin"
    p_s.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 4, 0, 1, len(bad_sig)) + bad_sig)
    assert _run_rc([str(binary), str(p_s), str(out_p)]) == 7

    # rc=8: non-positive discount factor
    bad_df = pack_analytic_task(0.05, 0.01, 1.0, -0.95, 0.80, 1.0, 0, [2.0], [0.90], [1.0], k_max=4)
    p_df = tmp_path / "bad_df.bin"
    p_df.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 4, 0, 1, len(bad_df)) + bad_df)
    assert _run_rc([str(binary), str(p_df), str(out_p)]) == 8

    # rc=9: invalid tree domain (j_max > 2048 via tiny a*dt, N=1, M==0 underflow)
    bad_jmax = pack_tree_task(
        1e-6, 0.01, 0.05, 0.04, 1.0, 10, 0, [0.99**m for m in range(11)], [0.0] * 11, [5], 16
    )
    p_jm = tmp_path / "bad_jmax.bin"
    p_jm.write_bytes(pack_header(HW_MODE_TREE, 0, 0, 1, 0, 16, 1, len(bad_jmax)) + bad_jmax)
    assert _run_rc([str(binary), str(p_jm), str(out_p)]) == 9

    bad_n1 = pack_tree_task(0.05, 0.01, 0.1, 0.04, 1.0, 1, 0, [1.0, 0.99], [0.0, 0.0], [1], 16)
    p_n1 = tmp_path / "bad_n1.bin"
    p_n1.write_bytes(pack_header(HW_MODE_TREE, 0, 0, 1, 0, 16, 1, len(bad_n1)) + bad_n1)
    assert _run_rc([str(binary), str(p_n1), str(out_p)]) == 9

    # rc=10: IEEE-754 NaN / Inf in input payload
    for bad_val in (float("nan"), float("inf")):
        pay = struct.pack("<2d", 1.0, bad_val)
        p_nf = tmp_path / "nonfin.bin"
        p_nf.write_bytes(pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, len(pay)) + pay)
        assert _run_rc([str(binary), str(p_nf), str(out_p)]) == 10

    # rc=14: Post-compute output finiteness guard (exp(800.0) -> +Inf)
    ovf_pay = struct.pack("<2d", 1.0, 800.0)
    p_ovf = tmp_path / "ovf.bin"
    p_ovf.write_bytes(pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, len(ovf_pay)) + ovf_pay)
    out_ovf = tmp_path / "out_ovf.bin"
    assert _run_rc([str(binary), str(p_ovf), str(out_ovf)]) == 14
    assert not out_ovf.exists()


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_toctou_free_aliasing_guard_preserves_input(binary: Path, tmp_path: Path) -> None:
    good_pay = struct.pack("<2d", 1.0, 2.0)
    good_bytes = pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, len(good_pay)) + good_pay
    p_alias = tmp_path / "alias_in.bin"
    p_alias.write_bytes(good_bytes)

    # Same path
    assert _run_rc([str(binary), str(p_alias), str(p_alias)]) == 12
    assert p_alias.read_bytes() == good_bytes

    # Hardlink (different path, identical st_dev & st_ino)
    p_hlink = tmp_path / "alias_hardlink.bin"
    os.link(p_alias, p_hlink)
    assert _run_rc([str(binary), str(p_alias), str(p_hlink)]) == 12
    assert p_alias.read_bytes() == good_bytes


# ---------------------------------------------------------------------------
# 5. Quantitative Finance & Mathematical Correctness Tests
# ---------------------------------------------------------------------------


def test_analytic_zbo_jamshidian_capfloor_reference_and_parities() -> None:
    curve = load_regimes()[2]  # 2026-12 Current Curve
    a, sig = 0.05, 0.01

    tasks = []
    refs = []
    t0, s = 2.0, 7.0
    p0, ps = curve.discount(t0), curve.discount(s)
    k_fwd = ps / p0
    tasks.append(pack_analytic_from_curve(curve, a, sig, t0, k_fwd, 10000.0, 0, [s]))
    refs.append(_ref_zbo(a, sig, t0, s, p0, ps, k_fwd, is_put=False) * 10000.0)
    tasks.append(pack_analytic_from_curve(curve, a, sig, t0, k_fwd, 10000.0, 1, [s]))
    refs.append(_ref_zbo(a, sig, t0, s, p0, ps, k_fwd, is_put=True) * 10000.0)

    # 1Yx5Y, 2Yx5Y, 5Yx5Y, 5Yx10Y, 10Yx10Y Jamshidian European Swaptions
    for exp_y, ten_y in [(1.0, 5), (2.0, 5), (5.0, 5), (5.0, 10), (10.0, 10)]:
        t_pay = [exp_y + 0.5 * i for i in range(1, ten_y * 2 + 1)]
        p_pay = [curve.discount(t) for t in t_pay]
        tau = [0.5] * len(t_pay)
        k_atm = curve.par_swap_rate(exp_y, t_pay)
        for dk in (-0.005, 0.0, 0.005):
            k = k_atm + dk
            for kind, is_rec in [(2, False), (3, True)]:
                tasks.append(pack_analytic_from_curve(curve, a, sig, exp_y, k, 10000.0, kind, t_pay))
                refs.append(
                    _ref_jamshidian(a, sig, exp_y, curve.discount(exp_y), t_pay, p_pay, tau, k, is_rec)
                    * 10000.0
                )

    t_cap = [0.5 + 0.5 * i for i in range(1, 10)]
    k_cap = curve.par_swap_rate(0.5, t_cap) + 0.0025
    tasks.append(pack_analytic_from_curve(curve, a, sig, 0.5, k_cap, 10000.0, 4, t_cap))
    tasks.append(pack_analytic_from_curve(curve, a, sig, 0.5, k_cap, 10000.0, 5, t_cap))

    payload = b"".join(tasks)
    raw_in = pack_header(HW_MODE_ANALYTIC, 0, len(tasks), 0, 32, 0, 1, len(payload)) + payload
    outs = {b.name: run_binary(b, raw_in)["analytic"] for b in ALL_BINS}

    for i, ref_val in enumerate(refs):
        arm_v = outs[BIN_ARM64.name][i]
        assert abs(arm_v["price"] - ref_val) < 1e-10
        assert arm_v["zcb_fit_err"] < 1e-14
        for bname in (BIN_C.name, BIN_C_SIMD.name):
            assert abs(arm_v["price"] - outs[bname][i]["price"]) < 1e-10

    for idx in range(2, 2 + 5 * 3 * 2, 2):
        payer = outs[BIN_ARM64.name][idx]
        rec = outs[BIN_ARM64.name][idx + 1]
        assert abs((payer["price"] - rec["price"]) - payer["pv_underlying"]) < 1e-10

    cap_v, flr_v = outs[BIN_ARM64.name][-2], outs[BIN_ARM64.name][-1]
    assert abs((cap_v["price"] - flr_v["price"]) - cap_v["pv_underlying"]) < 1e-10


def test_tree_european_converges_to_jamshidian() -> None:
    curve = load_regimes()[2]
    a, sig = 0.05, 0.01
    t_pay = [2.0 + 0.5 * i for i in range(1, 11)]
    k_atm = curve.par_swap_rate(2.0, t_pay)
    a_pay = pack_analytic_from_curve(curve, a, sig, 2.0, k_atm, 10000.0, 2, t_pay)
    eu_ref = run_binary(
        BIN_ARM64, pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 32, 0, 1, len(a_pay)) + a_pay
    )["analytic"][0]["price"]

    errs = []
    for n_steps in (28, 70, 140, 280):
        dt = 7.0 / n_steps
        ex_m = round(2.0 / dt)
        cpn = {round(t / dt): k_atm * 0.5 for t in t_pay}
        t_task = pack_tree_from_curve(curve, a, sig, dt, k_atm, 10000.0, n_steps, 0, cpn, [ex_m], 300)
        res = run_binary(
            BIN_ARM64, pack_header(HW_MODE_TREE, 0, 0, 1, 0, 300, 1, len(t_task)) + t_task
        )["trees"][0]
        assert res["max_zcb_err"] < 1e-14
        assert res["min_prob"] > 0.0
        errs.append(abs(res["price"] - eu_ref))

    assert errs[-1] < errs[0]
    assert errs[-1] < 0.15


@pytest.mark.parametrize("regime_idx", [0, 1, 2], ids=["2020_zlb", "2023_inv", "2026_cur"])
def test_bermudan_no_arbitrage_and_3way_parity_across_regimes(regime_idx: int) -> None:
    rg = load_regimes()[regime_idx]
    a, sig, dt, n_steps = 0.05, 0.01, 0.05, 200
    k_10 = rg.par_swap_rate(1.0, [float(y) for y in range(2, 11)])
    cpn_10 = {round(y / dt): k_10 * 1.0 for y in range(1, 11)}
    ex_all = [round(y / dt) for y in range(1, 10)]

    for is_rec in (0, 1):
        t_task = pack_tree_from_curve(rg, a, sig, dt, k_10, 10000.0, n_steps, is_rec, cpn_10, ex_all, 200)
        a_tasks = [
            pack_analytic_from_curve(
                rg, a, sig, float(ex_y), k_10, 10000.0, 2 + is_rec, [float(y) for y in range(ex_y + 1, 11)]
            )
            for ex_y in range(1, 10)
        ]
        pay = b"".join(a_tasks) + t_task
        raw_in = pack_header(HW_MODE_COMBINED, 0, len(a_tasks), 1, 32, 200, 1, len(pay)) + pay

        out_arm = run_binary(BIN_ARM64, raw_in)
        out_c = run_binary(BIN_C, raw_in)
        out_simd = run_binary(BIN_C_SIMD, raw_in)

        berm = out_arm["trees"][0]
        max_eu = max(x["price"] for x in out_arm["analytic"])
        assert berm["max_zcb_err"] < 1e-14
        assert berm["min_prob"] > 0.0
        assert berm["price"] > max_eu
        assert berm["ex_count"] == 9
        assert abs(berm["price"] - out_c["trees"][0]["price"]) < 1e-10
        assert abs(berm["price"] - out_simd["trees"][0]["price"]) < 1e-10
