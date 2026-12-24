"""Comprehensive test suite for hullwhite-silicon.

Covers:
  - Fail-closed exact-set data manifest verification, upstream provenance, symlink & .DS_Store
    rejection, and mutual-exclusion CLI rules
  - Mach-O / codesign / disassembly / size / zero-import / zero-x18 / operand-aware SP & XZR
    binary invariants + static verification of all 3 SYS_MMAP -> rc=11 branches
  - Dense 1,200+ point Math Probe ULP audits against 80-digit mpmath (_ln_2d, _exp_2d, _erfc_2d,
    _phi_2d including [-5.70, -5.60] seam) on both hullwhite_arm64 and matched hullwhite_c_simd
  - Exact live exit-code verification across all 3 binaries (rc=2..10, 12..15, aliasing, NaN/+Inf/-Inf,
    Cap/Floor 1+K*tau <= 0, exercise schedule n_ex>16 & maturity-only mask, Jamshidian rc=15)
  - Astra 10Yx20Y extreme Jamshidian regression test (< 1e-11 residual, < 1e-10 bp parity)
  - Independent scipy/mpmath reference checks for ZBO, Jamshidian swaptions, Caps/Floors,
    non-circular affine bond consistency P(0, T) = E[exp(-int_0^T r_s ds)] with r0 = f(0, 0),
    interpolated Bermudan early-exercise boundaries, DV01/Vega Greeks, and 3-way binary parity.
"""

from __future__ import annotations

import json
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
from scipy.integrate import quad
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
    GSWCurve,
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
) -> tuple[float, float]:
    var_fac = (sig * sig / (4.0 * a)) * (1.0 - math.exp(-2.0 * a * t0))
    bs = [(1.0 - math.exp(-a * (t - t0))) / a for t in t_pay]
    atils = [(p / p0) * math.exp(-var_fac * b * b) for p, b in zip(p_pay, bs)]
    cs = [k_swap * tau for tau in tau_pay]
    cs[-1] += 1.0

    def g(x: float) -> float:
        return sum(c * at * math.exp(-b * x) for c, at, b in zip(cs, atils, bs)) - 1.0

    x_star = brentq(g, -2.0, 2.0, xtol=1e-15, rtol=1e-15)
    total = 0.0
    for c, at, b, t, p in zip(cs, atils, bs, t_pay, p_pay):
        xk = at * math.exp(-b * x_star)
        total += c * _ref_zbo(a, sig, t0, t, p0, p, xk, is_put=not is_receiver)
    return total, x_star


def _ref_capfloor(
    a: float,
    sig: float,
    t0: float,
    p0: float,
    t_pay: list[float],
    p_pay: list[float],
    tau_pay: list[float],
    k_rate: float,
    is_floor: bool,
) -> float:
    total = 0.0
    t_prev, p_prev = t0, p0
    for tk, pk, tau in zip(t_pay, p_pay, tau_pay):
        one_plus = 1.0 + k_rate * tau
        xk = 1.0 / one_plus
        total += one_plus * _ref_zbo(a, sig, t_prev, tk, p_prev, pk, xk, is_put=not is_floor)
        t_prev, p_prev = tk, pk
    return total


def _ref_bermudan_tree(
    curve: GSWCurve,
    a: float,
    sig: float,
    dt: float,
    n_steps: int,
    is_rec: bool,
    cpn_map: dict[int, float],
    ex_set: set[int],
    notional: float = 10000.0,
    bump_dec: float = 0.0,
) -> tuple[float, list[float]]:
    """Independent pure-Python Hull-White (1994) trinomial tree with interpolated boundaries."""
    p_m = [curve.discount(m * dt, bump_dec) for m in range(n_steps + 1)]
    m_drift = math.exp(-a * dt) - 1.0
    var = (sig * sig / (2.0 * a)) * (1.0 - math.exp(-2.0 * a * dt))
    dr = math.sqrt(3.0 * var)
    jmax = math.ceil(0.184 / (-m_drift))
    w = 2 * jmax + 1

    dpu, dpm, dpd, df_j = [0.0] * w, [0.0] * w, [0.0] * w, [0.0] * w
    for idx in range(w):
        j = idx - jmax
        jm = j * m_drift
        jm2 = jm * jm
        if idx == 0:
            pu, pm, pd = 1 / 6 + 0.5 * (jm2 - jm), -1 / 3 - jm2 + 2 * jm, 7 / 6 + 0.5 * (jm2 - 3 * jm)
        elif idx == w - 1:
            pu, pm, pd = 7 / 6 + 0.5 * (jm2 + 3 * jm), -1 / 3 - jm2 - 2 * jm, 1 / 6 + 0.5 * (jm2 + jm)
        else:
            pu, pm, pd = 1 / 6 + 0.5 * (jm2 + jm), 2 / 3 - jm2, 1 / 6 + 0.5 * (jm2 - jm)
        dfj = math.exp(-j * dr * dt)
        df_j[idx] = dfj
        dpu[idx], dpm[idx], dpd[idx] = pu * dfj, pm * dfj, pd * dfj

    qcur = [0.0] * w
    qcur[jmax] = 1.0
    df_alpha = [0.0] * n_steps
    for m in range(n_steps):
        lim = min(m, jmax)
        lo, hi = jmax - lim, jmax + lim
        sm = sum(qcur[i] * df_j[i] for i in range(lo, hi + 1))
        dfa = p_m[m + 1] / sm
        df_alpha[m] = dfa
        qnext = [0.0] * w
        for i in range(lo, hi + 1):
            wt = qcur[i] * dfa
            if i == 0:
                qnext[2] += wt * dpu[0]
                qnext[1] += wt * dpm[0]
                qnext[0] += wt * dpd[0]
            elif i == w - 1:
                qnext[w - 1] += wt * dpu[w - 1]
                qnext[w - 2] += wt * dpm[w - 1]
                qnext[w - 3] += wt * dpd[w - 1]
            else:
                qnext[i + 1] += wt * dpu[i]
                qnext[i] += wt * dpm[i]
                qnext[i - 1] += wt * dpd[i]
        qcur = qnext

    vcur = [0.0] * w
    bcur = [1.0 + cpn_map.get(n_steps, 0.0)] * w
    bds_rev: list[float] = []
    for m in range(n_steps - 1, -1, -1):
        lim = min(m, jmax)
        lo, hi = jmax - lim, jmax + lim
        dfa = df_alpha[m]
        vnew = [0.0] * w
        bnew = [0.0] * w
        for i in range(lo, hi + 1):
            if i == 0:
                vnew[0] = dfa * (dpu[0] * vcur[2] + dpm[0] * vcur[1] + dpd[0] * vcur[0])
                bnew[0] = dfa * (dpu[0] * bcur[2] + dpm[0] * bcur[1] + dpd[0] * bcur[0])
            elif i == w - 1:
                vnew[w - 1] = dfa * (dpu[w - 1] * vcur[w - 1] + dpm[w - 1] * vcur[w - 2] + dpd[w - 1] * vcur[w - 3])
                bnew[w - 1] = dfa * (dpu[w - 1] * bcur[w - 1] + dpm[w - 1] * bcur[w - 2] + dpd[w - 1] * bcur[w - 3])
            else:
                vnew[i] = dfa * (dpu[i] * vcur[i + 1] + dpm[i] * vcur[i] + dpd[i] * vcur[i - 1])
                bnew[i] = dfa * (dpu[i] * bcur[i + 1] + dpm[i] * bcur[i] + dpd[i] * bcur[i - 1])
        if m in ex_set:
            cross_idx = -1
            d_curr = 0.0
            for i in range(lo, hi + 1):
                intr = (bnew[i] - 1.0) if is_rec else (1.0 - bnew[i])
                vcont = vnew[i]
                if intr > vcont:
                    if not is_rec:
                        if cross_idx < 0:
                            cross_idx = i
                            d_curr = intr - vcont
                    else:
                        cross_idx = i
                        d_curr = intr - vcont
                    vnew[i] = intr
            r_star = 0.0
            if cross_idx >= 0:
                alpha_m = -math.log(dfa) / dt
                j_star = float(cross_idx - jmax)
                if not is_rec and cross_idx > lo:
                    d_prev = (1.0 - bnew[cross_idx - 1]) - vnew[cross_idx - 1]
                    j_star = float(cross_idx - 1 - jmax) + (-d_prev) / (d_curr - d_prev)
                elif is_rec and cross_idx < hi:
                    d_next = (bnew[cross_idx + 1] - 1.0) - vnew[cross_idx + 1]
                    j_star = float(cross_idx - jmax) + d_curr / (d_curr - d_next)
                r_star = alpha_m + j_star * dr
            bds_rev.append(r_star)
        if m > 0 and cpn_map.get(m, 0.0) != 0.0:
            c_add = cpn_map[m]
            for i in range(lo, hi + 1):
                bnew[i] += c_add
        vcur, bcur = vnew, bnew
    return vcur[jmax] * notional, list(reversed(bds_rev))


def _ulp_err(got: float, exact_mp: mp.mpf) -> float:
    ef = float(exact_mp)
    if ef == 0.0:
        return 0.0 if got == 0.0 else float("inf")
    return float(abs(mp.mpf(got) - exact_mp) / mp.mpf(math.ulp(ef)))


def _run_rc(args: list[str]) -> int:
    return subprocess.run(args, check=False, capture_output=True).returncode


# ---------------------------------------------------------------------------
# 1. Data Manifest, Provenance, Symlink & CLI Hygiene Tests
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


def test_fetch_data_verify_fail_closed_exact_set_provenance_symlinks_ds_store(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "fetch_data.py", tmp_path / "scripts" / "fetch_data.py")
    shutil.copytree(ROOT / "data", tmp_path / "data")
    script = tmp_path / "scripts" / "fetch_data.py"

    assert _run_rc([sys.executable, str(script), "--verify"]) == 0

    # Extra rogue file rejected
    rogue = tmp_path / "data" / "extra_unexpected.csv"
    rogue.write_text("rogue\n", encoding="utf-8")
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    rogue.unlink()

    # .DS_Store bypass rejected
    ds_store = tmp_path / "data" / ".DS_Store"
    ds_store.write_bytes(b"\x00\x00\x00\x01Bud1")
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    ds_store.unlink()

    # Removing upstream provenance section fails closed
    manifest_p = tmp_path / "data" / "manifest.json"
    orig_manifest = manifest_p.read_text(encoding="utf-8")
    m_obj = json.loads(orig_manifest)
    del m_obj["upstream"]
    manifest_p.write_text(json.dumps(m_obj, indent=2) + "\n", encoding="utf-8")
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    # Symlink replacement rejected even with valid content
    regimes_p = tmp_path / "data" / "regimes.json"
    outside = tmp_path / "regimes_outside.json"
    shutil.copy2(regimes_p, outside)
    regimes_p.unlink()
    regimes_p.symlink_to(outside)
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    regimes_p.unlink()
    shutil.copy2(outside, regimes_p)

    # Byte tamper rejected
    orig = regimes_p.read_bytes()
    regimes_p.write_bytes(orig + b" ")
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1
    regimes_p.write_bytes(orig)

    # Missing file rejected
    (tmp_path / "data" / "fred_h15_sofr_regimes.csv").unlink()
    assert _run_rc([sys.executable, str(script), "--verify"]) == 1


# ---------------------------------------------------------------------------
# 2. Mach-O, Codesign, Disassembly, SP/XZR & SYS_MMAP->rc=11 Invariants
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


def test_arm64_disassembly_clean_operand_aware_sp_xzr_and_mmap_rc11() -> None:
    dis = subprocess.run(
        ["objdump", "-d", str(BIN_ARM64)], check=True, capture_output=True, text=True
    ).stdout
    lines = dis.splitlines()
    assert not any("\tudf" in ln or "<unknown>" in ln for ln in lines)
    assert not any(re.search(r"\b[xw]18\b", ln) for ln in lines)
    neon_count = sum(1 for ln in lines if (".2d" in ln or ".16b" in ln))
    assert neon_count >= 500

    # Operand-aware SP / XZR / WZR validation
    insn_re = re.compile(r"^([0-9a-f]+):\s+[0-9a-f]{8}\s+(\S+)\s*(.*)$")
    sp_base_ops = {"ldr", "str", "ldp", "stp", "ldur", "stur", "ldrb", "strb"}
    sp_arith_ops = {"add", "sub", "mov"}
    zr_store_ops = {"str", "stp", "stur", "strb"}
    parsed: list[tuple[str, str, str]] = []
    for ln in lines:
        m = insn_re.match(ln.strip())
        if not m:
            continue
        addr, op, operands = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
        parsed.append((addr, op, operands))
        if re.search(r"\bsp\b", operands):
            valid_sp = op in sp_arith_ops or (
                op in sp_base_ops
                and "[sp" in operands
                and not re.search(r"\bsp\b", operands.split("[", 1)[0])
            )
            assert valid_sp, f"Invalid SP operand usage: {ln}"
        if re.search(r"\b[xw]zr\b", operands):
            assert "[xzr" not in operands and "[wzr" not in operands, f"XZR/WZR used as base: {ln}"
            if op in zr_store_ops:
                assert re.search(r"\b[xw]zr\b", operands.split("[", 1)[0]), f"Bad ZR store: {ln}"
            else:
                assert op in {"madd", "msub", "cmp", "cmn", "tst", "mov", "csel", "orr"}, f"Bad ZR op: {ln}"

    # Verify all 3 SYS_MMAP (#0xc5) calls branch via b.hs/b.cs to exit(11) (rc=11 = 0xb)
    addr_to_idx = {addr: i for i, (addr, _, _) in enumerate(parsed)}
    mmap_checks = 0
    for i in range(len(parsed) - 2):
        _, op0, ops0 = parsed[i]
        _, op1, _ops1 = parsed[i + 1]
        _, op2, ops2 = parsed[i + 2]
        if op0 == "mov" and "x16" in ops0 and "#0xc5" in ops0 and op1 == "svc":
            assert op2 in {"b.hs", "b.cs"}, f"SYS_MMAP missing carry-check branch: {parsed[i+2]}"
            tgt_hex = ops2.split()[0].lstrip("0x")
            ti = addr_to_idx[tgt_hex]
            assert parsed[ti][1] == "mov" and "#0xb" in parsed[ti][2], f"MMAP handler != rc 11: {parsed[ti]}"
            assert parsed[ti + 1][1] == "mov" and "x16" in parsed[ti + 1][2] and "#0x1" in parsed[ti + 1][2]
            assert parsed[ti + 2][1] == "svc"
            mmap_checks += 1
    assert mmap_checks == 3

    # Verify both C baselines check all 3 mmap() calls for MAP_FAILED -> HW_ERR_MMAP (11)
    for c_src in (ROOT / "src" / "hullwhite_c.c", ROOT / "src" / "hullwhite_c_simd.c"):
        src_text = c_src.read_text(encoding="utf-8")
        assert src_text.count("MAP_FAILED") == 3
        assert src_text.count("HW_ERR_MMAP") == 3


# ---------------------------------------------------------------------------
# 3. Dense 1,200+ Point Math Probe ULP Audits (ARM64 & Matched NEON-C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binary", [BIN_ARM64, BIN_C_SIMD], ids=["arm64", "c_simd"])
def test_math_probe_dense_ln_2d_subnormal_safe(binary: Path) -> None:
    mp.mp.dps = 80
    xs = (
        [5e-324, 1e-320, 2.2250738585072014e-308, 1e-200, 1e-50, 0.5, 0.7071067811865475, 1.0, math.sqrt(2.0), math.e, 1e308]
        + [math.ldexp(1.0 + (i % 64) / 64.0, -1074 + i * 2) for i in range(1040)]
        + [0.999 + 0.002 * i / 200 for i in range(201)]
    )
    assert len(xs) >= 1000
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 0, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(binary, raw_in)["values"]
    worst = max(_ulp_err(y, mp.log(mp.mpf(x))) for x, y in zip(xs, vals))
    assert worst <= 2.0, f"{binary.name} _ln_2d max ULP {worst:.4f} > 2.0"


@pytest.mark.parametrize("binary", [BIN_ARM64, BIN_C_SIMD], ids=["arm64", "c_simd"])
def test_math_probe_dense_exp_2d_split_k_subnormal_safe(binary: Path) -> None:
    mp.mp.dps = 80
    xs = (
        [-745.13, -744.0, -709.0, -708.396, -100.0, -1.0, 0.0, 0.34657359, 1.0, 100.0, 709.0, 709.7827]
        + [-745.13 + (709.7827 + 745.13) * i / 1000 for i in range(1001)]
        + [-745.13 + 37.0 * i / 200 for i in range(201)]
    )
    assert len(xs) >= 1000
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 1, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(binary, raw_in)["values"]
    worst = max(_ulp_err(y, mp.exp(mp.mpf(x))) for x, y in zip(xs, vals))
    assert worst <= 2.0, f"{binary.name} _exp_2d max ULP {worst:.4f} > 2.0"


@pytest.mark.parametrize("binary", [BIN_ARM64, BIN_C_SIMD], ids=["arm64", "c_simd"])
def test_math_probe_dense_erfc_2d_all_regions_and_mixed_lanes(binary: Path) -> None:
    mp.mp.dps = 80
    xs = (
        [-10.0, -4.5, -4.0, -0.46875, 0.0, 0.46875, 3.99, 4.0, 4.01, 26.0, 0.2, 1.5, 2.5, 6.0, 0.1, 8.0]
        + [-10.0 + 36.5 * i / 1000 for i in range(1001)]
        + [3.95 + 0.10 * i / 200 for i in range(201)]
    )
    assert len(xs) >= 1000
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 2, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(binary, raw_in)["values"]
    worst = max(_ulp_err(y, mp.erfc(mp.mpf(x))) for x, y in zip(xs, vals))
    assert worst <= 4.5, f"{binary.name} _erfc_2d max ULP {worst:.4f} > 4.5"


@pytest.mark.parametrize("binary", [BIN_ARM64, BIN_C_SIMD], ids=["arm64", "c_simd"])
def test_math_probe_dense_phi_2d_including_seam_5651(binary: Path) -> None:
    mp.mp.dps = 80
    xs = (
        [-35.0, -20.0, -8.0, -5.656854249492381, -5.656854249492380, -5.651, -1.5, 0.0, 1.5, 5.651, 8.0, -10.0, 0.25, -0.5, -6.0]
        + [-36.0 + 44.0 * i / 1000 for i in range(1001)]
        + [-5.70 + 0.10 * i / 250 for i in range(251)]
    )
    assert len(xs) >= 1000
    payload = struct.pack(f"<{len(xs)}d", *xs)
    raw_in = pack_header(HW_MODE_PROBE, 3, len(xs), 0, 0, 0, 1, len(payload)) + payload
    vals = run_binary(binary, raw_in)["values"]
    worst = max(
        _ulp_err(y, mp.mpf("0.5") * mp.erfc(-mp.mpf(x) / mp.sqrt(2)))
        for x, y in zip(xs, vals)
    )
    assert worst <= 5.0, f"{binary.name} _phi_2d max ULP {worst:.4f} > 5.0"


# ---------------------------------------------------------------------------
# 4. Exact Exit-Code & Hardening Tests Across All 3 Binaries (rc=2..15)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_codes_cli_header_and_io(binary: Path, tmp_path: Path) -> None:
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

    # rc=5: bad magic / bad mode / odd max_coupons / payload_bytes mismatch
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

    bad_pay = tmp_path / "bad_payload_len.bin"
    bad_pay.write_bytes(pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, 24) + struct.pack("<2d", 1.0, 2.0))
    assert _run_rc([str(binary), str(bad_pay), str(out_p)]) == 5

    # rc=13: output I/O error (non-existent parent directory and directory as output)
    good_pay = struct.pack("<2d", 1.0, 2.0)
    good_in = tmp_path / "good.bin"
    good_in.write_bytes(pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, len(good_pay)) + good_pay)
    assert _run_rc([str(binary), str(good_in), str(tmp_path / "missing_dir" / "out.bin")]) == 13
    assert _run_rc([str(binary), str(good_in), str(tmp_path)]) == 13


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_exact_exit_codes_domain_finiteness_schedule_and_convergence(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "out.bin"
    curve = load_regimes()[2]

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

    # rc=8: non-positive DF & Cap/Floor strike with 1 + K*tau <= 0
    bad_df = pack_analytic_task(0.05, 0.01, 1.0, -0.95, 0.80, 1.0, 0, [2.0], [0.90], [1.0], k_max=4)
    p_df = tmp_path / "bad_df.bin"
    p_df.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 4, 0, 1, len(bad_df)) + bad_df)
    assert _run_rc([str(binary), str(p_df), str(out_p)]) == 8

    for kind in (4, 5):
        bad_cf = pack_analytic_task(0.05, 0.01, 1.0, 0.95, -2.5, 1.0, kind, [1.5], [0.92], [0.5], k_max=4)
        p_cf = tmp_path / f"bad_cf_{kind}.bin"
        p_cf.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 4, 0, 1, len(bad_cf)) + bad_cf)
        assert _run_rc([str(binary), str(p_cf), str(out_p)]) == 8

    # rc=9: j_max > 2048, N=1, n_ex > 16 (19 dates), maturity-only mask, mask/count mismatch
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

    pms40 = [0.99**m for m in range(41)]
    cpns40 = [0.0] * 41
    bad_19ex = pack_tree_task(0.05, 0.01, 0.1, 0.04, 1.0, 40, 0, pms40, cpns40, list(range(1, 20)), 40)
    p_19 = tmp_path / "bad_19ex.bin"
    p_19.write_bytes(pack_header(HW_MODE_TREE, 0, 0, 1, 0, 40, 1, len(bad_19ex)) + bad_19ex)
    assert _run_rc([str(binary), str(p_19), str(out_p)]) == 9

    bad_mat_only = pack_tree_task(0.05, 0.01, 0.1, 0.04, 1.0, 40, 0, pms40, cpns40, [40], 40)
    p_mo = tmp_path / "bad_mat_only.bin"
    p_mo.write_bytes(pack_header(HW_MODE_TREE, 0, 0, 1, 0, 40, 1, len(bad_mat_only)) + bad_mat_only)
    assert _run_rc([str(binary), str(p_mo), str(out_p)]) == 9

    # rc=10: NaN, +Inf, -Inf in probe, analytic, and tree modes
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        pay = struct.pack("<2d", 1.0, bad_val)
        p_nf = tmp_path / "nonfin.bin"
        p_nf.write_bytes(pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, len(pay)) + pay)
        assert _run_rc([str(binary), str(p_nf), str(out_p)]) == 10

    bad_a_ninf = pack_analytic_task(0.05, 0.01, 1.0, 0.95, float("-inf"), 1.0, 2, [2.0], [0.90], [1.0], k_max=4)
    p_anf = tmp_path / "bad_a_ninf.bin"
    p_anf.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 4, 0, 1, len(bad_a_ninf)) + bad_a_ninf)
    assert _run_rc([str(binary), str(p_anf), str(out_p)]) == 10

    bad_t_ninf = pack_tree_task(0.05, 0.01, 0.1, 0.04, float("-inf"), 10, 0, [0.99**m for m in range(11)], [0.0] * 11, [5], 16)
    p_tnf = tmp_path / "bad_t_ninf.bin"
    p_tnf.write_bytes(pack_header(HW_MODE_TREE, 0, 0, 1, 0, 16, 1, len(bad_t_ninf)) + bad_t_ninf)
    assert _run_rc([str(binary), str(p_tnf), str(out_p)]) == 10

    # rc=14: post-compute finiteness guard in probe (exp(800), log(0), log(-1)) AND analytic overflow
    for flag, bad_x, tag in [(1, 800.0, "exp_ovf"), (0, 0.0, "ln_zero"), (0, -1.0, "ln_neg")]:
        ovf_pay = struct.pack("<2d", 1.0, bad_x)
        p_ovf = tmp_path / f"{tag}.bin"
        out_ovf = tmp_path / f"out_{tag}.bin"
        p_ovf.write_bytes(pack_header(HW_MODE_PROBE, flag, 2, 0, 0, 0, 1, len(ovf_pay)) + ovf_pay)
        assert _run_rc([str(binary), str(p_ovf), str(out_ovf)]) == 14
        assert not out_ovf.exists()

    ovf_task = pack_analytic_from_curve(curve, 0.05, 0.01, 2.0, 10.0, 1e308, 3, [3.0, 4.0, 5.0])
    p_ao = tmp_path / "a_ovf.bin"
    out_ao = tmp_path / "out_a_ovf.bin"
    p_ao.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 32, 0, 1, len(ovf_task)) + ovf_task)
    assert _run_rc([str(binary), str(p_ao), str(out_ao)]) == 14
    assert not out_ao.exists()

    # rc=15: Jamshidian non-convergence gate (impossible negative-coupon swaption K=-5.0)
    unconv = pack_analytic_from_curve(curve, 0.05, 0.01, 2.0, -5.0, 10000.0, 2, [3.0, 4.0, 5.0])
    p_uc = tmp_path / "unconv.bin"
    out_uc = tmp_path / "out_unconv.bin"
    p_uc.write_bytes(pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 32, 0, 1, len(unconv)) + unconv)
    assert _run_rc([str(binary), str(p_uc), str(out_uc)]) == 15
    assert not out_uc.exists()


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_scalar", "c_simd"])
def test_toctou_free_aliasing_guard_preserves_input(binary: Path, tmp_path: Path) -> None:
    good_pay = struct.pack("<2d", 1.0, 2.0)
    good_bytes = pack_header(HW_MODE_PROBE, 1, 2, 0, 0, 0, 1, len(good_pay)) + good_pay
    p_alias = tmp_path / "alias_in.bin"
    p_alias.write_bytes(good_bytes)

    assert _run_rc([str(binary), str(p_alias), str(p_alias)]) == 12
    assert p_alias.read_bytes() == good_bytes

    p_hlink = tmp_path / "alias_hardlink.bin"
    os.link(p_alias, p_hlink)
    assert _run_rc([str(binary), str(p_alias), str(p_hlink)]) == 12
    assert p_alias.read_bytes() == good_bytes


# ---------------------------------------------------------------------------
# 5. Quantitative Finance, Astra 10Yx20Y Regression & Non-Circular Affine Checks
# ---------------------------------------------------------------------------


def test_jamshidian_astra_10yx20y_extreme_vol_regression() -> None:
    """Astra C#1 regression: 2026 curve, annual 10Yx20Y, a=0.03, sigma=0.05, K=1%.
    Must achieve Jamshidian residual <= 1e-11 and payer-receiver parity < 1e-10 bp across all 3 binaries.
    """
    curve = load_regimes()[2]
    a, sig, t0, k_swap = 0.03, 0.05, 10.0, 0.01
    t_pay = [10.0 + float(i) for i in range(1, 21)]
    p0 = curve.discount(t0)
    p_pay = [curve.discount(t) for t in t_pay]
    tau_pay = [1.0] * len(t_pay)

    ref_payer, ref_x = _ref_jamshidian(a, sig, t0, p0, t_pay, p_pay, tau_pay, k_swap, is_receiver=False)
    ref_rec, _ = _ref_jamshidian(a, sig, t0, p0, t_pay, p_pay, tau_pay, k_swap, is_receiver=True)

    t_p = pack_analytic_from_curve(curve, a, sig, t0, k_swap, 10000.0, 2, t_pay)
    t_r = pack_analytic_from_curve(curve, a, sig, t0, k_swap, 10000.0, 3, t_pay)
    raw = pack_header(HW_MODE_ANALYTIC, 0, 2, 0, 32, 0, 1, len(t_p) + len(t_r)) + t_p + t_r

    var_fac = (sig * sig / (4.0 * a)) * (1.0 - math.exp(-2.0 * a * t0))
    bs = [(1.0 - math.exp(-a * (t - t0))) / a for t in t_pay]
    atils = [(p / p0) * math.exp(-var_fac * b * b) for p, b in zip(p_pay, bs)]
    cs = [k_swap * 1.0 for _ in t_pay]
    cs[-1] += 1.0

    for b in ALL_BINS:
        out = run_binary(b, raw)["analytic"]
        payer, rec = out[0], out[1]
        resid = abs(sum(c * at * math.exp(-bk * payer["r_star"]) for c, at, bk in zip(cs, atils, bs)) - 1.0)
        parity = abs((payer["price"] - rec["price"]) - payer["pv_underlying"])
        assert resid <= 1e-11, f"{b.name} Jamshidian residual {resid:.3e} > 1e-11"
        assert parity < 1e-10, f"{b.name} payer-receiver parity {parity:.3e} >= 1e-10 bp"
        assert abs(payer["price"] - ref_payer * 10000.0) < 1e-9
        assert abs(rec["price"] - ref_rec * 10000.0) < 1e-9
        assert abs(payer["r_star"] - ref_x) < 1e-12
        assert payer["zcb_fit_err"] < 1e-13


def test_noncircular_affine_short_rate_expectation_from_actual_r0() -> None:
    """Independent verification of P(0, T) = E^Q[exp(-int_0^T r_s ds)] using actual short rate
    r0 = f^M(0, 0) = (BETA0 + BETA1)/100 and exact Svensson instantaneous forward curve f^M(0, t).
    """
    a, sig = 0.05, 0.01
    for curve in load_regimes():
        r0 = curve.zero_yield(0.0)
        assert abs(r0 - (curve.beta0 + curve.beta1) / 100.0) < 1e-15

        def inst_fwd(t: float, c: GSWCurve = curve) -> float:
            # Exact GSW Svensson instantaneous forward rate f^M(0, t) = d(t * y(t)) / dt
            if t <= 0.0:
                return c.zero_yield(0.0)
            x1 = t / c.tau1
            x2 = t / c.tau2
            e1 = math.exp(-x1)
            e2 = math.exp(-x2)
            return (c.beta0 + c.beta1 * e1 + c.beta2 * x1 * e1 + c.beta3 * x2 * e2) / 100.0

        assert abs(inst_fwd(0.0) - r0) < 1e-15

        for T in (1.0, 5.0, 10.0, 20.0):
            # Hull-White 1F: int_0^T r_s ds = int_0^T alpha(s) ds + int_0^T x_s ds
            # where alpha(s) = f^M(0, s) + (sig^2 / (2 a^2)) * (1 - exp(-a s))^2
            # and Var(int_0^T x_s ds) = (sig^2 / a^2) * int_0^T (1 - exp(-a (T - s)))^2 ds
            mean_int, _ = quad(
                lambda s: inst_fwd(s) + (sig * sig / (2.0 * a * a)) * (1.0 - math.exp(-a * s)) ** 2,
                0.0,
                T,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            var_int, _ = quad(
                lambda s, t_mat=T: (sig * sig / (a * a)) * (1.0 - math.exp(-a * (t_mat - s))) ** 2,
                0.0,
                T,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            p_expected = math.exp(-mean_int + 0.5 * var_int)
            p_market = curve.discount(T)
            assert abs(p_expected - p_market) < 1e-13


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
                ref_p, _ = _ref_jamshidian(a, sig, exp_y, curve.discount(exp_y), t_pay, p_pay, tau, k, is_rec)
                refs.append(ref_p * 10000.0)

    # Independent Cap & Floor pricing references (not just parity!)
    t_cap = [0.5 + 0.5 * i for i in range(1, 10)]
    p_cap = [curve.discount(t) for t in t_cap]
    tau_cap = [0.5] * len(t_cap)
    k_cap = curve.par_swap_rate(0.5, t_cap) + 0.0025
    tasks.append(pack_analytic_from_curve(curve, a, sig, 0.5, k_cap, 10000.0, 4, t_cap))
    refs.append(_ref_capfloor(a, sig, 0.5, curve.discount(0.5), t_cap, p_cap, tau_cap, k_cap, is_floor=False) * 10000.0)
    tasks.append(pack_analytic_from_curve(curve, a, sig, 0.5, k_cap, 10000.0, 5, t_cap))
    refs.append(_ref_capfloor(a, sig, 0.5, curve.discount(0.5), t_cap, p_cap, tau_cap, k_cap, is_floor=True) * 10000.0)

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
def test_bermudan_no_arbitrage_interpolated_boundary_greeks_and_3way_parity(regime_idx: int) -> None:
    rg = load_regimes()[regime_idx]
    a, sig, dt, n_steps = 0.05, 0.01, 0.05, 200
    k_10 = rg.par_swap_rate(1.0, [float(y) for y in range(2, 11)])
    cpn_10 = {round(y / dt): k_10 * 1.0 for y in range(1, 11)}
    ex_all = [round(y / dt) for y in range(1, 10)]

    for is_rec in (0, 1):
        t_tasks = [
            pack_tree_from_curve(rg, a, sig, dt, k_10, 10000.0, n_steps, is_rec, cpn_10, ex_all, 200, 0.0),
            pack_tree_from_curve(rg, a, sig, dt, k_10, 10000.0, n_steps, is_rec, cpn_10, ex_all, 200, +1e-4),
            pack_tree_from_curve(rg, a, sig, dt, k_10, 10000.0, n_steps, is_rec, cpn_10, ex_all, 200, -1e-4),
            pack_tree_from_curve(rg, a, sig + 1e-4, dt, k_10, 10000.0, n_steps, is_rec, cpn_10, ex_all, 200, 0.0),
            pack_tree_from_curve(rg, a, sig - 1e-4, dt, k_10, 10000.0, n_steps, is_rec, cpn_10, ex_all, 200, 0.0),
        ]
        a_tasks = [
            pack_analytic_from_curve(
                rg, a, sig, float(ex_y), k_10, 10000.0, 2 + is_rec, [float(y) for y in range(ex_y + 1, 11)]
            )
            for ex_y in range(1, 10)
        ]
        pay = b"".join(a_tasks) + b"".join(t_tasks)
        raw_in = pack_header(HW_MODE_COMBINED, 0, len(a_tasks), len(t_tasks), 32, 200, 1, len(pay)) + pay

        out_arm = run_binary(BIN_ARM64, raw_in)
        out_c = run_binary(BIN_C, raw_in)
        out_simd = run_binary(BIN_C_SIMD, raw_in)

        berm, t_up, t_dn, t_vup, t_vdn = out_arm["trees"]
        max_eu = max(x["price"] for x in out_arm["analytic"])
        assert berm["max_zcb_err"] < 1e-14
        assert berm["min_prob"] > 0.0
        assert berm["price"] > max_eu
        assert berm["ex_count"] == 9

        # Independent pure-Python Bermudan price, interpolated boundaries, DV01, and Vega checks
        ref_p, ref_bds = _ref_bermudan_tree(rg, a, sig, dt, n_steps, bool(is_rec), cpn_10, set(ex_all))
        ref_up, _ = _ref_bermudan_tree(rg, a, sig, dt, n_steps, bool(is_rec), cpn_10, set(ex_all), bump_dec=+1e-4)
        ref_dn, _ = _ref_bermudan_tree(rg, a, sig, dt, n_steps, bool(is_rec), cpn_10, set(ex_all), bump_dec=-1e-4)
        ref_vup, _ = _ref_bermudan_tree(rg, a, sig + 1e-4, dt, n_steps, bool(is_rec), cpn_10, set(ex_all))
        ref_vdn, _ = _ref_bermudan_tree(rg, a, sig - 1e-4, dt, n_steps, bool(is_rec), cpn_10, set(ex_all))

        assert abs(berm["price"] - ref_p) < 1e-9
        dv01 = (t_up["price"] - t_dn["price"]) / 2.0
        ref_dv01 = (ref_up - ref_dn) / 2.0
        vega = (t_vup["price"] - t_vdn["price"]) / 2.0
        ref_vega = (ref_vup - ref_vdn) / 2.0
        assert abs(dv01 - ref_dv01) < 1e-9
        assert abs(vega - ref_vega) < 1e-9
        assert (dv01 < 0.0) if is_rec else (dv01 > 0.0)
        assert vega > 0.0

        for idx_bd in range(9):
            assert abs(berm["ex_boundary"][idx_bd] - ref_bds[idx_bd]) < 1e-10

        # 3-way binary parity for price and interpolated exercise boundaries
        for cmp_out in (out_c, out_simd):
            assert abs(berm["price"] - cmp_out["trees"][0]["price"]) < 1e-10
            for idx_bd in range(9):
                assert abs(berm["ex_boundary"][idx_bd] - cmp_out["trees"][0]["ex_boundary"][idx_bd]) < 1e-10


def test_benchmark_receipt_parity_enforced() -> None:
    bench_p = ROOT / "results" / "benchmark_results.json"
    if not bench_p.is_file():
        pytest.skip("benchmark_results.json not generated yet")
    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    for key, wk in bench["workloads"].items():
        assert wk["max_abs_diff_bps"] < 1e-9, f"{key} parity {wk['max_abs_diff_bps']} >= 1e-9"
