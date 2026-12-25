#!/usr/bin/env python3
"""Run empirical Hull-White 1F derivative analysis and Apple Silicon hardware benchmarks.

Outputs verified JSON receipts:
  - results/empirical_results.json
  - results/benchmark_results.json
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import statistics
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mpmath as mp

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
    pack_header,
    pack_tree_from_curve,
    run_binary,
)

RESULTS_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_brand() -> str:
    proc = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else platform.processor()


def _build_dense_probe_grids() -> list[tuple[str, int, list[float], object]]:
    """Build dense 1,200+ point audit grids covering subnormals, seams, and mixed lanes."""
    ln_xs = (
        [
            5e-324,
            1e-320,
            2.2250738585072014e-308,
            1e-307,
            1e-200,
            1e-100,
            1e-50,
            0.5,
            0.7071067811865475,
            0.9999999,
            1.0,
            1.0000001,
            math.sqrt(2.0),
            math.e,
            1e100,
            1e308,
        ]
        + [math.ldexp(1.0 + (i % 64) / 64.0, -1074 + i * 2) for i in range(1040)]
        + [0.999 + 0.002 * i / 200 for i in range(201)]
    )
    exp_xs = (
        [
            -745.13,
            -744.0,
            -709.0,
            -708.396,
            -100.0,
            -1.0,
            0.0,
            0.34657359,
            1.0,
            10.0,
            100.0,
            709.0,
            709.7827,
        ]
        + [-745.13 + (709.7827 + 745.13) * i / 1000 for i in range(1001)]
        + [-745.13 + 37.0 * i / 200 for i in range(201)]
    )
    erfc_xs = (
        [
            -10.0,
            -4.5,
            -4.0,
            -2.0,
            -0.46875,
            0.0,
            0.46875,
            1.0,
            3.99,
            4.0,
            4.01,
            10.0,
            26.0,
            # Mixed-region lane pairs
            0.2,
            1.5,
            2.5,
            6.0,
            0.1,
            8.0,
        ]
        + [-10.0 + 36.5 * i / 1000 for i in range(1001)]
        + [3.95 + 0.10 * i / 200 for i in range(201)]
    )
    phi_xs = (
        [
            -35.0,
            -20.0,
            -8.0,
            -5.656854249492381,
            -5.656854249492380,
            -5.651,
            -3.0,
            -1.5,
            -1.0,
            0.0,
            1.0,
            1.5,
            3.0,
            5.651,
            8.0,
            # Mixed-region lane pairs
            -10.0,
            0.25,
            -0.5,
            -6.0,
        ]
        + [-36.0 + 44.0 * i / 1000 for i in range(1001)]
        + [-5.70 + 0.10 * i / 250 for i in range(251)]
    )
    return [
        ("ln_2d", 0, ln_xs, mp.log),
        ("exp_2d", 1, exp_xs, mp.exp),
        ("erfc_2d", 2, erfc_xs, mp.erfc),
        ("phi_2d", 3, phi_xs, lambda z: mp.mpf("0.5") * mp.erfc(-z / mp.sqrt(2))),
    ]


def run_math_probe_audit() -> dict[str, dict]:
    mp.mp.dps = 80
    specs = _build_dense_probe_grids()
    summary = {}
    for name, flag, xs, ref_fn in specs:
        pay = struct.pack(f"<{len(xs)}d", *xs)
        raw_in = pack_header(HW_MODE_PROBE, flag, len(xs), 0, 0, 0, 1, len(pay)) + pay
        vals = run_binary(BIN_ARM64, raw_in)["values"]
        worst_ulp = 0.0
        worst_x = xs[0]
        for x, y in zip(xs, vals):
            ex = ref_fn(mp.mpf(x))
            ef = float(ex)
            u = 0.0 if (ef == 0.0 and y == 0.0) else float(abs(mp.mpf(y) - ex) / mp.mpf(math.ulp(ef)))
            if u > worst_ulp:
                worst_ulp = u
                worst_x = x
        summary[name] = {
            "n_points": len(xs),
            "max_ulp": round(worst_ulp, 4),
            "worst_input": worst_x,
        }
    return summary


def run_empirical_study() -> dict:
    regimes = load_regimes()
    a_base, sig_base = 0.05, 0.01

    # 1. Tree-vs-Jamshidian convergence table (2026-12 curve, 2Yx5Y ATM Payer Swaption)
    cur = regimes[2]
    t_2x5 = [2.0 + 0.5 * i for i in range(1, 11)]
    k_2x5 = cur.par_swap_rate(2.0, t_2x5)
    a_pay = pack_analytic_from_curve(cur, a_base, sig_base, 2.0, k_2x5, 10000.0, 2, t_2x5)
    jam_2x5 = run_binary(
        BIN_ARM64, pack_header(HW_MODE_ANALYTIC, 0, 1, 0, 32, 0, 1, len(a_pay)) + a_pay
    )["analytic"][0]

    conv_rows = []
    for n_steps in (28, 56, 70, 140, 280, 350):
        dt = 7.0 / n_steps
        ex_m = round(2.0 / dt)
        cpn = {round(t / dt): k_2x5 * 0.5 for t in t_2x5}
        t_task = pack_tree_from_curve(cur, a_base, sig_base, dt, k_2x5, 10000.0, n_steps, 0, cpn, [ex_m], 400)
        res = run_binary(
            BIN_ARM64, pack_header(HW_MODE_TREE, 0, 0, 1, 0, 400, 1, len(t_task)) + t_task
        )["trees"][0]
        err = res["price"] - jam_2x5["price"]
        conv_rows.append(
            {
                "N": n_steps,
                "dt": round(dt, 6),
                "j_max": res["j_max"],
                "jamshidian_bps": round(jam_2x5["price"], 6),
                "tree_bps": round(res["price"], 6),
                "signed_err_bps": round(err, 6),
                "abs_err_bps": round(abs(err), 6),
                "max_zcb_err": res["max_zcb_err"],
                "min_prob": round(res["min_prob"], 6),
            }
        )

    # 2. Jamshidian European Swaption Matrix (1Yx5Y, 2Yx5Y, 5Yx5Y, 5Yx10Y, 10Yx10Y) + 5Y Cap/Floor
    swaption_tenors = [(1, 5), (2, 5), (5, 5), (5, 10), (10, 10)]
    swaption_matrix = []
    for rg in regimes:
        a_tasks = []
        meta = []
        for exp_y, ten_y in swaption_tenors:
            t_pay = [exp_y + 0.5 * i for i in range(1, ten_y * 2 + 1)]
            k_atm = rg.par_swap_rate(float(exp_y), t_pay)
            a_tasks.append(pack_analytic_from_curve(rg, a_base, sig_base, float(exp_y), k_atm, 10000.0, 2, t_pay))
            a_tasks.append(pack_analytic_from_curve(rg, a_base, sig_base, float(exp_y), k_atm, 10000.0, 3, t_pay))
            meta.append((f"{exp_y}Yx{ten_y}Y", k_atm))
        t_cap = [0.5 + 0.5 * i for i in range(1, 10)]
        k_cap = rg.par_swap_rate(0.5, t_cap)
        a_tasks.append(pack_analytic_from_curve(rg, a_base, sig_base, 0.5, k_cap, 10000.0, 4, t_cap))
        a_tasks.append(pack_analytic_from_curve(rg, a_base, sig_base, 0.5, k_cap, 10000.0, 5, t_cap))

        pay = b"".join(a_tasks)
        out = run_binary(
            BIN_ARM64, pack_header(HW_MODE_ANALYTIC, 0, len(a_tasks), 0, 32, 0, 1, len(pay)) + pay
        )["analytic"]

        entries = {}
        for idx, (label, k_atm) in enumerate(meta):
            p_res = out[2 * idx]
            r_res = out[2 * idx + 1]
            entries[label] = {
                "atm_swap_pct": round(k_atm * 100.0, 4),
                "payer_bps": round(p_res["price"], 4),
                "receiver_bps": round(r_res["price"], 4),
                "parity_err": abs((p_res["price"] - r_res["price"]) - p_res["pv_underlying"]),
                "r_star_shift_pct": round(p_res["r_star"] * 100.0, 4),
            }
        entries["5Y_Cap_ATM_bps"] = round(out[-2]["price"], 4)
        entries["5Y_Floor_ATM_bps"] = round(out[-1]["price"], 4)
        swaption_matrix.append({"regime_id": rg.regime_id, "label": rg.label, "date": rg.date, "quotes": entries})

    # 3. Bermudan 10NC1 Callable Swaptions across all 3 Regimes x Volatility {60, 100, 140} bps
    # Plus DV01, Gamma (±1 bp parallel bump), Vega (±1 bp vol bump), and exact exercise boundary r*(t_e)!
    dt = 0.05
    n_steps = 200
    ex_all = [round(y / dt) for y in range(1, 10)]
    bermudan_summary = []

    for rg in regimes:
        k_10 = rg.par_swap_rate(1.0, [float(y) for y in range(2, 11)])
        cpn_10 = {round(y / dt): k_10 * 1.0 for y in range(1, 11)}
        for sig_bps in (60, 100, 140):
            sig = sig_bps / 10000.0
            for side_idx, side_name in ((0, "payer"), (1, "receiver")):
                # Batch 5 tree evaluations: base, curve +1bp, curve -1bp, vol +1bp, vol -1bp
                t_tasks = [
                    pack_tree_from_curve(rg, a_base, sig, dt, k_10, 10000.0, n_steps, side_idx, cpn_10, ex_all, 200, 0.0),
                    pack_tree_from_curve(rg, a_base, sig, dt, k_10, 10000.0, n_steps, side_idx, cpn_10, ex_all, 200, +1e-4),
                    pack_tree_from_curve(rg, a_base, sig, dt, k_10, 10000.0, n_steps, side_idx, cpn_10, ex_all, 200, -1e-4),
                    pack_tree_from_curve(rg, a_base, sig + 1e-4, dt, k_10, 10000.0, n_steps, side_idx, cpn_10, ex_all, 200, 0.0),
                    pack_tree_from_curve(rg, a_base, sig - 1e-4, dt, k_10, 10000.0, n_steps, side_idx, cpn_10, ex_all, 200, 0.0),
                ]
                # Batch all 9 co-terminal European swaptions (1Yx9Y .. 9Yx1Y) via Jamshidian
                a_tasks = [
                    pack_analytic_from_curve(
                        rg, a_base, sig, float(ex_y), k_10, 10000.0, 2 + side_idx, [float(y) for y in range(ex_y + 1, 11)]
                    )
                    for ex_y in range(1, 10)
                ]
                pay = b"".join(a_tasks) + b"".join(t_tasks)
                out = run_binary(
                    BIN_ARM64, pack_header(HW_MODE_COMBINED, 0, len(a_tasks), len(t_tasks), 32, 200, 1, len(pay)) + pay
                )
                eu_prices = [x["price"] for x in out["analytic"]]
                max_eu = max(eu_prices)
                best_eu_idx = eu_prices.index(max_eu) + 1  # expiry year 1..9

                t0, t_up, t_dn, t_vup, t_vdn = out["trees"]
                berm_p = t0["price"]
                prem = berm_p - max_eu
                dv01 = (t_up["price"] - t_dn["price"]) / 2.0  # bps per +1bp parallel shift
                gamma = (t_up["price"] - 2.0 * berm_p + t_dn["price"])  # bps per bp^2
                vega = (t_vup["price"] - t_vdn["price"]) / 2.0  # bps per +1bp normal vol

                bermudan_summary.append(
                    {
                        "regime_id": rg.regime_id,
                        "label": rg.label,
                        "date": rg.date,
                        "side": side_name,
                        "a": a_base,
                        "sigma_bps": sig_bps,
                        "strike_pct": round(k_10 * 100.0, 4),
                        "bermudan_bps": round(berm_p, 4),
                        "max_european_bps": round(max_eu, 4),
                        "best_coterminal": f"{best_eu_idx}Yx{10 - best_eu_idx}Y",
                        "bermudan_premium_bps": round(prem, 4),
                        "bermudan_premium_pct": round(prem / max_eu * 100.0, 2),
                        "dv01_bps_per_bp": round(dv01, 4),
                        "gamma_bps_per_bp2": round(gamma, 5),
                        "vega_bps_per_bp": round(vega, 4),
                        "max_zcb_err": t0["max_zcb_err"],
                        "min_prob": round(t0["min_prob"], 6),
                        "exercise_boundary_pct": [round(x * 100.0, 4) for x in t0["ex_boundary"][:9]],
                    }
                )

    # Also record an N=800 fine-grid Stage-2 ZCB fit observation for transparent worst-case reporting
    dt_800 = 7.0 / 800.0
    ex_800 = round(2.0 / dt_800)
    cpn_800 = {round(t / dt_800): k_2x5 * 0.5 for t in t_2x5}
    t_task_800 = pack_tree_from_curve(cur, a_base, sig_base, dt_800, k_2x5, 10000.0, 800, 0, cpn_800, [ex_800], 800)
    res_800 = run_binary(
        BIN_ARM64, pack_header(HW_MODE_TREE, 0, 0, 1, 0, 800, 1, len(t_task_800)) + t_task_800
    )["trees"][0]

    return {
        "schema": "hullwhite-silicon-empirical-v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "math_probe_ulp": run_math_probe_audit(),
        "tree_zcb_fit_n800_max_err": res_800["max_zcb_err"],
        "regimes": [
            {
                "regime_id": rg.regime_id,
                "label": rg.label,
                "date": rg.date,
                "sofr_pct": rg.sofr_pct,
                "dgs10_pct": rg.dgs10_pct,
                "slope_10y_2y_bps": rg.slope_10y_2y_bps,
                "gsw_curve_pct": {str(y): round(rg.zero_yield(float(y)) * 100.0, 4) for y in (1, 2, 3, 5, 7, 10, 20, 30)},
            }
            for rg in regimes
        ],
        "convergence_2yx5y": conv_rows,
        "jamshidian_matrix": swaption_matrix,
        "bermudan_10nc1": bermudan_summary,
    }


def run_hardware_benchmarks() -> dict:
    regimes = load_regimes()

    # Workload 1: 1,200 Analytic Swaption / Cap-Floor / ZBO grid across all 3 Treasury regimes
    a_tasks = []
    for rg in regimes:
        for t0, ten in [(1.0, 5), (2.0, 5), (5.0, 5), (5.0, 10), (10.0, 10)]:
            t_pay = [t0 + 0.5 * i for i in range(1, ten * 2 + 1)]
            k_atm = rg.par_swap_rate(t0, t_pay)
            for a_v in (0.03, 0.05, 0.10, 0.15):
                for sig in (0.006, 0.010, 0.014, 0.018):
                    for dk in (-0.005, 0.0, 0.005, 0.010, 0.015):
                        kind = 2 if dk >= 0.0 else 3
                        a_tasks.append(pack_analytic_from_curve(rg, a_v, sig, t0, k_atm + dk, 10000.0, kind, t_pay))
    assert len(a_tasks) == 1200

    # Workload 2: 180 Hull-White (1994) Trinomial Tree Bermudan 10NC1 (N=200) grid across all 3 regimes
    dt = 0.05
    ex_10 = [round(y / dt) for y in range(1, 10)]
    t_tasks = []
    for rg in regimes:
        k_10 = rg.par_swap_rate(1.0, [float(y) for y in range(2, 11)])
        for a_v in (0.03, 0.05, 0.08, 0.10):
            for sig in (0.006, 0.010, 0.014):
                for dk in (-0.010, -0.005, 0.0, 0.005, 0.010):
                    k = k_10 + dk
                    cpn = {round(y / dt): k * 1.0 for y in range(1, 11)}
                    is_rec = 1 if dk < 0.0 else 0
                    t_tasks.append(pack_tree_from_curve(rg, a_v, sig, dt, k, 10000.0, 200, is_rec, cpn, ex_10, 200))
    assert len(t_tasks) == 180

    a_pay = b"".join(a_tasks)
    t_pay_bytes = b"".join(t_tasks)
    workloads = [
        (
            "analytic_1200",
            "Analytic Swaption Grid (1,200 contracts x 15 reps)",
            pack_header(HW_MODE_ANALYTIC, 0, len(a_tasks), 0, 32, 0, 15, len(a_pay)) + a_pay,
            len(a_tasks) * 15,
        ),
        (
            "tree_bermudan_180",
            "Trinomial Tree 10NC1 Bermudan (180 trees x N=200 x 8 reps)",
            pack_header(HW_MODE_TREE, 0, 0, len(t_tasks), 0, 200, 8, len(t_pay_bytes)) + t_pay_bytes,
            len(t_tasks) * 8,
        ),
        (
            "combined_1380",
            "Full Combined Grid (1,200 Analytic + 180 Bermudan Trees x 8 reps)",
            pack_header(HW_MODE_COMBINED, 0, len(a_tasks), len(t_tasks), 32, 200, 8, len(a_pay) + len(t_pay_bytes))
            + a_pay
            + t_pay_bytes,
            (len(a_tasks) + len(t_tasks)) * 8,
        ),
    ]

    dis = subprocess.run(["objdump", "-d", str(BIN_ARM64)], check=True, capture_output=True, text=True).stdout
    dis_lines = dis.splitlines()
    neon_count = sum(1 for ln in dis_lines if (".2d" in ln or ".16b" in ln))
    insn_count = sum(1 for ln in dis_lines if re.match(r"^[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln))

    trials = 9
    bench_out = {}
    bins_order = [("c_scalar", BIN_C), ("c_simd", BIN_C_SIMD), ("arm64", BIN_ARM64)]
    for key, desc, raw_in, total_evals in workloads:
        # 1 warmup run per binary before interleaved measurement
        for _, bpath in bins_order:
            run_binary(bpath, raw_in)

        ms_by_bin: dict[str, list[float]] = {bname: [] for bname, _ in bins_order}
        outputs_ref: dict[str, dict] = {}
        for tr in range(trials):
            order = bins_order if (tr % 2 == 0) else list(reversed(bins_order))
            for bname, bpath in order:
                res = run_binary(bpath, raw_in)
                ms_by_bin[bname].append(res["elapsed_ms"])
                outputs_ref[bname] = res

        per_bin = {}
        for bname, _ in bins_order:
            ms_runs = ms_by_bin[bname]
            med = statistics.median(ms_runs)
            s_runs = sorted(ms_runs)
            q1 = s_runs[trials // 4]
            q3 = s_runs[(3 * trials) // 4]
            per_bin[bname] = {
                "median_ms": round(med, 4),
                "min_ms": round(min(ms_runs), 4),
                "iqr_ms": round(q3 - q1, 4),
                "throughput_per_sec": round(total_evals / (med / 1000.0), 1),
            }

        # Verify 3-way numerical parity on the exact benchmark workload (fail-closed!)
        max_diff = 0.0
        for cmp_name in ("c_scalar", "c_simd"):
            if "analytic" in outputs_ref["arm64"]:
                for x, y in zip(outputs_ref["arm64"]["analytic"], outputs_ref[cmp_name]["analytic"]):
                    max_diff = max(max_diff, abs(x["price"] - y["price"]))
            if "trees" in outputs_ref["arm64"]:
                for x, y in zip(outputs_ref["arm64"]["trees"], outputs_ref[cmp_name]["trees"]):
                    max_diff = max(max_diff, abs(x["price"] - y["price"]))
        if max_diff >= 1e-9:
            raise RuntimeError(f"Benchmark 3-way parity failed on {key}: max_diff={max_diff:.3e} >= 1e-9")

        med_arm = per_bin["arm64"]["median_ms"]
        bench_out[key] = {
            "description": desc,
            "total_evaluations": total_evals,
            "trials": trials,
            "timings": per_bin,
            "speedup_vs_c_scalar": round(per_bin["c_scalar"]["median_ms"] / med_arm, 3),
            "speedup_vs_c_simd": round(per_bin["c_simd"]["median_ms"] / med_arm, 3),
            "max_abs_diff_bps": max_diff,
        }

    return {
        "schema": "hullwhite-silicon-benchmark-v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "timer": "CNTVCT_EL0 / CNTFRQ_EL0",
        },
        "binaries": {
            "hullwhite_arm64": {
                "bytes": BIN_ARM64.stat().st_size,
                "sha256": sha256_file(BIN_ARM64),
                "instructions": insn_count,
                "neon_instructions": neon_count,
            },
            "hullwhite_c": {
                "bytes": BIN_C.stat().st_size,
                "sha256": sha256_file(BIN_C),
                "flags": "-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize",
            },
            "hullwhite_c_simd": {
                "bytes": BIN_C_SIMD.stat().st_size,
                "sha256": sha256_file(BIN_C_SIMD),
                "flags": "-O3 -mcpu=native (<arm_neon.h>, matched kernels)",
            },
        },
        "workloads": bench_out,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    emp = run_empirical_study()
    (RESULTS_DIR / "empirical_results.json").write_text(json.dumps(emp, indent=2) + "\n", encoding="utf-8")
    bench = run_hardware_benchmarks()
    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")

    print("=== Empirical & Benchmark Summary ===")
    for k, v in bench["workloads"].items():
        t = v["timings"]
        print(
            f"{k:18s}: c={t['c_scalar']['median_ms']:7.3f}ms  "
            f"c_simd={t['c_simd']['median_ms']:7.3f}ms  "
            f"arm64={t['arm64']['median_ms']:7.3f}ms  |  "
            f"vs_c={v['speedup_vs_c_scalar']:.2f}x  vs_simd={v['speedup_vs_c_simd']:.2f}x  "
            f"max_diff={v['max_abs_diff_bps']:.2e}"
        )
    print("\n=== Bermudan 10NC1 Early-Exercise Premia (a=0.05, sigma=100bps) ===")
    for row in emp["bermudan_10nc1"]:
        if row["sigma_bps"] == 100:
            print(
                f"{row['label']:22s} {row['side']:8s} K={row['strike_pct']:5.2f}%  "
                f"Berm={row['bermudan_bps']:6.2f}  MaxEU={row['max_european_bps']:6.2f} ({row['best_coterminal']})  "
                f"Prem=+{row['bermudan_premium_bps']:5.2f}bps (+{row['bermudan_premium_pct']:4.1f}%)  "
                f"DV01={row['dv01_bps_per_bp']:+6.2f}  Vega={row['vega_bps_per_bp']:5.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
