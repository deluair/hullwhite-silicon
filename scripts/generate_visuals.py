#!/usr/bin/env python3
"""Generate publication-grade header (assets/header.jpg) and 4-panel empirical +
benchmark figure (assets/hullwhite_benchmark.png) strictly from real JSON receipts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from hw_protocol import load_regimes

ASSETS_DIR = ROOT / "assets"
RESULTS_DIR = ROOT / "results"


def build_header(emp: dict) -> None:
    """Publication-grade dark editorial header: Hull-White lattice + US Treasury regimes.
    Zero premature badges, zero fake metrics.
    """
    regimes = load_regimes()
    fig = plt.figure(figsize=(16.0, 5.2), dpi=150, facecolor="#0B132B")

    # Background subtle trinomial lattice art on right side
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B132B")
    ax_bg.set_xlim(0, 16)
    ax_bg.set_ylim(0, 5.2)
    ax_bg.axis("off")

    # Subtle grid lines
    for y in np.linspace(0.4, 4.8, 12):
        ax_bg.plot([0, 16], [y, y], color="#1C2541", lw=0.6, alpha=0.45)
    for x in np.linspace(0.5, 15.5, 16):
        ax_bg.plot([x, x], [0, 5.2], color="#1C2541", lw=0.6, alpha=0.35)

    # Stylized Hull-White (1994) trinomial tree with j_max top/bottom branching on the right
    j_max = 4
    n_steps = 11
    x0, dx = 8.8, 0.56
    y_mid, dy = 2.6, 0.42
    for m in range(n_steps):
        lim = min(m, j_max)
        xm = x0 + m * dx
        xn = x0 + (m + 1) * dx
        for j in range(-lim, lim + 1):
            ym = y_mid + j * dy
            if j == j_max:
                children = (j, j - 1, j - 2)
                col = "#F59E0B"
                lw = 1.0
            elif j == -j_max:
                children = (j + 2, j + 1, j)
                col = "#F59E0B"
                lw = 1.0
            else:
                children = (j + 1, j, j - 1)
                col = "#38BDF8"
                lw = 0.75
            for c_j in children:
                ax_bg.plot([xm, xn], [ym, y_mid + c_j * dy], color=col, lw=lw, alpha=0.32)
            ax_bg.scatter([xm], [ym], s=14, color="#E2E8F0", alpha=0.55, zorder=3)

    # Overlay actual 2026-12 Bermudan 10NC1 Payer exercise boundary trajectory across lattice
    b_2026 = next(
        r for r in emp["bermudan_10nc1"] if r["regime_id"] == "current_2026_12" and r["side"] == "payer" and r["sigma_bps"] == 100
    )
    bd = b_2026["exercise_boundary_pct"]
    bx = np.linspace(x0 + 1.5 * dx, x0 + (n_steps - 0.3) * dx, len(bd))
    # Map short-rate boundary [5.0%, 7.5%] smoothly onto upper lattice band
    bd_arr = np.array(bd)
    by = y_mid + 0.55 + (bd_arr - bd_arr.min()) / max(float(np.ptp(bd_arr)), 1e-6) * 1.15
    ax_bg.plot(bx, by, color="#F43F5E", lw=2.6, zorder=5)
    ax_bg.scatter(bx, by, s=36, color="#F43F5E", edgecolor="#FFF1F2", lw=0.8, zorder=6)
    ax_bg.text(
        bx[-1],
        4.62,
        "Bermudan Early-Exercise Boundary r*(t)",
        color="#FDA4AF",
        fontsize=9.8,
        ha="right",
        fontfamily="DejaVu Sans",
        fontweight="bold",
    )

    # Mini inset of the 3 real Federal Reserve GSW Treasury curves at bottom-left
    ax_in = fig.add_axes([0.055, 0.13, 0.42, 0.34], facecolor="#111C38")
    ts = np.linspace(0.5, 30.0, 120)
    palette = ["#38BDF8", "#F59E0B", "#34D399"]
    for rg, col in zip(regimes, palette):
        ys = [rg.zero_yield(float(t)) * 100.0 for t in ts]
        ax_in.plot(ts, ys, color=col, lw=2.0, label=f"{rg.date} ({rg.label.split(' ', 1)[1]})")
    ax_in.set_xlabel("Maturity (Years)", color="#94A3B8", fontsize=8.5)
    ax_in.set_ylabel("Zero Yield (%)", color="#94A3B8", fontsize=8.5)
    ax_in.tick_params(colors="#94A3B8", labelsize=8)
    ax_in.set_xlim(0, 30)
    ax_in.set_ylim(0, 6.4)
    ax_in.grid(True, color="#1E293B", lw=0.6)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_in.spines[sp].set_color("#334155")
    ax_in.legend(
        loc="lower right",
        frameon=True,
        facecolor="#0B132B",
        edgecolor="#334155",
        labelcolor="#E2E8F0",
        fontsize=7.6,
    )

    # Editorial Title & Subtitle (top-left)
    ax_bg.text(
        0.88,
        4.35,
        "hullwhite-silicon",
        color="#F8FAFC",
        fontsize=34,
        fontweight="bold",
        fontfamily="DejaVu Sans",
    )
    ax_bg.text(
        0.90,
        3.72,
        "Hull-White (1990/1994) 1F Short-Rate Trinomial Tree, Jamshidian Swaptions\n"
        "& Bermudan Callable Backward Induction — Raw Apple Silicon ARM64+NEON",
        color="#CBD5E1",
        fontsize=12.5,
        linespacing=1.45,
        fontfamily="DejaVu Sans",
    )
    ax_bg.text(
        0.90,
        2.96,
        r"$dr_t = (\theta(t) - a\,r_t)\,dt + \sigma\,dW_t$   |   Federal Reserve GSW & FRED H.15 / SOFR",
        color="#38BDF8",
        fontsize=11.0,
        fontfamily="DejaVu Sans",
    )

    out_jpg = ASSETS_DIR / "header.jpg"
    fig.savefig(out_jpg, dpi=150, format="jpeg", pil_kwargs={"quality": 94})
    plt.close(fig)
    print(f"Wrote {out_jpg.relative_to(ROOT)} ({out_jpg.stat().st_size} B)")


def build_4panel_figure(emp: dict, bench: dict) -> None:
    """4-panel empirical + hardware benchmark chart strictly driven by JSON receipts."""
    regimes = load_regimes()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2), dpi=200, facecolor="#FFFFFF")
    fig.suptitle(
        "Hull-White 1F Interest-Rate Derivatives & Apple Silicon ARM64+NEON Performance",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        f"Primary Data: Federal Reserve Board GSW Zero-Coupon Curves & FRED H.15/SOFR  |  "
        f"Hardware: {bench['hardware']['cpu']} ({bench['hardware']['timer']})",
        ha="center",
        fontsize=10.0,
        color="#475569",
    )

    # --- Panel A: US Treasury Zero-Coupon Regimes + Bermudan Payer Exercise Boundaries ---
    ax = axes[0, 0]
    ts = np.linspace(0.5, 30.0, 150)
    colors = {"zlb_2020_08": "#0284C7", "inverted_2023_10": "#D97706", "current_2026_12": "#059669"}
    for rg in regimes:
        col = colors[rg.regime_id]
        ys = [rg.zero_yield(float(t)) * 100.0 for t in ts]
        ax.plot(ts, ys, color=col, lw=2.2, label=f"GSW {rg.date} ({rg.label.split(' ', 1)[1]})")
        # Overlay 10NC1 Payer early-exercise boundary r*(t_e) at 1Y..9Y
        brow = next(
            r
            for r in emp["bermudan_10nc1"]
            if r["regime_id"] == rg.regime_id and r["side"] == "payer" and r["sigma_bps"] == 100
        )
        ex_t = np.arange(1, 10)
        ax.plot(
            ex_t,
            brow["exercise_boundary_pct"],
            color=col,
            lw=1.4,
            ls="--",
            marker="o",
            ms=3.8,
            alpha=0.85,
        )
    ax.set_title("A. Federal Reserve GSW Curves & 10NC1 Payer Exercise Boundary r*(t)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("Maturity / Exercise Horizon (Years)", fontsize=9.5)
    ax.set_ylabel("Continuously Compounded Rate (%)", fontsize=9.5)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 8.2)
    ax.grid(True, color="#E2E8F0", lw=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="#F8FAFC")
    ax.text(
        10.2,
        7.35,
        "Dashed curves: Interpolated Bermudan 10NC1\nPayer boundary r*(t) (a=0.05, σ=100bp)",
        fontsize=8.0,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # --- Panel B: Tree-vs-Jamshidian (1989) Convergence ---
    ax = axes[0, 1]
    conv = emp["convergence_2yx5y"]
    ns = np.array([r["N"] for r in conv], dtype=float)
    errs = np.array([r["abs_err_bps"] for r in conv], dtype=float)
    ax.loglog(ns, errs, color="#2563EB", lw=2.3, marker="s", ms=6.5, label="HW94 Trinomial Tree |Tree − Jamshidian|")
    ref_line = errs[0] * (ns[0] / ns)
    ax.loglog(ns, ref_line, color="#94A3B8", lw=1.5, ls="--", label=r"$O(1/N)$ reference slope")
    offsets = [(6, 6), (-18, 9), (7, 5), (0, -14), (-14, -15), (6, 7)]
    for (n_v, e_v), (dx_o, dy_o) in zip(zip(ns, errs), offsets):
        ax.annotate(
            f"{e_v:.3f} bp",
            (n_v, e_v),
            textcoords="offset points",
            xytext=(dx_o, dy_o),
            fontsize=8.0,
            color="#1E3A8A",
        )
    ax.set_xlim(22, 520)
    ax.set_ylim(0.06, 5.5)
    ax.set_title("B. Tree Convergence to Exact Jamshidian (1989) 2Y×5Y ATM Swaption", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("Trinomial Tree Time Steps N (log scale)", fontsize=9.5)
    ax.set_ylabel("Absolute Pricing Error (bps on 10,000 notional)", fontsize=9.5)
    ax.grid(True, which="both", color="#E2E8F0", lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="#F8FAFC")
    max_zcb = max(r["max_zcb_err"] for r in conv)
    ax.text(
        0.97,
        0.93,
        f"Stage-2 Arrow-Debreu ZCB Fit\nmax |Σ Q − P^M| = {max_zcb:.2e}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": "#A7F3D0"},
    )

    # --- Panel C: Bermudan 10NC1 Value vs Max Co-Terminal European & Early-Exercise Premium ---
    ax = axes[1, 0]
    p_rows = [r for r in emp["bermudan_10nc1"] if r["side"] == "payer" and r["sigma_bps"] == 100]
    r_rows = [r for r in emp["bermudan_10nc1"] if r["side"] == "receiver" and r["sigma_bps"] == 100]
    labels = [f"{r['date'][:7]}\nPayer" for r in p_rows] + [f"{r['date'][:7]}\nReceiver" for r in r_rows]
    rows_all = p_rows + r_rows
    x = np.arange(len(rows_all))
    max_eu = np.array([r["max_european_bps"] for r in rows_all])
    prem = np.array([r["bermudan_premium_bps"] for r in rows_all])

    ax.bar(x, max_eu, width=0.58, color="#3B82F6", label="Max Co-Terminal European (Jamshidian)")
    ax.bar(x, prem, width=0.58, bottom=max_eu, color="#F59E0B", label="Bermudan Early-Exercise Premium")
    for xi, eu, pr, r in zip(x, max_eu, prem, rows_all):
        ax.text(
            xi,
            eu + pr + 12,
            f"+{pr:.1f} bp\n(+{r['bermudan_premium_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#92400E",
        )
    ax.set_title("C. Bermudan 10NC1 Swaption Decomposition & Early-Exercise Premia (σ=100bp)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Swaption Value (bps on 10,000 notional)", fontsize=9.5)
    ax.set_ylim(0, max(max_eu + prem) * 1.24)
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#F8FAFC")

    # --- Panel D: Apple Silicon Hardware Benchmark (Median Latency & Speedups) ---
    ax = axes[1, 1]
    wk_keys = ["analytic_1200", "tree_bermudan_180", "combined_1380"]
    wk_labels = [
        "Analytic Grid\n1,200 × 15 reps",
        "Trinomial Tree\n180 × N=200 × 8",
        "Combined Grid\n1,380 × 8 reps",
    ]
    w_x = np.arange(len(wk_keys))
    width = 0.27

    t_c = [bench["workloads"][k]["timings"]["c_scalar"]["median_ms"] for k in wk_keys]
    t_simd = [bench["workloads"][k]["timings"]["c_simd"]["median_ms"] for k in wk_keys]
    t_arm = [bench["workloads"][k]["timings"]["arm64"]["median_ms"] for k in wk_keys]

    arm_kb = bench["binaries"]["hullwhite_arm64"]["bytes"] / 1024.0
    ax.bar(w_x - width, t_c, width * 0.92, color="#94A3B8", label="hullwhite_c (-O3 scalar)")
    ax.bar(w_x, t_simd, width * 0.92, color="#38BDF8", label="hullwhite_c_simd (-O3 matched NEON-C)")
    ax.bar(w_x + width, t_arm, width * 0.92, color="#0F766E", label=f"hullwhite_arm64 ({arm_kb:.1f} KB raw ARM64+NEON)")

    for i, k in enumerate(wk_keys):
        w = bench["workloads"][k]
        sp_c = w["speedup_vs_c_scalar"]
        sp_s = w["speedup_vs_c_simd"]
        ax.text(
            w_x[i] + width + 0.03,
            t_arm[i] + max(t_c) * 0.03,
            f"{t_arm[i]:.1f}ms\n{sp_c:.2f}× C\n{sp_s:.2f}× SIMD",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#0F766E",
        )
        ax.text(
            w_x[i] - width,
            t_c[i] + max(t_c) * 0.015,
            f"{t_c[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#475569",
        )
        ax.text(
            w_x[i],
            t_simd[i] + max(t_c) * 0.015,
            f"{t_simd[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#0369A1",
        )

    ax.set_title("D. Apple Silicon Hardware Benchmark (Median ms, Lower Is Better)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_xticks(w_x)
    ax.set_xticklabels(wk_labels, fontsize=8.8)
    ax.set_ylabel("Kernel Compute Time (ms, CNTVCT_EL0)", fontsize=9.5)
    ax.set_ylim(0, max(t_c) * 1.25)
    ax.grid(True, axis="y", color="#E2E8F0", lw=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="#F8FAFC")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.925])
    out_png = ASSETS_DIR / "hullwhite_benchmark.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_png.relative_to(ROOT)} ({out_png.stat().st_size} B)")


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    emp = json.loads((RESULTS_DIR / "empirical_results.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    build_header(emp)
    build_4panel_figure(emp, bench)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
