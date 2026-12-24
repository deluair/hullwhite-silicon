# hullwhite-silicon

![hullwhite-silicon header](assets/header.jpg)

**Hull-White (1990/1994) One-Factor Short-Rate Trinomial Tree, Exact Analytic Zero-Coupon Bond Options, Jamshidian (1989) European Swaptions, Caps/Floors, and Bermudan Callable Swaption Backward Induction — Raw Apple Silicon ARM64+NEON.**

`hullwhite-silicon` emits a standalone, ad-hoc codesigned, zero-dependency **16,704-byte** Apple Silicon ARM64 Mach-O binary (`dist/hullwhite_arm64`, zero `libc`/`libm` imports, empty `nm -u`, empty `otool -L`) directly from Python (`scripts/build_arm64.py`), evaluated on primary **Federal Reserve Board Gürkaynak-Sack-Wright (GSW)** daily zero-coupon Treasury yield curves and **FRED H.15 / SOFR** rates across three distinct monetary regimes (`2020-08-04` ZLB Trough, `2023-10-19` Inverted Peak, and `2026-12-18` Current Curve).

---

## Model & Numerical Architecture

Under the risk-neutral measure $\mathbb{Q}$, the Hull-White (1990) one-factor short rate evolves as:

$$dr_t = \bigl(\theta(t) - a\,r_t\bigr)\,dt + \sigma\,dW_t, \qquad a > 0,\ \sigma > 0$$

where $\theta(t)$ fits the observed initial discount curve $P^M(0, t)$ identically.

### 1. Exact Analytic Kernel (`mode = 1` / `3`)
- **Affine Zero-Coupon Bond Formula:** $P(t, T; r_t) = A(t, T)\exp(-B(t, T)\,r_t)$ with $B(t, T) = \frac{1 - e^{-a(T-t)}}{a}$, matching the initial GSW discount curve $P^M(0, T)$ to machine precision (`< 1e-14`).
- **Zero-Coupon Bond Options (`ZBC`/`ZBP`):** Exact Black-Scholes-type $\Phi(h)$ pricing using branchless 2-wide NEON `_ln_2d`, `_exp_2d`, and `_phi_2d`.
- **Jamshidian (1989) European Swaptions (`1Y×5Y`, `2Y×5Y`, `5Y×5Y`, `5Y×10Y`, `10Y×10Y`):** Solves $\sum_{k=1}^K c_k \tilde{A}(T_0, T_k) e^{-B(T_0, T_k) x^*} = 1$ via vectorized 2-leg NEON Newton-Raphson (`< 1e-14` step tolerance), decomposing payer/receiver swaptions into portfolios of exact ZBOs.
- **Interest-Rate Caps & Floors:** Exact sum of ZBP/ZBC caplets/floorlets verifying put-call parity (`Cap - Floor == Payer Swap`) to `< 1e-11`.

### 2. Hull-White (1994) Trinomial Tree & Bermudan Backward Induction (`mode = 2` / `3`)
- **Stage 1 (Exact OU Moments & Positive Probabilities):** Conditional variance $V = \frac{\sigma^2}{2a}(1 - e^{-2a\Delta t})$, $\Delta R = \sqrt{3V}$, drift $M = e^{-a\Delta t} - 1 \in (-1, 0)$, and branching cap $j_{\max} = \lceil 0.184 / (-M) \rceil$. Because $0 < -M < 1$, all normal, top (`j = +j_max`), and bottom (`j = -j_max`) probabilities are mathematically guaranteed strictly in $(0, 1)$ and runtime-verified (`rc = 9` fail-closed).
- **Stage 2 (Arrow-Debreu Forward Calibration — Zero-Conflict NEON Gather):** Instead of a write-conflicting scatter loop, `hullwhite_arm64` flips Stage 2 into a padded **4-node `LDP` + `EXT.16B` sliding-window NEON gather** that fuses Arrow-Debreu state propagation, the ZCB fit check $\sum_j Q_{m+1, j} = P^M(0, t_{m+1})$, and the next step's discount-weighted sum $S_{m+1} = \sum_j Q_{m+1, j} e^{-j\Delta R \Delta t}$ into a **single memory pass**. Every calibrated tree reproduces the full market discount curve $P^M(0, t_m)$ to `<= 6.66e-16`.
- **Stage 3 (Bermudan 10NC1 Backward Induction — 8-Node Unrolled Sliding Window):** Rolls continuation value $V(m, j)$ and exact tree-consistent remaining coupon bond $B_{\text{ex}}(m, j)$ backwards in lockstep using **4-way (8-node) unrolled `LDP` + `EXT.16B` `.2d` kernels** with pre-multiplied discounted probabilities $\tilde{p}_{u,m,d}(j) = p_{u,m,d}(j) e^{-j\Delta R \Delta t}$ (zero `exp()` calls inside the entire backward sweep), recording the exact Bermudan early-exercise boundary $r^*(t_e)$ at every exercise date.

### 3. Direct Math Probe ULP Audit (`mode = 99` vs 80-digit `mpmath`)
All transcendentals are implemented in pure NEON `.2d` with zero `libm` calls and audited directly via binary opcode `mode = 99`:

| Kernel | Method | Domain Audited | Max Error (ULP vs `mpmath`) | Worst Input |
| :--- | :--- | :--- | ---: | ---: |
| `_ln_2d` | Branchless `2^54` subnormal scaling + `[sqrt(0.5), sqrt(2)]` + Estrin odd Taylor | `[5e-324, 1e308]` | `1.1152 ULP` | `1.0000001` |
| `_exp_2d` | Cody-Waite reduction + 4-level Estrin deg-13 + split-$k$ exponent scaling | `[-745.13, +709.7827]` | `1.1770 ULP` | `0.34657359` |
| `_erfc_2d` | Cody (1969) 3-region piecewise rational (Estrin R2 + split-$y^2$ R3) | `[-10.0, +26.0]` (incl. mixed lanes) | `3.1035 ULP` | `6.0` |
| `_phi_2d` | Exact `0.5 * erfc(-x / sqrt(2))` + deep-tail `-0.5 * x_hi^2` split | `[-35.0, +8.0]` | `4.7669 ULP` | `-3.0` |

---

## Primary Data & Empirical Results

Pinned primary data (`data/manifest.json`, verified fail-closed by `scripts/fetch_data.py --verify`):
- **Federal Reserve Board GSW Daily Zero-Coupon Treasury Yield Curve (`feds200628.csv`)** — Svensson parameterization reproduces published `SVENY01..SVENY30` to `< 0.005 bps` on all three dates.
- **FRED H.15 Constant Maturity Treasuries (`DGS1`..`DGS30`) & `SOFR`**.

| Treasury Regime | Date | SOFR (%) | GSW 1Y (%) | GSW 5Y (%) | GSW 10Y (%) | GSW 30Y (%) | 10Y−2Y Slope (bps) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2020-08 ZLB Trough** | `2020-08-04` | `0.09` | `0.1335` | `0.2218` | `0.5202` | `1.3765` | `+41.0` |
| **2023-10 Inverted Peak** | `2023-10-19` | `5.30` | `5.3374` | `4.8946` | `5.0584` | `5.0883` | `-16.0` |
| **2026-12 Current Curve** | `2026-12-18` | `4.18` | `4.7105` | `4.7912` | `5.0185` | `5.5474` | `+17.0` |

![Hull-White 1F empirical and benchmark results](assets/hullwhite_benchmark.png)

### Tree-vs-Jamshidian (1989) Convergence (`2026-12-18`, `2Y×5Y` ATM Payer Swaption, $a = 0.05$, $\sigma = 100\text{ bps}$)
Exact Jamshidian analytic value: **`194.943205 bps`** (on 10,000 notional).

| Steps $N$ | $\Delta t$ (yr) | $j_{\max}$ | Tree Price (bps) | Signed Error (bps) | `|Error|` (bps) | Stage-2 Max ZCB Error | $\min(p_u, p_m, p_d)$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `28` | `0.250` | `15` | `191.654392` | `-3.288813` | `3.288813` | `4.44e-16` | `0.004613` |
| `56` | `0.125` | `30` | `193.822230` | `-1.120975` | `1.120975` | `3.33e-16` | `0.005560` |
| `70` | `0.100` | `37` | `194.197498` | `-0.745707` | `0.745707` | `4.44e-16` | `0.001689` |
| `140` | `0.050` | `74` | `194.839116` | `-0.104089` | `0.104089` | `4.44e-16` | `0.002065` |
| `280` | `0.025` | `148` | `195.051700` | `+0.108495` | `0.108495` | `5.55e-16` | `0.002253` |
| `350` | `0.020` | `185` | `195.074679` | `+0.131474` | `0.131474` | `6.66e-16` | `0.002291` |

*(At $N \ge 140$, pricing error stays within `~0.10–0.13 bps` — displaying the standard Hull-White lattice odd/even strike-alignment oscillation around the critical rate $r^*$.)*

### Bermudan 10NC1 Callable Swaptions & Early-Exercise Premia ($a = 0.05$, $\sigma = 100\text{ bps}$, $N = 200$)
All values in bps on 10,000 notional; Bermudan Premium = Bermudan minus maximum co-terminal European swaption (`1Y×9Y` .. `9Y×1Y`).

| Regime | Side | Strike $K$ (%) | Bermudan (bps) | Max Co-Terminal EU (bps) | Best Co-Term | Early-Ex Premium (bps) | Premium (%) | DV01 (bp/bp) | Vega (bp/bp) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **2020-08 ZLB Trough** | Payer | `0.5600` | `581.47` | `425.35` | `4Y×6Y` | **`+156.13`** | `+36.7%` | `+3.57` | `5.28` |
| **2020-08 ZLB Trough** | Receiver | `0.5600` | `465.59` | `328.39` | `3Y×7Y` | **`+137.20`** | `+41.8%` | `-4.45` | `4.99` |
| **2023-10 Inverted Peak** | Payer | `5.1240` | `434.19` | `304.73` | `4Y×6Y` | **`+129.46`** | `+42.5%` | `+2.85` | `4.10` |
| **2023-10 Inverted Peak** | Receiver | `5.1240` | `374.06` | `267.99` | `2Y×8Y` | **`+106.07`** | `+39.6%` | `-3.43` | `3.90` |
| **2026-12 Current Curve** | Payer | `5.1488` | `441.10` | `312.91` | `3Y×7Y` | **`+128.18`** | `+41.0%` | `+2.83` | `4.12` |
| **2026-12 Current Curve** | Receiver | `5.1488` | `372.05` | `260.92` | `3Y×7Y` | **`+111.13`** | `+42.6%` | `-3.45` | `3.92` |

---

## Apple Silicon Hardware Benchmark (`CNTVCT_EL0 / CNTFRQ_EL0`)

Measured on **Apple M5 Max** (`Darwin 27.3.0`, `arm64`, 7-trial median after warmup, matched page pre-touch, identical input/output binary protocol, zero handicapped baselines). Full receipts in [`results/benchmark_results.json`](results/benchmark_results.json).

- **`hullwhite_c`**: `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -lm` (`34,280 B`)
- **`hullwhite_c_simd`**: `clang -O3 -mcpu=native -lm` with explicit `<arm_neon.h>` `float64x2_t` intrinsics (`34,288 B`)
- **`hullwhite_arm64`**: Standalone raw ARM64+NEON Mach-O (`16,704 B`, `2,611` instructions, `527` NEON `.2d`/`.16b` instructions, zero `libc`/`libm`)

| Workload | `hullwhite_c` (ms) | `hullwhite_c_simd` (ms) | `hullwhite_arm64` (ms) | Speedup vs C | Speedup vs NEON-C | Max `|Diff|` (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Analytic Swaption Grid** (`1,200 × 15 reps` = `18,000` swaptions) | `7.570` | `8.004` | **`6.693`** | **`1.13×`** | **`1.20×`** | `3.01e-12` |
| **Trinomial Tree 10NC1 Bermudan** (`180 × N=200 × 8 reps` = `1,440` trees) | `152.779` | `116.759` | **`26.966`** | **`5.67×`** | **`4.33×`** | `2.09e-11` |
| **Full Combined Grid** (`1,200` Analytic + `180` Trees × `8 reps`) | `164.760` | `127.053` | **`30.684`** | **`5.37×`** | **`4.14×`** | `2.09e-11` |

---

## Security & Hardening Guarantees

All three binaries enforce identical fail-closed runtime contracts (verified by `tests/test_hullwhite.py`):
1. **Private Input Copy:** Reads input via `SYS_READ` loop into a private `MAP_PRIVATE | MAP_ANON` buffer before inspecting headers or dimensions (eliminates TOCTOU mutations and concurrent-truncation `SIGBUS`).
2. **TOCTOU-Free Aliasing Guard:** Opens output with `O_WRONLY | O_CREAT` (**no `O_TRUNC`**), runs `fstat64(out_fd)` fail-closed, compares `(st_dev, st_ino)` against `in_fd` (exiting `rc = 12` with input byte-for-byte intact on same-path or hardlink aliasing), and only then calls `ftruncate(out_fd, 0)` and checks `SYS_CLOSE` return status.
3. **IEEE-754 `0x7FF` Input & Post-Compute Output Finiteness Guards:** Rejects any `NaN`/`Inf` in inputs (`rc = 10`) and scans every computed output scalar/array before opening the output file (`rc = 14`).
4. **Clean ARM64 Disassembly:** Zero `x18`/`w18` platform-register touches, zero `SP`/`XZR` misuse, zero `udf` instructions.

---

## Reproducing Everything Locally

```bash
# Full local verification pipeline ($0.00, zero GitHub Actions):
# verifies data manifest, builds all 3 binaries, audits Mach-O/codesign/disassembly,
# runs all 23 pytests, re-runs empirical + benchmark receipts, and regenerates visuals.
./scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

- **One-Factor Parallel Correlation:** Hull-White 1F drives the entire yield curve by a single Brownian motion $W_t$, implying instantaneously perfectly correlated forward rates across maturities. It captures parallel level moves and Bermudan early-exercise timing well, but underprices spread options, CMS steepeners, and multi-factor Bermudan swaptions sensitive to curve-twist decorrelation (which require 2F Hull-White / G2++ or LMM/SABR).
- **Gaussian Short-Rate Distribution:** Hull-White 1F allows negative short rates with positive probability — useful in ZLB regimes (`2020-08`), but lacks an explicit shifted-lognormal volatility smile across strikes; quoting deep OTM swaption smiles requires time-varying/stochastic volatility (e.g., Cheyette or Hull-White + local vol).
- **Where We Lose to C / Compiler Code:**
  - On the **pure analytic Jamshidian grid (`1,200` contracts)**, our speedup is a modest **`1.13×` vs scalar C and `1.20×` vs NEON-C** (unlike the **`4.33×–5.67×`** win on the trinomial tree). Apple's `libm` (`libsystem_m.dylib`) has hand-tuned assembly `exp`/`log`/`erfc` with fast table lookups, and per-contract control flow (Newton convergence breaks + stack framing) limits pure SIMD gain unless contracts are transposed into wide Structure-of-Arrays (SoA) batches.
  - **Single-threaded execution:** All timings are single-core. On a 16-core Apple Silicon chip, dispatching independent tree calibrations across `pthread` / GCD worker threads scales nearly linearly (~10–12× additional throughput) for large risk books.
  - **Fixed Constant $(a, \sigma)$ Per Tree:** Each tree task uses constant mean reversion $a$ and volatility $\sigma$ calibrated to the full GSW term structure $\theta(t)$; piecewise-constant $\sigma(t)$ calibration to a full co-terminal diagonal swaption strip is outside this kernel's scope.

---

## Author & License

- **Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
- **License:** MIT ([`LICENSE`](LICENSE))
