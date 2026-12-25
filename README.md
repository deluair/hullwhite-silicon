# hullwhite-silicon

![hullwhite-silicon header](assets/header.jpg)

**Hull-White (1990/1994) One-Factor Short-Rate Trinomial Tree, Exact Analytic Zero-Coupon Bond Options, Jamshidian (1989) European Swaptions, Caps/Floors, and Bermudan Callable Swaption Backward Induction — Raw Apple Silicon ARM64+NEON.**

`hullwhite-silicon` emits a standalone, ad-hoc codesigned, zero-dependency **33,120-byte** (`32.3 KiB`) Apple Silicon ARM64 Mach-O binary (`dist/hullwhite_arm64`, zero `libc`/`libm` imports, empty `nm -u`, empty `otool -L`) directly from Python (`scripts/build_arm64.py`), evaluated on primary **Federal Reserve Board Gürkaynak-Sack-Wright (GSW)** daily zero-coupon Treasury yield curves and **FRED H.15 / SOFR** rates across three distinct monetary regimes (`2020-08-04` ZLB Trough, `2023-10-19` Inverted Peak, and `2026-12-18` Current Curve).

---

## Model & Numerical Architecture

Under the risk-neutral measure $\mathbb{Q}$, the Hull-White (1990) one-factor short rate evolves as:

$$dr_t = \bigl(\theta(t) - a\,r_t\bigr)\,dt + \sigma\,dW_t, \qquad a > 0,\ \sigma > 0$$

where $\theta(t)$ is calibrated to fit the observed initial discount curve $P^M(0, t)$ identically for fixed scenario parameters $(a, \sigma)$.

### 1. Exact Analytic Kernel (`mode = 1` / `3`)
- **Non-Circular Affine Bond Consistency Check:** Evaluates the forward-measure expectation $P_{\text{quad}}(0, T_{\text{last}}) = P^M(0, T_0)\,\mathbb{E}^{\mathbb{Q}^{T_0}}\!\bigl[\tilde{A}(T_0, T_{\text{last}})e^{-B(T_0, T_{\text{last}})x_{T_0}}\bigr]$ via 20-point Gauss-Hermite quadrature (5 NEON `.2d` pairs), matching $P^M(0, T_{\text{last}})$ to `< 1e-14` (`tests/test_hullwhite.py` also independently verifies $P(0, T) = \mathbb{E}^{\mathbb{Q}}[e^{-\int_0^T r_s ds}]$ using the actual initial short rate $r_0 = f^M(0, 0)$ and Svensson instantaneous forward curve across all three regimes).
- **Zero-Coupon Bond Options (`ZBC`/`ZBP`):** Exact Black-Scholes-type $\Phi(h)$ pricing using branchless 2-wide NEON `_ln_2d`, `_exp_2d`, and `_phi_2d`.
- **Jamshidian (1989) European Swaptions (`1Y×5Y`, `2Y×5Y`, `5Y×5Y`, `5Y×10Y`, `10Y×10Y`):** Solves $\sum_{k=1}^K c_k \tilde{A}(T_0, T_k) e^{-B(T_0, T_k) x^*} = 1$ via **safeguarded bracketed Newton-Bisection** (`max 64 iterations`, enforcing $|\sum_k c_k P(T_0, T_k; r^*) - 1| \le 10^{-11}$, exiting fail-closed with `rc = 15` if unconverged). Verified even on extreme stress cases (`2026-12` curve, annual `10Y×20Y`, $a=0.03$, $\sigma=500\text{ bps}$, $K=1\%$: residual `< 1e-15`, payer-receiver parity `< 1e-11 bp`).
- **Interest-Rate Caps & Floors:** Exact sum of ZBP/ZBC caplets/floorlets rejecting invalid strikes with $1 + K\tau_k \le 0$ (`rc = 8`) across all three binaries and verified against both independent Python pricing and put-call parity (`Cap - Floor == Payer Swap`) to `< 1e-10 bp`.

### 2. Hull-White (1994) Trinomial Tree & Bermudan Backward Induction (`mode = 2` / `3`)
- **Stage 1 (Exact OU Moments & Positive Probabilities):** Conditional variance $V = \frac{\sigma^2}{2a}(1 - e^{-2a\Delta t})$, $\Delta R = \sqrt{3V}$, drift $M = e^{-a\Delta t} - 1 \in (-1, 0)$, and branching cap $j_{\max} = \lceil 0.184 / (-M) \rceil$. All normal, top (`j = +j_max`), and bottom (`j = -j_max`) probabilities are verified strictly in $[0, 1]$ (`rc = 9` fail-closed).
- **Stage 2 (Arrow-Debreu Forward Calibration — Zero-Conflict NEON Gather):** Flips Stage 2 into a padded **4-node `LDP` + `EXT.16B` sliding-window NEON gather** with dual accumulators that fuses Arrow-Debreu state propagation, the ZCB fit check $\sum_j Q_{m+1, j} = P^M(0, t_{m+1})$, and the next step's discount-weighted sum $S_{m+1} = \sum_j Q_{m+1, j} e^{-j\Delta R \Delta t}$ into a **single memory pass**. Observed Stage-2 ZCB fit maxima are `3.33e-16` across the $N \le 350$ convergence table, `4.44e-16` across the 18-scenario $N=200$ Bermudan grid, and `5.55e-16` on the $N = 800$ fine-grid check.
- **Stage 3 (Bermudan 10NC1 Backward Induction — 8-Node Unrolled Sliding Window):** Rolls continuation value $V(m, j)$ and exact tree-consistent remaining coupon bond $B_{\text{ex}}(m, j)$ backwards in lockstep using **4-way (8-node) unrolled `LDP` + `EXT.16B` `.2d` kernels** with pre-multiplied discounted probabilities $\tilde{p}_{u,m,d}(j) = p_{u,m,d}(j) e^{-j\Delta R \Delta t}$ (zero `exp()` calls inside the backward sweep). Validates exercise schedules fail-closed (`1 <= n_ex <= 16`, zero maturity-only masks, exact mask-count match, `rc = 9`) and records the **sub-grid linearly interpolated early-exercise boundary** $r^*(t_e)$ between the last exercising and first continuing lattice nodes (lattice spacing $\Delta R \approx 39\text{ bps}$ at $\sigma = 100\text{ bps}, \Delta t = 0.05$).

### 3. Dense Math Probe ULP Audit (`mode = 99` vs 80-digit `mpmath`)
All transcendentals are implemented in pure NEON `.2d` with zero `libm` calls and audited directly via binary opcode `mode = 99` across **1,215–1,271 dense points per function** (including subnormals, region seams, `[-5.70, -5.60]` around `-4*sqrt(2)`, and mixed-region lane pairs):

| Kernel | Method | Points Audited | Domain Audited | Max Error (ULP vs `mpmath`) | Worst Input |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `_ln_2d` | Branchless `2^54` subnormal scaling + `[sqrt(0.5), sqrt(2)]` + Estrin odd Taylor + `x <= 0` guard (`-Inf`/`NaN`) | `1,257` | `[5e-324, 1e308]` | `1.5920 ULP` | `1.00064` |
| `_exp_2d` | Cody-Waite reduction + 4-level Estrin deg-13 + split-$k$ exponent scaling | `1,215` | `[-745.13, +709.7827]` | `1.9053 ULP` | `465.3574` |
| `_erfc_2d` | Cody (1969) 3-region piecewise rational (Estrin R2 + split-$y^2$ R2 & R3) | `1,221` | `[-10.0, +26.5]` (incl. mixed lanes) | `4.1151 ULP` | `4.089` |
| `_phi_2d` | Exact `0.5 * erfc(-x / sqrt(2))` (`|x| < 1.5`) + seamless R2/R3 aligned at `4*sqrt(2)` with exact `-0.5 * x_hi^2` split | `1,271` | `[-36.0, +8.0]` (incl. 251 pts in `[-5.70, -5.60]`) | `4.1176 ULP` | `-1.284` |

---

## Primary Data & Empirical Results

Pinned primary data (`data/manifest.json`, verified fail-closed including upstream provenance, symlink rejection, and exact file set by `scripts/fetch_data.py --verify`):
- **Federal Reserve Board GSW Daily Zero-Coupon Treasury Yield Curve (`feds200628.csv`)** — Svensson parameterization reproduces published `SVENY01..SVENY30` to `< 0.005 bps` on all three dates.
- **FRED H.15 Constant Maturity Treasuries (`DGS1`..`DGS30`) & `SOFR`**.

| Treasury Regime | Date | FRED SOFR (%) | GSW 1Y Zero (%) | GSW 5Y Zero (%) | GSW 10Y Zero (%) | GSW 30Y Zero (%) | H.15 Par 10Y−2Y Slope (bps) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2020-08 ZLB Trough** | `2020-08-04` | `0.09` | `0.1335` | `0.2218` | `0.5202` | `1.3765` | `+41.0` |
| **2023-10 Inverted Peak** | `2023-10-19` | `5.30` | `5.3374` | `4.8946` | `5.0584` | `5.0883` | `-16.0` |
| **2026-12 Current Curve** | `2026-12-18` | `4.18` | `4.7105` | `4.7912` | `5.0185` | `5.5474` | `+17.0` |

![Hull-White 1F empirical and benchmark results](assets/hullwhite_benchmark.png)

### Tree-vs-Jamshidian (1989) Convergence (`2026-12-18`, `2Y×5Y` ATM Payer Swaption, assumed $a = 0.05$, $\sigma = 100\text{ bps}$)
Exact Jamshidian analytic value: **`194.943205 bps`** (on 10,000 notional).

| Steps $N$ | $\Delta t$ (yr) | $j_{\max}$ | Tree Price (bps) | Signed Error (bps) | `|Error|` (bps) | Stage-2 Max ZCB Error | $\min(p_u, p_m, p_d)$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `28` | `0.250` | `15` | `191.654392` | `-3.288813` | `3.288813` | `3.33e-16` | `0.004613` |
| `56` | `0.125` | `30` | `193.822230` | `-1.120975` | `1.120975` | `2.22e-16` | `0.005560` |
| `70` | `0.100` | `37` | `194.197498` | `-0.745707` | `0.745707` | `3.33e-16` | `0.001689` |
| `140` | `0.050` | `74` | `194.839116` | `-0.104089` | `0.104089` | `3.33e-16` | `0.002065` |
| `280` | `0.025` | `148` | `195.051700` | `+0.108495` | `0.108495` | `3.33e-16` | `0.002253` |
| `350` | `0.020` | `185` | `195.074679` | `+0.131474` | `0.131474` | `3.33e-16` | `0.002291` |

*(At $N \ge 140$, pricing error stays within `~0.10–0.13 bps`, with signed error shifting from `-0.104` to `+0.108` and `+0.131 bp` as discrete lattice nodes shift non-monotonically relative to the exercise strike $r^*$.)*

### Bermudan 10NC1 Callable Swaptions & Early-Exercise Premia (assumed $a = 0.05$, $\sigma = 100\text{ bps}$, $N = 200$)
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

Measured on **Apple M5 Max** (`Darwin 27.3.0`, `arm64`, 9-trial interleaved median with alternating order after warmup, matched 4 KiB page-stride pre-touch, identical binary protocol, **100% algorithmically matched strict-IEEE-754 NEON-C baseline** with zero `-ffast-math` and zero handicapped kernels). Full receipts in [`results/benchmark_results.json`](results/benchmark_results.json).

- **`hullwhite_c`**: `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -lm` (`34,280 B`) — scalar reference using `libm` and standard scatter Stage 2
- **`hullwhite_c_simd`**: `clang -O3 -mcpu=native -lm` (`67,344 B`, strict IEEE-754, zero `-ffast-math`, `restrict` pointers) — **matched NEON-C** (`<arm_neon.h>`) implementing the exact same polynomial `_exp_2d`/`_ln_2d`/`_erfc_2d`/`_phi_2d` kernels, fused 4-node Stage-2 NEON gather with 2-node tail & dual accumulators, and 8-node Stage-3 sliding window
- **`hullwhite_arm64`**: Standalone raw ARM64+NEON Mach-O (`33,120 B`, `2,967` instructions, `684` NEON `.2d`/`.16b` instructions, `25` `movi.2d #0`, `0` `eor.16b`, zero `libc`/`libm`)

| Workload | `hullwhite_c` (ms) | `hullwhite_c_simd` (ms) | `hullwhite_arm64` (ms) | vs Scalar C | vs Matched NEON-C | Max `|Diff|` (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Analytic Swaption Grid** (`1,200 × 15 reps` = `18,000` swaptions) | `9.070` | **`7.020`** | `7.257` | `1.25×` | `0.97×` | `5.17e-12` |
| **Trinomial Tree 10NC1 Bermudan** (`180 × N=200 × 8 reps` = `1,440` trees) | `155.770` | `20.394` | **`20.223`** | **`7.70×`** | **`1.01×`** | `1.76e-11` |
| **Full Combined Grid** (`1,200` Analytic + `180` Trees × `8 reps`) | `161.530` | **`24.130`** | `24.198` | **`6.68×`** | **`1.00×`** | `1.76e-11` |

*Controlled takeaway:* The **`7.70×`** trinomial-tree speedup over scalar C comes from the fused single-pass NEON gather and 8-node sliding-window architecture. When `hullwhite_c_simd` runs that exact same algorithm under strict-IEEE-754 `clang -O3 -mcpu=native`, our zero-dependency `33.1 KB` hand-assembled Mach-O edges `clang`'s `67.3 KB` inlined NEON-C binary on trees (`1.008×`) and ties it within `0.3%` on full combined (`0.997×`), while trailing by **`3.3%`** on analytic swaptions (`0.967×`) due to `clang`'s out-of-line-free inlining of `_exp_2d`/`_ln_2d`, maintaining 3-way FP64 parity within `1.76e-11 bp`.

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Census Field | Verified Value (Apple M5 Max, `CNTVCT_EL0`, 9 Interleaved Trials) |
| :--- | :--- |
| **`arm64_ms`** | `24.1984 ms` (primary `combined_1380`; `tree_bermudan_180 = 20.2228 ms`, `analytic_1200 = 7.2574 ms`) |
| **`fair_c_ms`** | `24.1304 ms` (matched NEON-C `combined_1380`; `tree_bermudan_180 = 20.3935 ms`, `analytic_1200 = 7.0204 ms`) |
| **`live_ratio`** | **`0.997×`** (`fair_c_ms / arm64_ms = 24.1304 / 24.1984`; `tree = 1.008×`, `analytic = 0.967×`, `vs_scalar_c = 6.675×`) |
| **`prior_ratio`** | `0.974×` (prior Apple M4 receipt: `27.1108 / 27.8401 ms`; `tree = 0.961×`, `analytic = 0.954×`) |
| **`handicap_fixed`** | Symmetric: ARM64 2-branch loops → 1-branch loops, `movi.2d #0` zeroing (`0` `eor.16b`), `ldp_q` const pairs + early `fdiv` in `_ln_2d`, Stage-2 `Qcur[0]`/`Qnext[1..2]` store-forwarding & 6-FMA boundary critical-path fix; C-SIMD `restrict` pointers + matched Stage-2 `Qcur[0]` zero-copy & 2-node NEON tail; interleaved benchmark harness |
| **`c_ffast_math_check`** | **PASS** — zero `-ffast-math` / `-Ofast`; strict IEEE-754 `clang -O3 -mcpu=native` (`3-way max |diff| = 1.76e-11 bps`) |
| **`verdict`** | **Statistical tie (`0.997×`) vs. matched NEON-C / LLVM (`6.68×` vs. scalar C) — Rust/C + explicit NEON is the pragmatic production choice; raw ARM64+NEON edges LLVM on trees (`1.008×`) with a `33.1 KB` zero-libc footprint.** |

---

## Security & Hardening Guarantees

All three binaries enforce identical fail-closed runtime contracts (verified by `tests/test_hullwhite.py`):
1. **Private Input Copy:** Reads input via `SYS_READ` loop into a private `MAP_PRIVATE | MAP_ANON` buffer before inspecting headers or dimensions (eliminates TOCTOU mutations and concurrent-truncation `SIGBUS`), checking both `out_fd` and `in_fd` `SYS_CLOSE` return status.
2. **TOCTOU-Free Aliasing Guard:** Opens output with `O_WRONLY | O_CREAT` (**no `O_TRUNC`**), runs `fstat64(out_fd)` fail-closed, compares `(st_dev, st_ino)` against `in_fd` (exiting `rc = 12` with input byte-for-byte intact on same-path or hardlink aliasing), and only then calls `ftruncate(out_fd, 0)`.
3. **IEEE-754 `0x7FF` Input, Domain & Output Guards:** Rejects any `NaN`/`+Inf`/`-Inf` in active input fields (`rc = 10`), enforces domain bounds (`a > 0`, `sigma > 0`, `0 < P <= 2`, `1 + K*tau > 0`, `1 <= n_ex <= 16`, non-maturity exercise masks, positive branching probabilities), enforces Jamshidian root convergence `|res| <= 1e-11` (`rc = 15`), and scans every computed output double before opening the output file (`rc = 14`, including `ln(0) -> -Inf` and `ln(-1) -> NaN`).
4. **Operand-Aware ARM64 Disassembly Audit:** Verified zero `x18`/`w18` platform-register touches, zero `udf`/`<unknown>` opcodes, valid operand-aware `SP`/`XZR`/`WZR` usage, and verified `SYS_MMAP -> rc = 11` error branches.

---

## Reproducing Everything Locally

```bash
# Full local verification pipeline ($0.00, zero GitHub Actions, third-party reproducible):
# verifies data manifest & upstream provenance, builds all 3 binaries, audits Mach-O/codesign/disassembly,
# runs all 30 pytests, re-runs empirical + benchmark receipts, and regenerates visuals.
./scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

- **One-Factor Parallel Correlation:** Hull-White 1F drives the entire yield curve by a single Brownian motion $W_t$, implying instantaneously perfectly correlated forward rates across maturities. It captures parallel level moves and Bermudan early-exercise timing well, but underprices spread options, CMS steepeners, and multi-factor Bermudan swaptions sensitive to curve-twist decorrelation (which require 2F Hull-White / G2++ or LMM/SABR).
- **Gaussian Short-Rate Distribution:** Hull-White 1F allows negative short rates with positive probability — useful in ZLB regimes (`2020-08`), but lacks an explicit shifted-lognormal volatility smile across strikes; quoting deep OTM swaption smiles requires time-varying/stochastic volatility (e.g., Cheyette or Hull-White + local vol).
- **Assumed Scenario Parameters $(a, \sigma)$:** Each empirical and benchmark task uses fixed assumed mean reversion $a$ and normal volatility $\sigma$ while calibrating only $\theta(t)$ to the GSW zero-coupon curve; calibrating piecewise-constant $\sigma(t)$ to a market swaption diagonal strip is outside this kernel's scope.
- **Where We Lose to Matched NEON-C (`clang -O3 -mcpu=native`):**
  - On the **controlled matched baseline** on Apple M5 Max, `hullwhite_arm64` edges `hullwhite_c_simd` on `tree_bermudan_180` (`20.223 ms` vs `20.394 ms`, `1.008×`) and ties it on `combined_1380` (`24.198 ms` vs `24.130 ms`, `0.997×`), but trails by **`~3.3%`** on `analytic_1200` (`7.257 ms` vs `7.020 ms`, `0.967×`). `clang -O3` aggressively inlines `_exp_2d`/`_ln_2d`, hoists polynomial constants across loops, and applies Apple M5 instruction scheduling (at the cost of a `67.3 KB` binary, ~2× the size of our `33.1 KB` zero-dependency raw Mach-O with out-of-line transcendental subroutines).
  - **Single-threaded execution:** All timings are single-core; parallel multi-core dispatch across independent contracts or trees is left to the caller.

---

## Author & License

- **Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
- **License:** MIT ([`LICENSE`](LICENSE))

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (hullwhite-silicon):** **No for general production (`0.997×`, statistical tie vs matched NEON-C / LLVM on Apple M5 Max) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Raw ASM ties matched strict-IEEE-754 NEON-C within `0.3%` (`24.198` vs `24.130 ms`, edging LLVM `1.008×` on trinomial trees) once the 8-node sliding window, single-pass Stage-2 gather, and polynomial NEON math are ported; Rust/C + NEON gives `6.7×` over scalar C (`7.7×` on trees) with zero assembly risk. Virtually all of the speedup over scalar C (`6.68×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `33,120 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`1,200 Analytic Swaptions + 180 Bermudan Trees (N=200)`) | **`24.198 ms`** (`1.00×`) | `24.130 ms` (**`0.997×`**) | `161.530 ms` (`6.68×`) | — (Scalar-C 6.68× (7.70× tree)) |
| **Binary Footprint & Imports** | **`33,120 B`**, `684` NEON `.2d`/`.16b` (`1,019` incl. `Q` ld/st), **`0` libc/libm imports** | `67,344 B` (`clang`/LLVM; same backend as `rustc`) | `34,280 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
