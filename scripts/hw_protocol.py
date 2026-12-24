"""Shared binary protocol helpers and Federal Reserve GSW curve evaluation."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HW_MAGIC_IN = 0x46315748
HW_MAGIC_OUT = 0x4F315748
HW_VERSION = 1

HW_MODE_ANALYTIC = 1
HW_MODE_TREE = 2
HW_MODE_COMBINED = 3
HW_MODE_PROBE = 99

BIN_ARM64 = ROOT / "dist" / "hullwhite_arm64"
BIN_C = ROOT / "dist" / "hullwhite_c"
BIN_C_SIMD = ROOT / "dist" / "hullwhite_c_simd"


@dataclass(frozen=True)
class GSWCurve:
    regime_id: str
    label: str
    date: str
    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float
    sofr_pct: float
    dgs10_pct: float
    slope_10y_2y_bps: float

    def zero_yield(self, t: float) -> float:
        """Continuously compounded zero yield (decimal, e.g. 0.05 = 5%)."""
        if t <= 0.0:
            return (self.beta0 + self.beta1) / 100.0
        x1 = t / self.tau1
        x2 = t / self.tau2
        e1 = math.exp(-x1)
        e2 = math.exp(-x2)
        f1 = (1.0 - e1) / x1
        y_pct = (
            self.beta0
            + self.beta1 * f1
            + self.beta2 * (f1 - e1)
            + self.beta3 * ((1.0 - e2) / x2 - e2)
        )
        return y_pct / 100.0

    def discount(self, t: float, parallel_bump_dec: float = 0.0) -> float:
        if t <= 0.0:
            return 1.0
        return math.exp(-(self.zero_yield(t) + parallel_bump_dec) * t)

    def par_swap_rate(
        self, t_start: float, pay_times: list[float], bump_dec: float = 0.0
    ) -> float:
        p0 = self.discount(t_start, bump_dec)
        pn = self.discount(pay_times[-1], bump_dec)
        taus = [pay_times[0] - t_start] + [
            pay_times[i] - pay_times[i - 1] for i in range(1, len(pay_times))
        ]
        ann = sum(tau * self.discount(t, bump_dec) for tau, t in zip(taus, pay_times, strict=True))
        return (p0 - pn) / ann


def load_regimes() -> list[GSWCurve]:
    data = json.loads((ROOT / "data" / "regimes.json").read_text(encoding="utf-8"))
    out = []
    for r in data["regimes"]:
        gp = r["gsw_params"]
        fr = r["fred_h15_sofr_pct"]
        out.append(
            GSWCurve(
                regime_id=r["id"],
                label=r["label"],
                date=r["date"],
                beta0=gp["BETA0"],
                beta1=gp["BETA1"],
                beta2=gp["BETA2"],
                beta3=gp["BETA3"],
                tau1=gp["TAU1"],
                tau2=gp["TAU2"],
                sofr_pct=fr["SOFR"],
                dgs10_pct=fr["DGS10"],
                slope_10y_2y_bps=r["slope_10y_2y_bps"],
            )
        )
    return out


def pack_header(
    mode: int,
    flags: int,
    n_analytic: int,
    n_trees: int,
    max_coupons: int,
    max_steps: int,
    reps: int,
    payload_bytes: int,
) -> bytes:
    return struct.pack(
        "<IIIIIIIIIIQQQ",
        HW_MAGIC_IN,
        HW_VERSION,
        mode,
        flags,
        n_analytic,
        n_trees,
        max_coupons,
        max_steps,
        reps,
        0,
        payload_bytes,
        0,
        0,
    )


def pack_analytic_task(
    a: float,
    sigma: float,
    t0: float,
    p0: float,
    k_strike: float,
    notional: float,
    kind: int,
    t_pay: list[float],
    p_pay: list[float],
    tau_pay: list[float],
    k_max: int = 32,
) -> bytes:
    n = len(t_pay)
    return (
        struct.pack("<ddddddIIQ", a, sigma, t0, p0, k_strike, notional, kind, n, 0)
        + struct.pack(f"<{k_max}d", *(t_pay + [0.0] * (k_max - n)))
        + struct.pack(f"<{k_max}d", *(p_pay + [0.0] * (k_max - n)))
        + struct.pack(f"<{k_max}d", *(tau_pay + [0.0] * (k_max - n)))
    )


def pack_analytic_from_curve(
    curve: GSWCurve,
    a: float,
    sigma: float,
    t0: float,
    k_strike: float,
    notional: float,
    kind: int,
    t_pay: list[float],
    k_max: int = 32,
    bump_dec: float = 0.0,
) -> bytes:
    p0 = curve.discount(t0, bump_dec)
    p_pay = [curve.discount(t, bump_dec) for t in t_pay]
    tau_pay = [t_pay[0] - t0] + [t_pay[i] - t_pay[i - 1] for i in range(1, len(t_pay))]
    return pack_analytic_task(
        a, sigma, t0, p0, k_strike, notional, kind, t_pay, p_pay, tau_pay, k_max=k_max
    )


def pack_tree_task(
    a: float,
    sigma: float,
    dt: float,
    k_swap: float,
    notional: float,
    n_steps: int,
    is_receiver: int,
    p_m: list[float],
    cpn_amt: list[float],
    ex_steps: list[int],
    max_steps: int = 400,
) -> bytes:
    d_stride = ((max_steps + 1) + 1) & ~1
    mask_bytes = ((max_steps + 1) + 15) & ~15
    pm_pad = p_m + [0.0] * (d_stride - len(p_m))
    cpn_pad = cpn_amt + [0.0] * (d_stride - len(cpn_amt))
    mask = bytearray(mask_bytes)
    for m in ex_steps:
        mask[m] = 1
    return (
        struct.pack(
            "<dddddIIIIQ",
            a,
            sigma,
            dt,
            k_swap,
            notional,
            n_steps,
            is_receiver,
            len(ex_steps),
            0,
            0,
        )
        + struct.pack(f"<{d_stride}d", *pm_pad)
        + struct.pack(f"<{d_stride}d", *cpn_pad)
        + bytes(mask)
    )


def pack_tree_from_curve(
    curve: GSWCurve,
    a: float,
    sigma: float,
    dt: float,
    k_swap: float,
    notional: float,
    n_steps: int,
    is_receiver: int,
    cpn_map: dict[int, float],
    ex_steps: list[int],
    max_steps: int = 400,
    bump_dec: float = 0.0,
) -> bytes:
    p_m = [curve.discount(m * dt, bump_dec) for m in range(n_steps + 1)]
    cpn_amt = [cpn_map.get(m, 0.0) for m in range(n_steps + 1)]
    return pack_tree_task(
        a, sigma, dt, k_swap, notional, n_steps, is_receiver, p_m, cpn_amt, ex_steps, max_steps
    )


def run_binary(binary: Path, raw_input: bytes) -> dict:
    with tempfile.TemporaryDirectory() as d:
        inp = Path(d) / "in.bin"
        outp = Path(d) / "out.bin"
        inp.write_bytes(raw_input)
        proc = subprocess.run([str(binary), str(inp), str(outp)], check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{binary.name} failed with exit code {proc.returncode}")
        raw = outp.read_bytes()

    magic, ver, mode, n_a, n_t, reps, ticks, freq, pay_bytes, _, _ = struct.unpack(
        "<IIIIIIQQQQQ", raw[:64]
    )
    assert magic == HW_MAGIC_OUT and ver == HW_VERSION
    assert len(raw) == 64 + pay_bytes

    result: dict = {
        "mode": mode,
        "n_analytic": n_a,
        "n_trees": n_t,
        "reps": reps,
        "elapsed_ticks": ticks,
        "cntfrq_hz": freq,
        "elapsed_ms": ticks / freq * 1000.0,
    }
    if mode == HW_MODE_PROBE:
        result["values"] = list(struct.unpack(f"<{n_a}d", raw[64:]))
    else:
        off = 64
        if n_a > 0:
            a_list = []
            for _ in range(n_a):
                price, r_star, pv_u, zcb_err = struct.unpack("<4d", raw[off : off + 32])
                a_list.append(
                    {
                        "price": price,
                        "r_star": r_star,
                        "pv_underlying": pv_u,
                        "zcb_fit_err": zcb_err,
                    }
                )
                off += 32
            result["analytic"] = a_list
        if n_t > 0:
            t_list = []
            for _ in range(n_t):
                vals = struct.unpack("<24d", raw[off : off + 192])
                t_list.append(
                    {
                        "price": vals[0],
                        "swap_pv0": vals[1],
                        "max_zcb_err": vals[2],
                        "min_prob": vals[3],
                        "j_max": round(vals[4]),
                        "alpha_0": vals[5],
                        "ex_count": round(vals[6]),
                        "r_star_first": vals[7],
                        "ex_boundary": list(vals[8:24]),
                    }
                )
                off += 192
            result["trees"] = t_list
    return result
