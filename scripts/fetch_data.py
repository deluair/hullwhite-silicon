#!/usr/bin/env python3
"""Fetch, pin, and verify primary US Treasury yield-curve & SOFR data.

Primary public sources (no API keys, $0 cost):
  1. Federal Reserve Board Gurkaynak-Sack-Wright (GSW, 2006) daily nominal
     zero-coupon Treasury yield curve (feds200628.csv).
  2. Federal Reserve Bank of St. Louis FRED H.15 Constant Maturity Treasury
     rates (DGS1, DGS2, DGS3, DGS5, DGS7, DGS10, DGS20, DGS30) and SOFR.

Pinned rate regimes:
  - 2020-08-04: ZLB Trough (COVID-19 zero-lower-bound regime)
  - 2023-10-19: Inverted Peak (higher-for-longer front-end inversion)
  - 2026-12-18: Current Curve (latest December 2026 Federal Reserve GSW release)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
FRED_SERIES = [
    "SOFR",
    "DGS1",
    "DGS2",
    "DGS3",
    "DGS5",
    "DGS7",
    "DGS10",
    "DGS20",
    "DGS30",
]

REGIME_SPECS = [
    {
        "id": "zlb_2020_08",
        "label": "2020-08 ZLB Trough",
        "date": "2020-08-04",
        "month_prefix": "2020-08-",
    },
    {
        "id": "inverted_2023_10",
        "label": "2023-10 Inverted Peak",
        "date": "2023-10-19",
        "month_prefix": "2023-10-",
    },
    {
        "id": "current_2026_12",
        "label": "2026-12 Current Curve",
        "date": "2026-12-18",
        "month_prefix": "2026-12-",
    },
]

EXPECTED_DATA_FILES = frozenset(
    {
        "gsw_regimes_raw.csv",
        "fred_h15_sofr_regimes.csv",
        "regimes.json",
        "manifest.json",
    }
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: int = 30) -> bytes:
    curl = shutil.which("curl")
    if curl is not None:
        proc = subprocess.run(
            [
                curl,
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                str(timeout),
                url,
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} fetching {url}")
        return resp.read()


def svensson_zero_yield_pct(
    t: float,
    beta0: float,
    beta1: float,
    beta2: float,
    beta3: float,
    tau1: float,
    tau2: float,
) -> float:
    """Evaluate Federal Reserve GSW Svensson continuously compounded zero yield (%)."""
    if t <= 0.0:
        return beta0 + beta1
    x1 = t / tau1
    x2 = t / tau2
    e1 = math.exp(-x1)
    e2 = math.exp(-x2)
    f1 = (1.0 - e1) / x1
    f2 = f1 - e1
    f3 = (1.0 - e2) / x2 - e2
    return beta0 + beta1 * f1 + beta2 * f2 + beta3 * f3


def download_and_pin() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"Downloading Federal Reserve GSW table: {GSW_URL}")
    gsw_bytes = http_get(GSW_URL, timeout=90)
    gsw_upstream_sha = sha256_bytes(gsw_bytes)
    gsw_text = gsw_bytes.decode("utf-8")
    gsw_lines = gsw_text.splitlines()

    header_idx = None
    for idx, line in enumerate(gsw_lines[:30]):
        if line.startswith("Date,BETA0,"):
            header_idx = idx
            break
    if header_idx is None:
        raise RuntimeError("Could not locate GSW CSV header (Date,BETA0,...)")

    header_line = gsw_lines[header_idx]
    prefixes = tuple(r["month_prefix"] for r in REGIME_SPECS)
    kept_gsw_lines = [header_line]
    for line in gsw_lines[header_idx + 1 :]:
        if line.startswith(prefixes):
            kept_gsw_lines.append(line)

    gsw_out_path = DATA_DIR / "gsw_regimes_raw.csv"
    gsw_out_path.write_text("\n".join(kept_gsw_lines) + "\n", encoding="utf-8")

    # Parse pinned GSW rows
    gsw_by_date: dict[str, dict[str, str]] = {}
    reader = csv.DictReader(io.StringIO("\n".join(kept_gsw_lines)))
    for row in reader:
        gsw_by_date[row["Date"]] = row

    # Download FRED H.15 & SOFR series in parallel
    fred_upstream_shas: dict[str, str] = {}
    fred_by_date: dict[str, dict[str, str]] = {}

    def _fetch_fred(series: str) -> tuple[str, bytes]:
        url = f"{FRED_BASE}{series}&cosd=2020-08-01"
        return series, http_get(url, timeout=30)

    print(f"Downloading {len(FRED_SERIES)} FRED H.15 / SOFR series...", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for series, raw in pool.map(_fetch_fred, FRED_SERIES):
            fred_upstream_shas[series] = sha256_bytes(raw)
            lines = raw.decode("utf-8").splitlines()
            if not lines or len(lines) < 2:
                raise RuntimeError(f"Empty FRED response for {series}")
            for line in lines[1:]:
                parts = line.split(",")
                if len(parts) < 2:
                    continue
                dt, val = parts[0].strip(), parts[1].strip()
                if dt.startswith(prefixes):
                    fred_by_date.setdefault(dt, {})[series] = val

    # Write combined verbatim FRED slice for the 3 regime months
    fred_out_path = DATA_DIR / "fred_h15_sofr_regimes.csv"
    with fred_out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Date"] + FRED_SERIES)
        for dt in sorted(fred_by_date.keys()):
            row_map = fred_by_date[dt]
            writer.writerow([dt] + [row_map.get(s, "") for s in FRED_SERIES])

    # Build structured regimes.json with consistency verification
    regimes_out = []
    for spec in REGIME_SPECS:
        dt = spec["date"]
        if dt not in gsw_by_date:
            raise RuntimeError(f"Pinned GSW date {dt} missing from feds200628.csv")
        grow = gsw_by_date[dt]
        params = {
            "BETA0": float(grow["BETA0"]),
            "BETA1": float(grow["BETA1"]),
            "BETA2": float(grow["BETA2"]),
            "BETA3": float(grow["BETA3"]),
            "TAU1": float(grow["TAU1"]),
            "TAU2": float(grow["TAU2"]),
        }
        sveny_published: dict[str, float] = {}
        max_svensson_err_bps = 0.0
        for yr in range(1, 31):
            col = f"SVENY{yr:02d}"
            val_str = grow.get(col, "NA")
            if val_str and val_str != "NA":
                pub = float(val_str)
                sveny_published[str(yr)] = pub
                calc = svensson_zero_yield_pct(
                    float(yr),
                    params["BETA0"],
                    params["BETA1"],
                    params["BETA2"],
                    params["BETA3"],
                    params["TAU1"],
                    params["TAU2"],
                )
                err_bps = abs(calc - pub) * 100.0
                max_svensson_err_bps = max(max_svensson_err_bps, err_bps)
        if max_svensson_err_bps > 0.005:
            raise RuntimeError(
                f"GSW Svensson check failed on {dt}: max_err={max_svensson_err_bps:.4f} bps"
            )

        fred_row = fred_by_date.get(dt, {})
        fred_rates: dict[str, float] = {}
        for s in FRED_SERIES:
            v = fred_row.get(s, "")
            if not v or v == ".":
                raise RuntimeError(f"Missing FRED {s} observation on pinned date {dt}")
            fred_rates[s] = float(v)

        regimes_out.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "date": dt,
                "gsw_params": params,
                "gsw_sveny_pct": sveny_published,
                "gsw_svensson_max_err_bps": round(max_svensson_err_bps, 6),
                "fred_h15_sofr_pct": fred_rates,
                "slope_10y_2y_bps": round((fred_rates["DGS10"] - fred_rates["DGS2"]) * 100.0, 2),
                "short_rate_r0_pct": round(params["BETA0"] + params["BETA1"], 6),
            }
        )

    regimes_path = DATA_DIR / "regimes.json"
    regimes_path.write_text(
        json.dumps(
            {
                "schema": "hullwhite-silicon-regimes-v1",
                "sources": {
                    "gsw": GSW_URL,
                    "fred_base": FRED_BASE,
                    "fred_series": FRED_SERIES,
                },
                "regimes": regimes_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    pinned_files = {}
    for fname in sorted(EXPECTED_DATA_FILES - {"manifest.json"}):
        fpath = DATA_DIR / fname
        pinned_files[fname] = {
            "sha256": sha256_file(fpath),
            "bytes": fpath.stat().st_size,
        }

    manifest = {
        "schema": "hullwhite-silicon-manifest-v1",
        "fetched_utc": fetched_at,
        "upstream": {
            "gsw_url": GSW_URL,
            "gsw_sha256": gsw_upstream_sha,
            "gsw_bytes": len(gsw_bytes),
            "fred_series_sha256": fred_upstream_shas,
        },
        "files": pinned_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Pinned {len(pinned_files)} primary data files and wrote {MANIFEST_PATH.name}.")
    return 0


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_valid_sha256(val: object) -> bool:
    return isinstance(val, str) and bool(SHA256_RE.match(val))


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def verify_manifest() -> int:
    """Read-only, fail-closed verification of exact expected file set, upstream provenance,
    symlink rejection, and SHA-256 digests.
    """
    if DATA_DIR.is_symlink() or not DATA_DIR.is_dir():
        print("FAIL: data/ directory missing or is a symlink", file=sys.stderr)
        return 1
    if MANIFEST_PATH.is_symlink() or not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json missing or is a symlink", file=sys.stderr)
        return 1

    entries = list(DATA_DIR.iterdir())
    for p in entries:
        if p.is_symlink():
            print(f"FAIL: symlink not allowed in data/: {p.name}", file=sys.stderr)
            return 1

    actual_entries = {p.name for p in entries}
    missing = EXPECTED_DATA_FILES - actual_entries
    extra = actual_entries - EXPECTED_DATA_FILES
    if missing:
        print(f"FAIL: missing expected data files: {sorted(missing)}", file=sys.stderr)
        return 1
    if extra:
        print(f"FAIL: unexpected extra files in data/: {sorted(extra)}", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: corrupt manifest.json: {exc}", file=sys.stderr)
        return 1

    if not isinstance(manifest, dict):
        print("FAIL: manifest.json root must be an object", file=sys.stderr)
        return 1
    if manifest.get("schema") != "hullwhite-silicon-manifest-v1":
        print("FAIL: manifest.json invalid or missing schema", file=sys.stderr)
        return 1
    fetched_utc = manifest.get("fetched_utc")
    if not isinstance(fetched_utc, str) or not fetched_utc.endswith("Z"):
        print("FAIL: manifest.json missing valid fetched_utc", file=sys.stderr)
        return 1

    upstream = manifest.get("upstream")
    if not isinstance(upstream, dict):
        print("FAIL: manifest.json missing required 'upstream' provenance section", file=sys.stderr)
        return 1
    if upstream.get("gsw_url") != GSW_URL:
        print("FAIL: manifest.json upstream.gsw_url mismatch", file=sys.stderr)
        return 1
    if not _is_valid_sha256(upstream.get("gsw_sha256")):
        print("FAIL: manifest.json upstream.gsw_sha256 invalid", file=sys.stderr)
        return 1
    if not _is_pos_int(upstream.get("gsw_bytes")):
        print("FAIL: manifest.json upstream.gsw_bytes invalid", file=sys.stderr)
        return 1
    fred_shas = upstream.get("fred_series_sha256")
    if not isinstance(fred_shas, dict) or set(fred_shas.keys()) != set(FRED_SERIES):
        print("FAIL: manifest.json upstream.fred_series_sha256 set mismatch", file=sys.stderr)
        return 1
    for series, digest in fred_shas.items():
        if not _is_valid_sha256(digest):
            print(f"FAIL: manifest.json invalid upstream SHA-256 for {series}", file=sys.stderr)
            return 1

    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict):
        print("FAIL: manifest.json missing 'files' map", file=sys.stderr)
        return 1

    expected_pinned = EXPECTED_DATA_FILES - {"manifest.json"}
    if set(files_meta.keys()) != expected_pinned:
        print(
            f"FAIL: manifest file set mismatch: got {sorted(files_meta.keys())}, "
            f"expected {sorted(expected_pinned)}",
            file=sys.stderr,
        )
        return 1

    for fname in sorted(expected_pinned):
        fpath = DATA_DIR / fname
        if fpath.is_symlink() or not fpath.is_file():
            print(f"FAIL: {fname} is not a regular non-symlink file", file=sys.stderr)
            return 1
        meta = files_meta[fname]
        if not isinstance(meta, dict):
            print(f"FAIL: manifest entry for {fname} must be an object", file=sys.stderr)
            return 1
        expected_sha = meta.get("sha256")
        expected_bytes = meta.get("bytes")
        if not _is_valid_sha256(expected_sha) or not _is_pos_int(expected_bytes):
            print(f"FAIL: invalid manifest metadata for {fname}", file=sys.stderr)
            return 1
        actual_sha = sha256_file(fpath)
        actual_bytes = fpath.stat().st_size
        if actual_sha != expected_sha or actual_bytes != expected_bytes:
            print(
                f"FAIL: digest mismatch for {fname}: "
                f"got ({actual_sha}, {actual_bytes} B), "
                f"expected ({expected_sha}, {expected_bytes} B)",
                file=sys.stderr,
            )
            return 1

    print(
        f"PASS: verified {len(expected_pinned)} pinned data files & upstream provenance "
        f"against data/manifest.json"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and verify primary Federal Reserve GSW and FRED H.15/SOFR data."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download primary data from Federal Reserve & FRED and write data/manifest.json.",
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Alias for --download: refresh pinned primary data and manifest.",
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Read-only, fail-closed check of exact file set and SHA-256 digests.",
    )
    args = parser.parse_args(argv)
    if args.verify:
        return verify_manifest()
    return download_and_pin()


if __name__ == "__main__":
    raise SystemExit(main())
