#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Select a Python 3 interpreter that has pytest, mpmath, scipy, and matplotlib
PYTHON_BIN=""
for cand in python3 python3.13 python3.12 python3.11 python3.10; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import pytest, mpmath, scipy, matplotlib' 2>/dev/null; then
            PYTHON_BIN="$cand"
            break
        fi
    fi
done
if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

echo "=== [1/8] Strict \$0.00 CI & Hygiene Check (Zero .github/) ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory must not exist" >&2
    exit 1
fi
echo "PASS: zero .github/ directory"

echo "=== [2/8] Fail-Closed Primary Data Manifest Verification ==="
"$PYTHON_BIN" scripts/fetch_data.py --verify

echo "=== [3/8] Build All 3 Binaries (Raw ARM64+NEON, Scalar C, Matched NEON-C) ==="
"$PYTHON_BIN" scripts/build_arm64.py
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    src/hullwhite_c.c -lm -o dist/hullwhite_c
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    src/hullwhite_c_simd.c -lm -o dist/hullwhite_c_simd

echo "=== [4/8] Binary SHA-256 Digests & Mach-O / Codesign / Disassembly Audit ==="
shasum -a 256 dist/hullwhite_arm64 dist/hullwhite_c dist/hullwhite_c_simd

ARM_SIZE="$(stat -f%z dist/hullwhite_arm64)"
if [ "$ARM_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/hullwhite_arm64 size $ARM_SIZE > 65536 B" >&2
    exit 1
fi

NM_OUT="$(nm -u dist/hullwhite_arm64)"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: dist/hullwhite_arm64 has undefined symbols: $NM_OUT" >&2
    exit 1
fi

OTOOL_DEPS="$(otool -L dist/hullwhite_arm64 | tail -n +2 | tr -d '[:space:]')"
if [ -n "$OTOOL_DEPS" ]; then
    echo "FAIL: dist/hullwhite_arm64 links shared libraries: $OTOOL_DEPS" >&2
    exit 1
fi

codesign -vvv dist/hullwhite_arm64

"$PYTHON_BIN" - <<'PY'
import re, subprocess
dis = subprocess.run(["objdump", "-d", "dist/hullwhite_arm64"], check=True, capture_output=True, text=True).stdout
lines = dis.splitlines()
assert not any("\tudf" in ln or "<unknown>" in ln for ln in lines), "Found udf/unknown instruction"
assert not any(re.search(r"\b[xw]18\b", ln) for ln in lines), "Found forbidden x18/w18 register"

insn_re = re.compile(r"^[0-9a-f]+:\s+[0-9a-f]{8}\s+(\S+)\s*(.*)$")
sp_base_ops = {"ldr", "str", "ldp", "stp", "ldur", "stur", "ldrb", "strb"}
sp_arith_ops = {"add", "sub", "mov"}
zr_store_ops = {"str", "stp", "stur", "strb"}
bad_r31 = []
for ln in lines:
    m = insn_re.match(ln.strip())
    if not m:
        continue
    op, operands = m.group(1).lower(), m.group(2).lower()
    if re.search(r"\bsp\b", operands):
        if op in sp_arith_ops:
            continue
        if op in sp_base_ops and "[sp" in operands:
            if not re.search(r"\bsp\b", operands.split("[", 1)[0]):
                continue
        bad_r31.append(ln)
    if re.search(r"\b[xw]zr\b", operands):
        if "[xzr" in operands or "[wzr" in operands:
            bad_r31.append(ln)
        elif op in zr_store_ops:
            if not re.search(r"\b[xw]zr\b", operands.split("[", 1)[0]):
                bad_r31.append(ln)
        elif op not in {"madd", "msub", "cmp", "cmn", "tst", "mov", "csel", "orr"}:
            bad_r31.append(ln)
assert not bad_r31, f"Found invalid SP/XZR/WZR operand usage: {bad_r31[:5]}"

neon = sum(1 for ln in lines if (".2d" in ln or ".16b" in ln))
insns = sum(1 for ln in lines if re.match(r"^[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln))
print(f"PASS: disassembly clean ({insns} insns, {neon} NEON .2d/.16b insns, zero udf, zero x18, valid SP/XZR)")
PY

echo "=== [5/8] Run Full Pytest Suite ==="
"$PYTHON_BIN" -m pytest -v tests/test_hullwhite.py

echo "=== [6/8] Run Empirical Analysis & Apple Silicon Benchmarks ==="
"$PYTHON_BIN" scripts/run_analysis_and_benchmark.py

echo "=== [7/8] Regenerate Publication-Grade Visuals ==="
"$PYTHON_BIN" scripts/generate_visuals.py

echo "=== [8/8] Generic Path & Personal-Email Hygiene Scan ==="
"$PYTHON_BIN" - <<'PY'
import pathlib, re

root = pathlib.Path(".")
pat = re.compile(
    r"/(?:Users|home)/[A-Za-z0-9_.-]+/"
    r"|[A-Za-z0-9_.+-]+@(?:gmail|yahoo|hotmail|outlook)\.com"
)
scan_exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".csv", ".txt"}
hits = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
        continue
    if p.suffix.lower() not in scan_exts:
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    for idx, line in enumerate(text.splitlines(), 1):
        if pat.search(line):
            hits.append(f"{p}:{idx}: {line[:100]}")
if hits:
    raise SystemExit("FAIL: hygiene scan found matches:\n" + "\n".join(hits[:10]))
print("PASS: generic path and personal-email hygiene scan clean")
PY

echo "=== ALL VERIFICATION GATES PASSED ==="
