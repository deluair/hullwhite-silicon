#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/8] Strict \$0.00 CI & Hygiene Check (Zero .github/) ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory must not exist" >&2
    exit 1
fi
echo "PASS: zero .github/ directory"

echo "=== [2/8] Fail-Closed Primary Data Manifest Verification ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/8] Build All 3 Binaries (Raw ARM64+NEON, Scalar C, NEON-C) ==="
python3 scripts/build_arm64.py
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

python3 - <<'PY'
import re, subprocess
dis = subprocess.run(["objdump", "-d", "dist/hullwhite_arm64"], check=True, capture_output=True, text=True).stdout
lines = dis.splitlines()
assert not any("\tudf" in ln or "<unknown>" in ln for ln in lines), "Found udf/unknown instruction"
assert not any(re.search(r"\b[xw]18\b", ln) for ln in lines), "Found forbidden x18/w18 register"
neon = sum(1 for ln in lines if (".2d" in ln or ".16b" in ln))
insns = sum(1 for ln in lines if re.match(r"^[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln))
print(f"PASS: disassembly clean ({insns} insns, {neon} NEON .2d/.16b insns, zero udf, zero x18)")
PY

echo "=== [5/8] Run Full Pytest Suite ==="
pytest -v tests/test_hullwhite.py

echo "=== [6/8] Run Empirical Analysis & Apple Silicon Benchmarks ==="
python3 scripts/run_analysis_and_benchmark.py

echo "=== [7/8] Regenerate Publication-Grade Visuals ==="
python3 scripts/generate_visuals.py

echo "=== [8/8] Privacy & Author Hygiene Scan ==="
python3 - <<'PY'
import pathlib, re, subprocess

root = pathlib.Path(".")
# Dynamically constructed patterns so no private literals appear in tracked files
path_email_tokens = [
    "/" + "Users" + "/",
    "/" + "tmp" + "/",
    "@" + "gmail" + ".com",
    "@" + "yahoo" + ".com",
]
word_tokens = [
    "dulal" + "m5",
    "dulal" + "m4",
    "agent" + "box",
    "dot" + "files",
    "m" + "m4",
    "m" + "s5",
]
pat = re.compile(
    "|".join(
        [re.escape(t) for t in path_email_tokens]
        + [r"\b" + re.escape(t) + r"\b" for t in word_tokens]
    )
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
    raise SystemExit("FAIL: private literal scan found matches:\n" + "\n".join(hits[:10]))

author_email = subprocess.run(
    ["git", "config", "user.email"], check=True, capture_output=True, text=True
).stdout.strip()
assert author_email == "deluair@users.noreply.github.com", f"Wrong git email: {author_email}"
print("PASS: privacy scan clean (zero private literals, author email verified)")
PY

echo "=== ALL VERIFICATION GATES PASSED ==="
