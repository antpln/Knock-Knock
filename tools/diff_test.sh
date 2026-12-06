#!/usr/bin/env bash
# Differential test: C++ (main --replay) and Python (full_analysis.py) must recover the same
# bank-mask span, equal to the ground truth, on synthetic datasets.
# Usage: tools/diff_test.sh [seeds]
set -euo pipefail
SEEDS=${1:-3}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
g++ -std=c++11 -O2 -Isrc/include tools/kk_synth.cpp src/solver.cpp -o "$TMP/kk_synth"
fail=0
for s in $(seq 1 "$SEEDS"); do
    "$TMP/kk_synth" "$TMP/d$s" 300000 "$s"
    ./main --replay "$TMP/d$s.banks.csv" --seed "$s" > "$TMP/cpp$s.txt" || true
    python3 full_analysis.py "$TMP/d$s.banks.csv" --seed "$s" > "$TMP/py$s.txt" || true
    python3 - "$TMP/d$s.truth.txt" "$TMP/cpp$s.txt" "$TMP/py$s.txt" <<'PY' || fail=1
import re, sys
import kk_solver as kk
truth = [int(l.split()[1], 16) for l in open(sys.argv[1]) if l.startswith("bank")]
def masks(path, start):
    out, on = [], False
    for line in open(path):
        if start in line:
            on = True
            continue
        m = re.match(r"\s+\d+: (0x[0-9a-f]+)\s+bits", line)
        if on and m:
            out.append(int(m.group(1), 16))
        elif on and out:
            break
    return out
cpp = masks(sys.argv[2], "Bank masks")
py = masks(sys.argv[3], "bank masks")
ok = kk.same_span(cpp, py) and kk.same_span(cpp, truth)
print(f"{sys.argv[1]}: C++ {len(cpp)} masks, Python {len(py)} masks, truth {len(truth)} -> "
      f"{'AGREE' if ok else 'DISAGREE'}")
sys.exit(0 if ok else 1)
PY
done
exit $fail
