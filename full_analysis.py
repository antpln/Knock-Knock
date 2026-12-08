#!/usr/bin/env python3
"""Offline Knock-Knock analysis of a recorded dataset (manual workflow).

Input: CSV with columns a1, a2 (hex physical addresses) and latency or elapsed_cycles, as written
by `main --save <prefix>` (<prefix>.banks.csv) or `main --timing`.
Uses kk_solver.py, the Python twin of src/solver.cpp.

Exit codes: 0 masks recovered and validated on held-out pairs, 1 usage/input error,
20 no validated bank masks.
"""
import argparse
import sys

import numpy as np

import kk_solver as kk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="bank dataset (random pairs)")
    ap.add_argument("--thresh", type=int, default=0,
                    help="fix the conflict threshold (default: chosen by held-out validation)")
    ap.add_argument("--rows", help="row dataset (constructed same-bank pairs, <prefix>.rows.csv)")
    ap.add_argument("--subsample", type=int, default=0, help="rows per subsample (default: informative bits + 10)")
    ap.add_argument("--rounds", "--repeat", type=int, default=400, help="subsamples (default: 400)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N pairs")
    ap.add_argument("--plot", metavar="PNG", help="save the latency histogram with the chosen threshold")
    args = ap.parse_args()

    try:
        a1, a2, lat = kk.read_dataset(args.csv)
    except Exception as e:  # noqa: BLE001 - report any parse problem with the file name
        print(f"[ERROR] cannot read {args.csv}: {e}")
        return 1
    if args.limit:
        a1, a2, lat = a1[:args.limit], a2[:args.limit], lat[:args.limit]
    print(f"[ LOG ] {len(a1)} pairs from {args.csv}")

    p = kk.SolveParams(subsample=args.subsample, rounds=args.rounds, seed=args.seed)
    r = kk.analyze_banks(a1, a2, lat, p, fixed_threshold=args.thresh)
    print("[ LOG ] threshold sweep (J on held-out pairs):")
    print(f"        {'threshold':>10} {'conflicts':>10} {'solve':>6} {'dim':>4} {'contam.':>8} {'J':>7}")
    for t, n, ok, dim, c, j in r.sweep:
        mark = "  <= chosen" if r.solve is not None and t == r.threshold else ""
        print(f"        {t:>10} {n:>10} {'ok' if ok else '-':>6} {dim:>4} {c:>8.3f} {j:>7.3f}{mark}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hi = np.percentile(lat, 99.9)
        plt.hist(lat[lat <= hi], bins=200, log=True)
        if r.threshold:
            plt.axvline(r.threshold, color="red", linestyle="--", label=f"threshold {r.threshold}")
            plt.legend()
        plt.xlabel("latency")
        plt.savefig(args.plot, dpi=120)
        print(f"[ LOG ] histogram saved to {args.plot}")
    if r.solve is None:
        print(f"[ERROR] bank stage failed: {r.reason}")
        return 20
    s = r.solve
    print(f"[ LOG ] chosen threshold {r.threshold}: {s.constraints} conflict rows, subsample {s.subsample} x "
          f"{s.rounds} rounds ({s.full_rank_rounds} full-rank), {s.candidates} candidates, {s.rejected} rejected")
    print(f"[ LOG ] estimated contamination of the conflict set: {100 * s.contamination:.1f}%")
    if r.level_thresholds:
        print(f"[ LOG ] further masks found at higher latency levels: {r.level_thresholds}")
    if s.reason:
        print(f"[ NOTE ] {s.reason}")
    print(f"[ LOG ] bank masks ({len(s.basis)}):")
    for i, m in enumerate(s.basis):
        print(f"        {i:2d}: {m:#018x}  bits {kk.bits_to_string(m)}")
    v = r.held_out
    print(f"[ LOG ] held-out: {v.pairs} pairs; predicted same bank {v.predicted_same} "
          f"({100 * v.tpr:.1f}% conflict), other {100 * v.fpr:.3f}% conflict, J = {v.j:.3f}")
    for i, (n, c) in enumerate(v.single_mask):
        print(f"        differs in mask {i:2d} only: {n:8d} pairs, {100 * c / max(1, n):.3f}% conflict")
    code = 0 if r.ok else 20
    if not r.ok:
        print(f"[ERROR] {r.reason}")
    if args.rows and r.ok:
        b1, b2, bl = kk.read_dataset(args.rows)
        rows = kk.analyze_rows(b1, b2, bl, r.threshold, s.basis, p)
        print(f"[ LOG ] same-bank pairs: {rows.hits} hits, {rows.conflicts} conflicts; observed bits "
              f"{kk.bits_to_string(rows.observed_bits)}")
        if rows.ok:
            print(f"[ LOG ] row masks ({len(rows.row_masks)}), observed bits only:")
            for i, m in enumerate(rows.row_masks):
                print(f"        {i:2d}: {m:#018x}  bits {kk.bits_to_string(m)}")
            print(f"[ LOG ] hypothesis C.1: {'holds' if rows.pivot_hypothesis_holds else 'does NOT hold'}")
        else:
            print(f"[ WARN ] rows not recovered: {rows.reason}")
    print(f"[ {'LOG' if code == 0 else 'ERROR'} ] verdict: {'RECOVERED' if code == 0 else 'FAILED'} (exit {code})")
    return code


if __name__ == "__main__":
    sys.exit(main())
