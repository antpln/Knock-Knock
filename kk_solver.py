"""Reference solver for Knock-Knock in Python (mirrors src/solver.cpp).

Hardware-independent: works on recorded pairs (physical addresses, latency). Masks and address
differences are Python ints / numpy uint64 arrays; GF(2) vectors are 64-bit masks.
See src/include/solver.h for the method; the two implementations are compared by
tools/diff_test.sh on the same datasets (spans must agree).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- GF(2) helpers


def weight(x: int) -> int:
    return bin(x).count("1")


def parity_array(d: np.ndarray, m: int) -> np.ndarray:
    """Parity of (d & m) for every element of a uint64 array."""
    x = d & np.uint64(m)
    for s in (32, 16, 8, 4, 2, 1):
        x = x ^ (x >> np.uint64(s))
    return (x & np.uint64(1)).astype(np.uint8)


def same_class_array(d: np.ndarray, masks) -> np.ndarray:
    ok = np.ones(d.shape[0], dtype=bool)
    for m in masks:
        ok &= parity_array(d, m) == 0
    return ok


class Echelon:
    def __init__(self):
        self.row = {}

    def reduce(self, v: int) -> int:
        while v:
            b = v.bit_length() - 1
            r = self.row.get(b)
            if r is None:
                return v
            v ^= r
        return 0

    def add(self, v: int) -> bool:
        v = self.reduce(v)
        if not v:
            return False
        self.row[v.bit_length() - 1] = v
        return True

    @property
    def dim(self):
        return len(self.row)


def rank(vectors) -> int:
    e = Echelon()
    for v in vectors:
        e.add(int(v))
    return e.dim


def canonical_basis(vectors):
    e = Echelon()
    for v in vectors:
        e.add(int(v))
    rows = dict(e.row)
    for b in sorted(rows):
        for c in rows:
            if c != b and (rows[c] >> b) & 1:
                rows[c] ^= rows[b]
    return [rows[b] for b in sorted(rows, reverse=True)]


def same_span(a, b) -> bool:
    return canonical_basis(a) == canonical_basis(b)


def nullspace(rows, columns: int):
    m = [int(r) & columns for r in rows]
    m = [r for r in m if r]
    pivots = []
    pr = 0
    for c in range(64):
        if not (columns >> c) & 1 or pr >= len(m):
            continue
        i = next((k for k in range(pr, len(m)) if (m[k] >> c) & 1), None)
        if i is None:
            continue
        m[pr], m[i] = m[i], m[pr]
        for k in range(len(m)):
            if k != pr and (m[k] >> c) & 1:
                m[k] ^= m[pr]
        pivots.append(c)
        pr += 1
    pivot_mask = sum(1 << c for c in pivots)
    basis = []
    for f in range(64):
        if not (columns >> f) & 1 or (pivot_mask >> f) & 1:
            continue
        v = 1 << f
        for k in range(pr):
            if (m[k] >> f) & 1:
                v |= 1 << pivots[k]
        basis.append(v)
    return basis


def _span_elements(basis):
    out = [0]
    for b in basis:
        out += [x ^ b for x in out]
    return out


def min_weight_complement(fixed, space):
    basis = canonical_basis(list(fixed) + list(space))
    if len(basis) > 22:
        return []
    elems = sorted(_span_elements(basis), key=lambda x: (weight(x), x))
    e = Echelon()
    for f in fixed:
        e.add(f)
    out = []
    for v in elems:
        if e.dim == len(basis):
            break
        if v and e.add(v):
            out.append(v)
    return out


def min_weight_basis(vectors):
    return min_weight_complement([], vectors)


def bits_to_string(mask: int) -> str:
    return "{" + ",".join(str(b) for b in range(64) if (mask >> b) & 1) + "}"


# ------------------------------------------------------------------------- constraint solve


@dataclass
class SolveParams:
    subsample: int = 0
    rounds: int = 400
    max_ratio: float = 0.5
    min_z: float = 4.0
    min_bit_support: int = 50
    max_reference: int = 50000
    seed: int = 1


@dataclass
class SolveResult:
    ok: bool = False
    reason: str = ""
    basis: list = field(default_factory=list)
    ratios: list = field(default_factory=list)
    columns: int = 0
    unresolved_bits: int = 0
    constraints: int = 0
    subsample: int = 0
    rounds: int = 0
    full_rank_rounds: int = 0
    candidates: int = 0
    rejected: int = 0
    contamination: float = 0.0


def _coset_test(v, A, cons, ref, p: SolveParams):
    """Enrichment test of v on the hardest element of v + span(A) (see solver.h)."""
    A = A[:12]
    j = len(A)
    syn_c = parity_array(cons, v).astype(np.int64)
    syn_r = parity_array(ref, v).astype(np.int64)
    for i, a in enumerate(A):
        syn_c |= parity_array(cons, a).astype(np.int64) << (i + 1)
        syn_r |= parity_array(ref, a).astype(np.int64) << (i + 1)
    S = 1 << (j + 1)
    hc = np.bincount(syn_c, minlength=S)
    hr = np.bincount(syn_r, minlength=S)
    # Coset element c violates syndrome (b0, rest) iff b0 xor parity(c & rest)
    idx = np.arange(1 << j, dtype=np.int64)
    P = np.bitwise_and.outer(idx, idx)
    for sh in (8, 4, 2, 1):
        P = P ^ (P >> sh)
    P = (P & 1).astype(np.int64)
    viol = (1 - P) @ hc[1::2] + P @ hc[0::2]
    rv = (1 - P) @ hr[1::2] + P @ hr[0::2]
    qs = rv / len(ref)
    k = int(np.argmin(qs))
    best = (float(qs[k]), int(viol[k]))
    q, viol = best
    expected = q * len(cons)
    ratio = viol / expected if expected > 0 else 1.0
    if expected <= 0:
        return False, ratio
    z = (expected - viol) / math.sqrt(expected)
    return (ratio <= p.max_ratio and z >= p.min_z), ratio


def _solve_pass(cons, ref, p: SolveParams, rng):
    res = SolveResult(constraints=len(cons))
    varying = int(np.bitwise_or.reduce(ref)) | int(np.bitwise_or.reduce(cons))
    for b in range(64):
        if not (varying >> b) & 1:
            continue
        frac = float(((ref >> np.uint64(b)) & np.uint64(1)).mean())
        if frac * len(cons) >= p.min_bit_support:
            res.columns |= 1 << b
        else:
            res.unresolved_bits |= 1 << b
    K = weight(res.columns)
    if K == 0:
        res.reason = "no address bit varies often enough among constraint pairs"
        return res
    if len(cons) < K:
        res.reason = "fewer constraint pairs than informative columns"
        return res
    res.subsample = min(p.subsample or K + 10, len(cons))
    res.rounds = p.rounds
    freq = {}
    cons_list = cons.tolist()
    for _ in range(res.rounds):
        idx = rng.choice(len(cons_list), size=res.subsample, replace=False)
        ns = canonical_basis(nullspace([cons_list[i] for i in idx], res.columns))
        if not ns:
            res.full_rank_rounds += 1
        for v in ns:
            freq[v] = freq.get(v, 0) + 1
    res.candidates = len(freq)
    cands = sorted(freq.items(), key=lambda kv: (-kv[1], weight(kv[0]), kv[0]))
    acc = Echelon()
    accepted = []
    for v, _ in cands:
        if acc.reduce(v) == 0:
            continue
        ok, _ = _coset_test(v, accepted, cons, ref, p)
        if ok:
            acc.add(v)
            accepted.append(v)
        else:
            res.rejected += 1
    res.basis = accepted
    res.ok = bool(accepted)
    if not res.ok:
        res.reason = ("every subsample had full rank (constraints too contaminated or no structure)"
                      if res.full_rank_rounds == res.rounds else "no candidate passed the enrichment test")
    return res


def solve_constraints(constraints, reference, p: SolveParams = SolveParams()) -> SolveResult:
    cons = np.asarray(constraints, dtype=np.uint64)
    cons = cons[cons != 0]
    ref_all = np.asarray(reference, dtype=np.uint64)
    ref_all = ref_all[ref_all != 0]
    rng = np.random.default_rng(p.seed)
    if len(cons) == 0:
        return SolveResult(reason="no constraint pairs")
    if len(ref_all) < 100:
        return SolveResult(reason="fewer than 100 reference pairs; cannot test candidates")

    def cap(a):
        return a if len(a) <= p.max_reference else rng.choice(a, size=p.max_reference, replace=False)

    ref = cap(ref_all)
    first = _solve_pass(cons, ref, p, rng)
    if not first.ok:
        return first
    found = list(first.basis)
    for _ in range(6):  # refinement: drop rows that violate accepted masks
        cf = cons[same_class_array(cons, found)]
        rf = ref_all[same_class_array(ref_all, found)]
        if len(rf) < 100 or len(cf) < 16:
            break
        more = _solve_pass(cf, cap(rf), p, rng)
        if not more.ok:
            break
        nxt = found + more.basis
        if rank(nxt) == rank(found):
            break
        found = canonical_basis(nxt)
    res = first
    # Rarely varying bits: assign them mask by mask by majority (see solver.cpp)
    for b in range(64):
        if not (res.unresolved_bits >> b) & 1:
            continue
        rows = cons[((cons >> np.uint64(b)) & np.uint64(1)) == 1]
        if len(rows) < 5:
            continue
        decided, clear = [], True
        for m in found:
            odd = int(parity_array(rows, m).sum())
            even = len(rows) - odd
            if abs(odd - even) < 2.0 * math.sqrt(len(rows)):
                clear = False
                break
            decided.append(m ^ (1 << b) if odd > even else m)
        if not clear:
            continue
        found = canonical_basis(decided)
        res.unresolved_bits &= ~(1 << b)
        res.columns |= 1 << b
    res.basis = min_weight_basis(found)
    i = 0  # re-test each vector on the pairs satisfying all the others (see solver.cpp)
    while i < len(res.basis) and len(res.basis) > 1:
        others = res.basis[:i] + res.basis[i + 1:]
        cf, rf = cons[same_class_array(cons, others)], ref_all[same_class_array(ref_all, others)]
        if len(rf) >= 200 and len(cf) >= 30 and not _coset_test(res.basis[i], [], cf, rf, p)[0]:
            res.basis, i = min_weight_basis(canonical_basis(others)), 0
        else:
            i += 1
    weak = []
    res.ratios = []
    for i, m in enumerate(res.basis):
        ok, ratio = _coset_test(m, res.basis[:i] + res.basis[i + 1:], cons, ref, p)
        res.ratios.append(ratio)
        if not ok:
            weak.append(bits_to_string(m))
    viol = int((~same_class_array(cons, res.basis)).sum())
    k = len(res.basis)
    res.contamination = min(1.0, viol / len(cons) / (1 - 2.0 ** -k))
    res.ok = True
    res.reason = ""
    if weak:
        res.reason = "masks supported only after refinement: " + " ".join(weak)
    if res.unresolved_bits:
        res.reason += ("; " if res.reason else "") + "unresolved bits " + bits_to_string(res.unresolved_bits)
    return res


# -------------------------------------------------------------------- validation and sweep


@dataclass
class Validation:
    pairs: int = 0
    predicted_same: int = 0
    tpr: float = 0.0
    fpr: float = 0.0
    j: float = 0.0
    single_mask: list = field(default_factory=list)   # (pairs, conflicts) per mask


def validate(diff, lat, threshold, masks) -> Validation:
    v = Validation(pairs=len(diff))
    conflict = lat > threshold
    odd = np.zeros(len(diff), dtype=np.int64)
    which = np.zeros(len(diff), dtype=np.int64)
    for i, m in enumerate(masks):
        p = parity_array(diff, m).astype(bool)
        odd += p
        which[p] = i
    same = odd == 0
    v.predicted_same = int(same.sum())
    v.tpr = float(conflict[same].mean()) if same.any() else 0.0
    v.fpr = float(conflict[~same].mean()) if (~same).any() else 0.0
    v.j = v.tpr - v.fpr
    for i in range(len(masks)):
        sel = (odd == 1) & (which == i)
        v.single_mask.append((int(sel.sum()), int(conflict[sel].sum())))
    return v


@dataclass
class BankAnalysis:
    ok: bool = False
    reason: str = ""
    threshold: int = 0
    solve: SolveResult = None
    held_out: Validation = None
    sweep: list = field(default_factory=list)          # (threshold, conflicts, ok, dim, contamination, J)
    level_thresholds: list = field(default_factory=list)


def analyze_banks(a1, a2, lat, params: SolveParams = SolveParams(), holdout=0.25, points=40,
                  min_q=0.5, max_q=0.9995, min_j=0.5, fixed_threshold=0) -> BankAnalysis:
    out = BankAnalysis()
    a1 = np.asarray(a1, dtype=np.uint64)
    a2 = np.asarray(a2, dtype=np.uint64)
    lat = np.asarray(lat, dtype=np.int64)
    keep = a1 != a2
    a1, a2, lat = a1[keep], a2[keep], lat[keep]
    # Repeated measurements of a pair become one pair with the median latency (see solver.cpp)
    lo, hi = np.minimum(a1, a2), np.maximum(a1, a2)
    order = np.lexsort((lat, hi, lo))
    lo, hi, lat = lo[order], hi[order], lat[order]
    new = np.ones(len(lo), dtype=bool)
    new[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], len(lo))
    mid = starts + (ends - starts) // 2
    diff, lat = (lo ^ hi)[mid], lat[mid]
    if len(diff) < 1000:
        out.reason = "fewer than 1000 pairs"
        return out
    rng = np.random.default_rng(params.seed ^ 0x9E3779B9)
    perm = rng.permutation(len(diff))
    n_test = int(len(diff) * holdout)
    te, tr = perm[:n_test], perm[n_test:]
    d_tr, l_tr, d_te, l_te = diff[tr], lat[tr], diff[te], lat[te]
    if fixed_threshold:
        thresholds = [fixed_threshold]
    else:
        ls = np.sort(l_tr)
        lo, hi = math.log(1 - min_q), math.log(1 - max_q)
        thresholds = []
        for i in range(points):
            q = 1 - math.exp(lo + (hi - lo) * i / max(1, points - 1))
            t = int(ls[min(len(ls) - 1, int(q * len(ls)))])
            if not thresholds or t != thresholds[-1]:
                thresholds.append(t)
    K = weight(int(np.bitwise_or.reduce(d_tr)))
    min_conf = 2 * (K + 10)
    best = None
    for t in thresholds:
        cons = d_tr[l_tr > t]
        if len(cons) < min_conf:
            out.sweep.append((t, len(cons), False, 0, 0.0, 0.0))
            continue
        r = solve_constraints(cons, d_tr, params)
        v = validate(d_te, l_te, t, r.basis) if r.ok else Validation()
        out.sweep.append((t, len(cons), r.ok, len(r.basis), r.contamination, v.j))
        if r.ok and (best is None or v.j > best[2].j + 1e-12 or
                     (abs(v.j - best[2].j) <= 1e-12 and t > best[0])):
            best = (t, r, v)
    if best is None:
        out.reason = "no threshold produced a solvable conflict set"
        return out
    out.threshold, out.solve, out.held_out = best
    # Latency levels (see solver.cpp)
    for _ in range(3):
        trm = same_class_array(d_tr, out.solve.basis)
        tem = same_class_array(d_te, out.solve.basis)
        if trm.sum() < 500 or tem.sum() < 100:
            break
        ls = np.sort(l_tr[trm])
        best_l = (0.0, 0, [])
        for i in range(1, 20):
            t2 = int(ls[len(ls) * i // 20])
            if t2 <= out.threshold:
                continue
            cons = d_tr[trm][l_tr[trm] > t2]
            if len(cons) < 50:
                continue
            r = solve_constraints(cons, d_tr[trm], params)
            if not r.ok:
                continue
            v = validate(d_te[tem], l_te[tem], t2, r.basis)
            if v.predicted_same >= 20 and v.j > best_l[0]:
                best_l = (v.j, t2, r.basis)
        if best_l[0] < min_j:
            break
        merged = out.solve.basis + best_l[2]
        if rank(merged) == len(out.solve.basis):
            break
        out.solve.basis = min_weight_basis(merged)
        out.level_thresholds.append(best_l[1])
        out.held_out = validate(d_te, l_te, out.threshold, out.solve.basis)
    if out.held_out.predicted_same < 20:
        out.reason = "too few held-out pairs predicted same-bank to validate"
        return out
    if out.held_out.j < min_j:
        out.reason = f"held-out separation J={out.held_out.j:.2f} below {min_j:.2f}"
        return out
    out.ok = True
    return out


@dataclass
class RowAnalysis:
    ok: bool = False
    reason: str = ""
    row_masks: list = field(default_factory=list)
    observed_bits: int = 0
    hits: int = 0
    conflicts: int = 0
    pivot_hypothesis_holds: bool = False
    solve: SolveResult = None


def analyze_rows(a1, a2, lat, threshold, bank_masks, params: SolveParams = SolveParams()) -> RowAnalysis:
    out = RowAnalysis()
    d = np.asarray(a1, dtype=np.uint64) ^ np.asarray(a2, dtype=np.uint64)
    lat = np.asarray(lat, dtype=np.int64)
    sel = (d != 0) & same_class_array(d, bank_masks)
    d, lat = d[sel], lat[sel]
    out.observed_bits = int(np.bitwise_or.reduce(d)) if len(d) else 0
    hit = lat <= threshold
    out.hits, out.conflicts = int(hit.sum()), int((~hit).sum())
    if out.hits < 10 or out.conflicts < 10:
        out.reason = "need both same-row hits and conflicts among constructed same-bank pairs"
        return out
    out.solve = solve_constraints(d[hit], d, params)
    if not out.solve.ok:
        out.reason = "row solve failed: " + out.solve.reason
        return out
    fixed = [m & out.observed_bits for m in bank_masks]
    out.row_masks = min_weight_complement(fixed, out.solve.basis)
    used, holds = 0, True
    for r in sorted(out.row_masks, key=lambda x: (weight(x), x)):
        free = r & ~used
        if not free:
            holds = False
            break
        used |= free & -free
    out.pivot_hypothesis_holds = holds
    out.ok = bool(out.row_masks)
    if not out.ok:
        out.reason = "no row direction beyond the bank masks among observed bits"
    return out


def read_dataset(path):
    """CSV with a1, a2 (hex) and latency or elapsed_cycles (decimal)."""
    import pandas as pd
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    lat_col = "latency" if "latency" in df.columns else "elapsed_cycles"
    a1 = np.array([int(str(x), 16) for x in df["a1"]], dtype=np.uint64)
    a2 = np.array([int(str(x), 16) for x in df["a2"]], dtype=np.uint64)
    return a1, a2, df[lat_col].to_numpy(np.int64)
