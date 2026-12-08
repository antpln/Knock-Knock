#include "solver.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace kk {

// ============================================================================ GF(2) helpers

namespace {

/** Incremental echelon basis keyed by highest set bit. */
struct Echelon {
    uint64_t row[64] = {0};
    size_t dim = 0;
    uint64_t reduce(uint64_t v) const {
        for (int b = 63; b >= 0 && v; --b) {
            if (((v >> b) & 1) && row[b]) v ^= row[b];
        }
        return v;
    }
    bool add(uint64_t v) {
        v = reduce(v);
        if (!v) return false;
        row[63 - __builtin_clzll(v)] = v;
        ++dim;
        return true;
    }
};

std::vector<uint64_t> span_elements(const std::vector<uint64_t>& basis) {
    std::vector<uint64_t> out(size_t(1) << basis.size());
    out[0] = 0;
    for (size_t i = 0; i < basis.size(); ++i) {
        const size_t half = size_t(1) << i;
        for (size_t j = 0; j < half; ++j) out[half + j] = out[j] ^ basis[i];
    }
    return out;
}

bool lighter(uint64_t a, uint64_t b) {
    const size_t wa = weight(a), wb = weight(b);
    return wa != wb ? wa < wb : a < b;
}

} // namespace

size_t rank(const std::vector<uint64_t>& vectors) {
    Echelon e;
    for (uint64_t v : vectors) e.add(v);
    return e.dim;
}

std::vector<uint64_t> canonical_basis(const std::vector<uint64_t>& vectors) {
    Echelon e;
    for (uint64_t v : vectors) e.add(v);
    // Full reduction: clear each pivot bit from every other row
    for (int b = 0; b < 64; ++b) {
        if (!e.row[b]) continue;
        for (int c = 0; c < 64; ++c) {
            if (c != b && e.row[c] && ((e.row[c] >> b) & 1)) e.row[c] ^= e.row[b];
        }
    }
    std::vector<uint64_t> out;
    for (int b = 63; b >= 0; --b) if (e.row[b]) out.push_back(e.row[b]);
    return out;
}

bool same_span(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    return canonical_basis(a) == canonical_basis(b);
}

size_t intersection_dim(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    std::vector<uint64_t> u(a);
    u.insert(u.end(), b.begin(), b.end());
    return rank(a) + rank(b) - rank(u);
}

std::vector<uint64_t> nullspace(const std::vector<uint64_t>& rows, uint64_t columns) {
    // Gauss-Jordan on the rows restricted to `columns`, pivoting on the lowest column
    std::vector<uint64_t> m;
    m.reserve(rows.size());
    for (uint64_t r : rows) {
        r &= columns;
        if (r) m.push_back(r);
    }
    std::vector<int> pivot_col;
    size_t pr = 0;
    for (int c = 0; c < 64 && pr < m.size(); ++c) {
        if (!((columns >> c) & 1)) continue;
        size_t i = pr;
        while (i < m.size() && !((m[i] >> c) & 1)) ++i;
        if (i == m.size()) continue;
        std::swap(m[pr], m[i]);
        for (size_t k = 0; k < m.size(); ++k) {
            if (k != pr && ((m[k] >> c) & 1)) m[k] ^= m[pr];
        }
        pivot_col.push_back(c);
        ++pr;
    }
    uint64_t pivots = 0;
    for (int c : pivot_col) pivots |= 1ULL << c;
    std::vector<uint64_t> basis;
    for (int f = 0; f < 64; ++f) {
        if (!((columns >> f) & 1) || ((pivots >> f) & 1)) continue;
        uint64_t v = 1ULL << f;
        for (size_t k = 0; k < pr; ++k) {
            if ((m[k] >> f) & 1) v |= 1ULL << pivot_col[k];
        }
        basis.push_back(v);
    }
    return basis;
}

std::vector<uint64_t> min_weight_basis(const std::vector<uint64_t>& vectors) {
    return min_weight_complement({}, vectors);
}

std::vector<uint64_t> min_weight_complement(const std::vector<uint64_t>& fixed,
                                            const std::vector<uint64_t>& space) {
    std::vector<uint64_t> all(fixed);
    all.insert(all.end(), space.begin(), space.end());
    const std::vector<uint64_t> basis = canonical_basis(all);
    if (basis.size() > 22) return {};
    std::vector<uint64_t> elems = span_elements(basis);
    std::sort(elems.begin(), elems.end(), lighter);
    Echelon e;
    for (uint64_t f : fixed) e.add(f);
    const size_t target = basis.size();
    std::vector<uint64_t> out;
    for (uint64_t v : elems) {
        if (e.dim == target) break;
        if (v && e.add(v)) out.push_back(v);
    }
    return out;
}

// ======================================================================= constraint solving

namespace {

/**
 * Enrichment test of candidate v against the already accepted vectors A.
 * If v were not a mask, v = a + w for some a in span(A) and some non-mask w, and conflicts
 * would violate w as often as unlabelled pairs do. The hardest such w is the element of the
 * coset v + span(A) that unlabelled pairs violate least (e.g. a vector over a rarely varying
 * bit), so the test is made on that element. Coset statistics are computed from syndrome
 * histograms: O(N * |A|) to build, O(4^|A|) to scan.
 */
bool coset_test(uint64_t v, const std::vector<uint64_t>& A, const std::vector<uint64_t>& constraints,
                const std::vector<uint64_t>& reference, const SolveParams& params, MaskStat& st) {
    const size_t j = std::min<size_t>(A.size(), 12);  // beyond 12, test against a subset
    const size_t S = size_t(1) << (j + 1);
    std::vector<size_t> hc(S, 0), hr(S, 0);
    auto syndrome = [&](uint64_t d) {
        size_t s = (size_t)parity(d & v);
        for (size_t i = 0; i < j; ++i) s |= (size_t)parity(d & A[i]) << (i + 1);
        return s;
    };
    for (uint64_t d : constraints) hc[syndrome(d)]++;
    for (uint64_t d : reference) hr[syndrome(d)]++;
    double best_q = 2.0;
    size_t best_viol = 0;
    uint64_t best_u = v;
    for (size_t c = 0; c < (size_t(1) << j); ++c) {
        size_t viol = 0, rv = 0;
        for (size_t s = 0; s < S; ++s) {
            const int bit = (int)(s & 1) ^ parity((uint64_t)(c & (s >> 1)));
            if (bit) { viol += hc[s]; rv += hr[s]; }
        }
        const double q = (double)rv / reference.size();
        if (q < best_q) {
            best_q = q;
            best_viol = viol;
            best_u = v;
            for (size_t i = 0; i < j; ++i) if ((c >> i) & 1) best_u ^= A[i];
        }
    }
    (void)best_u;
    st.mask = v;
    st.violations = best_viol;
    st.expected = best_q * constraints.size();
    st.ratio = st.expected > 0 ? best_viol / st.expected : 1.0;
    if (st.expected <= 0) return false;
    const double z = (st.expected - best_viol) / std::sqrt(st.expected);
    return st.ratio <= params.max_ratio && z >= params.min_z;
}

/** One pass: column selection, subsampled null spaces, vote with coset tests. */
SolveResult solve_pass(const std::vector<uint64_t>& constraints, const std::vector<uint64_t>& reference,
                       const SolveParams& params, std::mt19937_64& rng) {
    SolveResult res;
    res.constraints = constraints.size();
    // Columns: whether bit b belongs to a mask can only be decided if, were it not part of
    // any mask, enough constraint rows would be expected to differ in it. A bit that rarely
    // differs at all (top of the address range, small buffer) is a free column of almost every
    // subsample and would otherwise turn into a spurious mask. A bit that differs often among
    // reference pairs but never among constraints is, on the contrary, strong evidence of a
    // single-bit mask, and stays resolvable.
    size_t ref_support[64] = {0};
    for (uint64_t d : reference) {
        for (uint64_t x = d; x; x &= x - 1) ref_support[__builtin_ctzll(x)]++;
    }
    uint64_t varying = 0;
    for (uint64_t d : reference) varying |= d;
    for (uint64_t d : constraints) varying |= d;
    for (int b = 0; b < 64; ++b) {
        if (!((varying >> b) & 1)) continue;
        const double expected = (double)ref_support[b] / reference.size() * constraints.size();
        if (expected >= params.min_bit_support) res.columns |= 1ULL << b;
        else res.unresolved_bits |= 1ULL << b;
    }
    const size_t K = weight(res.columns);
    if (K == 0) {
        res.reason = "no address bit varies often enough among constraint pairs";
        return res;
    }
    if (constraints.size() < K) {
        res.reason = "fewer constraint pairs than informative columns";
        return res;
    }
    res.subsample = std::min(params.subsample ? params.subsample : K + 10, constraints.size());
    res.rounds = params.rounds;

    // Candidates: canonical null-space basis vectors of each subsample, with frequencies
    std::unordered_map<uint64_t, size_t> freq;
    std::vector<size_t> idx(constraints.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::vector<uint64_t> sub(res.subsample);
    for (size_t r = 0; r < res.rounds; ++r) {
        for (size_t i = 0; i < res.subsample; ++i) {  // partial Fisher-Yates
            std::uniform_int_distribution<size_t> pick(i, idx.size() - 1);
            std::swap(idx[i], idx[pick(rng)]);
            sub[i] = constraints[idx[i]];
        }
        const std::vector<uint64_t> ns = canonical_basis(nullspace(sub, res.columns));
        if (ns.empty()) res.full_rank_rounds++;
        for (uint64_t v : ns) freq[v]++;
    }
    res.candidates = freq.size();
    std::vector<std::pair<uint64_t, size_t>> cands(freq.begin(), freq.end());
    std::sort(cands.begin(), cands.end(), [](const std::pair<uint64_t, size_t>& x,
                                             const std::pair<uint64_t, size_t>& y) {
        if (x.second != y.second) return x.second > y.second;
        return lighter(x.first, y.first);
    });

    // Vote: most frequent first; vectors already in the accepted span need no test
    Echelon acc;
    std::vector<uint64_t> accepted;
    for (const auto& c : cands) {
        if (acc.reduce(c.first) == 0) continue;
        MaskStat st;
        if (coset_test(c.first, accepted, constraints, reference, params, st)) {
            acc.add(c.first);
            accepted.push_back(c.first);
        } else {
            res.rejected++;
        }
    }
    res.basis = accepted;
    if (accepted.empty()) {
        res.reason = res.full_rank_rounds == res.rounds
            ? "every subsample had full rank (constraints too contaminated or no structure)"
            : "no candidate passed the enrichment test";
    }
    res.ok = !accepted.empty();
    return res;
}

std::vector<uint64_t> capped(const std::vector<uint64_t>& v, size_t cap, std::mt19937_64& rng) {
    if (v.size() <= cap) return v;
    std::vector<uint64_t> out(v);
    std::shuffle(out.begin(), out.end(), rng);
    out.resize(cap);
    return out;
}

} // namespace

SolveResult solve_constraints(const std::vector<uint64_t>& constraints_in,
                              const std::vector<uint64_t>& reference_in,
                              const SolveParams& params) {
    SolveResult res;
    std::vector<uint64_t> constraints, reference_all;
    for (uint64_t d : constraints_in) if (d) constraints.push_back(d);
    for (uint64_t d : reference_in) if (d) reference_all.push_back(d);
    res.constraints = constraints.size();
    if (constraints.empty()) {
        res.reason = "no constraint pairs";
        return res;
    }
    if (reference_all.size() < 100) {
        res.reason = "fewer than 100 reference pairs; cannot test candidates";
        return res;
    }
    std::mt19937_64 rng(params.seed);
    const std::vector<uint64_t> reference = capped(reference_all, params.max_reference, rng);

    SolveResult first = solve_pass(constraints, reference, params, rng);
    if (!first.ok) return first;
    std::vector<uint64_t> found = first.basis;

    // Refinement: a row that violates an accepted mask is a mislabelled pair. Dropping those
    // rows (and conditioning the reference the same way) removes most of the contamination,
    // so directions lost to heavy noise in the first pass become recoverable.
    for (int it = 0; it < 6; ++it) {
        std::vector<uint64_t> cf, rf;
        for (uint64_t d : constraints) if (same_class(d, found)) cf.push_back(d);
        for (uint64_t d : reference_all) if (same_class(d, found)) rf.push_back(d);
        if (rf.size() < 100 || cf.size() < 16) break;
        rf = capped(rf, params.max_reference, rng);
        SolveResult more = solve_pass(cf, rf, params, rng);
        if (!more.ok) break;
        std::vector<uint64_t> next = found;
        for (uint64_t v : more.basis) next.push_back(v);
        if (rank(next) == rank(found)) break;
        found = canonical_basis(next);
    }

    res = first;
    res.constraints = constraints.size();
    res.basis = min_weight_basis(found);
    if (res.basis.empty()) {
        res.ok = false;
        res.reason = "recovered space has dimension > 22";
        return res;
    }
    // Rarely varying bits were left out of the solve. They can still be assigned mask by mask:
    // for a mask m, m and m ^ e_b differ only on the constraint rows where bit b differs, and
    // on each of those rows exactly one of them is violated. The right variant is violated
    // only by mislabelled rows, so a clear majority decides; otherwise the bit stays unresolved.
    // (Whether e_b alone is a mask cannot be decided this way and is not attempted.)
    for (int b = 0; b < 64; ++b) {
        if (!((res.unresolved_bits >> b) & 1)) continue;
        std::vector<uint64_t> rows;
        for (uint64_t d : constraints) if ((d >> b) & 1) rows.push_back(d);
        if (rows.size() < 5) continue;
        std::vector<uint64_t> decided = found;
        bool clear = true;
        for (uint64_t& m : decided) {
            size_t odd = 0;
            for (uint64_t d : rows) odd += parity(d & m);
            const size_t even = rows.size() - odd;
            const double margin = std::fabs((double)odd - (double)even);
            if (margin < 2.0 * std::sqrt((double)rows.size())) { clear = false; break; }
            if (odd > even) m ^= 1ULL << b;   // m is violated by most rows: the bit belongs in it
        }
        if (!clear) continue;
        found = canonical_basis(decided);
        res.unresolved_bits &= ~(1ULL << b);
        res.columns |= 1ULL << b;
    }
    found = canonical_basis(found);
    res.basis = min_weight_basis(found);
    // Re-test each vector on the pairs satisfying all the others: address bits coupled by the
    // populated physical range would otherwise pass the test above as masks
    for (size_t i = 0; i < res.basis.size() && res.basis.size() > 1;) {
        std::vector<uint64_t> others(res.basis), cf, rf;
        others.erase(others.begin() + i);
        for (uint64_t d : constraints) if (same_class(d, others)) cf.push_back(d);
        for (uint64_t d : reference_all) if (same_class(d, others)) rf.push_back(d);
        MaskStat st;
        if (rf.size() >= 200 && cf.size() >= 30 && !coset_test(res.basis[i], {}, cf, rf, params, st)) {
            res.basis = min_weight_basis(canonical_basis(others));
            i = 0;
        } else {
            ++i;
        }
    }

    // Final statistics on the original data, each vector against the others
    std::vector<std::string> weak;
    for (size_t i = 0; i < res.basis.size(); ++i) {
        std::vector<uint64_t> others;
        for (size_t k = 0; k < res.basis.size(); ++k) if (k != i) others.push_back(res.basis[k]);
        MaskStat st;
        if (!coset_test(res.basis[i], others, constraints, reference, params, st)) {
            weak.push_back(bits_to_string(res.basis[i]));
        }
        res.stats.push_back(st);
    }
    size_t viol = 0;
    for (uint64_t d : constraints) viol += !same_class(d, res.basis);
    const double k = (double)res.basis.size();
    res.contamination = std::min(1.0, (double)viol / constraints.size() / (1.0 - std::pow(2.0, -k)));
    res.ok = true;
    res.reason.clear();
    if (!weak.empty()) {
        res.reason = "masks supported only after refinement:";
        for (const auto& w : weak) res.reason += " " + w;
    }
    if (res.unresolved_bits) {
        if (!res.reason.empty()) res.reason += "; ";
        res.reason += "unresolved bits " + bits_to_string(res.unresolved_bits);
    }
    return res;
}

// ================================================================================ validation

Validation validate(const std::vector<Pair>& pairs, uint64_t threshold,
                    const std::vector<uint64_t>& masks) {
    Validation v;
    v.single_mask_pairs.assign(masks.size(), 0);
    v.single_mask_conflicts.assign(masks.size(), 0);
    for (const Pair& p : pairs) {
        const uint64_t d = p.a ^ p.b;
        if (!d) continue;
        v.pairs++;
        const bool conflict = p.latency > threshold;
        size_t odd = 0, which = 0;
        for (size_t i = 0; i < masks.size(); ++i) {
            if (parity(d & masks[i])) { ++odd; which = i; }
        }
        if (odd == 0) {
            v.predicted_same++;
            v.predicted_same_conflicts += conflict;
        } else {
            v.predicted_other++;
            v.predicted_other_conflicts += conflict;
            if (odd == 1) {
                v.single_mask_pairs[which]++;
                v.single_mask_conflicts[which] += conflict;
            }
        }
    }
    v.tpr = v.predicted_same ? (double)v.predicted_same_conflicts / v.predicted_same : 0.0;
    v.fpr = v.predicted_other ? (double)v.predicted_other_conflicts / v.predicted_other : 0.0;
    v.j = v.tpr - v.fpr;
    return v;
}

// ===================================================================== threshold selection

BankAnalysis analyze_banks(const std::vector<Pair>& pairs_in, const SweepParams& params) {
    BankAnalysis out;
    // Repeated measurements of the same pair (--timing files) become one pair with the median
    // latency; otherwise copies of a pair would land in both the training and held-out sets.
    std::vector<Pair> sorted;
    for (const Pair& p : pairs_in) {
        if (p.a == p.b) continue;
        sorted.push_back({std::min(p.a, p.b), std::max(p.a, p.b), p.latency});
    }
    std::sort(sorted.begin(), sorted.end(), [](const Pair& x, const Pair& y) {
        return x.a != y.a ? x.a < y.a : x.b != y.b ? x.b < y.b : x.latency < y.latency;
    });
    std::vector<Pair> pairs;
    for (size_t i = 0; i < sorted.size();) {
        size_t j = i;
        while (j < sorted.size() && sorted[j].a == sorted[i].a && sorted[j].b == sorted[i].b) ++j;
        pairs.push_back(sorted[i + (j - i) / 2]);
        i = j;
    }
    if (pairs.size() < 1000) {
        out.reason = "fewer than 1000 pairs";
        return out;
    }

    // Train / held-out split
    std::mt19937_64 rng(params.solve.seed ^ 0x9E3779B97F4A7C15ULL);
    std::shuffle(pairs.begin(), pairs.end(), rng);
    const size_t n_test = (size_t)(pairs.size() * params.holdout);
    const std::vector<Pair> test(pairs.begin(), pairs.begin() + n_test);
    const std::vector<Pair> train(pairs.begin() + n_test, pairs.end());

    std::vector<uint64_t> reference;
    reference.reserve(train.size());
    for (const Pair& p : train) reference.push_back(p.a ^ p.b);

    // Candidate thresholds
    std::vector<uint64_t> lat;
    lat.reserve(train.size());
    for (const Pair& p : train) lat.push_back(p.latency);
    std::sort(lat.begin(), lat.end());
    std::vector<uint64_t> thresholds;
    if (params.fixed_threshold) {
        thresholds.push_back(params.fixed_threshold);
    } else {
        // Quantiles spaced evenly in log(1 - q): dense in the upper tail where conflicts live
        const double lo = std::log(1.0 - params.min_quantile);
        const double hi = std::log(1.0 - params.max_quantile);
        for (size_t i = 0; i < params.points; ++i) {
            const double q = 1.0 - std::exp(lo + (hi - lo) * i / std::max<size_t>(1, params.points - 1));
            const size_t k = std::min(lat.size() - 1, (size_t)(q * lat.size()));
            if (thresholds.empty() || lat[k] != thresholds.back()) thresholds.push_back(lat[k]);
        }
    }

    size_t K = 0;
    {
        uint64_t cols = 0;
        for (uint64_t d : reference) cols |= d;
        K = weight(cols);
    }
    const size_t min_conflicts = params.min_conflicts ? params.min_conflicts : 2 * (K + 10);

    int best = -1;
    for (uint64_t t : thresholds) {
        SweepPoint pt;
        pt.threshold = t;
        std::vector<uint64_t> constraints;
        for (const Pair& p : train) if (p.latency > t) constraints.push_back(p.a ^ p.b);
        pt.conflicts = constraints.size();
        if (constraints.size() >= min_conflicts) {
            pt.solve = solve_constraints(constraints, reference, params.solve);
            if (pt.solve.ok) pt.held_out = validate(test, t, pt.solve.basis);
        } else {
            pt.solve.reason = "too few conflicts";
        }
        out.sweep.push_back(pt);
        if (!pt.solve.ok) continue;
        if (best < 0 || pt.held_out.j >= out.sweep[best].held_out.j - 1e-12) {
            if (best < 0 || pt.held_out.j > out.sweep[best].held_out.j + 1e-12 ||
                pt.threshold > out.sweep[best].threshold) {
                best = (int)out.sweep.size() - 1;
            }
        }
    }
    if (best < 0) {
        out.reason = "no threshold produced a solvable conflict set";
        return out;
    }
    const SweepPoint& b = out.sweep[best];
    out.threshold = b.threshold;
    out.solve = b.solve;
    out.held_out = b.held_out;

    // Latency levels: if pairs differing only in some bank function show an intermediate
    // latency (bank group, sub-channel, multi-chip parts), the chosen threshold counts them as
    // conflicts and that function is missed. Within the pairs predicted same-bank, look for a
    // higher threshold whose conflicts are explained by further masks, validated on held-out
    // pairs of the same class. On single-level data no candidate passes the enrichment test.
    for (int level = 0; level < 3; ++level) {
        std::vector<Pair> tr, te;
        for (const Pair& p : train) if (same_class(p.a ^ p.b, out.solve.basis)) tr.push_back(p);
        for (const Pair& p : test) if (same_class(p.a ^ p.b, out.solve.basis)) te.push_back(p);
        if (tr.size() < 500 || te.size() < 100) break;
        std::vector<uint64_t> l;
        for (const Pair& p : tr) l.push_back(p.latency);
        std::sort(l.begin(), l.end());
        std::vector<uint64_t> ref;
        for (const Pair& p : tr) ref.push_back(p.a ^ p.b);
        double best_j = 0;
        uint64_t best_t = 0;
        std::vector<uint64_t> best_new;
        for (int i = 1; i < 20; ++i) {
            const uint64_t t2 = l[l.size() * i / 20];
            if (t2 <= out.threshold) continue;
            std::vector<uint64_t> cons;
            for (const Pair& p : tr) if (p.latency > t2) cons.push_back(p.a ^ p.b);
            if (cons.size() < 50) continue;
            const SolveResult r = solve_constraints(cons, ref, params.solve);
            if (!r.ok) continue;
            const Validation v = validate(te, t2, r.basis);
            if (v.predicted_same >= 20 && v.j > best_j) {
                best_j = v.j;
                best_t = t2;
                best_new = r.basis;
            }
        }
        if (best_j < params.min_j) break;
        std::vector<uint64_t> merged = out.solve.basis;
        merged.insert(merged.end(), best_new.begin(), best_new.end());
        if (rank(merged) == out.solve.basis.size()) break;
        out.solve.basis = min_weight_basis(merged);
        out.solve.stats.clear();   // computed for the previous basis
        out.level_thresholds.push_back(best_t);
        out.held_out = validate(test, out.threshold, out.solve.basis);
    }
    if (out.held_out.predicted_same < 20) {
        out.reason = "too few held-out pairs predicted same-bank to validate";
        return out;
    }
    if (out.held_out.j < params.min_j) {
        char buf[160];
        snprintf(buf, sizeof(buf), "held-out separation J=%.2f below %.2f", out.held_out.j, params.min_j);
        out.reason = buf;
        return out;
    }
    out.ok = true;
    return out;
}

// ================================================================================== rows

RowAnalysis analyze_rows(const std::vector<Pair>& pairs, uint64_t threshold,
                         const std::vector<uint64_t>& bank_masks, const SolveParams& params) {
    RowAnalysis out;
    std::vector<uint64_t> hits, all;
    for (const Pair& p : pairs) {
        const uint64_t d = p.a ^ p.b;
        if (!d || !same_class(d, bank_masks)) continue;
        all.push_back(d);
        out.observed_bits |= d;
        if (p.latency > threshold) out.conflicts++;
        else { out.hits++; hits.push_back(d); }
    }
    if (out.hits < 10 || out.conflicts < 10) {
        out.reason = "need both same-row hits and conflicts among constructed same-bank pairs";
        return out;
    }
    // Hits are the constraints; the reference is all same-bank pairs, so the enrichment test
    // asks whether a vector separates hits from conflicts. Bank masks are even on every
    // same-bank pair, hence carry no information here and are added back afterwards.
    out.solve = solve_constraints(hits, all, params);
    if (!out.solve.ok) {
        out.reason = "row solve failed: " + out.solve.reason;
        return out;
    }
    std::vector<uint64_t> fixed;
    for (uint64_t m : bank_masks) fixed.push_back(m & out.observed_bits);
    out.row_masks = min_weight_complement(fixed, out.solve.basis);
    // Hypothesis C.1: row j contains bit j for distinct pivots; check it exists
    {
        std::vector<uint64_t> rows = out.row_masks;
        std::sort(rows.begin(), rows.end(), lighter);
        uint64_t used = 0;
        bool holds = true;
        for (uint64_t r : rows) {
            const uint64_t free_bits = r & ~used;
            if (!free_bits) { holds = false; break; }
            used |= free_bits & -free_bits;
        }
        out.pivot_hypothesis_holds = holds;
    }
    out.ok = !out.row_masks.empty();
    if (!out.ok) out.reason = "no row direction beyond the bank masks among observed bits";
    return out;
}

// ============================================================================== datasets

bool write_dataset(const std::string& path, const std::vector<Pair>& pairs) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) return false;
    fprintf(f, "a1,a2,latency\n");
    for (const Pair& p : pairs) {
        fprintf(f, "%llx,%llx,%llu\n", (unsigned long long)p.a, (unsigned long long)p.b,
                (unsigned long long)p.latency);
    }
    return fclose(f) == 0;
}

bool read_dataset(const std::string& path, std::vector<Pair>& pairs, std::string* error) {
    std::ifstream in(path);
    if (!in) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    std::string line;
    if (!std::getline(in, line)) {
        if (error) *error = "empty file";
        return false;
    }
    // Locate columns: a1, a2 and latency (or elapsed_cycles from --timing files)
    std::vector<std::string> head;
    {
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) {
            c.erase(std::remove_if(c.begin(), c.end(), ::isspace), c.end());
            head.push_back(c);
        }
    }
    int ia = -1, ib = -1, il = -1;
    for (size_t i = 0; i < head.size(); ++i) {
        if (head[i] == "a1") ia = (int)i;
        else if (head[i] == "a2") ib = (int)i;
        else if (head[i] == "latency" || head[i] == "elapsed_cycles") il = (int)i;
    }
    if (ia < 0 || ib < 0 || il < 0) {
        if (error) *error = "header must contain a1, a2 and latency (or elapsed_cycles)";
        return false;
    }
    size_t lineno = 1;
    while (std::getline(in, line)) {
        ++lineno;
        if (line.empty()) continue;
        std::vector<std::string> f;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, ',')) f.push_back(c);
        if ((int)f.size() <= std::max(ia, std::max(ib, il))) {
            if (error) *error = "short line " + std::to_string(lineno);
            return false;
        }
        Pair p;
        char* end = nullptr;
        p.a = strtoull(f[ia].c_str(), &end, 16);
        p.b = strtoull(f[ib].c_str(), &end, 16);
        p.latency = strtoull(f[il].c_str(), &end, 10);
        pairs.push_back(p);
    }
    return true;
}

std::string bits_to_string(uint64_t mask) {
    std::string s = "{";
    bool first = true;
    for (int b = 0; b < 64; ++b) {
        if (!((mask >> b) & 1)) continue;
        if (!first) s += ",";
        s += std::to_string(b);
        first = false;
    }
    return s + "}";
}

} // namespace kk
