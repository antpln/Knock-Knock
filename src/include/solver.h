/**
 * @file solver.h
 * @brief Hardware-independent reference solver for Knock-Knock.
 *
 * Everything in this header works on physical-address pairs and latencies only, so it can be
 * tested on synthetic data and replayed on recorded datasets without access to DRAM timing.
 *
 * Method (paper Sec. 5 and 7.3): every pair labelled as a row-buffer conflict gives one
 * homogeneous constraint D_i . M^T = 0 on the bank masks, so the masks span nullspace(D).
 * Mislabelled pairs are handled by solving many small subsamples and keeping the vectors that
 * the full data supports ("vote"):
 *  - subsamples are only slightly larger than the number of informative columns, so that many
 *    of them contain no mislabelled row (one wrong row halves the null space of its subsample);
 *  - a candidate vector v is kept if conflicts violate its parity much less often than
 *    unlabelled pairs do (enrichment test). For a true mask, only mislabelled pairs violate it,
 *    so the ratio estimates the contamination of the conflict set; for any other vector,
 *    conflicts and random pairs violate it at the same rate;
 *  - address bits that differ in too few conflict pairs cannot be resolved by any amount of
 *    algebra and are reported instead of being silently turned into masks.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kk {

/** One measured pair: physical addresses and the measured latency (cycles or timer ticks). */
struct Pair {
    uint64_t a;
    uint64_t b;
    uint64_t latency;
};

// ---------------------------------------------------------------- GF(2) helpers on 64-bit rows
inline int parity(uint64_t x) { return __builtin_parityll(x); }
inline size_t weight(uint64_t x) { return (size_t)__builtin_popcountll(x); }

/** Rank of the span of the given vectors. */
size_t rank(const std::vector<uint64_t>& vectors);
/** Canonical (reduced row echelon) basis of the span; equal spans give equal output. */
std::vector<uint64_t> canonical_basis(const std::vector<uint64_t>& vectors);
/** True if both sets span the same subspace. */
bool same_span(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b);
/** Dimension of span(a) intersected with span(b). */
size_t intersection_dim(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b);
/** Null space {x supported on `columns` : r.x = 0 for every row r}, as an RREF-derived basis. */
std::vector<uint64_t> nullspace(const std::vector<uint64_t>& rows, uint64_t columns);
/**
 * Basis of span(vectors) of minimum total Hamming weight (ties: smaller value first).
 * Exact: the bases of a vector space form a matroid, so the greedy choice over all span
 * elements sorted by weight is optimal. Requires dim <= 22.
 */
std::vector<uint64_t> min_weight_basis(const std::vector<uint64_t>& vectors);
/**
 * Minimum-weight set B of vectors from span(space) such that [fixed; B] has rank
 * rank(fixed + space), i.e. a lightest complement of span(fixed) in span(fixed + space).
 * Also a matroid greedy, hence exact (paper Algorithm 1 without hypothesis C.1, which is
 * checked and reported instead of enforced). Requires dim(span(fixed + space)) <= 22.
 */
std::vector<uint64_t> min_weight_complement(const std::vector<uint64_t>& fixed,
                                            const std::vector<uint64_t>& space);

// ------------------------------------------------------------------------ constraint solving
struct SolveParams {
    size_t subsample = 0;          ///< rows per subsample; 0 = informative columns + 10
    size_t rounds = 400;           ///< number of subsamples
    double max_ratio = 0.5;        ///< max (conflict violation rate / reference violation rate)
    double min_z = 4.0;            ///< required binomial z-score of the enrichment
    size_t min_bit_support = 50;   ///< constraint rows expected to differ in a bit, were it in
                                   ///< no mask, for the bit to be resolvable
    size_t max_reference = 50000;  ///< reference pairs used to estimate violation rates
    uint64_t seed = 1;
};

struct MaskStat {
    uint64_t mask;
    size_t violations;     ///< constraint rows with odd parity
    double expected;       ///< violations expected if the vector were not a mask
    double ratio;          ///< violations / expected (estimates contamination for true masks)
};

struct SolveResult {
    bool ok = false;
    std::string reason;                 ///< why ok == false, or a warning
    std::vector<uint64_t> basis;        ///< minimum-weight basis of the recovered span
    std::vector<MaskStat> stats;        ///< one entry per basis vector
    uint64_t columns = 0;               ///< resolvable address bits used in the solve
    uint64_t unresolved_bits = 0;       ///< bits varying in the data but too rarely in constraints
    size_t constraints = 0;
    size_t subsample = 0;
    size_t rounds = 0;
    size_t full_rank_rounds = 0;        ///< subsamples whose null space was {0}
    size_t candidates = 0;              ///< distinct candidate vectors tested
    size_t rejected = 0;                ///< candidates outside the current span that failed
    double contamination = 0.0;         ///< median ratio over the basis (fraction of bad rows)
};

/**
 * Recover span{v : v.d = 0 for every correct constraint d}.
 * @param constraints XOR differences that should be orthogonal to every mask (noisy).
 * @param reference   XOR differences of unlabelled pairs (all measured pairs), used for the
 *                    enrichment test. Must be drawn from the same address distribution.
 */
SolveResult solve_constraints(const std::vector<uint64_t>& constraints,
                              const std::vector<uint64_t>& reference,
                              const SolveParams& params);

// -------------------------------------------------------------- prediction and validation
/** Bank index predicted for a difference: bit i = parity(diff & masks[i]); 0 = same bank. */
inline bool same_class(uint64_t diff, const std::vector<uint64_t>& masks) {
    for (uint64_t m : masks) if (parity(diff & m)) return false;
    return true;
}

struct Validation {
    size_t pairs = 0;
    size_t predicted_same = 0;
    size_t predicted_same_conflicts = 0;
    size_t predicted_other = 0;
    size_t predicted_other_conflicts = 0;
    double tpr = 0;   ///< P(conflict | predicted same bank)
    double fpr = 0;   ///< P(conflict | predicted other bank)
    double j = 0;     ///< tpr - fpr (Youden); 1 = perfect separation
    std::vector<size_t> single_mask_pairs;      ///< pairs differing in mask i only
    std::vector<size_t> single_mask_conflicts;
};

/** Held-out validation: conflict rates by predicted relation, overall and per mask. */
Validation validate(const std::vector<Pair>& pairs, uint64_t threshold,
                    const std::vector<uint64_t>& masks);

// --------------------------------------------------------------------- threshold selection
struct SweepPoint {
    uint64_t threshold;
    size_t conflicts;
    SolveResult solve;
    Validation held_out;
};

struct BankAnalysis {
    bool ok = false;
    std::string reason;
    uint64_t threshold = 0;
    SolveResult solve;
    Validation held_out;
    std::vector<SweepPoint> sweep;
    std::vector<uint64_t> level_thresholds;  ///< higher thresholds that revealed further masks
};

struct SweepParams {
    SolveParams solve;
    double holdout = 0.25;            ///< fraction of pairs kept for validation
    size_t points = 40;               ///< thresholds tried (latency quantiles)
    double min_quantile = 0.5;        ///< lowest quantile tried (at most half the pairs conflict)
    double max_quantile = 0.9995;     ///< highest quantile tried
    size_t min_conflicts = 0;         ///< 0 = 2 * (informative columns + 10)
    double min_j = 0.5;               ///< held-out separation required to report success
    uint64_t fixed_threshold = 0;     ///< non-zero: skip the sweep
};

/**
 * Bank-mask recovery from raw pairs. The threshold is chosen by what it is for: each
 * candidate threshold labels the training pairs, the masks are solved, and the threshold whose
 * masks best separate conflicts from non-conflicts on held-out pairs is kept (largest Youden J;
 * ties go to the higher threshold, which yields fewer false conflicts).
 */
BankAnalysis analyze_banks(const std::vector<Pair>& pairs, const SweepParams& params);

// ------------------------------------------------------------------------------ row masks
struct RowAnalysis {
    bool ok = false;
    std::string reason;
    SolveResult solve;                 ///< span of bank + row masks over observed bits
    std::vector<uint64_t> row_masks;   ///< lightest complement of the bank masks
    uint64_t observed_bits = 0;        ///< bits varied by the same-bank pairs used
    bool pivot_hypothesis_holds = false; ///< paper hypothesis C.1 on the result
    size_t hits = 0, conflicts = 0;
};

/**
 * Row masks (paper Sec. 6): same-bank pairs below the threshold are same-row hits; their
 * differences are orthogonal to every bank and row mask. Pairs must have been constructed to
 * be same-bank under `bank_masks` (e.g. inside physically contiguous memory), otherwise hits
 * are almost never observed.
 */
RowAnalysis analyze_rows(const std::vector<Pair>& same_bank_pairs, uint64_t threshold,
                         const std::vector<uint64_t>& bank_masks, const SolveParams& params);

// ------------------------------------------------------------------------------- datasets
/** CSV with header "a1,a2,latency" (hex addresses, decimal latency); extra columns ignored. */
bool write_dataset(const std::string& path, const std::vector<Pair>& pairs);
bool read_dataset(const std::string& path, std::vector<Pair>& pairs, std::string* error);

std::string bits_to_string(uint64_t mask);

} // namespace kk
