// Unit and property tests for the hardware-independent solver (src/solver.cpp).
#include "solver.h"
#include "../synth.h"

#include <cstdio>
#include <functional>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            ++failures;                                                    \
            printf("  FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);     \
            printf(__VA_ARGS__);                                           \
            printf("\n");                                                  \
        }                                                                  \
    } while (0)

// Exhaustive null space on <= 10 columns
static void test_nullspace_exhaustive() {
    std::mt19937_64 rng(1);
    for (int trial = 0; trial < 3000; ++trial) {
        const int n = 1 + trial % 10;
        const uint64_t cols = (1ULL << n) - 1;
        std::vector<uint64_t> rows(rng() % 14);
        for (auto& r : rows) r = rng() & cols;
        if (trial % 7 == 0 && !rows.empty()) rows.push_back(rows[0]);  // duplicates
        std::vector<uint64_t> brute;
        for (uint64_t x = 1; x <= cols; ++x) {
            bool ok = true;
            for (uint64_t r : rows) ok = ok && !kk::parity(r & x);
            if (ok) brute.push_back(x);
        }
        const std::vector<uint64_t> ns = kk::nullspace(rows, cols);
        CHECK(kk::rank(ns) == ns.size(), "basis not independent");
        CHECK(ns.size() == (size_t)n - kk::rank(rows), "rank-nullity");
        CHECK(kk::same_span(ns, brute), "span differs from brute force (trial %d)", trial);
        for (uint64_t v : ns) CHECK((v & ~cols) == 0, "vector outside columns");
    }
    // Sparse column sets
    const uint64_t cols = (1ULL << 3) | (1ULL << 17) | (1ULL << 40) | (1ULL << 63);
    std::vector<uint64_t> rows = {(1ULL << 3) | (1ULL << 63), (1ULL << 17) | 1ULL};
    const auto ns = kk::nullspace(rows, cols);
    CHECK(ns.size() == 2, "sparse columns: dim %zu", ns.size());
    for (uint64_t v : ns) for (uint64_t r : rows) CHECK(!kk::parity(v & r), "not orthogonal");
}

// Minimum-weight basis against exhaustive search
static void test_min_weight_exhaustive() {
    std::mt19937_64 rng(2);
    for (int trial = 0; trial < 300; ++trial) {
        const int n = 6 + trial % 6;
        const int k = 1 + trial % 4;
        std::vector<uint64_t> gens(k);
        for (auto& g : gens) g = (rng() & ((1ULL << n) - 1)) | 1ULL << (rng() % n);
        const auto b = kk::min_weight_basis(gens);
        CHECK(kk::same_span(b, gens), "span changed");
        size_t w = 0;
        for (uint64_t v : b) w += kk::weight(v);
        // brute force: all subsets of span elements of size dim
        std::vector<uint64_t> elems;
        const auto cb = kk::canonical_basis(gens);
        for (uint64_t s = 1; s < (1ULL << cb.size()); ++s) {
            uint64_t v = 0;
            for (size_t i = 0; i < cb.size(); ++i) if ((s >> i) & 1) v ^= cb[i];
            elems.push_back(v);
        }
        size_t best = ~(size_t)0;
        const size_t d = cb.size();
        std::vector<size_t> idx(d);
        std::function<void(size_t, size_t)> rec = [&](size_t start, size_t depth) {
            if (depth == d) {
                std::vector<uint64_t> sel;
                size_t ww = 0;
                for (size_t i : idx) { sel.push_back(elems[i]); ww += kk::weight(elems[i]); }
                if (kk::rank(sel) == d && ww < best) best = ww;
                return;
            }
            for (size_t i = start; i < elems.size(); ++i) { idx[depth] = i; rec(i + 1, depth + 1); }
        };
        if (elems.size() <= 15) {
            rec(0, 0);
            CHECK(w == best, "weight %zu vs optimum %zu", w, best);
        }
    }
    // Complement keeps fixed vectors out and reaches the full rank
    std::vector<uint64_t> fixed = {0x3, 0xC};
    std::vector<uint64_t> space = {0x3, 0x10 | 0x1, 0x20 | 0x2};
    const auto c = kk::min_weight_complement(fixed, space);
    std::vector<uint64_t> all = fixed;
    all.insert(all.end(), c.begin(), c.end());
    CHECK(c.size() == 2 && kk::rank(all) == 4, "complement size %zu", c.size());
    for (uint64_t v : c) CHECK(kk::weight(v) == 2, "complement not lightest: %llx", (unsigned long long)v);
}

// Constraint solve on synthetic mappings with injected label noise
static std::vector<uint64_t> labelled(synth::Generator& g, size_t n_conf, double fp,
                                      std::vector<uint64_t>& reference) {
    std::uniform_real_distribution<> u(0, 1);
    std::vector<uint64_t> conf;
    while (conf.size() < n_conf) {
        const uint64_t d = synth::address(g.rng, g.am) ^ synth::address(g.rng, g.am);
        if (!d) continue;
        reference.push_back(d);
        if (g.same_bank(d) || u(g.rng) < fp) conf.push_back(d);
    }
    return conf;
}

static void test_solve_contamination() {
    // Contamination as a fraction of conflict rows: fp per different-bank pair * 127 / ...
    const double fps[] = {0, 0.0005, 0.001, 0.005};
    for (double fp : fps) {
        for (uint64_t seed = 1; seed <= 3; ++seed) {
            synth::Generator g(seed);
            g.map = synth::intel_like();
            std::vector<uint64_t> ref;
            const auto conf = labelled(g, 5000, fp, ref);
            kk::SolveParams p;
            p.seed = seed;
            const auto r = kk::solve_constraints(conf, ref, p);
            CHECK(r.ok, "fp=%g seed=%llu: %s", fp, (unsigned long long)seed, r.reason.c_str());
            CHECK(kk::same_span(r.basis, synth::restrict(g.map.bank, r.columns)),
                  "fp=%g seed=%llu: dim %zu, overlap %zu", fp, (unsigned long long)seed,
                  r.basis.size(), kk::intersection_dim(r.basis, g.map.bank));
        }
    }
}

static void test_rare_bit_reported_not_spurious() {
    for (double rare : {0.01, 0.002, 0.0005}) {
        synth::Generator g(11);
        g.map = synth::intel_like();
        g.am.rare_top = rare;
        std::vector<uint64_t> ref;
        const auto conf = labelled(g, 5000, 0, ref);
        kk::SolveParams p;
        const auto r = kk::solve_constraints(conf, ref, p);
        CHECK(r.ok, "rare=%g: %s", rare, r.reason.c_str());
        CHECK(r.basis.size() == 7, "rare=%g: dim %zu (spurious mask?)", rare, r.basis.size());
        CHECK(kk::same_span(r.basis, synth::restrict(g.map.bank, r.columns)), "rare=%g: span", rare);
        if (rare < 0.002) CHECK((r.unresolved_bits >> 33) & 1, "rare=%g: bit 33 not reported", rare);
    }
}

static void test_single_bit_mask() {
    synth::Generator g(5);
    g.map.bank = {1ULL << 31, (1ULL << 13) | (1ULL << 20), 1ULL << 14};
    std::vector<uint64_t> ref;
    const auto conf = labelled(g, 3000, 0.002, ref);
    const auto r = kk::solve_constraints(conf, ref, kk::SolveParams());
    CHECK(r.ok && kk::same_span(r.basis, g.map.bank), "single-bit masks: %s dim %zu",
          r.reason.c_str(), r.basis.size());
}

static void test_failure_is_explicit() {
    // Pure noise: labels independent of addresses -> must not claim a mapping
    std::mt19937_64 rng(3);
    std::vector<uint64_t> conf, ref;
    for (int i = 0; i < 20000; ++i) {
        const uint64_t d = (rng() ^ rng()) & 0x3FFFFFFC0ULL;
        ref.push_back(d);
        if (i % 50 == 0) conf.push_back(d);
    }
    const auto r = kk::solve_constraints(conf, ref, kk::SolveParams());
    CHECK(!r.ok, "noise accepted as %zu masks", r.basis.size());
}

static void test_random_mappings() {
    std::mt19937_64 rng(7);
    int exact = 0, wrong_ok = 0, total = 0;
    for (int t = 0; t < 40; ++t) {
        synth::Generator g(100 + t);
        const int k = 2 + t % 9;
        g.map = synth::random_mapping(rng, k, 6, 34, 1 + t % 6);
        std::vector<uint64_t> ref;
        const auto conf = labelled(g, 40 * (1 << std::min(k, 7)), 0.3 / (1 << k), ref);
        kk::SolveParams p;
        p.seed = t;
        const auto r = kk::solve_constraints(conf, ref, p);
        ++total;
        const bool right = r.ok && kk::same_span(r.basis, synth::restrict(g.map.bank, r.columns));
        exact += right;
        if (r.ok && !right) ++wrong_ok;
    }
    printf("  random mappings: %d/%d exact, %d wrong-but-ok\n", exact, total, wrong_ok);
    CHECK(wrong_ok == 0, "silent wrong results");
    CHECK(exact >= total - 2, "too many explicit failures");
}

static void test_threshold_sweep() {
    struct Case { const char* name; synth::LatencyModel lm; };
    std::vector<Case> cases;
    synth::LatencyModel base;
    cases.push_back({"clean", base});
    synth::LatencyModel o = base; o.outliers = 0.001; cases.push_back({"outliers", o});
    synth::LatencyModel q = base; q.timer_step = 8; cases.push_back({"step8", q});
    synth::LatencyModel c = base; c.conflict = 335; cases.push_back({"close modes", c});
    for (const Case& cs : cases) {
        synth::Generator g(21);
        g.map = synth::intel_like();
        g.lm = cs.lm;
        const auto pairs = g.pairs(400000);
        kk::SweepParams sp;
        const auto r = kk::analyze_banks(pairs, sp);
        CHECK(r.ok, "%s: %s", cs.name, r.reason.c_str());
        CHECK(kk::same_span(r.solve.basis, synth::restrict(g.map.bank, r.solve.columns)),
              "%s: wrong span (dim %zu)", cs.name, r.solve.basis.size());
        printf("  sweep %-12s T=%llu J=%.3f contamination=%.3f\n", cs.name,
               (unsigned long long)r.threshold, r.held_out.j, r.solve.contamination);
    }
}

static void test_rows() {
    synth::Generator g(31);
    g.map = synth::intel_like();
    const auto pairs = g.same_bank_pairs_in_runs(20000, 21);  // 2 MiB runs
    const auto r = kk::analyze_rows(pairs, 330, g.map.bank, kk::SolveParams());
    CHECK(r.ok, "rows: %s", r.reason.c_str());
    // Truth on observed bits: row bits 18..20 (+ bank span); compare full spans
    std::vector<uint64_t> truth_rows;
    for (int b = 18; b < 21; ++b) truth_rows.push_back(1ULL << b);
    std::vector<uint64_t> got = r.row_masks, want = truth_rows;
    for (uint64_t m : g.map.bank) { got.push_back(m & r.observed_bits); want.push_back(m & r.observed_bits); }
    CHECK(kk::same_span(got, want), "rows: span mismatch (%zu row masks)", r.row_masks.size());
}

static void test_dataset_roundtrip() {
    std::vector<kk::Pair> p = {{0x1234, 0xabcdef00, 300}, {0xffffffffffULL, 0x40, 17}};
    const char* path = "tests/bin/roundtrip.csv";
    CHECK(kk::write_dataset(path, p), "write");
    std::vector<kk::Pair> q;
    std::string err;
    CHECK(kk::read_dataset(path, q, &err), "read: %s", err.c_str());
    CHECK(q.size() == 2 && q[1].a == p[1].a && q[0].b == p[0].b && q[1].latency == 17, "content");
}

int main() {
    test_nullspace_exhaustive();
    test_min_weight_exhaustive();
    test_solve_contamination();
    test_rare_bit_reported_not_spurious();
    test_single_bit_mask();
    test_failure_is_explicit();
    test_random_mappings();
    test_threshold_sweep();
    test_rows();
    test_dataset_roundtrip();
    printf("solver tests: %s (%d failures)\n", failures ? "FAILED" : "passed", failures);
    return failures ? 1 : 0;
}
