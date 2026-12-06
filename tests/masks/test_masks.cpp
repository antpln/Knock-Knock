// Synthetic-mapping tests for bank/row mask inference.
//
// full_analysis.cpp keeps the inference routines in an anonymous namespace, so the
// translation unit is included directly instead of exporting them.
#include "../../src/full_analysis.cpp"

#include <cstdio>
#include <random>
#include <set>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static bool parity(uint64_t v) { return __builtin_popcountll(v) & 1; }

static uint64_t bit(int a) { return 1ULL << a; }

// DRAMA-style bank function: 4 XOR pairs on disjoint bits.
static const std::vector<uint64_t> kBank = {bit(6) | bit(13), bit(14) | bit(17),
                                            bit(15) | bit(18), bit(16) | bit(19)};
static const int kAddrBits = 33;

// Random physical-address XOR difference landing in the same bank (all bank parities 0).
static uint64_t same_bank_diff(std::mt19937_64& rng, uint64_t forced_zero_bits) {
    for (;;) {
        uint64_t d = rng() & ((1ULL << kAddrBits) - 1) & ~forced_zero_bits;
        if (d == 0) continue;
        bool ok = true;
        for (uint64_t m : kBank) ok = ok && !parity(d & m);
        if (ok) return d;
    }
}

static std::vector<std::vector<bool>> as_rows(const std::vector<uint64_t>& masks) {
    std::vector<std::vector<bool>> rows;
    for (uint64_t m : masks) rows.push_back(mask_to_bool(m));
    return rows;
}

static void test_bank_masks_recovered() {
    std::mt19937_64 rng(1234);
    std::vector<uint64_t> conflicts;
    for (int i = 0; i < 3000; ++i) conflicts.push_back(same_bank_diff(rng, 0));

    AnalysisConfig cfg;
    cfg.bank_repeat_rounds = 10;
    BankMaskAnalysis a;
    CHECK(compute_bank_masks_from_conflicts(conflicts, cfg, a));

    // The four weight-2 masks are the unique minimal-weight basis of this space.
    std::set<uint64_t> got(a.final_masks.begin(), a.final_masks.end());
    std::set<uint64_t> want(kBank.begin(), kBank.end());
    CHECK(got == want);
}

// ~2% of the "conflict" rows are misclassified (random differences), as with a noisy timer.
// Exact solves over large subsamples fail; small subsamples plus validation against all rows
// must still recover the true masks, and a rarely-set high bit must not become a mask.
static void test_bank_masks_with_misclassified_rows() {
    std::mt19937_64 rng(555);
    std::vector<uint64_t> conflicts;
    for (int i = 0; i < 4000; ++i) {
        uint64_t d = same_bank_diff(rng, 0);
        if (rng() % 100 < 2) d = (rng() & ((1ULL << kAddrBits) - 1)) | 1;  // misclassified row
        if (rng() % 8 == 0) d |= bit(34);  // bit 34 only set above the PCI hole
        conflicts.push_back(d);
    }

    AnalysisConfig cfg;
    cfg.bank_subsample_size = 40;
    cfg.bank_repeat_rounds = 400;
    BankMaskAnalysis a;
    CHECK(compute_bank_masks_from_conflicts(conflicts, cfg, a));

    std::set<uint64_t> got(a.final_masks.begin(), a.final_masks.end());
    std::set<uint64_t> want(kBank.begin(), kBank.end());
    CHECK(got == want);
}

static void test_bank_masks_degenerate_input() {
    AnalysisConfig cfg;
    BankMaskAnalysis a;
    CHECK(!compute_bank_masks_from_conflicts({}, cfg, a));
    CHECK(!compute_bank_masks_from_conflicts({0, 0, 0}, cfg, a));
}

static void test_row_masks_consistent() {
    std::mt19937_64 rng(99);
    const uint64_t column_bits = 0x3F;  // bits 0..5: vary within a row, so not hit-invariant
    std::vector<uint64_t> hits, conflicts;
    for (int i = 0; i < 2000; ++i) {
        // Same bank, same row: only column bits differ (any column diff keeps the bank unless bits 6+ change).
        uint64_t d = rng() & column_bits;
        if (d) hits.push_back(d);
        conflicts.push_back(same_bank_diff(rng, column_bits));
    }

    RowMaskAnalysis r;
    CHECK(derive_row_masks(hits, conflicts, as_rows(kBank), r));
    CHECK(!r.final_masks.empty());
    for (uint64_t m : r.final_masks) {
        CHECK((m & column_bits) == 0);              // only hit-invariant bits
        for (uint64_t b : kBank) CHECK(!parity(m & b));  // orthogonal to the bank function
    }
    // final masks are an independent set
    GF2Basis basis;
    for (uint64_t m : r.final_masks) CHECK(basis.add(m));
}

static void test_row_masks_degenerate_input() {
    RowMaskAnalysis r;
    CHECK(!derive_row_masks({1}, {2}, {}, r));  // no bank masks
}

int main() {
    test_bank_masks_recovered();
    test_bank_masks_with_misclassified_rows();
    test_bank_masks_degenerate_input();
    test_row_masks_consistent();
    test_row_masks_degenerate_input();
    if (failures) return 1;
    std::puts("mask tests OK");
    return 0;
}
