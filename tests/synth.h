// Synthetic DRAM mappings, address distributions and latency models with a known ground truth.
// Shared by the unit tests. Header-only.
#pragma once

#include "solver.h"

#include <cmath>
#include <random>
#include <vector>

namespace synth {

struct Mapping {
    std::vector<uint64_t> bank;   // bank/channel functions (span is what matters)
    uint64_t row_bits = 0;        // pure row bits (row = these bits)
};

/** Intel-like 7-function, 128-bank mapping on 34 address bits, rows from bit 18 up. */
inline Mapping intel_like() {
    Mapping m;
    m.bank = {(1ULL << 9) | (1ULL << 12),
              (1ULL << 9) | (1ULL << 10) | (1ULL << 13) | (1ULL << 19),
              (1ULL << 8) | (1ULL << 9) | (1ULL << 11) | (1ULL << 15) | (1ULL << 18),
              (1ULL << 14) | (1ULL << 21) | (1ULL << 25) | (1ULL << 29) | (1ULL << 33),
              (1ULL << 11) | (1ULL << 15) | (1ULL << 20) | (1ULL << 24) | (1ULL << 28) | (1ULL << 32),
              (1ULL << 16) | (1ULL << 22),
              (1ULL << 17) | (1ULL << 23)};
    for (int b = 18; b < 34; ++b) m.row_bits |= 1ULL << b;
    return m;
}

/** Random linear mapping: k independent masks of weight 1..max_w over bits [lo, hi). */
inline Mapping random_mapping(std::mt19937_64& rng, int k, int lo, int hi, int max_w) {
    Mapping m;
    std::uniform_int_distribution<int> bit(lo, hi - 1), w(1, max_w);
    while ((int)kk::rank(m.bank) < k) {
        uint64_t v = 0;
        const int ww = w(rng);
        while ((int)kk::weight(v) < ww) v |= 1ULL << bit(rng);
        std::vector<uint64_t> t = m.bank;
        t.push_back(v);
        if (kk::rank(t) > kk::rank(m.bank)) m.bank.push_back(v);
    }
    for (int b = 18; b < hi; ++b) m.row_bits |= 1ULL << b;
    return m;
}

struct AddressModel {
    int bits = 34;            // physical address width
    double rare_top = -1;     // if >= 0: P(top bit set), e.g. memory slightly over a power of 2
};

inline uint64_t address(std::mt19937_64& rng, const AddressModel& am) {
    uint64_t a = rng() & ((1ULL << am.bits) - 1) & ~0x3FULL;
    if (am.rare_top >= 0) {
        a &= ~(1ULL << (am.bits - 1));
        if (std::uniform_real_distribution<>(0, 1)(rng) < am.rare_top) a |= 1ULL << (am.bits - 1);
    }
    return a;
}

struct LatencyModel {
    double hit = 300, conflict = 360, sigma_hit = 8, sigma_conflict = 10;
    double outliers = 0;           // fraction of pairs with a huge latency (interrupts)
    int timer_step = 1;            // quantization of the timer
    double drift = 0;              // amplitude of a slowly switching latency offset
    double drift_switch = 0.001;   // per-pair probability that the offset regime switches
    // Structured contamination: pairs whose bank differs only in `partial_mask` get this
    // latency (e.g. same bank group / sub-channel); 0 = off
    uint64_t partial_mask = 0;
    double partial = 0;
    // Label noise injected directly (ignores latencies): P(conflict | different bank)
    double fp_rate = 0;
};

struct Generator {
    Mapping map;
    AddressModel am;
    LatencyModel lm;
    std::mt19937_64 rng;
    double offset = 0;
    explicit Generator(uint64_t seed) : rng(seed) {}

    bool same_bank(uint64_t d) const { return kk::same_class(d, map.bank); }

    uint64_t latency(uint64_t a, uint64_t b) {
        std::normal_distribution<> nh(lm.hit, lm.sigma_hit), nc(lm.conflict, lm.sigma_conflict);
        std::uniform_real_distribution<> u(0, 1);
        if (lm.drift > 0 && u(rng) < lm.drift_switch) offset = (u(rng) < 0.5) ? 0 : lm.drift;
        const uint64_t d = a ^ b;
        double x;
        const bool sb = same_bank(d);
        const bool same_row = ((a ^ b) & map.row_bits) == 0;
        if (sb && !same_row) x = nc(rng);
        else if (!sb && lm.partial_mask && partial_only(d))
            x = std::normal_distribution<>(lm.partial, lm.sigma_hit)(rng);
        else x = nh(rng);
        if (!sb && lm.fp_rate > 0 && u(rng) < lm.fp_rate) x = nc(rng);
        if (lm.outliers > 0 && u(rng) < lm.outliers) x = 2000 + u(rng) * 200000;
        x += offset;
        if (x < 1) x = 1;
        uint64_t q = (uint64_t)x;
        return q - q % lm.timer_step;
    }

    // Bank differs only through the functions in partial_mask's span (one function)
    bool partial_only(uint64_t d) const {
        size_t odd = 0;
        bool partial_odd = false;
        for (uint64_t m : map.bank) {
            if (kk::parity(d & m)) {
                ++odd;
                if (m == lm.partial_mask) partial_odd = true;
            }
        }
        return odd == 1 && partial_odd;
    }

    std::vector<kk::Pair> pairs(size_t n) {
        std::vector<kk::Pair> out;
        out.reserve(n);
        while (out.size() < n) {
            const uint64_t a = address(rng, am), b = address(rng, am);
            if (a == b) continue;
            out.push_back({a, b, latency(a, b)});
        }
        return out;
    }

    /** Same-bank pairs inside aligned contiguous runs of 2^run_bits bytes. */
    std::vector<kk::Pair> same_bank_pairs_in_runs(size_t n, int run_bits) {
        std::vector<kk::Pair> out;
        const uint64_t low = (1ULL << run_bits) - 1;
        while (out.size() < n) {
            const uint64_t a = address(rng, am);
            const uint64_t b = (a & ~low) | (rng() & low & ~0x3FULL);
            if (a == b || !same_bank(a ^ b)) continue;
            out.push_back({a, b, latency(a, b)});
        }
        return out;
    }
};

/** Truth restricted to the columns a solve could resolve. */
inline std::vector<uint64_t> restrict(const std::vector<uint64_t>& masks, uint64_t cols) {
    std::vector<uint64_t> out;
    for (uint64_t m : masks) out.push_back(m & cols);
    return out;
}

} // namespace synth
