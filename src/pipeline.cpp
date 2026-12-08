#include "pipeline.h"

#include "rev-mc.h"
#include "utils.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <csetjmp>
#include <csignal>
#include <random>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

uint64_t measure_one_block_access_time(volatile void* p1, volatile void* p2);

namespace {

// ------------------------------------------------------------------------------ reporting
struct StageLog {
    std::vector<std::pair<std::string, std::string>> rows;
    void add(const std::string& stage, const std::string& status) { rows.push_back({stage, status}); }
    void print() const {
        printf("\n==================== SUMMARY ====================\n");
        for (const auto& r : rows) printf("  %-14s %s\n", r.first.c_str(), r.second.c_str());
        printf("=================================================\n");
    }
};

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0) {
    char buf[256];
    snprintf(buf, sizeof(buf), f, a, b, c);
    return buf;
}

void print_masks(const char* title, const std::vector<uint64_t>& masks,
                 const std::vector<kk::MaskStat>* stats) {
    printf("[ LOG ] - %s (%zu):\n", title, masks.size());
    for (size_t i = 0; i < masks.size(); ++i) {
        printf("           %2zu: 0x%016llx  bits %s", i, (unsigned long long)masks[i],
               kk::bits_to_string(masks[i]).c_str());
        if (stats && i < stats->size()) {
            printf("  (violation ratio %.3f)", (*stats)[i].ratio);
        }
        printf("\n");
    }
}

void print_bank_analysis(const kk::BankAnalysis& r) {
    printf("[ LOG ] - Threshold sweep (training pairs; J measured on held-out pairs):\n");
    printf("           %10s %10s %6s %5s %14s %7s %7s %7s\n", "threshold", "conflicts", "solve",
           "dim", "contamination", "TPR", "FPR", "J");
    for (const auto& pt : r.sweep) {
        printf("           %10llu %10zu %6s %5zu %14.3f %7.3f %7.4f %7.3f%s\n",
               (unsigned long long)pt.threshold, pt.conflicts, pt.solve.ok ? "ok" : "-",
               pt.solve.basis.size(), pt.solve.contamination, pt.held_out.tpr, pt.held_out.fpr,
               pt.held_out.j, pt.threshold == r.threshold && pt.solve.ok ? "  <= chosen" : "");
    }
    if (!r.solve.ok) return;
    const kk::SolveResult& s = r.solve;
    printf("[ LOG ] - Chosen threshold %llu: %zu conflict rows, subsample %zu x %zu rounds "
           "(%zu full-rank), %zu candidates, %zu rejected.\n",
           (unsigned long long)r.threshold, s.constraints, s.subsample, s.rounds,
           s.full_rank_rounds, s.candidates, s.rejected);
    printf("[ LOG ] - Estimated contamination of the conflict set: %.1f%%\n", 100 * s.contamination);
    if (s.unresolved_bits) {
        printf("[ WARN ] - Address bits %s differ too rarely to be resolved; masks are given "
               "without them (more pairs or a larger buffer would resolve them).\n",
               kk::bits_to_string(s.unresolved_bits).c_str());
    }
    if (!s.reason.empty()) printf("[ NOTE ] - %s\n", s.reason.c_str());
    print_masks("Bank masks (minimum-weight basis)", s.basis, &s.stats);
    const kk::Validation& v = r.held_out;
    printf("[ LOG ] - Held-out pairs: %zu. Predicted same bank: %zu, of which %.1f%% conflict. "
           "Predicted other bank: %zu, of which %.3f%% conflict. J = %.3f\n",
           v.pairs, v.predicted_same, 100 * v.tpr, v.predicted_other, 100 * v.fpr, v.j);
    for (size_t i = 0; i < v.single_mask_pairs.size(); ++i) {
        printf("           differs in mask %2zu only: %8zu pairs, %.3f%% conflict\n", i,
               v.single_mask_pairs[i],
               v.single_mask_pairs[i] ? 100.0 * v.single_mask_conflicts[i] / v.single_mask_pairs[i] : 0.0);
    }
}

void print_rows(const kk::RowAnalysis& r) {
    printf("[ LOG ] - Same-bank pairs: %zu row hits, %zu row conflicts; observed bits %s\n",
           r.hits, r.conflicts, kk::bits_to_string(r.observed_bits).c_str());
    if (!r.ok) return;
    print_masks("Row masks (lightest complement of the bank masks, observed bits only)",
                r.row_masks, nullptr);
    printf("[ LOG ] - Hypothesis C.1 (distinct pivot bit per row mask): %s\n",
           r.pivot_hypothesis_holds ? "holds" : "does NOT hold");
    if (r.solve.unresolved_bits) {
        printf("[ WARN ] - Bits %s could not be resolved within the contiguous blocks.\n",
               kk::bits_to_string(r.solve.unresolved_bits).c_str());
    }
}

// --------------------------------------------------------------------------- environment
struct Pagemap {
    int fd = -1;
    long page = 4096;
    Pagemap() {
        page = sysconf(_SC_PAGESIZE);
        fd = open("/proc/self/pagemap", O_RDONLY);
    }
    ~Pagemap() { if (fd >= 0) close(fd); }
    /** Physical frame number of the page holding va, 0 if unknown. */
    uint64_t pfn(uintptr_t va) const {
        uint64_t e = 0;
        if (fd < 0 || pread(fd, &e, 8, (off_t)(va / page) * 8) != 8) return 0;
        if (!(e & (1ULL << 63))) return 0;
        return e & ((1ULL << 55) - 1);
    }
    uint64_t phys(uintptr_t va) const {
        const uint64_t f = pfn(va);
        return f ? f * (uint64_t)page + (va % page) : 0;
    }
};

struct Buffer {
    char* base = nullptr;
    size_t size = 0;
    ~Buffer() { if (base) munmap(base, size); }
};

bool setup_buffer(Buffer& buf, size_t size, std::string& err) {
    void* p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        err = std::string("mmap: ") + strerror(errno);
        return false;
    }
    buf.base = (char*)p;
    buf.size = size;
#ifdef MADV_HUGEPAGE
    // Huge pages give physically contiguous 2 MiB blocks, which the row stage needs; bank
    // sampling is unaffected because pairs still span many blocks.
    madvise(p, size, MADV_HUGEPAGE);
#endif
    for (size_t i = 0; i < size; i += 4096) buf.base[i] = 1;
    return true;
}

bool probe_pfns(const Pagemap& pm, const Buffer& buf, std::string& err) {
    if (pm.fd < 0) {
        err = "cannot open /proc/self/pagemap";
        return false;
    }
    std::mt19937_64 rng(1);
    size_t zero = 0, n = 64;
    uint64_t first = 0;
    bool distinct = false;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t f = pm.pfn((uintptr_t)(buf.base + (rng() % (buf.size / 4096)) * 4096));
        if (f == 0) ++zero;
        if (i == 0) first = f;
        else if (f != first) distinct = true;
    }
    if (zero == n || !distinct) {
        err = "pagemap hides physical frame numbers (needs CAP_SYS_ADMIN; root inside a "
              "container or under a lockdown/LSM policy is not enough)";
        return false;
    }
    if (zero) {
        err = "some pages have no physical frame number";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------- timing
#if defined(__aarch64__)
sigjmp_buf g_sigill_jmp;
void on_sigill(int) { siglongjmp(g_sigill_jmp, 1); }
/** PMCCNTR_EL0 traps at EL0 unless the enable_arm_pmu module is loaded. */
bool cycle_counter_readable() {
    struct sigaction sa, old;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigill;
    sigaction(SIGILL, &sa, &old);
    bool ok = false;
    if (sigsetjmp(g_sigill_jmp, 1) == 0) {
        uint64_t v;
        asm volatile("mrs %0, pmccntr_el0" : "=r"(v));
        (void)v;
        ok = true;
    }
    sigaction(SIGILL, &old, NULL);
    return ok;
}
#else
bool cycle_counter_readable() { return true; }
#endif

struct Timer {
    bool relative = false;
    size_t repeat = 1;
    uint64_t confirm_above = 0;
    unsigned delay_us = 0;
    uint64_t operator()(char* p1, char* p2) const {
        uint64_t t;
        if (relative) {
            t = time_excess((volatile char*)p1, (volatile char*)p2, 7, confirm_above);
        } else if (repeat <= 1) {
            t = measure_one_block_access_time(p1, p2);
        } else {
            t = time_tuple((volatile char*)p1, (volatile char*)p2, repeat);
        }
        if (delay_us) usleep(delay_us);
        return t;
    }
};

struct Line {
    char* v;
    uint64_t p;
};

std::vector<kk::Pair> collect_random_pairs(const Buffer& buf, const Pagemap& pm, const Timer& timer,
                                           size_t n, std::mt19937_64& rng) {
    std::vector<kk::Pair> out;
    out.reserve(n);
    const size_t lines = buf.size / 64;
    for (size_t i = 0; i < n; ++i) {
        char* p1 = buf.base + (rng() % lines) * 64;
        char* p2 = buf.base + (rng() % lines) * 64;
        if (p1 == p2) continue;
        const uint64_t t = timer(p1, p2);
        out.push_back({pm.phys((uintptr_t)p1), pm.phys((uintptr_t)p2), t});
        if (n >= 10 && (i + 1) % (n / 10) == 0) {
            printf("[ LOG ] - Timed %zu / %zu pairs\n", i + 1, n);
            fflush(stdout);
        }
    }
    return out;
}

uint32_t bank_id(uint64_t pa, const std::vector<uint64_t>& masks) {
    uint32_t id = 0;
    for (size_t m = 0; m < masks.size(); ++m) id |= (uint32_t)kk::parity(pa & masks[m]) << m;
    return id;
}

/** Stage 4: freshly timed pairs of each predicted relation. */
bool verify_on_hardware(const Buffer& buf, const Pagemap& pm, const Timer& timer,
                        const std::vector<uint64_t>& masks, uint64_t threshold, size_t trials,
                        std::mt19937_64& rng, std::string& status) {
    std::vector<Line> pool;
    const size_t lines = buf.size / 64;
    for (size_t i = 0; i < 200000; ++i) {
        char* v = buf.base + (rng() % lines) * 64;
        pool.push_back({v, pm.phys((uintptr_t)v)});
    }
    const size_t n = masks.size();
    std::vector<size_t> pairs(n + 2, 0), conf(n + 2, 0);
    for (size_t t = 0; t < trials; ++t) {
        for (size_t cls = 0; cls < n + 2; ++cls) {
            const Line& a = pool[rng() % pool.size()];  // reusing an anchor back to back skews latency
            const uint32_t ba = bank_id(a.p, masks);
            const Line* b = nullptr;
            for (int tries = 0; tries < 400000 && !b; ++tries) {
                const Line& c = pool[rng() % pool.size()];
                if (c.v == a.v) continue;
                const uint32_t d = ba ^ bank_id(c.p, masks);
                const bool match = cls == 0 ? d == 0 : (cls <= n ? d == (1u << (cls - 1)) : d != 0);
                if (match) b = &c;
            }
            if (!b) continue;
            pairs[cls]++;
            conf[cls] += timer(b->v, a.v) > threshold;
        }
    }
    printf("[ LOG ] - Verification on freshly timed pairs (threshold %llu):\n",
           (unsigned long long)threshold);
    printf("           %-26s %8s %10s %8s\n", "pair class", "pairs", "conflicts", "rate");
    auto rate = [&](size_t c) { return pairs[c] ? (double)conf[c] / pairs[c] : 0.0; };
    for (size_t c = 0; c < n + 2; ++c) {
        char label[48];
        if (c == 0) snprintf(label, sizeof(label), "predicted same bank");
        else if (c <= n) snprintf(label, sizeof(label), "differs in mask %zu only", c - 1);
        else snprintf(label, sizeof(label), "other bank");
        printf("           %-26s %8zu %10zu %7.1f%%\n", label, pairs[c], conf[c], 100 * rate(c));
    }
    // Same-bank pairs must conflict much more often than any other class
    const double same = rate(0);
    bool ok = pairs[0] >= 20 && same >= 0.5;
    std::string bad;
    for (size_t c = 1; c < n + 2; ++c) {
        if (rate(c) > std::max(0.1, same / 3)) {
            ok = false;
            bad += c <= n ? " mask" + std::to_string(c - 1) : std::string(" other");
        }
    }
    status = ok ? fmt("PASSED (same-bank conflict rate %.0f%%)", 100 * same)
                : fmt("FAILED (same-bank conflict rate %.0f%%", 100 * same) +
                      (bad.empty() ? ")" : ", too many conflicts in:" + bad + ")");
    return ok;
}

/** Stage 5: same-bank pairs inside physically contiguous, aligned blocks. */
std::vector<kk::Pair> collect_row_pairs(const Buffer& buf, const Pagemap& pm, const Timer& timer,
                                        const std::vector<uint64_t>& masks, size_t n,
                                        std::mt19937_64& rng, int& block_bits) {
    // Physically contiguous runs in virtual order
    struct Run { char* v; uint64_t p; size_t len; };
    std::vector<Run> runs;
    const size_t page = (size_t)pm.page;
    for (size_t off = 0; off < buf.size; off += page) {
        const uint64_t f = pm.pfn((uintptr_t)(buf.base + off));
        if (!f) continue;
        if (!runs.empty() && runs.back().v + runs.back().len == buf.base + off &&
            runs.back().p + runs.back().len == f * page) {
            runs.back().len += page;
        } else {
            runs.push_back({buf.base + off, f * page, page});
        }
    }
    // Largest aligned power-of-two block available, and every block of that size
    struct Block { char* v; uint64_t p; };
    block_bits = 0;
    for (const Run& r : runs) {
        for (int b = 30; b >= 12; --b) {
            const uint64_t sz = 1ULL << b;
            const uint64_t start = (r.p + sz - 1) & ~(sz - 1);
            if (start + sz <= r.p + r.len) { block_bits = std::max(block_bits, b); break; }
        }
    }
    std::vector<Block> blocks;
    if (block_bits < 13) return {};
    const uint64_t sz = 1ULL << block_bits;
    for (const Run& r : runs) {
        for (uint64_t s = (r.p + sz - 1) & ~(sz - 1); s + sz <= r.p + r.len; s += sz) {
            blocks.push_back({r.v + (s - r.p), s});
        }
    }
    printf("[ LOG ] - Row stage: %zu physically contiguous blocks of %llu KiB.\n", blocks.size(),
           (unsigned long long)(sz >> 10));
    std::vector<kk::Pair> out;
    size_t attempts = 0;
    while (out.size() < n && attempts < n * 4096) {
        ++attempts;
        const Block& bl = blocks[rng() % blocks.size()];
        const uint64_t oa = (rng() % (sz / 64)) * 64, ob = (rng() % (sz / 64)) * 64;
        if (oa == ob) continue;
        const uint64_t pa = bl.p + oa, pb = bl.p + ob;
        if (!kk::same_class(pa ^ pb, masks)) continue;
        out.push_back({pa, pb, timer(bl.v + oa, bl.v + ob)});
    }
    return out;
}

int finish(StageLog& log, int code) {
    const char* verdict = code == EXIT_RECOVERED ? "RECOVERED" :
                          code == EXIT_VERIFY_FAILED ? "UNVERIFIED (masks did not pass verification)" :
                          code == EXIT_NO_BANK_MASKS ? "FAILED at bank stage" :
                          code == EXIT_ENVIRONMENT ? "FAILED at environment stage" : "FAILED";
    char buf[128];
    snprintf(buf, sizeof(buf), "%s (exit code %d)", verdict, code);
    log.add("verdict", buf);
    log.print();
    return code;
}

uint64_t pick_seed(uint64_t s) {
    if (s) return s;
    std::random_device rd;
    return ((uint64_t)rd() << 32) ^ rd();
}

kk::RowAnalysis run_rows(const std::vector<kk::Pair>& pairs, const kk::BankAnalysis& banks,
                         const kk::SolveParams& params, StageLog& log) {
    kk::RowAnalysis rows = kk::analyze_rows(pairs, banks.threshold, banks.solve.basis, params);
    print_rows(rows);
    if (rows.ok) {
        log.add("rows", fmt("%.0f row masks over observed bits ", (double)rows.row_masks.size()) +
                            kk::bits_to_string(rows.observed_bits));
    } else {
        log.add("rows", "NOT RECOVERED: " + rows.reason);
    }
    return rows;
}

} // namespace

int run_pipeline(const PipelineConfig& cfg) {
    StageLog log;
    const uint64_t seed = pick_seed(cfg.seed);
    std::mt19937_64 rng(seed);
    printf("[ LOG ] - Seed %llu (pass --seed to reproduce the sampling)\n", (unsigned long long)seed);

    // 1. environment
    Buffer buf;
    std::string err;
    Pagemap pm;
    if (!setup_buffer(buf, cfg.mem_size, err) || !probe_pfns(pm, buf, err)) {
        printf("[ERROR] - %s\n", err.c_str());
        log.add("environment", "FAILED: " + err);
        return finish(log, EXIT_ENVIRONMENT);
    }
    if (!cycle_counter_readable()) {
        err = "the cycle counter (PMCCNTR_EL0) is not readable from user space; load the "
              "enable_arm_pmu module (see README)";
        printf("[ERROR] - %s\n", err.c_str());
        log.add("environment", "FAILED: " + err);
        return finish(log, EXIT_ENVIRONMENT);
    }
    log.add("environment", fmt("ok (%.0f MiB, physical addresses visible)", cfg.mem_size >> 20));

    // 2. collection
    Timer timer;
    timer.relative = cfg.relative;
    timer.repeat = cfg.repeat;
    timer.delay_us = cfg.delay_us;
    if (cfg.relative) {
        // Confirmation of suspected conflicts needs a provisional cut: the 97th percentile of
        // unconfirmed excesses is above almost every hit and below the conflicts.
        std::vector<kk::Pair> pre = collect_random_pairs(buf, pm, timer, 20000, rng);
        std::vector<uint64_t> l;
        for (const auto& p : pre) l.push_back(p.latency);
        std::sort(l.begin(), l.end());
        timer.confirm_above = l[l.size() * 97 / 100];
        printf("[ LOG ] - Relative timing: confirming excesses above %llu\n",
               (unsigned long long)timer.confirm_above);
    }
    {
        // A timer too coarse to separate row hits from conflicts shows almost no distinct values
        std::vector<kk::Pair> probe = collect_random_pairs(buf, pm, timer, 2000, rng);
        std::vector<uint64_t> l;
        for (const auto& p : probe) l.push_back(p.latency);
        std::sort(l.begin(), l.end());
        const size_t distinct = std::unique(l.begin(), l.end()) - l.begin();
        printf("[ LOG ] - Timer probe: %zu distinct values over 2000 pairs (median %llu)\n", distinct,
               (unsigned long long)l[l.size() / 2]);
        if (distinct < 3) {
            log.add("collection", "FAILED: timer resolution too coarse (fewer than 3 distinct latencies)");
            return finish(log, EXIT_ENVIRONMENT);
        }
    }
    printf("[ LOG ] - Timing %zu random pairs...\n", cfg.pairs);
    std::vector<kk::Pair> pairs = collect_random_pairs(buf, pm, timer, cfg.pairs, rng);
    if (!cfg.save_prefix.empty()) {
        const std::string path = cfg.save_prefix + ".banks.csv";
        printf("[ LOG ] - Saved bank dataset to %s (%s)\n", path.c_str(),
               kk::write_dataset(path, pairs) ? "ok" : "FAILED");
    }
    log.add("collection", fmt("%.0f pairs", (double)pairs.size()) + (cfg.relative ? " (relative timing)" : ""));

    // 3. banks
    kk::SweepParams sp = cfg.sweep;
    sp.solve.seed = seed;
    kk::BankAnalysis banks = kk::analyze_banks(pairs, sp);
    print_bank_analysis(banks);
    if (!banks.ok) {
        printf("[ERROR] - Bank stage failed: %s\n", banks.reason.c_str());
        log.add("banks", "FAILED: " + banks.reason);
        return finish(log, EXIT_NO_BANK_MASKS);
    }
    log.add("banks", fmt("%.0f masks (%.0f banks), threshold %.0f", (double)banks.solve.basis.size(),
                         std::pow(2.0, banks.solve.basis.size()), (double)banks.threshold) +
                     fmt(", held-out J %.3f, contamination %.1f%%", banks.held_out.j,
                         100 * banks.solve.contamination));

    // 4. verification
    std::string vstatus;
    const bool verified = verify_on_hardware(buf, pm, timer, banks.solve.basis, banks.threshold,
                                             cfg.verify_trials, rng, vstatus);
    log.add("verification", vstatus);

    // 5. rows
    if (cfg.skip_rows) {
        log.add("rows", "skipped");
    } else {
        int block_bits = 0;
        std::vector<kk::Pair> rp = collect_row_pairs(buf, pm, timer, banks.solve.basis, cfg.row_pairs,
                                                     rng, block_bits);
        if (rp.empty()) {
            log.add("rows", "NOT RECOVERED: no physically contiguous block of 8 KiB or more "
                            "(enable transparent huge pages or hugetlbfs)");
        } else {
            if (!cfg.save_prefix.empty()) {
                const std::string path = cfg.save_prefix + ".rows.csv";
                printf("[ LOG ] - Saved row dataset to %s (%s)\n", path.c_str(),
                       kk::write_dataset(path, rp) ? "ok" : "FAILED");
            }
            run_rows(rp, banks, sp.solve, log);
            printf("[ NOTE ] - Row bits at or above bit %d are not observable inside %d-bit blocks.\n",
                   block_bits, block_bits);
        }
    }
    return finish(log, verified ? EXIT_RECOVERED : EXIT_VERIFY_FAILED);
}

int run_replay(const PipelineConfig& cfg) {
    StageLog log;
    std::vector<kk::Pair> pairs;
    std::string err;
    if (!kk::read_dataset(cfg.replay_banks, pairs, &err)) {
        printf("[ERROR] - %s: %s\n", cfg.replay_banks.c_str(), err.c_str());
        log.add("dataset", "FAILED: " + err);
        return finish(log, EXIT_USAGE);
    }
    log.add("dataset", fmt("%.0f pairs from ", (double)pairs.size()) + cfg.replay_banks);
    kk::SweepParams sp = cfg.sweep;
    sp.solve.seed = cfg.seed ? cfg.seed : 1;
    kk::BankAnalysis banks = kk::analyze_banks(pairs, sp);
    print_bank_analysis(banks);
    if (!banks.ok) {
        log.add("banks", "FAILED: " + banks.reason);
        return finish(log, EXIT_NO_BANK_MASKS);
    }
    log.add("banks", fmt("%.0f masks, threshold %.0f, held-out J %.3f", (double)banks.solve.basis.size(),
                         (double)banks.threshold, banks.held_out.j));
    log.add("verification", "held-out pairs only (no hardware in replay)");
    if (!cfg.replay_rows.empty()) {
        std::vector<kk::Pair> rp;
        if (!kk::read_dataset(cfg.replay_rows, rp, &err)) {
            log.add("rows", "FAILED to read: " + err);
        } else {
            run_rows(rp, banks, sp.solve, log);
        }
    }
    return finish(log, EXIT_RECOVERED);
}
