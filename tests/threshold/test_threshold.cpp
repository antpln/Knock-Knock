#include "threshold.h"

#include <cstdio>
#include <random>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static uint64_t clamp0(double v) { return v < 0 ? 0 : (uint64_t)v; }

static std::vector<uint64_t> bimodal(double hm, double hs, double cm, double cs, int nh, int nc) {
    std::mt19937_64 rng(42);
    std::normal_distribution<double> hit(hm, hs), conflict(cm, cs);
    std::vector<uint64_t> lat;
    for (int i = 0; i < nh; ++i) lat.push_back(clamp0(hit(rng)));
    for (int i = 0; i < nc; ++i) lat.push_back(clamp0(conflict(rng)));
    return lat;
}

// Row hits around 100, conflicts around 250. The legacy heuristic only has to land between the
// modes (it tends to sit close to the conflict peak).
static void test_legacy_bimodal() {
    ThresholdDetectionResult r = detect_latency_threshold(bimodal(100, 5, 250, 8, 9000, 1000));
    CHECK(r.threshold > 120);
    CHECK(r.threshold < 250);
}

// The foot method must place the threshold in the gap / at the base of the conflict bump,
// at least ~2 sigma below the conflict mean, and report the result as valid.
static void test_foot_bimodal() {
    struct Case { double hm, hs, cm, cs; int nh, nc; } cases[] = {
        {100, 5, 250, 8, 9000, 1000},
        {100, 10, 250, 20, 9000, 1000},
        {100, 5, 250, 8, 5000, 5000},
        {100, 10, 250, 20, 5000, 5000},
        {100, 5, 250, 8, 9900, 100},
        {100, 10, 200, 15, 8000, 2000},
    };
    for (const Case& c : cases) {
        ThresholdDetectionResult r = detect_latency_threshold(
            bimodal(c.hm, c.hs, c.cm, c.cs, c.nh, c.nc), 7, 0.95, ThresholdMethod::Foot);
        CHECK(r.threshold_valid);
        CHECK(!r.used_fallback);
        CHECK(r.threshold > c.hm + 4 * c.hs);
        CHECK(r.threshold < c.cm - 1.5 * c.cs);
    }
}

// A few absurd samples (interrupts) must neither crash nor change the answer.
static void test_outliers_ignored() {
    auto clean = bimodal(100, 5, 250, 8, 9000, 1000);
    auto noisy = clean;
    noisy.push_back(1000000000000ULL);
    noisy.push_back(5000000);
    noisy.push_back(UINT64_MAX);
    for (ThresholdMethod m : {ThresholdMethod::Foot, ThresholdMethod::Legacy}) {
        ThresholdDetectionResult a = detect_latency_threshold(clean, 7, 0.95, m);
        ThresholdDetectionResult b = detect_latency_threshold(noisy, 7, 0.95, m);
        CHECK(b.threshold == a.threshold);
        CHECK(b.threshold_valid == a.threshold_valid);
    }
}

// Close modes (hits ~860, conflicts ~960) plus a long
// latency tail. The tail must not inflate the "too close to the main peak" exclusion zone
// and hide the conflict peak.
static void test_close_modes_with_tail() {
    std::mt19937_64 rng(7);
    std::normal_distribution<double> hit(860, 20), conflict(960, 22);
    std::exponential_distribution<double> tail(1.0 / 600);
    std::vector<uint64_t> lat;
    for (int i = 0; i < 110000; ++i) lat.push_back(clamp0(hit(rng)));
    for (int i = 0; i < 85000; ++i) lat.push_back(clamp0(conflict(rng)));
    for (int i = 0; i < 5000; ++i) lat.push_back(1000 + (uint64_t)tail(rng));
    lat.push_back(7400);
    for (ThresholdMethod m : {ThresholdMethod::Foot, ThresholdMethod::Legacy}) {
        ThresholdDetectionResult r = detect_latency_threshold(lat, 7, 0.95, m);
        CHECK(r.min_latency + r.high_latency_peak_idx > 930);
        CHECK(r.min_latency + r.high_latency_peak_idx < 990);   // the conflict mode, not the tail
        CHECK(r.threshold > 880 && r.threshold < 960);          // between the modes
    }
}

static void test_empty_falls_back() {
    ThresholdDetectionResult r = detect_latency_threshold({});
    CHECK(r.used_fallback);
    CHECK(!r.threshold_valid);
}

static void test_too_few_samples() {
    ThresholdDetectionResult r = detect_latency_threshold(std::vector<uint64_t>(50, 100));
    CHECK(r.used_fallback);
}

static void test_identical_samples() {
    ThresholdDetectionResult r = detect_latency_threshold(std::vector<uint64_t>(1000, 120));
    CHECK(r.used_fallback);
    CHECK(r.threshold > 120);
}

// Valid preferred result is returned untouched, whichever method that is.
static void test_auto_keeps_valid_preferred() {
    auto lat = bimodal(100, 5, 250, 8, 9000, 1000);
    for (ThresholdMethod m : {ThresholdMethod::Foot, ThresholdMethod::Legacy}) {
        ThresholdMethod used;
        ThresholdDetectionResult a = detect_latency_threshold_auto(lat, m, &used);
        ThresholdDetectionResult b = detect_latency_threshold(lat, 7, 0.95, m);
        if (b.threshold_valid) {
            CHECK(used == m);
            CHECK(a.threshold == b.threshold);
        }
    }
}

// Never worse than either single method: valid if either is valid, else best confidence.
static void test_auto_never_worse() {
    struct Case { double hm, hs, cm, cs; int nh, nc; } cases[] = {
        {100, 5, 250, 8, 9000, 1000}, {100, 20, 160, 25, 6000, 4000},
        {100, 30, 150, 30, 5000, 5000}, {100, 10, 200, 15, 9990, 10},
    };
    for (const Case& c : cases) {
        auto lat = bimodal(c.hm, c.hs, c.cm, c.cs, c.nh, c.nc);
        for (ThresholdMethod m : {ThresholdMethod::Foot, ThresholdMethod::Legacy}) {
            ThresholdMethod used;
            ThresholdDetectionResult a = detect_latency_threshold_auto(lat, m, &used);
            ThresholdDetectionResult f = detect_latency_threshold(lat, 7, 0.95, ThresholdMethod::Foot);
            ThresholdDetectionResult l = detect_latency_threshold(lat, 7, 0.95, ThresholdMethod::Legacy);
            CHECK(a.threshold_valid == (f.threshold_valid || l.threshold_valid));
            CHECK(a.confidence >= f.confidence - 1e-12 || a.confidence >= l.confidence - 1e-12);
        }
    }
}

static void test_auto_degenerate() {
    ThresholdMethod used;
    ThresholdDetectionResult r = detect_latency_threshold_auto({}, ThresholdMethod::Foot, &used);
    CHECK(!r.threshold_valid);
    CHECK(used == ThresholdMethod::Foot);  // tie goes to the preferred method
}

int main() {
    test_legacy_bimodal();
    test_foot_bimodal();
    test_outliers_ignored();
    test_close_modes_with_tail();
    test_empty_falls_back();
    test_too_few_samples();
    test_identical_samples();
    test_auto_keeps_valid_preferred();
    test_auto_never_worse();
    test_auto_degenerate();
    if (failures) return 1;
    std::puts("threshold tests OK");
    return 0;
}
