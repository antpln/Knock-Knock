#ifndef THRESHOLD_H
#define THRESHOLD_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class ThresholdMethod {
    Legacy,  // first steep rise walking left from the conflict peak (original heuristic)
    Foot     // left foot of the conflict bump, validity judged on the true valley
};

struct ThresholdDetectionResult {
    uint64_t threshold;
    uint64_t min_latency;
    uint64_t max_latency;
    size_t main_peak_idx;
    size_t high_latency_peak_idx;
    size_t threshold_idx;
    bool used_fallback;
    bool threshold_valid;
    double separation_ratio;
    double confidence;
    std::string fallback_reason;
    std::vector<int> histogram;
    std::vector<double> smoothed_histogram;
};

ThresholdDetectionResult detect_latency_threshold(
    const std::vector<uint64_t>& latencies,
    int smoothing_window = 7,
    double fallback_quantile = 0.95,
    ThresholdMethod method = ThresholdMethod::Legacy);

/**
 * Runs the preferred method and, only if its result fails the quality check, the other
 * method on the same samples. A valid result wins; if neither is valid the one with the
 * higher confidence is returned (the preferred method on ties). *used (optional) receives
 * the method whose result was returned.
 */
ThresholdDetectionResult detect_latency_threshold_auto(
    const std::vector<uint64_t>& latencies,
    ThresholdMethod preferred,
    ThresholdMethod* used = nullptr,
    int smoothing_window = 7,
    double fallback_quantile = 0.95);

#endif // THRESHOLD_H
