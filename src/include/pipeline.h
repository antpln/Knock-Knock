/**
 * @file pipeline.h
 * @brief Automatic Knock-Knock pipeline built on the reference solver (solver.h).
 *
 * Stages, each reporting its own status:
 *   1. environment  - buffer, physical addresses visible (PFN probe)
 *   2. collection   - random pairs timed once each (or relative timing), saved as a dataset
 *   3. banks        - threshold chosen by held-out separation, masks solved (solver.h)
 *   4. verification - masks predict conflicts on freshly timed, constructed pairs
 *   5. rows         - same-bank pairs constructed inside physically contiguous memory
 * The same stages 3 (and 5) run offline on a recorded dataset with --replay.
 */
#pragma once

#include "solver.h"

#include <cstddef>
#include <cstdint>
#include <string>

/** Process exit codes; the summary at the end names the stage as well. */
enum PipelineExit {
    EXIT_RECOVERED = 0,         ///< bank masks recovered and verified
    EXIT_USAGE = 1,             ///< bad command line
    EXIT_ENVIRONMENT = 10,      ///< not root, no PFNs, allocation failed
    EXIT_NO_BANK_MASKS = 20,    ///< no threshold produced a validated mask set
    EXIT_VERIFY_FAILED = 30,    ///< masks found but failed verification on fresh pairs
};

struct PipelineConfig {
    size_t mem_size = 0;
    unsigned delay_us = 0;
    size_t pairs = 1000000;          ///< random pairs to time for the bank stage
    size_t repeat = 1;               ///< median of this many back-to-back timings per pair
    bool relative = false;           ///< time pairs relative to a row-hit reference
    uint64_t seed = 0;               ///< 0 = random
    std::string save_prefix;         ///< write <prefix>.banks.csv / <prefix>.rows.csv
    std::string replay_banks;        ///< offline: dataset for the bank stage
    std::string replay_rows;         ///< offline: dataset for the row stage
    size_t row_pairs = 30000;        ///< constructed same-bank pairs for the row stage
    bool skip_rows = false;
    size_t verify_trials = 400;      ///< anchors for the verification stage
    kk::SweepParams sweep;           ///< threshold sweep and solver parameters
};

/** Run on hardware (needs root). Returns a PipelineExit code. */
int run_pipeline(const PipelineConfig& cfg);
/** Run stages 3 (and 5) on recorded datasets; no root or timing needed. */
int run_replay(const PipelineConfig& cfg);
