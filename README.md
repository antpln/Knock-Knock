# Knock-Knock: Black-Box, Platform-Agnostic DRAM Address-Mapping Reverse Engineering [uASC '26]
## Antoine Plin, Lorenzo Casalino, Thomas Rokicki, Ruben Salvador 

*Automated DRAM address mapping reverse engineering for x86_64, ARMv8, and POWER9/10.*
Preprint available at https://arxiv.org/abs/2509.19568

The version that accompanied the publication is commit [`d54f6c0`](https://github.com/antpln/Knock-Knock/tree/d54f6c03d4ba65c60b6f1390d786c12706a9a071).

## Overview

Knock-Knock provides two workflows for DRAM reverse engineering:

1. **Automatic Pipeline** (`main`): C++ implementation that times random pairs, chooses the conflict threshold by held-out validation, solves the bank masks, verifies them on freshly timed pairs, and solves the row masks. It ends with a summary and an exit code.

2. **Manual Pipeline** (`main --timing` + `full_analysis.py`): Two-stage process where C++ collects timing data, then Python performs offline analysis with full control over parameters.

**Platform Support:** x86_64, ARMv8 (AArch64), POWER9/10

**Core Techniques:**
- Timing-based row buffer conflict detection
- GF(2) nullspace analysis for mask discovery
- Minimal-weight basis optimization
- Threshold selection by held-out validation of the recovered masks
- Majority vote over small subsamples to tolerate mislabelled pairs

## Installation

### 1. Build
```bash
make
make test    # optional: unit tests
```
This produces `main` (automatic pipeline) and supporting components.

### 2. ARM64 PMU Setup (ARM platforms only)
```bash
cd enable_arm_pmu
make
sudo ./load-module
```

### 3. Python Dependencies (for manual pipeline only)
```bash
./setup_python_env.sh           # Automated setup
source venv/bin/activate

# Or install manually:
pip3 install numpy pandas matplotlib
python3 check_python_deps.py
```

---

## Workflow 1: Automatic Pipeline (Recommended)

The automatic pipeline runs all stages in C++ with a single command: it chooses the threshold, solves the bank masks, verifies them, and derives the row masks.

### Basic Usage
```bash
sudo ./main --full-analysis -p 50
```

This runs the complete analysis using 50% of system memory.

### Pipeline Stages

| Stage | What it does | Failure exit code |
|---|---|---|
| 1. environment | allocates the buffer and checks that `/proc/self/pagemap` exposes physical frame numbers | 10 |
| 2. collection | times `--pairs` random cache-line pairs and records physical addresses and latencies | |
| 3. banks | chooses the conflict threshold and solves the bank masks | 20 |
| 4. verification | builds fresh pairs from the masks alone and times them: predicted same-bank pairs must conflict, pairs differing in a single mask must not | 30 |
| 5. rows | builds same-bank pairs inside physically contiguous blocks and solves the row masks over the bits those blocks cover | reported, not fatal |

Exit code 0 means the bank masks were recovered **and** passed verification. Exit code 1 is a usage error.

The bank stage follows the paper: each conflict pair gives a constraint `D_i . M^T = 0` and the masks span the null space over GF(2) (Sec. 5), with mislabelled pairs handled by solving many subsamples and voting (Sec. 7.3). A candidate is kept only if conflicts violate it much less often than other pairs do. Bits that differ in too few pairs are reported as unresolved instead of being turned into masks. The threshold is the one whose masks best separate conflicts on held-out pairs.

### Automatic Pipeline Parameters

#### Memory Configuration
- `-m <MB>`: Memory size in megabytes (default: 25% of RAM, at most 8 GiB)
- `-p <percent>`: Portion of system DRAM to allocate (overrides `-m`)
- `-d, --delay <us>`: Inter-pair delay in microseconds to avoid tFAW violations (default: 0)

#### Collection Options
- `--pairs <n>`: Random pairs timed for the bank stage (default: 1000000)
- `--repeat <n>`: Median of n back-to-back timings per pair (default: 1)
- `--relative`: Time each pair as the excess over a row-hit reference measured just before and after it. Use it when absolute latency drifts over time or when verification fails
- `--parallel`: Time both loads of a pair back to back instead of as a dependent chain, for controllers that close a row once nothing else is queued for it. Use with `--repeat`
- `--seed <n>`: Make sampling and solving reproducible (the seed is always printed)
- `--save <prefix>`: Write `<prefix>.banks.csv` and `<prefix>.rows.csv`
- `-c, --cpu <id>`: Pin to this core (default: 3, else the first allowed)

#### Stage 1: Threshold Detection Options
- `--threshold <cycles>`: Manually set threshold, skip auto-detection (default: auto)
  - Example: `--threshold 260`
- `--threshold-samples <n>`: Samples for histogram (default: 100000)
  - Example: `--threshold-samples 200000`
- `--threshold-method <legacy|foot>`: Preferred heuristic; the other is tried if it fails (default: legacy)

#### Stage 2: Bank Mask Detection Options
- `--bank-conflicts <n>`: Target conflict samples (default: 5000)
- `--bank-measurements <n>`: Max measurements (default: 3000000)
- `--bank-subsample <n>`: Subsample size for nullspace (default: informative bits + 10)
- `--bank-rounds <n>`: Subsampling iterations (default: 400)
- `--bank-attempts <n>`: Max retry attempts (default: 3)

#### Stage 3: Row Mask Detection Options
- `--row-pairs <n>`: Target same-bank pairs (default: 30000)
- `--row-min-hits <n>`: Minimum hit samples (default: 1000)
- `--row-min-conflicts <n>`: Minimum conflict samples (default: 1000)
- `--row-max-attempts <n>`: Max sampling attempts (default: 2400000)

#### Other Options
- `-v`: Verbose output
- `-d, --delay <us>`: Delay between measurements (µs) for tFAW mitigation (default: 0)
- `--force-multiple-rounds`: Force multiple rounds for validation
- `--skip-rows`: Skip the row stage
- `--verify-trials <n>`: Anchors timed in the verification stage (default: 400)
- `--verify-masks <m,m,...>`: Time pairs predicted by the given masks (needs `--threshold` and `--relative`)
- `--legacy-analysis`: Run the original analysis instead of the pipeline

### Examples

#### Basic Run
```bash
sudo ./main --full-analysis -p 25
```

#### High Precision
```bash
sudo ./main --full-analysis -p 50 \
  --bank-conflicts 10000 --bank-rounds 60 --row-pairs 15000
```

#### Manual Threshold (Skip Stage 1)
```bash
sudo ./main --full-analysis --threshold 260 -p 25
```

#### Difficult/Noisy Systems
```bash
sudo ./main --full-analysis -p 50 \
  --threshold-samples 200000 \
  --bank-conflicts 15000 --bank-subsample 2000 --bank-rounds 80 \
  --row-pairs 20000 --row-min-hits 3000
```

#### With tFAW Mitigation
```bash
sudo ./main --full-analysis -p 50 --delay 10
```

### Output Files
- `latencies.dat`: Raw latency samples for threshold analysis
- `smoothed_histogram.dat`: Histogram with smoothing applied
- `analysis_points.dat`: Auto-detected threshold, peaks, confidence score
- `threshold_analysis_summary.txt`: Detailed threshold detection report

These four files come from `--legacy-analysis`. The pipeline writes `<prefix>.banks.csv` and `<prefix>.rows.csv` with `--save`.

### Offline Replay
```bash
sudo ./main -m 4096 --save run1
./main --replay run1.banks.csv --replay-rows run1.rows.csv    # no root needed
python3 full_analysis.py run1.banks.csv --rows run1.rows.csv  # same method in Python
```

---

## Workflow 2: Manual Pipeline (Python Analytics)

The manual pipeline separates data collection (C++) from analysis (Python), giving you full control over the analysis parameters and allowing iterative experimentation.

### Step 1: Collect Timing Data (C++)

Use the legacy timing measurement mode to generate CSV files:

```bash
sudo ./main --timing -a -p 50 -n 100000 -r 50
```

#### Data Collection Parameters
- `-a`: Auto-name output as `data/<hostname>_<mem>.csv`
- `-o <file>`: Specify custom output file
- `-p <percent>`: Memory allocation (% of system RAM)
- `-m <MB>`: Memory allocation (absolute MB, overridden by `-p`)
- `-n <count>`: Number of address pairs to measure (default: 100000)
- `-r <rounds>`: Timing rounds per pair for median calculation (default: 50)
- `-d <us>`: Inter-measurement delay in microseconds

#### Alternative: Bitflip Probe Mode
```bash
sudo ./main --bitflip -p 50 -r 50
```
Systematically flips bits in physical addresses to probe bank mapping functions.

### Step 2: Analyze with Python

```bash
python3 full_analysis.py data/<hostname>_<mem>.csv --thresh <value> [options]
```

#### Analysis Parameters
- `--thresh <cycles>`: Fix the conflict threshold (default: chosen by held-out validation)
- `--rows <file>`: Row dataset (`<prefix>.rows.csv`) to solve the row masks
- `--subsample <n>`: Rows per subsample (default: informative bits + 10)
- `--rounds <n>`, `--repeat <n>`: Number of subsamples (default: 400)
- `--seed <n>`: Seed for the solver (default: 1)
- `--limit <n>`: Use only the first n pairs (for quick tests)
- `--plot <png>`: Save the latency histogram with the chosen threshold

#### Python Pipeline Output
The script uses `kk_solver.py`, the Python counterpart of `src/solver.cpp`. It performs:
1. **Data loading**, merging repeated pairs into their median
2. **Threshold selection** by held-out validation
3. **GF(2) nullspace analysis** with subsampling and voting
4. **Minimal-weight basis** extraction
5. **Held-out evaluation** of the recovered masks
6. **Row mask derivation** when a row dataset is given

### Visualization

After either workflow, visualize threshold detection:

```bash
python3 plot_histogram.py [--interactive] [--save output.png]
```

Options:
- `--interactive`: Click to select manual threshold
- `--save <file>`: Save plot instead of displaying

### CSV Output Format
```csv
a1,a2,elapsed_cycles,v_a1,v_a2
1a2b3c4d,5e6f7890,234,7f8e9d0c,1b2a3948
```
- `a1`, `a2`: Physical addresses (hex)
- `elapsed_cycles`: Access latency in CPU cycles
- `v_a1`, `v_a2`: Virtual addresses (hex)

---

## Testing

```bash
make test             # GF(2) routines, threshold, mask and solver tests
tools/diff_test.sh 3  # C++ and Python solvers agree with the ground truth on synthetic datasets
```

---

## Platform-Specific Implementation

### x86/x86_64
- **Cache eviction:** `clflush` instruction
- **Timing:** `rdtsc`/`rdtscp` timestamp counter
- **Barriers:** `mfence`, `lfence`

### ARM64 (AArch64)
- **Cache eviction:** `DC CIVAC` (clean & invalidate)
- **Timing:** `PMCCNTR_EL0` cycle counter (requires PMU kernel module)
- **Barriers:** `DSB`, `ISB`
- **Anti-speculation:** Dependency chains to prevent speculative loads

### POWER (ppc64le)
- **Cache eviction:** `dcbf` (data cache block flush)
- **Timing:** Time-base register
- **Barriers:** `sync`, `isync`

---

## Troubleshooting

### Automatic Pipeline

**Bank masks fail to converge:**
- Increase conflict samples: `--bank-conflicts 10000`
- More subsampling rounds: `--bank-rounds 80`
- Larger subsample: `--bank-subsample 2000`
- Verify threshold: `python3 plot_histogram.py`

**Row masks not found:**
- Increase same-bank pairs: `--row-pairs 15000`
- Raise minimums: `--row-min-hits 2000`
- More attempts: `--row-max-attempts 3000000`

**Threshold detection fails:**
- Manual threshold: `--threshold <value>`
- More samples: `--threshold-samples 200000`
- Visualize distribution: `python3 plot_histogram.py`

### Reading the Summary

- **exit 10, environment**: run as root on the host. Root inside a container, or under a kernel lockdown policy, may not get physical frame numbers from pagemap
- **exit 20, banks**: no threshold gave masks that separate conflicts on held-out pairs. Check the sweep table; try `--relative` or `--parallel`, more `--pairs`, or `--repeat`
- **exit 30, verification**: the masks fit the recorded data but freshly timed pairs disagree. The table names the mask whose single-mask pairs still conflict
- **Unresolved bits**: a bit that rarely differs (top of the physical range, small buffer) cannot be assigned. Use a larger buffer or more pairs
- **Rows not recovered**: needs physically contiguous memory; check that transparent huge pages are enabled

### Manual Pipeline

**Determining threshold:**
1. Generate histogram: `python3 plot_histogram.py --interactive`
2. Look for the "left foot" where high-latency bump begins
3. Choose value in the valley between two modes

**Low accuracy (<70%):**
- Verify threshold is correct
- Increase Python analysis rounds: `--repeat 100`
- Larger subsample: `--subsample 2000`
- Collect more data with longer C++ runs

**Python analysis tips:**
- Start with `--verbose` to see detailed progress
- Use `--limit 50000` for quick testing
- Increase `--repeat` if masks are inconsistent
- Check consistency filtering output

### General Issues

**System-specific:**
- High contention: Add `--delay 10`
- Noisy timings: Double all sample counts
- Slow systems: Reduce memory `-p 10`
- Ensure system is idle during measurements

## Requirements
- Linux with root access (for `/proc/self/pagemap` and PMU control)
- GCC with C++11 support, GNU make
- Python 3.8+ (optional, for analytics)

## Contributing
Issues and PRs welcome. Please document your hardware platform, kernel version, and parameter configuration. Keep patches focused and well-tested.

## Citation
If you use this tool in your research, please cite the Knock-Knock paper and let us know about your findings.
```
@inproceedings{plin2026knockknock,
  title     = {Knock-Knock: Black-Box, Platform-Agnostic DRAM Address-Mapping Reverse Engineering},
  author    = {Antoine Plin and Lorenzo Casalino and Thomas Rokicki and Ruben Salvador},
  booktitle = {2026: Proceedings of the Microarchitecture Security Conference (uASC '26)},
  series    = {Proceedings of the Microarchitecture Security Conference},
  publisher = {Ruhr University Bochum},
  address   = {Leuven, Belgium},
  year      = {2026},
  month     = feb,
  day       = {3},
}
```
