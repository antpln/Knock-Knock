/**
 * @file main.cpp
 * @brief DRAM Reverse Engineering Tool - Knock-Knock Attack Implementation
 * 
 * This tool implements a timing-based attack to reverse engineer DRAM memory controller
 * mappings and bank configurations. It uses row buffer conflicts and timing analysis
 * to understand how physical addresses map to DRAM banks and rows.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "stdio.h"
#include <stdint.h>
#include <assert.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <sched.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdbool.h>
#include <getopt.h>
#include <sys/mman.h>
#include <errno.h>
#include <vector>
#include <algorithm>

#include "utils.h"
#include "rev-mc.h"
#include "full_analysis.h"
#include "pipeline.h"

// Default configuration constants
#define ROUNDS_std      50               // Default number of timing measurement rounds
#define O_FILE_std      "output.csv"     // Default output file for results
#define MEM_SIZE_MB_std 0                // Default memory size: 0 = min(25% of RAM, 8 GiB)
#define MEASUREMENTS_std 100000          // Default number of measurements to perform
#define BITFLIP_ANCHORS  10              // Anchor addresses used by --bitflip


//-----------------------------------------------
//                  GLOBALS



//-----------------------------------------------
/**
 * @brief Prints usage information for the program
 * 
 * Displays all available command-line options and their descriptions,
 * including default values for configurable parameters.
 */
void print_usage() {
    fprintf(stderr, "DRAM Reverse Engineering Tool - Knock-Knock Attack Implementation\n\n");
    fprintf(stderr, "Usage: ./main [OPTIONS]\n\n");
    fprintf(stderr, "Basic Options:\n");
    fprintf(stderr, "  -h, --help                     Show this help message\n");
    fprintf(stderr, "  -v, --verbose                  Verbose output\n");
    fprintf(stderr, "  -c, --cpu <id>                 Pin to this CPU core (default: 3, else first allowed)\n");
    fprintf(stderr, "  --verify-masks <m,m,...>       Check bank masks by timing predicted conflicts (needs --threshold, uses --relative timing)\n");
    fprintf(stderr, "  --full-analysis                Run full automated analysis (default mode)\n");
    fprintf(stderr, "  --legacy-analysis              Run the original v1 analysis instead (for comparison)\n\n");

    fprintf(stderr, "Pipeline (default mode):\n");
    fprintf(stderr, "  --pairs <n>                    Random pairs timed for the bank stage (default: 1000000)\n");
    fprintf(stderr, "  --repeat <n>                   Median of n back-to-back timings per pair (default: 1)\n");
    fprintf(stderr, "  --seed <n>                     Seed for sampling and solving (default: random, printed)\n");
    fprintf(stderr, "  --save <prefix>                Save datasets as <prefix>.banks.csv and <prefix>.rows.csv\n");
    fprintf(stderr, "  --replay <file>                Solve a saved dataset offline (no root, no timing)\n");
    fprintf(stderr, "  --replay-rows <file>           With --replay: also solve a saved row dataset\n");
    fprintf(stderr, "  --skip-rows                    Skip the row stage\n");
    fprintf(stderr, "  --verify-trials <n>            Anchors timed in the verification stage (default: 400)\n");
    fprintf(stderr, "  Exit codes: 0 recovered and verified, 1 usage, 10 environment (root/pagemap/memory),\n");
    fprintf(stderr, "              20 no bank masks, 30 masks failed verification on fresh pairs\n\n");
    
    fprintf(stderr, "Memory Configuration:\n");
    fprintf(stderr, "  -m <MB>                        Memory size in MB (default: 25%% of RAM, at most 8192 MB)\n");
    fprintf(stderr, "  -p <percent>                   Memory size as %% of total (overrides -m)\n");
    fprintf(stderr, "  -d, --delay <us>               Delay in microseconds after each measurement\n");
    fprintf(stderr, "                                 (helps avoid tFAW violations, default: 0)\n\n");
    
    fprintf(stderr, "Threshold Detection Options:\n");
    fprintf(stderr, "  --threshold <cycles>           Fix the conflict threshold (default: chosen by held-out validation)\n");
    fprintf(stderr, "  --threshold-samples <n>        Number of samples for threshold detection (default: 100000)\n");
    fprintf(stderr, "  --threshold-method <m>         Preferred heuristic: legacy (default) or foot; the other is tried if it fails\n");
    fprintf(stderr, "  --parallel                     Time A and B as independent back-to-back loads (for controllers that close idle rows)\n");
    fprintf(stderr, "  --relative                     Time pairs as the excess over a row-hit reference (robust to latency drift)\n");
    fprintf(stderr, "  --threshold-attempts <n>       Max sampling attempts, doubling samples each time (default: 3)\n\n");
    
    fprintf(stderr, "Bank Mask Detection Options:\n");
    fprintf(stderr, "  --bank-conflicts <n>           Target number of conflict samples (default: 5000)\n");
    fprintf(stderr, "  --bank-measurements <n>        Max measurements for bank detection (default: 3000000)\n");
    fprintf(stderr, "  --bank-subsample <n>           Subsample size (default: informative bits + 10; legacy: 1000)\n");
    fprintf(stderr, "  --bank-rounds <n>              Number of subsampling rounds (default: 400; legacy: 35)\n");
    fprintf(stderr, "  --bank-attempts <n>            Max retry attempts if first round fails (default: 3)\n\n");
    
    fprintf(stderr, "Row Mask Detection Options:\n");
    fprintf(stderr, "  --row-pairs <n>                Target number of same-bank pairs (default: 8000)\n");
    fprintf(stderr, "  --row-min-hits <n>             Minimum hit samples required (default: 1000)\n");
    fprintf(stderr, "  --row-min-conflicts <n>        Minimum conflict samples required (default: 1000)\n");
    fprintf(stderr, "  --row-max-attempts <n>         Max attempts for row sampling (default: 2400000)\n\n");
    
    fprintf(stderr, "Advanced Options:\n");
    fprintf(stderr, "  --force-multiple-rounds        Force multiple detection rounds even if first succeeds\n\n");
    
    fprintf(stderr, "Output Options (legacy):\n");
    fprintf(stderr, "  -o <file>                      Output file for measurements (default: %s)\n", O_FILE_std);
    fprintf(stderr, "  -a                             Auto-name output as <hostname>_<size_mb>.csv\n");
    fprintf(stderr, "  --timing                       Run timing measurement mode\n");
    fprintf(stderr, "  --bitflip                      Run mapping bitflip probe\n\n");
    
    fprintf(stderr, "Examples:\n");
    fprintf(stderr, "  # Run with default settings:\n");
    fprintf(stderr, "  sudo ./main --full-analysis\n\n");
    fprintf(stderr, "  # Use 50%% of system memory:\n");
    fprintf(stderr, "  sudo ./main --full-analysis -p 50\n\n");
    fprintf(stderr, "  # Manual threshold and custom bank detection:\n");
    fprintf(stderr, "  sudo ./main --threshold 180\n\n");
    fprintf(stderr, "  # Record, then re-solve offline:\n");
    fprintf(stderr, "  sudo ./main -m 4096 --save run1 && ./main --replay run1.banks.csv --replay-rows run1.rows.csv\n\n");
}

/**
 * @brief Parses a strictly positive integer option value
 *
 * Rejects empty input, trailing garbage, negative numbers and zero, printing an
 * error naming the option on failure.
 */
template <typename T>
static bool parse_positive(const char *arg, const char *what, T *out)
{
    char *end = NULL;
    errno = 0;
    if (arg[0] != '-') {
        unsigned long long v = strtoull(arg, &end, 10);
        if (errno == 0 && end != arg && *end == '\0' && v > 0 && (unsigned long long)(T)v == v) {
            *out = (T)v;
            return true;
        }
    }
    fprintf(stderr, "[ERROR] - Invalid %s: %s\n", what, arg);
    return false;
}

/**
 * @brief Like parse_positive(), but also accepts 0
 */
template <typename T>
static bool parse_nonneg(const char *arg, const char *what, T *out)
{
    if (strcmp(arg, "0") == 0) {
        *out = 0;
        return true;
    }
    return parse_positive(arg, what, out);
}

//-----------------------------------------------
/**
 * @brief Retrieves the total system memory in megabytes
 * 
 * Reads /proc/meminfo to determine the total available system memory.
 * This is used when the user specifies memory size as a percentage
 * instead of an absolute value.
 * 
 * @return Total system memory in megabytes
 * @note Exits the program if unable to read or parse /proc/meminfo
 */
size_t get_total_memory_mb() {
    FILE *meminfo = fopen("/proc/meminfo", "r");
    if (meminfo == NULL) {
        fprintf(stderr, "[ERROR] - Unable to read /proc/meminfo\n");
        exit(1);
    }
    
    char line[256];
    size_t total_kb = 0;
    
    // Parse the MemTotal line from /proc/meminfo
    while (fgets(line, sizeof(line), meminfo)) {
        if (sscanf(line, "MemTotal: %zu kB", &total_kb) == 1) {
            break;
        }
    }
    
    fclose(meminfo);
    
    if (total_kb == 0) {
        fprintf(stderr, "[ERROR] - Unable to parse total memory from /proc/meminfo\n");
        exit(1);
    }
    
    // Convert KB to MB
    return total_kb / 1024;
}

//-----------------------------------------------
/**
 * @brief Chooses the CPU core to pin to when --cpu is not given
 *
 * Prefers core 3 (historical default), else the first core in the allowed set.
 */
int default_core()
{
    // Prefer core 3 (historical default) but fall back to the first CPU we may run on
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return 3;
    }
    if (CPU_ISSET(3, &allowed)) {
        return 3;
    }
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, &allowed)) {
            return i;
        }
    }
    return 0;
}

/**
 * @brief Pins the current process to a specific CPU core
 * 
 * Uses CPU affinity to ensure consistent timing measurements by
 * preventing the process from migrating between cores during execution.
 * This is crucial for accurate timing analysis in reverse engineering.
 * 
 * @param core_id The CPU core ID to pin the process to
 * @note Exits the program if unable to set CPU affinity
 */
void pin_to_core(int core_id)
{
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);

    pid_t pid = getpid(); // Get current process ID

    if (sched_setaffinity(pid, sizeof(cpu_set_t), &cpuset) != 0) {
        perror("sched_setaffinity");
        exit(EXIT_FAILURE);
    }
    else {
        fprintf(stderr, "[ LOG ] - Pinned to core %d\n", core_id);
    }
}

/**
 * @brief Generates an output filename based on hostname and memory size
 * 
 * Creates a filename in the format "<hostname>_<size_in_mb>.csv" by
 * reading the system hostname and using the specified memory size.
 * 
 * @param mem_size_mb Memory size in megabytes to include in filename
 * @return Allocated string containing the generated filename (must be freed by caller)
 * @note Exits the program if unable to get hostname or allocate memory
 */
char* generate_auto_filename(size_t mem_size_mb) {
    char hostname[256];
    
    // Get the system hostname
    if (gethostname(hostname, sizeof(hostname)) != 0) {
        fprintf(stderr, "[ERROR] - Unable to get hostname\n");
        exit(1);
    }
    
    // Calculate required buffer size for the filename
    // Format: "<hostname>_<size_in_mb>.csv"
    size_t filename_len = strlen(hostname) + 32; // Extra space for size and extension
    char* filename = (char*) malloc(filename_len);
    
    if (filename == NULL) {
        fprintf(stderr, "[ERROR] - Unable to allocate memory for filename\n");
        exit(1);
    }
    
    // Generate the filename
    snprintf(filename, filename_len, "data/%s_%zu.csv", hostname, mem_size_mb);
    
    return filename;
}

/**
 * @brief Main entry point for the DRAM reverse engineering tool
 * 
 * Parses command-line arguments and executes either timing measurements
 * or bitflip probing to analyze DRAM memory controller behavior.
 * 
 * @param argc Number of command-line arguments
 * @param argv Array of command-line argument strings
 * @return 0 on success, 1 on error
 */
int main(int argc, char** argv) {

    // Configuration variables with default values
    uint64_t    flags       = 0ULL;              // Control flags for memory allocation
    size_t      rounds      = ROUNDS_std;        // Number of timing measurement rounds
    char*       o_file      = (char*) O_FILE_std; // Output file path
    size_t      mem_size_mb = MEM_SIZE_MB_std;   // Memory size in megabytes
    bool        run_timing = false;              // Whether to run timing measurements
    bool        bank_subsample_set = false;      // --bank-subsample given
    bool        bank_rounds_set = false;         // --bank-rounds given
    bool        row_pairs_set = false;           // --row-pairs given
    std::vector<uint64_t> verify_list;           // Bank masks to check (--verify-masks)
    bool        run_bitflip = false;             // Whether to run bitflip analysis
    size_t      measurements = MEASUREMENTS_std;  // Number of measurements to perform
    double      mem_percent = 0.0;               // Memory size as percentage of total
    bool        mem_size_set = false;            // -m given explicitly
    bool        use_percentage = false;          // Flag to use percentage instead of fixed size
    bool        auto_name = false;               // Flag to auto-generate filename based on hostname and size
    int         core_id   = -1;                 // CPU to pin to (-1: auto)
    unsigned int delay_us = 0;                   // Delay in us after pair measurement for tFAW
    bool        legacy = false;                  // --legacy-analysis
    PipelineConfig pcfg;                         // New pipeline configuration

    // Analysis configuration with defaults
    AnalysisConfig analysis_config;

    // Set default flags for memory population and verbose output
    flags |= F_POPULATE;
    flags |= F_VERBOSE;

    // Parse command-line arguments
    while (1) {
        int option_index = 0;
        static struct option long_options[] =
            {
              {"timing", no_argument, 0, '1'},    // Enable timing measurement mode
              {"bitflip", no_argument, 0, '2'},   // Enable bitflip probing mode
              {"full-analysis", no_argument, 0, '3'}, // Enable full analysis mode
              {"delay", required_argument, 0, 'd'},
              {"help", no_argument, 0, 'h'},
              {"verbose", no_argument, 0, 'v'},
              {"cpu", required_argument, 0, 'c'},
              // Threshold options
              {"threshold", required_argument, 0, 1000},
              {"threshold-samples", required_argument, 0, 1001},
              {"threshold-method", required_argument, 0, 1002},
              {"threshold-attempts", required_argument, 0, 1003},
              {"relative", no_argument, 0, 1005},
              {"parallel", no_argument, 0, 1006},
              {"verify-masks", required_argument, 0, 1042},
              // Bank mask options
              {"bank-conflicts", required_argument, 0, 1010},
              {"bank-measurements", required_argument, 0, 1011},
              {"bank-subsample", required_argument, 0, 1012},
              {"bank-rounds", required_argument, 0, 1013},
              {"bank-attempts", required_argument, 0, 1014},
              // Row mask options
              {"row-pairs", required_argument, 0, 1020},
              {"row-min-hits", required_argument, 0, 1021},
              {"row-min-conflicts", required_argument, 0, 1022},
              {"row-max-attempts", required_argument, 0, 1023},
              // Advanced options
              {"force-multiple-rounds", no_argument, 0, 1030},
              {"legacy-analysis", no_argument, 0, 1050},
              {"pairs", required_argument, 0, 1051},
              {"repeat", required_argument, 0, 1052},
              {"seed", required_argument, 0, 1053},
              {"save", required_argument, 0, 1054},
              {"replay", required_argument, 0, 1055},
              {"replay-rows", required_argument, 0, 1056},
              {"skip-rows", no_argument, 0, 1057},
              {"verify-trials", required_argument, 0, 1058},
              {0, 0, 0, 0}
            };
        int arg = getopt_long(argc, argv, "o:hvm:r:n:p:ad:c:",
                              long_options, &option_index);

        if (arg == -1)
            break;

        switch(arg) {
            case '1': // Handle --timing
                run_timing = true;
                break;
            case '2': // Handle --bitflip
                run_bitflip = true;
                break;
            case '3': // Handle --full-analysis (the default mode)
                break;
            case 'o': // Output file specification
                o_file = strdup(optarg);
                if (o_file == NULL) {
                    perror("strdup");
                    return 1;
                }
                flags |= F_EXPORT;
                break;
            case 'a': // Auto-generate filename
                auto_name = true;
                flags |= F_EXPORT;
                break;
            case 'm': // Memory size in MB
                if (!parse_positive(optarg, "memory size", &mem_size_mb)) return 1;
                mem_size_set = true;
                break;
            case 'r': // Number of timing rounds
                if (!parse_positive(optarg, "number of rounds", &rounds)) return 1;
                break;
            case 'n': // Number of measurements
                if (!parse_positive(optarg, "number of measurements", &measurements)) return 1;
                break;
            case 'p': // Memory size as percentage
                {
                    char *end = NULL;
                    errno = 0;
                    mem_percent = strtod(optarg, &end);
                    if (errno != 0 || end == optarg || *end != '\0') mem_percent = 0.0;
                }
                if (!(mem_percent > 0.0 && mem_percent <= 100.0)) {  // also rejects NaN
                    fprintf(stderr, "[ERROR] - Invalid memory percentage: %s (must be between 0 and 100)\n", optarg);
                    return 1;
                }
                use_percentage = true;
                break;
            case 'd': // Delay in us
                if (!parse_nonneg(optarg, "delay", &delay_us)) return 1;
                break;
            
            // Threshold detection options
            case 1000: // --threshold
                if (!parse_positive(optarg, "threshold", &analysis_config.manual_threshold)) return 1;
                break;
            case 1001: // --threshold-samples
                if (!parse_positive(optarg, "threshold samples", &analysis_config.threshold_samples)) return 1;
                break;
            
            case 1002: // --threshold-method
                if (strcmp(optarg, "legacy") == 0) {
                    analysis_config.threshold_method = ThresholdMethod::Legacy;
                } else if (strcmp(optarg, "foot") == 0) {
                    analysis_config.threshold_method = ThresholdMethod::Foot;
                } else {
                    fprintf(stderr, "[ERROR] - Invalid threshold method: %s (use legacy or foot)\n", optarg);
                    return 1;
                }
                break;

            case 1003: // --threshold-attempts
                if (!parse_positive(optarg, "threshold attempts", &analysis_config.threshold_attempts)) return 1;
                break;

            case 1042: { // --verify-masks 0xMASK,0xMASK,...
                char *list = strdup(optarg), *save = NULL;
                for (char *tok = strtok_r(list, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
                    char *end = NULL;
                    unsigned long long m = strtoull(tok, &end, 0);
                    if (end == tok || *end != '\0' || m == 0) {
                        fprintf(stderr, "[ERROR] - Invalid mask: %s\n", tok);
                        return 1;
                    }
                    verify_list.push_back(m);
                }
                free(list);
                break;
            }
            case 1005: // --relative
                analysis_config.relative_timing = true;
                break;
            case 1006: // --parallel
                g_parallel_timing = true;
                break;

            // Bank mask options
            case 1010: // --bank-conflicts
                if (!parse_positive(optarg, "bank conflicts", &analysis_config.bank_target_conflicts)) return 1;
                break;
            case 1011: // --bank-measurements
                if (!parse_positive(optarg, "bank measurements", &analysis_config.bank_max_measurements)) return 1;
                break;
            case 1012: // --bank-subsample
                if (!parse_positive(optarg, "bank subsample size", &analysis_config.bank_subsample_size)) return 1;
                bank_subsample_set = true;
                break;
            case 1013: // --bank-rounds
                if (!parse_positive(optarg, "bank rounds", &analysis_config.bank_repeat_rounds)) return 1;
                bank_rounds_set = true;
                break;
            case 1014: // --bank-attempts
                if (!parse_positive(optarg, "bank attempts", &analysis_config.bank_max_attempts)) return 1;
                break;
            
            // Row mask options
            case 1020: // --row-pairs
                if (!parse_positive(optarg, "row pairs", &analysis_config.row_target_pairs)) return 1;
                row_pairs_set = true;
                break;
            case 1021: // --row-min-hits
                if (!parse_positive(optarg, "row min hits", &analysis_config.row_min_hits)) return 1;
                break;
            case 1022: // --row-min-conflicts
                if (!parse_positive(optarg, "row min conflicts", &analysis_config.row_min_conflicts)) return 1;
                break;
            case 1023: // --row-max-attempts
                if (!parse_positive(optarg, "row max attempts", &analysis_config.row_max_attempts)) return 1;
                break;
            
            // Advanced options
            case 1030: // --force-multiple-rounds
                analysis_config.force_multiple_rounds = true;
                break;
            
            case 1050: legacy = true; break;
            case 1051: if (!parse_positive(optarg, "pairs", &pcfg.pairs)) return 1; break;
            case 1052: if (!parse_positive(optarg, "repeat", &pcfg.repeat)) return 1; break;
            case 1053: if (!parse_positive(optarg, "seed", &pcfg.seed)) return 1; break;
            case 1054: pcfg.save_prefix = optarg; break;
            case 1055: pcfg.replay_banks = optarg; break;
            case 1056: pcfg.replay_rows = optarg; break;
            case 1057: pcfg.skip_rows = true; break;
            case 1058: if (!parse_positive(optarg, "verify trials", &pcfg.verify_trials)) return 1; break;
            case 'c': // CPU core to pin to
                if (!parse_nonneg(optarg, "CPU core", &core_id)) return 1;
                break;
            case 'v':
                flags |= F_VERBOSE;
                break;
            case 'h':
                print_usage();
                return 0;
            default:
                print_usage();
                return EXIT_USAGE;
        }
    }
    
    if (use_percentage && mem_size_set) {
        fprintf(stderr, "[ERROR] - Cannot specify both -m and -p options simultaneously\n");
        return 1;
    }

    // New-pipeline settings shared by hardware and replay runs
    pcfg.delay_us = delay_us;
    pcfg.relative = analysis_config.relative_timing;
    pcfg.sweep.fixed_threshold = analysis_config.manual_threshold;
    if (bank_subsample_set) pcfg.sweep.solve.subsample = analysis_config.bank_subsample_size;
    if (bank_rounds_set) pcfg.sweep.solve.rounds = analysis_config.bank_repeat_rounds;
    if (row_pairs_set)
        pcfg.row_pairs = analysis_config.row_target_pairs;

    if (!pcfg.replay_banks.empty()) {
        return run_replay(pcfg);
    }
    if (!pcfg.replay_rows.empty()) {
        fprintf(stderr, "[ERROR] - --replay-rows needs --replay\n");
        return 1;
    }

    // Ensure running as root to access /proc/self/pagemap (checked after parsing so --help works)
    if(geteuid() != 0) {
    	fprintf(stderr, "[ERROR] - You need to run as root to access pagemap!\n");
	return EXIT_ENVIRONMENT;
    }


    // Prevent the kernel from swapping out our memory to ensure consistent timing
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall");
        return 1;
    }

    // Relative timing leaves about 1% misclassified rows, so exact solves over big subsamples never
    // succeed; small subsamples with many rounds do, and the candidates are validated afterwards.
    if (legacy && analysis_config.relative_timing) {
        if (!bank_subsample_set) analysis_config.bank_subsample_size = 40;
        if (!bank_rounds_set) analysis_config.bank_repeat_rounds = 400;
    }

    pin_to_core(core_id >= 0 ? core_id : default_core());

    // Check for conflicting options
    if (auto_name && flags & F_EXPORT && o_file != (char*) O_FILE_std) {
        fprintf(stderr, "[ERROR] - Cannot specify both -o and -a options simultaneously\n");
        return 1;
    }
    
    // Calculate final memory size based on user input
    size_t m_size;
    if (use_percentage) {
        // Use percentage of total system memory
        size_t total_mem_mb = get_total_memory_mb();
        mem_size_mb = (size_t)(total_mem_mb * mem_percent / 100.0);
        if (mem_size_mb == 0) {
            fprintf(stderr, "[ERROR] - %.1f%% of %zu MB rounds down to 0 MB\n", mem_percent, total_mem_mb);
            return 1;
        }
        printf("[ LOG ] - Using %.1f%% of total memory (%zu MB out of %zu MB)\n", 
               mem_percent, mem_size_mb, total_mem_mb);
        m_size = MB(mem_size_mb);
    } else {
        // Use fixed memory size
        if (mem_size_mb == 0) {
            mem_size_mb = std::min<size_t>(get_total_memory_mb() / 4, 8192);
        }
        m_size = MB(mem_size_mb);
        printf("[ LOG ] - Using fixed memory size: %zu MB\n", mem_size_mb);
    }
    
    // Generate auto filename if requested
    if (auto_name) {
        o_file = generate_auto_filename(mem_size_mb);
        printf("[ LOG ] - Auto-generated output filename: %s\n", o_file);
    }
    
    if (!verify_list.empty()) {
        if (analysis_config.manual_threshold == 0) {
            fprintf(stderr, "[ERROR] - --verify-masks needs --threshold (excess over the row-hit reference, in cycles)\n");
            return 1;
        }
        mem_buff_t mem = { .buffer = NULL, .size = m_size, .flags = flags };
        if (alloc_buffer(&mem) != 0) {
            fprintf(stderr, "[ERROR] - Buffer allocation failed.\n");
            return 1;
        }
        const bool passed = verify_masks(verify_list, rounds, mem.buffer, mem.size,
                                         analysis_config.manual_threshold);
        free_buffer(&mem);
        return passed ? 0 : 1;
    }

    // Execute the selected mode (full analysis is the default)
    if (run_timing || run_bitflip) {
        // The legacy modes write into data/
        if (mkdir("data", 0755) != 0 && errno != EEXIST) {
            perror("mkdir data");
            return 1;
        }
        if (run_timing) {
            timing_measurement(rounds, m_size, o_file, flags, measurements);
        }
        if (run_bitflip) {
            mapping_bitflip_probe(m_size, rounds, flags, BITFLIP_ANCHORS);
        }
    } else if (legacy) {
        FullAnalysis analysis(m_size, delay_us, analysis_config);
        analysis.run();
    } else {
        pcfg.mem_size = m_size;
        const int code = run_pipeline(pcfg);
        if (o_file != (char*) O_FILE_std) free(o_file);
        return code;
    }

    // Clean up allocated memory
    if (o_file != (char*) O_FILE_std) {
        free(o_file);
    }

    return 0;
}
