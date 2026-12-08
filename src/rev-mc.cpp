/**
 * @file rev-mc.cpp
 * @brief DRAM Memory Controller Reverse Engineering Implementation
 * 
 * This file implements the core algorithms for reverse engineering DRAM
 * memory controller mappings using timing-based side-channel attacks.
 * It includes both timing measurement and bitflip analysis techniques.
 */

#include <stdbool.h>
#include <time.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <assert.h>
#include <string.h>

#include <vector>
#include <algorithm>
#include <random>

#include "rev-mc.h"

#ifdef __aarch64__
/**
 * @brief Read ARM64 performance counter (cycle counter)
 * 
 * Reads the Performance Monitors Cycle Count Register (PMCCNTR_EL0)
 * which provides high-resolution cycle counting for timing measurements.
 * 
 * @return Current cycle count
 */
static inline uint64_t read_pmccntr(void)
{
    uint64_t val;
    asm volatile("mrs %0, pmccntr_el0" : "=r"(val));
    return val;
}
#endif



bool g_parallel_timing = false;

#ifdef __powerpc64__
static uint64_t measure_pair_parallel(volatile void*, volatile void*)
{
    fprintf(stderr, "--parallel is not supported on POWER\n");
    exit(EXIT_FAILURE);
}
#else
static inline uint64_t cycles(void)
{
#ifdef __aarch64__
    return read_pmccntr();
#else
    return rdtsc();
#endif
}

/**
 * Times p1 and p2 together as two independent back-to-back loads (--parallel). A controller that closes
 * a row once no request for it is queued never shows a conflict on a dependent
 * p1 -> p2 chain, but does when p2 is already queued while p1 is served.
 */
static uint64_t measure_pair_parallel(volatile void* p1, volatile void* p2)
{
    asm volatile("" ::"r"(*(volatile char *)p1), "r"(*(volatile char *)p2));  // warm the TLB
    clflush(p1);
    clflush(p2);
    mfence();
    lfence();
    uint64_t t0 = cycles();
    char a = *(volatile char *)p1;
    char b = *(volatile char *)p2;
    asm volatile("" ::"r"(a), "r"(b));
    mfence();
    lfence();
    return cycles() - t0;
}
#endif

uint64_t measure_one_block_access_time(volatile void* p1, volatile void* p2)
{
    if (g_parallel_timing)
        return measure_pair_parallel(p1, p2);

    uint64_t t0, t1;
    
    #if defined(__aarch64__)
    // Evict both addresses from the cache to eliminate cache effects
    asm volatile("DC CIVAC, %0" ::"r"(p1));  // Clean & invalidate p1
    asm volatile("DC CIVAC, %0" ::"r"(p2));  // Clean & invalidate p2

    // Memory barriers to ensure cache operations complete
    asm volatile("DSB SY");  // Data synchronization barrier
    asm volatile("ISB");
    asm volatile("NOP; NOP; NOP; NOP; NOP; NOP; NOP; NOP; NOP; NOP");
    // Access p1 to open its row
    volatile char val = *(volatile char *)p1;

    // Conditional branch to prevent OoO speculation
    if (val == 0xAB)
    {
        asm volatile("nop" ::: "memory");
    }

    // Create a fake dependency on val, but don't change the address
    // this allows to avoid speculative load of p2
    uintptr_t safe_ptr;
    asm volatile(
        "add %0, %1, #0\n\t"
        "eor %0, %0, %2\n\t"
        "eor %0, %0, %2\n\t"
        : "=&r"(safe_ptr)
        : "r"(p2), "r"(val)
        : "memory");
    volatile void *safe_p2 = (void *)safe_ptr;

    asm volatile("NOP; NOP; NOP; NOP; NOP; NOP; NOP; NOP; NOP; NOP");

    // Time access to actual p2
    asm volatile("DSB SY");
    asm volatile("ISB");
    asm volatile("mrs %0, pmccntr_el0" : "=r"(t0)); // Time start
    val = *(volatile char *)safe_p2;
    asm volatile("DSB SY");
    asm volatile("ISB");
    asm volatile("mrs %0, pmccntr_el0" : "=r"(t1)); // Time end

    return t1 - t0;

    #elif defined(__powerpc64__)
    /* 1.  Evict p1 / p2 from the data cache */
    asm volatile("dcbf 0,%0" :: "r"(p1) : "memory");
    asm volatile("dcbf 0,%0" :: "r"(p2) : "memory");

    /* 2.  Make the write-backs globally visible */
    asm volatile("sync");            /* full-barrier for all threads */

    /* 3.  Give the cache machinery a couple of cycles */
    asm volatile("nop; nop; nop; nop; nop; nop; nop; nop; nop; nop");

    /* 4.  Touch p1 so its row is open (RowHammer-style pattern) */
    volatile char val = *(volatile char *)p1;

    /* 5.  Prevent OoO speculation from pulling-in p2 early      */
    if (val == 0xAB)                 /* dummy data-dependent branch */
        asm volatile("nop" ::: "memory");

    asm volatile("nop; nop; nop; nop; nop; nop; nop; nop; nop; nop");

    /* 6-7.  Time the access to p2 ********************************/

    asm volatile("sync");            /* drain prior writes/reads   */
    asm volatile("isync");           /* serialise the pipeline     */
    t0 = __builtin_ppc_get_timebase();   /* TIME-START (64-bit)   */

    val = *(volatile char *)p2;     /*   >>> load p2 <<<     */

    asm volatile("sync");
    asm volatile("isync");
    t1 = __builtin_ppc_get_timebase();   /* TIME-END              */

    return t1 - t0;

    #elif defined(__riscv)
    // Touch both lines first: small TLBs would otherwise miss on nearly every random pair, and
    // the page walk reads memory between the timed accesses. The flushes before the touch cache
    // the physical addresses, so the system call this may take happens before the touch.
    clflush(p1);
    clflush(p2);
    (void)*(volatile char *)p1;
    (void)*(volatile char *)p2;
    clflush(p1);
    clflush(p2);
    mfence();
    (void)*(volatile char *)p1;
    mfence();
    t0 = rdtsc();
    (void)*(volatile char *)p2;
    mfence();
    t1 = rdtsc();
    return t1 - t0;

    #else // Default to x86
    asm volatile("clflush (%0)" ::"r"(p1));
    asm volatile("clflush (%0)" ::"r"(p2));
    asm volatile("mfence"); // Ensure all cache flushes are complete
    asm volatile("lfence");
    
    (void)*(volatile char *)p1;
    asm volatile("mfence"); // Ensure the load is complete before timing
    asm volatile("lfence");
    t0 = rdtsc(); // Time start
    (void)*(volatile char *)p2;
    asm volatile("mfence"); // Ensure the load is complete before timing
    asm volatile("lfence");
    t1 = rdtscp(); // Time end with serialization

    return t1 - t0;
    #endif
}

/**
 * @brief Measures access time between two memory addresses with high precision
 * 
 * This function implements the core timing attack for detecting DRAM row buffer
 * conflicts. It first accesses address a1 (row opener), then measures the time
 * to access a2 (victim). If both addresses are in the same DRAM row, a2 will
 * be faster (row buffer hit). If in different rows, a2 will be slower (row buffer miss).
 * 
 * The implementation includes several anti-speculation techniques:
 * - Cache line eviction to eliminate cache effects
 * - Memory barriers to prevent out-of-order execution
 * - Fake dependency creation to prevent speculative loads
 * 
 * @param a1 First address to access (row opener)
 * @param a2 Second address to measure timing for (victim)
 * @param rounds Number of measurements to perform for statistical reliability
 * @return Median access time in CPU cycles
 */
uint64_t time_tuple(volatile char *a1, volatile char *a2, size_t rounds)
{
    std::vector<uint64_t> times;
    times.reserve(rounds);
    
    for (size_t i = 0; i < rounds; i++)
    {
        times.push_back(measure_one_block_access_time(a1, a2));
    }
    std::sort(times.begin(), times.end());
    uint64_t median_time = times[times.size() / 2];
    return median_time;
}


/**
 * @brief Generates a random address within the allocated memory buffer
 * 
 * Selects a random byte offset within the memory buffer to use for
 * timing measurements, ensuring uniform sampling across the address space.
 * 
 * @param base Base address of the memory buffer
 * @param m_size Size of the memory buffer in bytes
 * @return Random address within the buffer bounds
 */
char *get_rnd_addr(char *base, size_t m_size)
{
    // rand() only yields 31 bits, which would never reach high offsets of large buffers
    static std::mt19937_64 rng{std::random_device{}()};
    uint64_t random_offset = std::uniform_int_distribution<uint64_t>(0, m_size - 1)(rng);

    return base + random_offset;
}

/**
 * @brief Structure for mapping physical frame numbers to virtual addresses
 * 
 * Used to maintain a mapping between physical page frame numbers (PFNs)
 * and their corresponding virtual addresses for efficient address translation.
 */
typedef struct
{
    uint64_t pfn;  // Physical Frame Number (page-aligned)
    uint64_t va;   // Virtual Address (page-aligned)
} pfn_va_t;

//----------------------------------------------------------
/**
 * @brief Extracts the Physical Frame Number from a pagemap entry
 * 
 * Extracts the PFN from a /proc/self/pagemap entry by masking out
 * the control bits, leaving only the frame number.
 * 
 * @param entry Raw pagemap entry from /proc/self/pagemap
 * @return Physical Frame Number
 */
uint64_t get_pfn(uint64_t entry)
{
    return ((entry) & 0x3fffffffffffff);
}

//----------------------------------------------------------
/**
 * @brief Converts a virtual address to its physical address
 * 
 * Uses /proc/self/pagemap to translate a virtual address to its corresponding
 * physical address, essential for analyzing DRAM address mappings.
 * 
 * @param v_addr Virtual address to translate
 * @return Corresponding physical address
 */
uint64_t get_phys_addr(uint64_t v_addr)
{
    static int fd = -1;
    if (fd < 0) {
        fd = open("/proc/self/pagemap", O_RDONLY);
        if (fd < 0) {
            perror("[ERROR] open /proc/self/pagemap");
            exit(EXIT_FAILURE);
        }
    }

    uint64_t entry;
    long page_sz    = sysconf(_SC_PAGESIZE);          /* 4096 or 65536   */
    int  page_shift = __builtin_ctzl(page_sz);        /* 12 or 16        */

    uint64_t offset = (v_addr >> page_shift) * 8;     /* correct seek    */

    if (pread(fd, &entry, sizeof(entry), offset) != (ssize_t)sizeof(entry)) {
        perror("[ERROR] pagemap read");
        exit(EXIT_FAILURE);
    }
    if (!(entry & (1ULL << 63))) {
        fprintf(stderr, "[ERROR] page for VA 0x%lx is not present\n", v_addr);
        exit(EXIT_FAILURE);
    }

    uint64_t pfn = entry & ((1ULL << 55) - 1);        /* bits 0-54       */
    if (pfn == 0) {
        fprintf(stderr, "[ERROR] pagemap returned PFN 0 (need root / CAP_SYS_ADMIN)\n");
        exit(EXIT_FAILURE);
    }

    return (pfn << page_shift) | (v_addr & (page_sz - 1));
}


/**
 * @brief Converts a physical address to a virtual address using a PFN-to-VA map
 * 
 * Performs reverse address translation from physical to virtual address
 * using a pre-built mapping table.
 * 
 * @param pa Physical address to convert
 * @param map PFN-to-VA mapping table
 * @param n Number of entries in the mapping table
 * @return Corresponding virtual address, or NULL if not found
 */
void *pa_to_va(uint64_t pa, pfn_va_t *map, size_t n)
{
    uint64_t pfn = pa >> 12;     // Extract PFN from physical address
    uint64_t off = pa & 0xFFF;   // Extract page offset

    /* Linear search is fine for <= a few thousand pages */
    for (size_t i = 0; i < n; ++i)
        if (map[i].pfn == pfn)
            return (void *)(map[i].va + off);

    return NULL; /* PFN not found or table stale */
}

//----------------------------------------------------------
/**
 * @brief Creates an address tuple linking virtual and physical addresses
 * 
 * Convenience function to create an addr_tuple structure containing
 * both the virtual address and its corresponding physical address.
 * 
 * @param v_addr Virtual address
 * @return addr_tuple structure with virtual and physical addresses
 */
addr_tuple gen_addr_tuple(char *v_addr)
{
    return (addr_tuple){v_addr, get_phys_addr((uint64_t)v_addr)};
}

/**
 * @brief Performs comprehensive timing measurements for DRAM analysis
 * 
 * This function conducts a systematic timing analysis by:
 * 1. Allocating a large memory buffer with scattered physical addresses
 * 2. Performing thousands of timing measurements between random address pairs
 * 3. Recording timing data along with physical addresses for analysis
 * 4. Saving results to CSV for post-processing and visualization
 * 
 * The timing data reveals patterns in DRAM row buffer behavior, allowing
 * reverse engineering of memory controller address mapping functions.
 * 
 * @param rounds Number of timing measurements per address pair
 * @param m_size Size of memory buffer to allocate in bytes
 * @param o_file Output file path (if NULL or empty, uses default naming)
 * @param flags Memory allocation control flags
 * @param measurements Total number of address pairs to measure
 */
void timing_measurement(size_t rounds, size_t m_size, char *o_file, uint64_t flags, size_t measurements)
{
    // Determine the output filename
    char log_file_name[256];
    if (o_file != NULL && strlen(o_file) > 0) {
        // Use the provided filename
        snprintf(log_file_name, sizeof(log_file_name), "%s", o_file);
    } else {
        // Create a default log file named with the memory size for organization
        snprintf(log_file_name, sizeof(log_file_name), "data/access_module_%ld.csv", m_size / 1024 / 1024);
    }

    FILE *log_file = fopen(log_file_name, "w");
    if (log_file == NULL)
    {
        fprintf(stderr, "[ERROR] - Unable to create log file: %s\n", log_file_name);
        exit(1);
    }
    // CSV header: physical addresses, timing, virtual addresses
    fprintf(log_file, "a1,a2,elapsed_cycles,v_a1,v_a2\n");

    // Initialize memory buffer structure
    mem_buff_t mem = {
        .buffer = NULL,
        .size = m_size,
        .flags = flags,
    };

    // Allocate the memory buffer with scattered physical pages
    if (alloc_buffer(&mem) != 0) {
        fprintf(stderr, "[ERROR] - Buffer allocation failed.\n");
        exit(1);
    }

    // Each outer iteration draws a fresh anchor and 50 partners. The 10 repeats of a pair are
    // spread over 10 passes through the partners, so they are spaced in time and a burst of
    // misreads cannot make all of them agree.
    for (size_t i = 0; i < measurements; i++)
    {
        addr_tuple tp = gen_addr_tuple(get_rnd_addr(mem.buffer, mem.size));
        addr_tuple partners[50];
        for (int j = 0; j < 50; j++) {
            partners[j] = gen_addr_tuple(get_rnd_addr(mem.buffer, mem.size));
        }
        for (int k = 0; k < 10; k++)
        {
            for (int j = 0; j < 50; j++)
            {
                const addr_tuple &tmp = partners[j];
                const uint64_t time = time_tuple((volatile char *)tmp.v_addr, (volatile char *)tp.v_addr, rounds);
                // Log: physical addr1, physical addr2, timing, virtual addr1, virtual addr2
                fprintf(log_file, "%lx,%lx,%ld, %lx, %lx\n",
                        (uint64_t)tp.p_addr, (uint64_t)tmp.p_addr, time,
                        (uint64_t)tp.v_addr, (uint64_t)tmp.v_addr);
            }
        }

        // Progress reporting every 100 measurements
        if (i % 100 == 0)
        {
            printf("Measurement %ld out of %ld for memory size %ld\n", i, measurements, m_size);
        }
    }
    printf("Results saved to %s\n", log_file_name);
    fclose(log_file);
    free_buffer(&mem);
}





/**
 * @brief Builds a mapping table from physical frame numbers to virtual addresses
 * 
 * Creates a lookup table that maps each physical page frame number (PFN) in
 * the allocated buffer to its corresponding virtual address. This is essential
 * for the bitflip analysis to convert between physical and virtual addresses.
 * 
 * @param buf Base virtual address of the memory buffer
 * @param bytes Size of the memory buffer in bytes
 * @param out_n Output parameter: number of entries in the mapping table
 * @return Pointer to the PFN-to-VA mapping table
 */
pfn_va_t *build_pfn_map(void *buf, size_t bytes, size_t *out_n)
{
    // Open pagemap file for address translation
    int pg = open("/proc/self/pagemap", O_RDONLY);
    assert(pg >= 0);

    size_t pages = bytes >> 12;                 /* 4 KiB pages   */
    pfn_va_t *map = (pfn_va_t *)calloc(pages, sizeof *map); /* dense vector  */

    // Build mapping for each page in the buffer
    for (size_t i = 0; i < pages; ++i)
    {
        uint64_t va = (uint64_t)buf + (i << 12);  // Calculate virtual address
        uint64_t entry;
        
        // Read pagemap entry for this virtual address
        if (pread(pg, &entry, sizeof entry, (va >> 12) * 8) != sizeof(entry))
        {
            perror("Failed to read entry from pagemap");
            exit(EXIT_FAILURE);
        }
        
        // Extract PFN and store in mapping table
        uint64_t pfn = entry & ((1ULL << 55) - 1);
        map[i].pfn = pfn;
        map[i].va = va & ~0xFFFULL;  // Page-aligned virtual address
    }
    close(pg);
    *out_n = pages;
    return map;
}

/**
 * @brief Probes DRAM bank mappings using systematic bit manipulation
 * 
 * This function implements a sophisticated bitflip analysis to reverse engineer
 * the memory controller's bank mapping function. It works by:
 * 
 * 1. Selecting anchor addresses at random locations in physical memory
 * 2. Systematically flipping individual bits and bit combinations in physical addresses
 * 3. Measuring timing differences between anchor and modified addresses
 * 4. Recording patterns that indicate same-bank vs. different-bank relationships
 * 
 * The analysis focuses on bits that are likely to control bank selection,
 * including common bank bits and their combinations. Same-bank addresses
 * will show faster access times due to row buffer locality effects.
 * 
 * @param m_size Size of memory buffer to allocate for analysis
 * @param rounds Number of timing measurements per address pair
 * @param flags Memory allocation control flags
 * @param num_anchors Number of anchor addresses to test from
 */
void mapping_bitflip_probe(size_t m_size, size_t rounds, size_t flags, int num_anchors) {
    printf("=== DRAM Bank XOR Mapping: Same-Row Bank Probing ===\n");

    // Create output file for bitflip analysis results
    char log_file_name[64];
    snprintf(log_file_name, sizeof(log_file_name), "data/bitflip_probe_%lu.csv", m_size / (1024 * 1024));
    FILE *log_file = fopen(log_file_name, "w");
    if (!log_file) {
        fprintf(stderr, "[ERROR] - Could not create log file.\n");
        exit(1);
    }
    // CSV header for bitflip analysis data
    fprintf(log_file, "anchor_va,a1,delta,probe_va,a2,elapsed_cycles\n");

    // Allocate memory buffer for analysis
    mem_buff_t mem = {
        .buffer = NULL,
        .size = m_size,
        .flags = flags,
    };
    if (alloc_buffer(&mem) != 0) {
        fprintf(stderr, "[ERROR] - Buffer allocation failed.\n");
        exit(1);
    }

    // Build PFN-to-VA mapping table for address translation
    size_t pfn_map_size;
    pfn_va_t *pfn_map = build_pfn_map(mem.buffer, mem.size, &pfn_map_size);
    printf("[LOG] - PFN map built with %zu entries.\n", pfn_map_size);
    if (pfn_map_size == 0) {
        fprintf(stderr, "[ERROR] - PFN map is empty. Exiting.\n");
        fclose(log_file);
        free_buffer(&mem);
        exit(1);
    }

    // Define candidate bank bits to test (covering typical DRAM address ranges)
    const int bank_bits[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43};
    const int n_bank_bits = sizeof(bank_bits)/sizeof(bank_bits[0]);
    const int n_probe_bits = 33; // only the first 33 candidates (bits 1..33) are probed
    assert(n_probe_bits <= n_bank_bits);

    // Test each anchor address
    for (int a_idx = 0; a_idx < num_anchors; a_idx++) {
        // Step 1: pick an anchor address at random.
        char *anchor_va = get_rnd_addr(mem.buffer, mem.size);
        uint64_t anchor_pa = get_phys_addr((uint64_t)anchor_va);
        printf("[anchor %d/%d] VA=%p PA=0x%lx\n", a_idx+1, num_anchors, anchor_va, anchor_pa);

        // Step 2: test single-bit flips and bit-10 combinations.
        for (int b = 0; b < n_probe_bits; b++) {
            int i = bank_bits[b];
            
            // Single bit flip test
            uint64_t delta = (1UL << i);
            uint64_t probe_pa = anchor_pa ^ delta;
            char *probe_va = (char *)pa_to_va(probe_pa, pfn_map, pfn_map_size);
            if (probe_va) {
                uint64_t cyc = time_tuple((volatile char*)probe_va, (volatile char*)anchor_va, rounds);
                fprintf(log_file, "%lx,%lx,%lx,%lx,%lx,%lu\n",
                        (uint64_t)anchor_va, anchor_pa,
                        delta,
                        (uint64_t)probe_va, probe_pa,
                        cyc);
            }
            
            // Bit flip combined with bit 10 (often part of bank selection)
            delta = (1UL << i) ^ (1UL << 10);
            probe_pa = anchor_pa ^ delta;
            probe_va = (char *)pa_to_va(probe_pa, pfn_map, pfn_map_size);
            if (probe_va) {
                uint64_t cyc = time_tuple((volatile char*)probe_va, (volatile char*)anchor_va, rounds);
                fprintf(log_file, "%lx,%lx,%lx,%lx,%lx,%lu\n",
                        (uint64_t)anchor_va, anchor_pa,
                        delta,
                        (uint64_t)probe_va, probe_pa,
                        cyc);
            }
        }

        // Step 3: test two-bit flips and bit-10 combinations.
        for (int bi = 0; bi < n_probe_bits; bi++) {
            for (int bj = 0; bj < bi; bj++) {
                // Two-bit flip pattern
                uint64_t delta = (1UL << bank_bits[bi]) ^ (1UL << bank_bits[bj]);
                
                // Two-bit flip combined with bit 10
                uint64_t delta_with_10 = delta ^ (1UL << 10);

                // Test the two-bit flip
                uint64_t probe_pa = anchor_pa ^ delta;
                char *probe_va = (char *)pa_to_va(probe_pa, pfn_map, pfn_map_size);
                if (probe_va) {
                    uint64_t cyc = time_tuple((volatile char*)probe_va, (volatile char*)anchor_va, rounds);
                    fprintf(log_file, "%lx,%lx,%lx,%lx,%lx,%lu\n",
                            (uint64_t)anchor_va, anchor_pa,
                            delta,
                            (uint64_t)probe_va, probe_pa,
                            cyc);
                }
                
                // Test the two-bit flip combined with bit 10
                probe_pa = anchor_pa ^ delta_with_10;
                probe_va = (char *)pa_to_va(probe_pa, pfn_map, pfn_map_size);
                if (probe_va) {
                    uint64_t cyc = time_tuple((volatile char*)probe_va, (volatile char*)anchor_va, rounds);
                    fprintf(log_file, "%lx,%lx,%lx,%lx,%lx,%lu\n",
                            (uint64_t)anchor_va, anchor_pa,
                            delta_with_10,
                            (uint64_t)probe_va, probe_pa,
                            cyc);
                }
            }
        }
    }

    // Cleanup and completion
    fclose(log_file);
    free_buffer(&mem);
    printf("Bank-probing complete. Data saved to %s\n", log_file_name);
}


/**
 * @brief Busy-waits for the given number of microseconds
 *
 * Sleeping would let the core drop to a low-power state and skew the next measurement.
 */
static void spin_us(long us)
{
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    do {
        clock_gettime(CLOCK_MONOTONIC, &now);
    } while ((now.tv_sec - start.tv_sec) * 1000000L + (now.tv_nsec - start.tv_nsec) / 1000L < us);
}

#define CONFIRM_REPEATS 3     // Extra measurements of a suspected conflict
#define CONFIRM_GAP_US  300   // Spacing between them

uint64_t time_excess(volatile char *a1, volatile char *a2, size_t rounds, uint64_t confirm_above)
{
    // a2 ^ 64 is the neighbouring cache line, in the same DRAM row as a2
    volatile char *neighbour = (volatile char *)((uintptr_t)a2 ^ 64);

    auto excess_once = [&]() {
        const uint64_t ref_before = time_tuple(neighbour, a2, rounds);
        const uint64_t pair = time_tuple(a1, a2, rounds);
        const uint64_t ref_after = time_tuple(neighbour, a2, rounds);
        const double ref = (ref_before + ref_after) / 2.0;
        return pair > ref ? (uint64_t)(pair - ref + 0.5) : (uint64_t)0;
    };

    uint64_t samples[CONFIRM_REPEATS + 1];
    samples[0] = excess_once();
    if (confirm_above == 0 || samples[0] <= confirm_above) {
        return samples[0];
    }

    // Misreads come in bursts of about a millisecond, genuine conflicts persist
    for (int i = 1; i <= CONFIRM_REPEATS; i++) {
        spin_us(CONFIRM_GAP_US);
        samples[i] = excess_once();
    }
    std::sort(samples, samples + CONFIRM_REPEATS + 1);
    return samples[1];
}

#define VERIFY_MIN_SAME_RATE   0.8    // Predicted same-bank pairs that must conflict
#define VERIFY_MAX_OTHER_RATE  0.05   // Other pairs that may conflict

bool verify_masks(const std::vector<uint64_t> &masks, size_t rounds, char *buffer, size_t size,
                  uint64_t threshold, size_t trials)
{
    // Random cache lines and the bank each mask set predicts for them
    struct Line { char *v; uint32_t bank; };
    std::vector<Line> pool;
    for (size_t i = 0; i < 400000; i++) {
        char *v = (char *)((uintptr_t)get_rnd_addr(buffer, size) & ~(uintptr_t)63);
        const uint64_t p = virt_to_phys((uint64_t)v);
        if (p == 0) continue;
        uint32_t bank = 0;
        for (size_t m = 0; m < masks.size(); m++) {
            bank |= (uint32_t)__builtin_parityll(p & masks[m]) << m;
        }
        pool.push_back({v, bank});
    }
    printf("[ LOG ] - Pool of %zu addresses, %zu masks (%zu predicted banks).\n",
           pool.size(), masks.size(), (size_t)1 << masks.size());

    // Classes: 0 = same bank, 1..n = differs in mask i-1 only, n+1 = any other bank
    const size_t n = masks.size();
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<size_t> pairs(n + 2, 0), conflicts(n + 2, 0);
    for (size_t t = 0; t < trials; t++) {
        const Line &first = pool[rng() % pool.size()];
        for (size_t cls = 0; cls < n + 2; cls++) {
            const Line *second = NULL;
            for (int tries = 0; tries < 200000 && second == NULL; tries++) {
                const Line &cand = pool[rng() % pool.size()];
                const uint32_t diff = first.bank ^ cand.bank;
                const bool match = cls == 0 ? diff == 0 : (cls <= n ? diff == (1u << (cls - 1)) : diff != 0);
                if (match && cand.v != first.v) second = &cand;
            }
            if (second == NULL) continue;
            pairs[cls]++;
            if (time_excess(second->v, first.v, rounds, threshold) > threshold) conflicts[cls]++;
        }
    }

    printf("\n%-28s %8s %10s %8s\n", "pair class", "pairs", "conflicts", "rate");
    for (size_t cls = 0; cls < n + 2; cls++) {
        char label[48];
        if (cls == 0) snprintf(label, sizeof(label), "same bank");
        else if (cls <= n) snprintf(label, sizeof(label), "differs in mask %zu only", cls - 1);
        else snprintf(label, sizeof(label), "other bank");
        printf("%-28s %8zu %10zu %7.1f%%\n", label, pairs[cls], conflicts[cls],
               pairs[cls] ? 100.0 * conflicts[cls] / pairs[cls] : 0.0);
    }

    // The masks hold if same-bank pairs conflict and no other class does
    bool passed = pairs[0] > 0 && conflicts[0] >= VERIFY_MIN_SAME_RATE * pairs[0];
    for (size_t cls = 1; cls < n + 2; cls++) {
        passed = passed && conflicts[cls] <= VERIFY_MAX_OTHER_RATE * pairs[cls];
    }
    printf("[ %s ] - Prediction test %s.\n", passed ? "LOG" : "WARN", passed ? "passed" : "failed");
    return passed;
}
