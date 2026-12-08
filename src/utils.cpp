/**
 * @file utils.cpp
 * @brief Utility functions for memory allocation and management
 * 
 * Implements memory allocation functions optimized for DRAM reverse engineering,
 * including support for scattered physical page allocation and huge pages.
 */

#include <sys/types.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <errno.h>
#include <assert.h>
#include <string.h>
#include <linux/mman.h>
#include <time.h>
#include <random>

#include "utils.h"


//-----------------------------------------------
// 			Memory allocation functions

/**
 * @brief Fisher-Yates shuffle algorithm for randomizing page order
 * 
 * Randomly shuffles an array of page indices to ensure pages are faulted
 * in random order, promoting scattered physical page allocation.
 * 
 * @param idx Array of page indices to shuffle
 * @param n Number of elements in the array
 */
static void shuffle_pages(size_t *idx, size_t n)
{
    if (n < 2) return;
    static std::mt19937_64 rng{std::random_device{}()};
    for (size_t i = n - 1; i; --i) {
        size_t j = std::uniform_int_distribution<size_t>(0, i)(rng);
        size_t tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
}

/**
 * @brief Allocate a memory buffer optimized for DRAM analysis
 * 
 * Allocates memory with specific properties beneficial for DRAM reverse engineering:
 * - Uses anonymous memory mapping for control over physical allocation
 * - Disables transparent huge pages for consistent 4KB granularity
 * - Faults pages in random order to promote scattered physical addresses
 * - Supports various allocation flags for different analysis needs
 * 
 * @param mem Pointer to mem_buff_t structure with allocation parameters
 * @return 0 on success, -1 on failure
 */
int alloc_buffer(mem_buff_t *mem)
{
    // Validate input parameters
    if (mem->buffer) {
        fprintf(stderr, "[ERROR] buffer already allocated\n");
        return -1;
    }
    if (mem->size == 0 || (mem->size % KB(4))) {
        fprintf(stderr, "[ERROR] size must be >0 and 4-KiB aligned\n");
        return -1;
    }

    /* 1. Reserve anonymous virtual space (lazy allocation). */
    mem->buffer = (char*)mmap(NULL, mem->size,
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS,
                       -1, 0);
    if (mem->buffer == MAP_FAILED) {
        perror("[ERROR] mmap");
        return -1;
    }

    /* 2. Never promote to THP, we want 4-KiB granularity for precise analysis. */
    if (madvise(mem->buffer, mem->size, MADV_NOHUGEPAGE) != 0)
        perror("[WARN] madvise(MADV_NOHUGEPAGE)");

    /* 3. Fault pages in *random order* so buddy allocator
          pulls from many free lists -> scattered PFNs for better analysis. */
    const size_t npages = mem->size / KB(4);
    size_t *order = (size_t *)malloc(npages * sizeof(size_t));
    if (!order) { perror("malloc"); return -1; }

    // Initialize page indices
    for (size_t i = 0; i < npages; ++i) order[i] = i;
    // Randomize the order
    shuffle_pages(order, npages);

    // Fault pages in random order to scatter physical addresses
    for (size_t k = 0; k < npages; ++k) {
        volatile char *p = mem->buffer + order[k] * KB(4);
        *p = 0;                        /* one write => one page-fault */
    }
    free(order);

    fprintf(stderr,
            "[LOG] allocated %.2f MiB (%zu pages) at %p "
            "(4-KiB pages, NUMA-interleaved, shuffled)\n",
            mem->size / (double)MB(1), npages, mem->buffer);
    return 0;
}

/**
 * @brief Free a previously allocated memory buffer
 * 
 * Unmaps the memory region allocated by alloc_buffer().
 * 
 * @param mem Pointer to mem_buff_t structure containing buffer to free
 * @return 0 on success, -1 on failure
 */
int free_buffer(mem_buff_t* mem) {
	return munmap(mem->buffer, mem->size);
}

/**
 * @brief Convert a virtual address to a physical address
 * 
 * This function uses the /proc/self/pagemap interface to translate a virtual
 * address to its corresponding physical address. It is primarily used for
 * debugging and analysis purposes, to verify the physical memory mapping
 * of allocated buffers.
 * 
 * @param v_addr The virtual address to convert
 * @return The corresponding physical address, or 0 on failure
 */
uint64_t virt_to_phys(uint64_t v_addr) {
    long page_size = sysconf(_SC_PAGESIZE);
    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd < 0) {
        return 0;
    }
    uint64_t p_addr = 0;
    uint64_t offset = (v_addr / page_size) * sizeof(uint64_t);
    if (lseek(fd, offset, SEEK_SET) < 0) {
        close(fd);
        return 0;
    }
    uint64_t entry;
    if (read(fd, &entry, sizeof(uint64_t)) != sizeof(uint64_t)) {
        close(fd);
        return 0;
    }
    close(fd);

    if (!(entry & (1ULL << 63))) {
        return 0;
    }

    p_addr = (entry & ((1ULL << 55) - 1)) * page_size + (v_addr % page_size);
    return p_addr;
}

#if defined(__riscv)
#include <dirent.h>
#include <linux/perf_event.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/syscall.h>
#include <string>

/*
 * Cache line eviction on RISC-V. The standard cbo.flush (Zicbom) is used when the kernel lets
 * user space execute it. Otherwise, SiFive-compatible cache controllers
 * ("*ccache*" in the device tree) flush the line holding a physical address written to their
 * Flush64 register (offset 0x200), inner caches included. The controller is mapped through
 * /dev/mem; physical addresses come from /proc/self/pagemap and are cached, because a system
 * call between two timed accesses makes the kernel touch memory and shows up as latency noise.
 *
 * The first call also starts the cycle counter: with the SBI PMU it only runs, and is only
 * readable from user space, while a perf event for it is mapped (kernel.perf_user_access=1).
 */
static bool g_use_cbo;
static volatile uint64_t *g_ccache;
static int g_pagemap = -1;
static struct { uint64_t vpage, ppage; } *g_xlat;  // direct-mapped translation cache
static const size_t XLAT_ENTRIES = 1 << 20;

static std::string read_dt(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    std::string s;
    char b[256];
    size_t n;
    while (f && (n = fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
    if (f) fclose(f);
    return s;
}

static bool find_ccache(const std::string &dir, uint64_t &base, int depth) {
    const std::string reg = read_dt(dir + "/reg");
    if (read_dt(dir + "/compatible").find("ccache") != std::string::npos && reg.size() >= 8) {
        base = 0;
        for (int i = 0; i < 8; ++i) base = (base << 8) | (unsigned char)reg[i];
        return true;
    }
    DIR *d = depth < 3 ? opendir(dir.c_str()) : NULL;
    bool found = false;
    while (d && !found) {
        struct dirent *e = readdir(d);
        if (!e) break;
        if (e->d_name[0] != '.' && e->d_type == DT_DIR) found = find_ccache(dir + "/" + e->d_name, base, depth + 1);
    }
    if (d) closedir(d);
    return found;
}

static inline void cbo_flush(volatile void *p) {
    asm volatile(".insn i 0x0f, 2, x0, %0, 2" ::"r"(p) : "memory");  // cbo.flush 0(p)
}

static sigjmp_buf g_cbo_jmp;
static void on_cbo_sigill(int) { siglongjmp(g_cbo_jmp, 1); }

// cbo.flush traps unless the core has Zicbom and the kernel enabled it for user space
static bool cbo_flush_usable(void) {
    struct sigaction sa, old;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_cbo_sigill;
    sigaction(SIGILL, &sa, &old);
    volatile char probe = 0;
    bool ok = false;
    if (sigsetjmp(g_cbo_jmp, 1) == 0) {
        cbo_flush(&probe);
        ok = true;
    }
    sigaction(SIGILL, &old, NULL);
    return ok;
}

static void riscv_init(void) {
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_CPU_CYCLES;
    attr.pinned = 1;
    const long ev = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
    const perf_event_mmap_page *pg = ev < 0 ? NULL
        : (const perf_event_mmap_page *)mmap(NULL, KB(4), PROT_READ, MAP_SHARED, (int)ev, 0);
    if (!pg || pg == MAP_FAILED || !pg->cap_user_rdpmc) {
        fprintf(stderr, "[ERROR] - cycle counter not readable from user space (needs kernel.perf_user_access=1)\n");
        exit(EXIT_FAILURE);
    }
    if ((g_use_cbo = cbo_flush_usable())) return;
    uint64_t base = 0;
    const int fd = open("/dev/mem", O_RDWR | O_SYNC);
    void *m = MAP_FAILED;
    if (find_ccache("/proc/device-tree", base, 0) && fd >= 0)
        m = mmap(NULL, KB(4), PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)base);
    g_pagemap = open("/proc/self/pagemap", O_RDONLY);
    g_xlat = (decltype(g_xlat))calloc(XLAT_ENTRIES, sizeof(*g_xlat));
    if (m == MAP_FAILED || g_pagemap < 0 || !g_xlat) {
        fprintf(stderr, "[ERROR] - no way to flush a cache line: cbo.flush (Zicbom) is not available to user space "
                        "and no SiFive-compatible cache controller is reachable through /dev/mem\n");
        exit(EXIT_FAILURE);
    }
    g_ccache = (volatile uint64_t *)m;
}

void riscv_flush_line(volatile void *p) {
    if (!g_use_cbo && !g_ccache) riscv_init();
    if (g_use_cbo) {
        cbo_flush(p);
        return;
    }
    const uint64_t va = (uint64_t)(uintptr_t)p, vpage = va >> 12;
    auto &t = g_xlat[vpage & (XLAT_ENTRIES - 1)];
    if (t.vpage != vpage + 1) {  // stored +1 so that the zeroed table starts empty
        uint64_t e = 0;
        if (pread(g_pagemap, &e, sizeof(e), vpage * 8) != sizeof(e) || !(e & (1ULL << 63)) || !(e & ((1ULL << 55) - 1))) {
            fprintf(stderr, "[ERROR] - no physical address for %p\n", (void *)p);
            exit(EXIT_FAILURE);
        }
        t.vpage = vpage + 1;
        t.ppage = e & ((1ULL << 55) - 1);
    }
    asm volatile("fence rw, o" ::: "memory");
    g_ccache[0x200 / 8] = (t.ppage << 12) | (va & 0xfff);
    asm volatile("fence o, i" ::: "memory");
    (void)g_ccache[0];  // returns only after the flush was accepted
    asm volatile("fence i, r" ::: "memory");
}
#endif
