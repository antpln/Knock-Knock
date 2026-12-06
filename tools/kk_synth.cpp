// Write a synthetic dataset with a known mapping, for --replay and Python/C++ differential tests.
// Usage: kk_synth <prefix> [pairs] [seed]  ->  <prefix>.banks.csv, <prefix>.rows.csv, <prefix>.truth.txt
#include "solver.h"
#include "../tests/synth.h"
#include <cstdio>
#include <cstdlib>
#include <string>
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s prefix [pairs] [seed]\n", argv[0]); return 1; }
    const std::string pre = argv[1];
    const size_t n = argc > 2 ? strtoull(argv[2], 0, 10) : 400000;
    synth::Generator g(argc > 3 ? strtoull(argv[3], 0, 10) : 1);
    g.map = synth::intel_like();
    g.lm.outliers = 0.0005;
    if (!kk::write_dataset(pre + ".banks.csv", g.pairs(n))) return 1;
    if (!kk::write_dataset(pre + ".rows.csv", g.same_bank_pairs_in_runs(20000, 21))) return 1;
    FILE* f = fopen((pre + ".truth.txt").c_str(), "w");
    for (uint64_t m : g.map.bank) fprintf(f, "bank 0x%llx\n", (unsigned long long)m);
    fprintf(f, "row_bits 0x%llx\n", (unsigned long long)g.map.row_bits);
    fclose(f);
    return 0;
}
