// int8peak.c: one core's VPMADDWD and VPMADDUBSW issue rate, load-free (KS0 a2's int8 roof on nobara).
// build: gcc -O2 -mavx2 int8peak.c -o int8peak && taskset -c 2 ./int8peak
// 12 independent chains per instruction, so the reading is throughput, not latency. A VPMADDWD ymm is 16 MACs (int16),
// a VPMADDUBSW ymm 32 (u8 x s8). Median of 7 runs of 2e8 iterations.
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
volatile int sink;

// The loop body is inline assembly: with intrinsics on constant inputs the compiler folds the whole loop away.
#define BODY(I) \
    I " %%ymm0, %%ymm12, %%ymm0\n\t" I " %%ymm1, %%ymm12, %%ymm1\n\t" I " %%ymm2, %%ymm12, %%ymm2\n\t"     \
    I " %%ymm3, %%ymm12, %%ymm3\n\t" I " %%ymm4, %%ymm12, %%ymm4\n\t" I " %%ymm5, %%ymm12, %%ymm5\n\t"     \
    I " %%ymm6, %%ymm12, %%ymm6\n\t" I " %%ymm7, %%ymm12, %%ymm7\n\t" I " %%ymm8, %%ymm12, %%ymm8\n\t"     \
    I " %%ymm9, %%ymm12, %%ymm9\n\t" I " %%ymm10, %%ymm12, %%ymm10\n\t" I " %%ymm11, %%ymm12, %%ymm11\n\t"

static double run(int which, long iters) {
    double t0 = now();
    long n = iters;
    if (which == 0)
        __asm__ volatile("vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
                         "1:\n\t" BODY("vpmaddwd") "dec %0\n\tjnz 1b\n\t"
                         : "+r"(n) :: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",
                           "xmm10", "xmm11", "xmm12", "cc");
    else
        __asm__ volatile("vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
                         "1:\n\t" BODY("vpmaddubsw") "dec %0\n\tjnz 1b\n\t"
                         : "+r"(n) :: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",
                           "xmm10", "xmm11", "xmm12", "cc");
    sink = (int)n;
    return now() - t0;
}

int main(void) {
    const long iters = 200000000;
    const char *name[2] = {"VPMADDWD ymm (16 MAC)", "VPMADDUBSW ymm (32 MAC)"};
    const int macs[2] = {16, 32};
    for (int w = 0; w < 2; w++) {
        double s[7];
        for (int r = 0; r < 7; r++) s[r] = run(w, iters);
        qsort(s, 7, sizeof(double), cmp);
        double insn = (double)iters * 12 / s[3];
        printf("%-26s %.2f G insn/s  %.1f GMAC/s\n", name[w], insn / 1e9, insn * macs[w] / 1e9);
    }
    return 0;
}
