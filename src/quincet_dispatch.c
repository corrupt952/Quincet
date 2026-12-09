/* SPDX-License-Identifier: Apache-2.0 OR MIT */
#include "quincet_dispatch.h"
#include <stdlib.h>
#include <string.h>

#if (!defined(__x86_64__) && !defined(_M_X64)) || defined(_M_ARM64EC)
#error "QUINCET_CLI_DISPATCH requires x86-64"
#endif
#if defined(__AVX__) || defined(__BMI__) || defined(__BMI2__) || defined(__POPCNT__)
#error "Build the Quincet dispatcher at baseline without global CPU tuning flags"
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static void qnc_cpuid(unsigned leaf, unsigned regs[4]) {
    int values[4];
    __cpuidex(values, (int)leaf, 0);
    memcpy(regs, values, sizeof(values));
}
static unsigned qnc_xcr0(void) {
    return (unsigned)_xgetbv(0);
}
#else
#include <cpuid.h>
static void qnc_cpuid(unsigned leaf, unsigned regs[4]) {
    __cpuid_count(leaf, 0, regs[0], regs[1], regs[2], regs[3]);
}
static unsigned qnc_xcr0(void) {
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return lo;
}
#endif

static int qnc_has_v3(void) {
    /* SSE3, SSSE3, CX16, SSE4.1, SSE4.2, POPCNT */
    const unsigned v2 = (1u << 0) | (1u << 9) | (1u << 13) | (1u << 19) | (1u << 20) | (1u << 23);
    /* FMA, MOVBE, XSAVE, OSXSAVE, AVX, F16C */
    const unsigned leaf1 = v2 | (1u << 12) | (1u << 22) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    const unsigned leaf7 = (1u << 3) | (1u << 5) | (1u << 8); /* BMI1, AVX2, BMI2 */
    const unsigned extended = (1u << 0) | (1u << 5); /* LAHF/SAHF, LZCNT */
    enum { EAX, EBX, ECX, EDX };
    unsigned regs[4];
    qnc_cpuid(0, regs);
    if (regs[EAX] < 7) return 0;
    qnc_cpuid(0x80000000u, regs);
    if (regs[EAX] < 0x80000001u) return 0;
    qnc_cpuid(1, regs);
    if ((regs[ECX] & leaf1) != leaf1) return 0;
    qnc_cpuid(7, regs);
    if ((regs[EBX] & leaf7) != leaf7) return 0;
    qnc_cpuid(0x80000001u, regs);
    if ((regs[ECX] & extended) != extended) return 0;
    /* Check OSXSAVE before XGETBV. Bits 1 and 2 enable XMM and YMM state. */
    return (qnc_xcr0() & 6u) == 6u;
}

const QncCodec *qnc_select_codec(void) {
    const char *force = getenv("QUINCET_FORCE_BASELINE");
    if (force && strcmp(force, "1") == 0) return &qnc_baseline;
    return qnc_has_v3() ? &qnc_avx2 : &qnc_baseline;
}
