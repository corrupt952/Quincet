/* SPDX-License-Identifier: Apache-2.0 */
#ifndef RANSET_TEST_HARNESS_H
#define RANSET_TEST_HARNESS_H

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static int g_test_passed = 0;
static int g_test_failed = 0;
static int g_current_failed = 0;
static const char *g_suite_name = "suite";

static inline double test_now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

#define TEST(name) static void test_##name(void)

#define TEST_SUITE_BEGIN(name) \
    do { \
        g_suite_name = (name); \
        g_test_passed = 0; \
        g_test_failed = 0; \
        printf("=== %s ===\n", g_suite_name); \
    } while (0)

#define RUN_TEST(name) \
    do { \
        g_current_failed = 0; \
        double _t0 = test_now_ms(); \
        test_##name(); \
        double _dt = test_now_ms() - _t0; \
        if (g_current_failed == 0) { \
            g_test_passed++; \
            printf("  [PASS] %-38s (%.2f ms)\n", #name, _dt); \
        } else { \
            g_test_failed++; \
            printf("  [FAIL] %-38s (%.2f ms)\n", #name, _dt); \
        } \
    } while (0)

#define TEST_SUITE_END() \
    (printf("--- %s: %d passed, %d failed ---\n\n", \
            g_suite_name, g_test_passed, g_test_failed), \
     (g_test_failed == 0 ? 0 : 1))

#define TEST_FAIL_MSG(...) \
    do { \
        fprintf(stderr, "    FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_current_failed++; \
        return; \
    } while (0)

#define ASSERT_TRUE(cond) \
    do { \
        if (!(cond)) { \
            TEST_FAIL_MSG("expected true: %s", #cond); \
        } \
    } while (0)

#define ASSERT_EQ(actual, expected) \
    do { \
        long long _a = (long long)(actual); \
        long long _e = (long long)(expected); \
        if (_a != _e) { \
            TEST_FAIL_MSG("%s == %s (got %lld, expected %lld)", #actual, #expected, _a, _e); \
        } \
    } while (0)

#define ASSERT_NE(actual, unexpected) \
    do { \
        long long _a = (long long)(actual); \
        long long _u = (long long)(unexpected); \
        if (_a == _u) { \
            TEST_FAIL_MSG("%s != %s (both %lld)", #actual, #unexpected, _a); \
        } \
    } while (0)

#define ASSERT_GT(actual, bound) \
    do { \
        double _a = (double)(actual); \
        double _b = (double)(bound); \
        if (!(_a > _b)) { \
            TEST_FAIL_MSG("%s > %s (got %.4f, bound %.4f)", #actual, #bound, _a, _b); \
        } \
    } while (0)

#define ASSERT_LE(actual, bound) \
    do { \
        double _a = (double)(actual); \
        double _b = (double)(bound); \
        if (!(_a <= _b)) { \
            TEST_FAIL_MSG("%s <= %s (got %.4f, bound %.4f)", #actual, #bound, _a, _b); \
        } \
    } while (0)

#define ASSERT_MEM_EQ(actual, expected, len) \
    do { \
        if ((len) > 0 && memcmp((actual), (expected), (len)) != 0) { \
            TEST_FAIL_MSG("memory mismatch: %s vs %s (%zu bytes)", #actual, #expected, (size_t)(len)); \
        } \
    } while (0)

#endif
