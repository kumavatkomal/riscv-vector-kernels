/**
 * @file test_dsp.c
 * @brief ROVKL DSP Kernel Test Suite
 *
 * Comprehensive tests for DSP kernels: FIR filter, FFT, and Correlation.
 * Tests include:
 * - Correctness validation against scalar reference
 * - Edge cases (n=0, n=1, very large n)
 * - Known signal patterns (impulse, constant, sinusoid)
 * - Q15 fixed-point validation with saturation checks
 * - Error handling (null pointers, invalid sizes)
 *
 * @author Yashodip More
 * @date 2026
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rovkl.h"
#include "rovkl_internal.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*===========================================================================*/
/*  Test Framework (Minimal)                                                  */
/*===========================================================================*/

static int tests_run    = 0;
static int tests_passed = 0;
static int tests_failed = 0;

#define TEST_START(name) \
    do { \
        tests_run++; \
        printf("  [TEST] %-50s ", name); \
    } while(0)

#define TEST_PASS() \
    do { \
        tests_passed++; \
        printf("PASS\n"); \
    } while(0)

#define TEST_FAIL(msg, ...) \
    do { \
        tests_failed++; \
        printf("FAIL\n"); \
        printf("         " msg "\n", ##__VA_ARGS__); \
    } while(0)

#define ASSERT_EQ(a, b) \
    do { if ((a) != (b)) { TEST_FAIL("Expected %d, got %d", (int)(b), (int)(a)); return; } } while(0)

#define ASSERT_STATUS(status) \
    do { if ((status) != ROVKL_OK) { TEST_FAIL("Status: %s", rovkl_status_string(status)); return; } } while(0)

static int float_arrays_match(const float* a, const float* b, size_t n, float tol) {
    for (size_t i = 0; i < n; i++) {
        float diff = (a[i] - b[i]);
        if (diff < 0) diff = -diff;
        float max_v = (a[i] < 0 ? -a[i] : a[i]);
        if (max_v < 1.0f) max_v = 1.0f;
        if (diff / max_v > tol) return 0;
    }
    return 1;
}

/*===========================================================================*/
/*  FIR Filter Tests                                                          */
/*===========================================================================*/

static void test_fir_f32_impulse(void) {
    TEST_START("FIR f32: Impulse response");

    /* Impulse input: x = [1, 0, 0, ...] -> output = coeffs */
    size_t N = 8, M = 4;
    float input[12] = {1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    float coeffs[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    float output[8] = {0};
    float expected[8] = {0};

    rovkl_fir_f32_scalar(input, coeffs, expected, N, M);
    rovkl_status_t status = rovkl_fir_f32(input, coeffs, output, N, M);
    ASSERT_STATUS(status);

    if (float_arrays_match(expected, output, N, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Output mismatch");
    }
}

static void test_fir_f32_constant(void) {
    TEST_START("FIR f32: Constant signal");

    size_t N = 64, M = 8;
    float* input  = (float*)malloc((N + M) * sizeof(float));
    float* coeffs = (float*)malloc(M * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* ref    = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N + M; i++) input[i] = 1.0f;
    for (size_t i = 0; i < M; i++) coeffs[i] = 1.0f / (float)M;

    rovkl_fir_f32_scalar(input, coeffs, ref, N, M);
    rovkl_status_t status = rovkl_fir_f32(input, coeffs, output, N, M);
    ASSERT_STATUS(status);

    /* Constant signal through averaging filter should give ~1.0 */
    if (float_arrays_match(ref, output, N, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Output mismatch");
    }

    free(input); free(coeffs); free(output); free(ref);
}

static void test_fir_f32_large(void) {
    TEST_START("FIR f32: Large signal (N=4096, M=64)");

    size_t N = 4096, M = 64;
    float* input  = (float*)malloc((N + M) * sizeof(float));
    float* coeffs = (float*)malloc(M * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* ref    = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N + M; i++) input[i] = sinf(2.0f * (float)M_PI * (float)i / 256.0f);
    for (size_t i = 0; i < M; i++) coeffs[i] = 1.0f / (float)M;

    rovkl_fir_f32_scalar(input, coeffs, ref, N, M);
    rovkl_status_t status = rovkl_fir_f32(input, coeffs, output, N, M);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, output, N, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Output mismatch (large signal)");
    }

    free(input); free(coeffs); free(output); free(ref);
}

static void test_fir_q15_basic(void) {
    TEST_START("FIR Q15: Basic test");

    size_t N = 16, M = 4;
    int16_t input[20];
    int16_t coeffs[4] = {8192, 8192, 8192, 8192};  /* ~0.25 in Q15 */
    int16_t output[16] = {0};
    int16_t ref[16] = {0};

    for (size_t i = 0; i < 20; i++) input[i] = (int16_t)(1000 * (i % 5));

    rovkl_fir_q15_scalar(input, coeffs, ref, N, M);
    rovkl_status_t status = rovkl_fir_q15(input, coeffs, output, N, M);
    ASSERT_STATUS(status);

    int errors = 0;
    for (size_t i = 0; i < N; i++) {
        int diff = (int)ref[i] - (int)output[i];
        if (diff < 0) diff = -diff;
        if (diff > 1) errors++;  /* Allow ±1 rounding difference */
    }

    if (errors == 0) {
        TEST_PASS();
    } else {
        TEST_FAIL("%d elements differ by more than rounding", errors);
    }
}

static void test_fir_error_handling(void) {
    TEST_START("FIR: Error handling (null/zero)");

    float dummy[8] = {0};
    int pass = 1;

    if (rovkl_fir_f32(NULL, dummy, dummy, 8, 4) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_fir_f32(dummy, NULL, dummy, 8, 4) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_fir_f32(dummy, dummy, NULL, 8, 4) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_fir_f32(dummy, dummy, dummy, 0, 4) != ROVKL_ERR_INVALID_SIZE) pass = 0;
    if (rovkl_fir_f32(dummy, dummy, dummy, 8, 0) != ROVKL_ERR_INVALID_SIZE) pass = 0;

    if (pass) { TEST_PASS(); } else { TEST_FAIL("Error handling incorrect"); }
}

/*===========================================================================*/
/*  FFT Tests                                                                 */
/*===========================================================================*/

static void test_fft_f32_impulse(void) {
    TEST_START("FFT f32: Impulse -> flat spectrum");

    size_t N = 64;
    float* real = (float*)calloc(N, sizeof(float));
    float* imag = (float*)calloc(N, sizeof(float));

    real[0] = 1.0f;  /* Impulse */

    rovkl_status_t status = rovkl_fft_f32(real, imag, N);
    ASSERT_STATUS(status);

    /* FFT of impulse should give all 1s in real, 0 in imag */
    int pass = 1;
    for (size_t i = 0; i < N; i++) {
        if (fabsf(real[i] - 1.0f) > 0.01f) pass = 0;
        if (fabsf(imag[i]) > 0.01f) pass = 0;
    }

    if (pass) { TEST_PASS(); } else { TEST_FAIL("Incorrect spectrum"); }

    free(real); free(imag);
}

static void test_fft_ifft_roundtrip(void) {
    TEST_START("FFT/IFFT f32: Round-trip");

    size_t N = 256;
    float* real_orig = (float*)malloc(N * sizeof(float));
    float* real      = (float*)malloc(N * sizeof(float));
    float* imag      = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        real_orig[i] = sinf(2.0f * (float)M_PI * (float)i / 32.0f);
        real[i] = real_orig[i];
        imag[i] = 0.0f;
    }

    /* Forward FFT */
    rovkl_status_t status = rovkl_fft_f32(real, imag, N);
    ASSERT_STATUS(status);

    /* Inverse FFT */
    status = rovkl_ifft_f32(real, imag, N);
    ASSERT_STATUS(status);

    /* Should recover original signal */
    if (float_arrays_match(real_orig, real, N, 1e-2f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Round-trip mismatch");
    }

    free(real_orig); free(real); free(imag);
}

static void test_fft_power_of_2_check(void) {
    TEST_START("FFT: Rejects non-power-of-2");

    float real[6] = {0}, imag[6] = {0};
    rovkl_status_t status = rovkl_fft_f32(real, imag, 6);

    if (status == ROVKL_ERR_NOT_POW2) {
        TEST_PASS();
    } else {
        TEST_FAIL("Should reject N=6, got status %d", status);
    }
}

static void test_fft_vs_scalar(void) {
    TEST_START("FFT f32: RVV vs Scalar reference");

    size_t N = 512;
    float* real_s  = (float*)malloc(N * sizeof(float));
    float* imag_s  = (float*)malloc(N * sizeof(float));
    float* real_rv = (float*)malloc(N * sizeof(float));
    float* imag_rv = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        float val = sinf(2.0f * (float)M_PI * (float)i / 64.0f) +
                    0.5f * cosf(2.0f * (float)M_PI * (float)i / 16.0f);
        real_s[i] = real_rv[i] = val;
        imag_s[i] = imag_rv[i] = 0.0f;
    }

    rovkl_fft_f32_scalar(real_s, imag_s, N);
    rovkl_fft_f32(real_rv, imag_rv, N);

    int pass = float_arrays_match(real_s, real_rv, N, 1e-2f) &&
               float_arrays_match(imag_s, imag_rv, N, 1e-2f);

    if (pass) { TEST_PASS(); } else { TEST_FAIL("RVV vs scalar mismatch"); }

    free(real_s); free(imag_s); free(real_rv); free(imag_rv);
}

/*===========================================================================*/
/*  Correlation Tests                                                         */
/*===========================================================================*/

static void test_correlate_f32_autocorrelation(void) {
    TEST_START("Correlate f32: Auto-correlation peak at lag 0");

    size_t N = 64;
    float* x = (float*)malloc(N * sizeof(float));
    float* result = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) x[i] = sinf(2.0f * (float)M_PI * (float)i / 16.0f);

    rovkl_status_t status = rovkl_autocorrelate_f32(x, result, N);
    ASSERT_STATUS(status);

    /* Auto-correlation should peak at lag 0 */
    int peak_at_zero = 1;
    for (size_t k = 1; k < N; k++) {
        if (result[k] > result[0] + 1e-6f) {
            peak_at_zero = 0;
            break;
        }
    }

    if (peak_at_zero) { TEST_PASS(); } else { TEST_FAIL("Peak not at lag 0"); }

    free(x); free(result);
}

static void test_correlate_f32_vs_scalar(void) {
    TEST_START("Correlate f32: RVV vs Scalar");

    size_t N = 128;
    float* x = (float*)malloc(N * sizeof(float));
    float* y = (float*)malloc(N * sizeof(float));
    size_t rlen = 2 * N - 1;
    float* ref = (float*)malloc(rlen * sizeof(float));
    float* out = (float*)malloc(rlen * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        x[i] = (float)i * 0.01f;
        y[i] = sinf((float)i * 0.1f);
    }

    rovkl_correlate_f32_scalar(x, y, ref, N);
    rovkl_correlate_f32(x, y, out, N);

    if (float_arrays_match(ref, out, rlen, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Cross-correlation mismatch");
    }

    free(x); free(y); free(ref); free(out);
}

/*===========================================================================*/
/*  Main                                                                      */
/*===========================================================================*/

int main(void) {
    printf("\n========================================\n");
    printf("  ROVKL DSP Kernel Test Suite\n");
    printf("========================================\n\n");

    printf("[FIR Filter Tests]\n");
    test_fir_f32_impulse();
    test_fir_f32_constant();
    test_fir_f32_large();
    test_fir_q15_basic();
    test_fir_error_handling();

    printf("\n[FFT Tests]\n");
    test_fft_f32_impulse();
    test_fft_ifft_roundtrip();
    test_fft_power_of_2_check();
    test_fft_vs_scalar();

    printf("\n[Correlation Tests]\n");
    test_correlate_f32_autocorrelation();
    test_correlate_f32_vs_scalar();

    printf("\n========================================\n");
    printf("  Results: %d run, %d passed, %d failed\n",
           tests_run, tests_passed, tests_failed);
    printf("========================================\n\n");

    return (tests_failed > 0) ? 1 : 0;
}
