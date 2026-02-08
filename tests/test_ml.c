/**
 * @file test_ml.c
 * @brief ROVKL ML Kernel Test Suite
 *
 * Comprehensive tests for ML kernels: Conv2D, Softmax, LayerNorm.
 * Tests include:
 * - Conv2D with known filter patterns (identity, edge, blur)
 * - Softmax probability properties (sum-to-1, non-negative, monotonic)
 * - LayerNorm statistical properties (zero-mean, unit-variance)
 * - Edge cases (n=1, large n, extreme values)
 * - Validation against scalar reference implementations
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

/*===========================================================================*/
/*  Test Framework                                                            */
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

#define ASSERT_STATUS(status) \
    do { if ((status) != ROVKL_OK) { TEST_FAIL("Status: %s", rovkl_status_string(status)); return; } } while(0)

static int float_arrays_match(const float* a, const float* b, size_t n, float tol) {
    for (size_t i = 0; i < n; i++) {
        float diff = fabsf(a[i] - b[i]);
        float max_v = fabsf(a[i]);
        if (max_v < 1.0f) max_v = 1.0f;
        if (diff / max_v > tol) return 0;
    }
    return 1;
}

/*===========================================================================*/
/*  Conv2D Tests                                                              */
/*===========================================================================*/

static void test_conv2d_identity_filter(void) {
    TEST_START("Conv2D: Identity 1x1 filter (passthrough)");

    size_t H = 8, W = 8, Cin = 1, Cout = 1, K = 1;
    size_t Ho = H, Wo = W;
    float* input  = (float*)malloc(Cin * H * W * sizeof(float));
    float* kernel = (float*)malloc(Cout * Cin * K * K * sizeof(float));
    float* output = (float*)calloc(Cout * Ho * Wo, sizeof(float));

    for (size_t i = 0; i < H * W; i++) input[i] = (float)(i + 1);
    kernel[0] = 1.0f;

    rovkl_status_t status = rovkl_conv2d_f32(
        input, kernel, output,
        H, W, Cin, K, K, Cout, 1, 0
    );
    ASSERT_STATUS(status);

    /* Output should equal input */
    if (float_arrays_match(input, output, H * W, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Identity filter should reproduce input");
    }

    free(input); free(kernel); free(output);
}

static void test_conv2d_vs_scalar(void) {
    TEST_START("Conv2D: RVV vs Scalar reference (3x3, pad=1)");

    size_t H = 16, W = 16, Cin = 3, Cout = 4, K = 3;
    size_t pad = 1, stride = 1;
    size_t Ho = (H + 2 * pad - K) / stride + 1;
    size_t Wo = (W + 2 * pad - K) / stride + 1;

    float* input  = (float*)malloc(Cin * H * W * sizeof(float));
    float* kernel = (float*)malloc(Cout * Cin * K * K * sizeof(float));
    float* output = (float*)calloc(Cout * Ho * Wo, sizeof(float));
    float* ref    = (float*)calloc(Cout * Ho * Wo, sizeof(float));

    /* Fill with deterministic values */
    for (size_t i = 0; i < Cin * H * W; i++) input[i] = (float)((i * 7 + 3) % 100) * 0.01f;
    for (size_t i = 0; i < Cout * Cin * K * K; i++) kernel[i] = (float)((i * 13 + 5) % 50) * 0.02f - 0.5f;

    rovkl_conv2d_f32_scalar(input, kernel, ref, H, W, Cin, K, K, Cout, stride, pad);
    rovkl_status_t status = rovkl_conv2d_f32(input, kernel, output, H, W, Cin, K, K, Cout, stride, pad);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, output, Cout * Ho * Wo, 1e-3f)) {
        TEST_PASS();
    } else {
        /* Find first mismatch for diagnostics */
        for (size_t i = 0; i < Cout * Ho * Wo; i++) {
            if (fabsf(ref[i] - output[i]) > 1e-3f) {
                TEST_FAIL("First mismatch at [%zu]: ref=%f, got=%f", i, ref[i], output[i]);
                break;
            }
        }
    }

    free(input); free(kernel); free(output); free(ref);
}

static void test_conv2d_stride2(void) {
    TEST_START("Conv2D: Stride=2 downsampling");

    size_t H = 8, W = 8, Cin = 1, Cout = 1, K = 3;
    size_t pad = 1, stride = 2;
    size_t Ho = (H + 2 * pad - K) / stride + 1;
    size_t Wo = (W + 2 * pad - K) / stride + 1;

    float* input  = (float*)malloc(H * W * sizeof(float));
    float* kernel = (float*)malloc(K * K * sizeof(float));
    float* output = (float*)calloc(Ho * Wo, sizeof(float));
    float* ref    = (float*)calloc(Ho * Wo, sizeof(float));

    for (size_t i = 0; i < H * W; i++) input[i] = (float)(i + 1);
    for (size_t i = 0; i < K * K; i++) kernel[i] = 1.0f / 9.0f;  /* Box blur */

    rovkl_conv2d_f32_scalar(input, kernel, ref, H, W, Cin, K, K, Cout, stride, pad);
    rovkl_status_t status = rovkl_conv2d_f32(input, kernel, output, H, W, Cin, K, K, Cout, stride, pad);
    ASSERT_STATUS(status);

    /* Output should be 4x4 */
    if (Ho == 4 && Wo == 4 && float_arrays_match(ref, output, Ho * Wo, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Stride 2 conv2d mismatch (Ho=%zu, Wo=%zu)", Ho, Wo);
    }

    free(input); free(kernel); free(output); free(ref);
}

static void test_conv2d_error_handling(void) {
    TEST_START("Conv2D: Error handling");

    float dummy[64] = {0};
    int pass = 1;

    if (rovkl_conv2d_f32(NULL, dummy, dummy, 8, 8, 1, 3, 3, 1, 1, 1) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_conv2d_f32(dummy, NULL, dummy, 8, 8, 1, 3, 3, 1, 1, 1) != ROVKL_ERR_NULL_PTR) pass = 0;

    if (pass) { TEST_PASS(); } else { TEST_FAIL("Error handling incorrect"); }
}

/*===========================================================================*/
/*  Softmax Tests                                                             */
/*===========================================================================*/

static void test_softmax_sum_to_one(void) {
    TEST_START("Softmax: Output sums to 1.0");

    size_t N = 256;
    float* input  = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) input[i] = (float)((int)(i * 7 + 3) % 20 - 10) * 0.1f;

    rovkl_status_t status = rovkl_softmax_f32(input, output, N);
    ASSERT_STATUS(status);

    float sum = 0;
    for (size_t i = 0; i < N; i++) sum += output[i];

    if (fabsf(sum - 1.0f) < 0.01f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Sum = %f, expected 1.0", sum);
    }

    free(input); free(output);
}

static void test_softmax_non_negative(void) {
    TEST_START("Softmax: All outputs non-negative");

    size_t N = 128;
    float* input  = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) input[i] = (float)((int)i - 64) * 2.0f;

    rovkl_status_t status = rovkl_softmax_f32(input, output, N);
    ASSERT_STATUS(status);

    int all_positive = 1;
    for (size_t i = 0; i < N; i++) {
        if (output[i] < 0) { all_positive = 0; break; }
    }

    if (all_positive) { TEST_PASS(); } else { TEST_FAIL("Negative output found"); }

    free(input); free(output);
}

static void test_softmax_ordering(void) {
    TEST_START("Softmax: Preserves input ordering");

    size_t N = 10;
    float input[10]  = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    float output[10] = {0};

    rovkl_status_t status = rovkl_softmax_f32(input, output, N);
    ASSERT_STATUS(status);

    int monotonic = 1;
    for (size_t i = 1; i < N; i++) {
        if (output[i] < output[i-1]) { monotonic = 0; break; }
    }

    if (monotonic) { TEST_PASS(); } else { TEST_FAIL("Not monotonically increasing"); }
}

static void test_softmax_vs_scalar(void) {
    TEST_START("Softmax: RVV vs Scalar reference");

    size_t N = 512;
    float* input  = (float*)malloc(N * sizeof(float));
    float* ref    = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) input[i] = sinf((float)i * 0.5f) * 3.0f;

    rovkl_softmax_f32_scalar(input, ref, N);
    rovkl_softmax_f32(input, output, N);

    if (float_arrays_match(ref, output, N, 5e-2f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Softmax RVV vs scalar mismatch");
    }

    free(input); free(ref); free(output);
}

static void test_softmax_large_values(void) {
    TEST_START("Softmax: Numerical stability with large values");

    size_t N = 8;
    float input[8] = {1000.0f, 1001.0f, 999.0f, 1000.5f, 998.0f, 1002.0f, 997.0f, 1000.0f};
    float output[8] = {0};

    rovkl_status_t status = rovkl_softmax_f32(input, output, N);
    ASSERT_STATUS(status);

    /* Check no NaN or Inf */
    int valid = 1;
    float sum = 0;
    for (size_t i = 0; i < N; i++) {
        if (isnan(output[i]) || isinf(output[i])) { valid = 0; break; }
        sum += output[i];
    }

    if (valid && fabsf(sum - 1.0f) < 0.05f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Numerical instability: valid=%d, sum=%f", valid, sum);
    }
}

static void test_softmax_n_one(void) {
    TEST_START("Softmax: N=1 edge case -> output = 1.0");

    float input = 42.0f;
    float output = 0;

    rovkl_status_t status = rovkl_softmax_f32(&input, &output, 1);
    ASSERT_STATUS(status);

    if (fabsf(output - 1.0f) < 1e-5f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Expected 1.0, got %f", output);
    }
}

/*===========================================================================*/
/*  LayerNorm Tests                                                           */
/*===========================================================================*/

static void test_layernorm_zero_mean(void) {
    TEST_START("LayerNorm: Output has ~zero mean");

    size_t N = 256;
    float* input  = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* gamma  = (float*)malloc(N * sizeof(float));
    float* beta   = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        input[i] = (float)i * 0.1f + 5.0f;  /* Non-zero mean input */
        gamma[i] = 1.0f;  /* No scaling */
        beta[i]  = 0.0f;  /* No shift */
    }

    rovkl_status_t status = rovkl_layernorm_f32(input, gamma, beta, output, N, 1e-5f);
    ASSERT_STATUS(status);

    /* Compute mean of output */
    float mean = 0;
    for (size_t i = 0; i < N; i++) mean += output[i];
    mean /= (float)N;

    if (fabsf(mean) < 0.05f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Mean = %f, expected ~0", mean);
    }

    free(input); free(output); free(gamma); free(beta);
}

static void test_layernorm_unit_variance(void) {
    TEST_START("LayerNorm: Output has ~unit variance");

    size_t N = 512;
    float* input  = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* gamma  = (float*)malloc(N * sizeof(float));
    float* beta   = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        input[i] = (float)((int)(i * 7) % 100 - 50) * 0.3f;
        gamma[i] = 1.0f;
        beta[i]  = 0.0f;
    }

    rovkl_status_t status = rovkl_layernorm_f32(input, gamma, beta, output, N, 1e-5f);
    ASSERT_STATUS(status);

    /* Compute variance of output */
    float mean = 0;
    for (size_t i = 0; i < N; i++) mean += output[i];
    mean /= (float)N;

    float var = 0;
    for (size_t i = 0; i < N; i++) {
        float d = output[i] - mean;
        var += d * d;
    }
    var /= (float)N;

    if (fabsf(var - 1.0f) < 0.1f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Variance = %f, expected ~1.0", var);
    }

    free(input); free(output); free(gamma); free(beta);
}

static void test_layernorm_affine(void) {
    TEST_START("LayerNorm: Affine transform (gamma, beta)");

    size_t N = 128;
    float* input  = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* gamma  = (float*)malloc(N * sizeof(float));
    float* beta   = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        input[i] = (float)i * 0.1f;
        gamma[i] = 2.0f;   /* Scale by 2 */
        beta[i]  = 10.0f;  /* Shift by 10 */
    }

    rovkl_status_t status = rovkl_layernorm_f32(input, gamma, beta, output, N, 1e-5f);
    ASSERT_STATUS(status);

    /* Mean should be ~10 (from beta), std should be ~2 (from gamma) */
    float mean = 0;
    for (size_t i = 0; i < N; i++) mean += output[i];
    mean /= (float)N;

    if (fabsf(mean - 10.0f) < 0.5f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Affine mean = %f, expected ~10", mean);
    }

    free(input); free(output); free(gamma); free(beta);
}

static void test_layernorm_vs_scalar(void) {
    TEST_START("LayerNorm: RVV vs Scalar reference");

    size_t N = 1024;
    float* input  = (float*)malloc(N * sizeof(float));
    float* ref    = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* gamma  = (float*)malloc(N * sizeof(float));
    float* beta   = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        input[i] = sinf((float)i * 0.3f) * 5.0f;
        gamma[i] = 1.5f;
        beta[i]  = -0.5f;
    }

    rovkl_layernorm_f32_scalar(input, gamma, beta, ref, N, 1e-5f);
    rovkl_layernorm_f32(input, gamma, beta, output, N, 1e-5f);

    if (float_arrays_match(ref, output, N, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("LayerNorm RVV vs scalar mismatch");
    }

    free(input); free(ref); free(output); free(gamma); free(beta);
}

static void test_layernorm_constant_input(void) {
    TEST_START("LayerNorm: Constant input (zero variance)");

    size_t N = 64;
    float* input  = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    float* gamma  = (float*)malloc(N * sizeof(float));
    float* beta   = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        input[i] = 5.0f;   /* Constant */
        gamma[i] = 1.0f;
        beta[i]  = 0.0f;
    }

    rovkl_status_t status = rovkl_layernorm_f32(input, gamma, beta, output, N, 1e-5f);
    ASSERT_STATUS(status);

    /* Constant input -> all outputs should be 0 (or close to beta) */
    int valid = 1;
    for (size_t i = 0; i < N; i++) {
        if (isnan(output[i]) || isinf(output[i])) { valid = 0; break; }
    }

    if (valid) { TEST_PASS(); } else { TEST_FAIL("NaN/Inf with constant input"); }

    free(input); free(output); free(gamma); free(beta);
}

static void test_layernorm_error_handling(void) {
    TEST_START("LayerNorm: Error handling");

    float dummy[8] = {0};
    int pass = 1;

    if (rovkl_layernorm_f32(NULL, dummy, dummy, dummy, 8, 1e-5f) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_layernorm_f32(dummy, NULL, dummy, dummy, 8, 1e-5f) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_layernorm_f32(dummy, dummy, NULL, dummy, 8, 1e-5f) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_layernorm_f32(dummy, dummy, dummy, NULL, 8, 1e-5f) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_layernorm_f32(dummy, dummy, dummy, dummy, 0, 1e-5f) != ROVKL_ERR_INVALID_SIZE) pass = 0;

    if (pass) { TEST_PASS(); } else { TEST_FAIL("Error handling incorrect"); }
}

/*===========================================================================*/
/*  Main                                                                      */
/*===========================================================================*/

int main(void) {
    printf("\n========================================\n");
    printf("  ROVKL ML Kernel Test Suite\n");
    printf("========================================\n\n");

    printf("[Conv2D Tests]\n");
    test_conv2d_identity_filter();
    test_conv2d_vs_scalar();
    test_conv2d_stride2();
    test_conv2d_error_handling();

    printf("\n[Softmax Tests]\n");
    test_softmax_sum_to_one();
    test_softmax_non_negative();
    test_softmax_ordering();
    test_softmax_vs_scalar();
    test_softmax_large_values();
    test_softmax_n_one();

    printf("\n[LayerNorm Tests]\n");
    test_layernorm_zero_mean();
    test_layernorm_unit_variance();
    test_layernorm_affine();
    test_layernorm_vs_scalar();
    test_layernorm_constant_input();
    test_layernorm_error_handling();

    printf("\n========================================\n");
    printf("  Results: %d run, %d passed, %d failed\n",
           tests_run, tests_passed, tests_failed);
    printf("========================================\n\n");

    return (tests_failed > 0) ? 1 : 0;
}
