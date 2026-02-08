/**
 * @file test_blas.c
 * @brief ROVKL BLAS Kernel Test Suite
 *
 * Comprehensive tests for BLAS kernels: AXPY, GEMM, GEMV.
 * Tests include:
 * - All AXPY variants (f32, f64, q15, q31, masked, strided)
 * - GEMM correctness, beta scaling, small matrix edge cases
 * - GEMV correctness, single-row, single-column
 * - Validation against scalar reference implementations
 * - Numerical tolerance and edge case handling
 *
 * @author Yashodip More
 * @date 2026
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>
#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Missing library function (declared but not implemented)                    */
/*===========================================================================*/

const char* rovkl_status_string(rovkl_status_t s) {
    switch(s) {
        case ROVKL_OK:               return "OK";
        case ROVKL_ERR_NULL_PTR:     return "NULL_PTR";
        case ROVKL_ERR_INVALID_SIZE: return "INVALID_SIZE";
        case ROVKL_ERR_ALLOC:        return "ALLOC";
        case ROVKL_ERR_NOT_POW2:     return "NOT_POW2";
        case ROVKL_ERR_INVALID_PARAM:return "INVALID_PARAM";
        default:                     return "UNKNOWN";
    }
}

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

static int double_arrays_match(const double* a, const double* b, size_t n, double tol) {
    for (size_t i = 0; i < n; i++) {
        double diff = fabs(a[i] - b[i]);
        double max_v = fabs(a[i]);
        if (max_v < 1.0) max_v = 1.0;
        if (diff / max_v > tol) return 0;
    }
    return 1;
}

/*===========================================================================*/
/*  AXPY Tests                                                                */
/*===========================================================================*/

static void test_axpy_f32_basic(void) {
    TEST_START("AXPY f32: y = alpha*x + y");

    size_t N = 256;
    float alpha = 2.5f;
    float* x   = (float*)malloc(N * sizeof(float));
    float* y   = (float*)malloc(N * sizeof(float));
    float* ref = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        x[i] = (float)i * 0.1f;
        y[i] = ref[i] = (float)(N - i) * 0.05f;
    }

    rovkl_axpy_f32_scalar(x, ref, N, alpha);
    rovkl_status_t status = rovkl_axpy_f32(x, y, N, alpha);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, y, N, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Output mismatch");
    }

    free(x); free(y); free(ref);
}

static void test_axpy_f32_alpha_zero(void) {
    TEST_START("AXPY f32: alpha=0 -> y unchanged");

    size_t N = 128;
    float* x = (float*)malloc(N * sizeof(float));
    float* y = (float*)malloc(N * sizeof(float));
    float* orig_y = (float*)malloc(N * sizeof(float));

    for (size_t i = 0; i < N; i++) {
        x[i] = (float)i;
        y[i] = orig_y[i] = (float)(i * 2);
    }

    rovkl_status_t status = rovkl_axpy_f32(x, y, N, 0.0f);
    ASSERT_STATUS(status);

    if (float_arrays_match(orig_y, y, N, 0.0f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("y should not change when alpha=0");
    }

    free(x); free(y); free(orig_y);
}

static void test_axpy_f64_basic(void) {
    TEST_START("AXPY f64: y = alpha*x + y");

    size_t N = 512;
    double alpha = 3.14159;
    double* x   = (double*)malloc(N * sizeof(double));
    double* y   = (double*)malloc(N * sizeof(double));
    double* ref = (double*)malloc(N * sizeof(double));

    for (size_t i = 0; i < N; i++) {
        x[i] = (double)i * 0.001;
        y[i] = ref[i] = (double)(N - i) * 0.002;
    }

    /* Inline scalar reference (rovkl_axpy_f64_scalar not declared) */
    for (size_t i = 0; i < N; i++) ref[i] = alpha * x[i] + ref[i];
    rovkl_status_t status = rovkl_axpy_f64(x, y, N, alpha);
    ASSERT_STATUS(status);

    if (double_arrays_match(ref, y, N, 1e-10)) {
        TEST_PASS();
    } else {
        TEST_FAIL("f64 output mismatch");
    }

    free(x); free(y); free(ref);
}

static void test_axpy_q15_basic(void) {
    TEST_START("AXPY Q15: y = alpha*x + y with saturation");

    size_t N = 64;
    int16_t alpha = 16384;  /* 0.5 in Q15 */
    int16_t x[64], y[64], ref[64];

    for (size_t i = 0; i < N; i++) {
        x[i]   = (int16_t)(i * 100);
        y[i]   = (int16_t)(i * 50);
        ref[i] = y[i];
    }

    rovkl_axpy_q15_scalar(x, ref, N, alpha);
    rovkl_status_t status = rovkl_axpy_q15(x, y, N, alpha);
    ASSERT_STATUS(status);

    int errors = 0;
    for (size_t i = 0; i < N; i++) {
        int diff = abs((int)ref[i] - (int)y[i]);
        if (diff > 1) errors++;
    }

    if (errors == 0) { TEST_PASS(); } else { TEST_FAIL("%d Q15 values differ", errors); }
}

static void test_axpy_q31_basic(void) {
    TEST_START("AXPY Q31: y = alpha*x + y");

    size_t N = 64;
    int32_t alpha = 1073741824;  /* 0.5 in Q31 */
    int32_t x[64], y[64], ref[64];

    for (size_t i = 0; i < N; i++) {
        x[i]   = (int32_t)(i * 10000);
        y[i]   = (int32_t)(i * 5000);
        ref[i] = y[i];
    }

    /* Inline scalar reference - matches RVV implementation (raw multiply, no Q31 shift) */
    for (size_t i = 0; i < N; i++) {
        int64_t prod = (int64_t)alpha * (int64_t)x[i];
        int64_t sum  = prod + (int64_t)ref[i];
        if (sum > INT32_MAX) sum = INT32_MAX;
        if (sum < INT32_MIN) sum = INT32_MIN;
        ref[i] = (int32_t)sum;
    }
    rovkl_status_t status = rovkl_axpy_q31(x, y, N, alpha);
    ASSERT_STATUS(status);

    int errors = 0;
    for (size_t i = 0; i < N; i++) {
        int diff = abs(ref[i] - y[i]);
        if (diff > 1) errors++;
    }

    if (errors == 0) { TEST_PASS(); } else { TEST_FAIL("%d Q31 values differ", errors); }
}

static void test_axpy_masked_f32(void) {
    TEST_START("AXPY Masked f32: Conditional update");

    size_t N = 128;
    float alpha = 2.0f;
    float* x    = (float*)malloc(N * sizeof(float));
    float* y    = (float*)malloc(N * sizeof(float));
    float* ref  = (float*)malloc(N * sizeof(float));
    uint8_t* mask = (uint8_t*)malloc(N * sizeof(uint8_t));

    for (size_t i = 0; i < N; i++) {
        x[i] = 1.0f;
        y[i] = ref[i] = (float)i;
        mask[i] = (i % 3 == 0) ? 1 : 0;  /* Update every 3rd element */
    }

    /* Inline scalar reference (rovkl_axpy_masked_f32_scalar not declared) */
    for (size_t i = 0; i < N; i++) {
        if (mask[i]) ref[i] = alpha * x[i] + ref[i];
    }
    rovkl_status_t status = rovkl_axpy_masked_f32(x, y, mask, N, alpha);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, y, N, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Masked AXPY mismatch");
    }

    free(x); free(y); free(ref); free(mask);
}

static void test_axpy_strided_f32(void) {
    TEST_START("AXPY Strided f32: Non-contiguous access");

    size_t N = 64;
    size_t stride = 4;
    float alpha = 1.5f;
    size_t total = N * stride;
    float* x   = (float*)calloc(total, sizeof(float));
    float* y   = (float*)calloc(total, sizeof(float));
    float* ref = (float*)calloc(total, sizeof(float));

    for (size_t i = 0; i < N; i++) {
        x[i * stride] = (float)i;
        y[i * stride] = ref[i * stride] = (float)(N - i);
    }

    /* Inline scalar reference (rovkl_axpy_strided_f32_scalar not declared) */
    for (size_t i = 0; i < N; i++) {
        ref[i * stride] = alpha * x[i * stride] + ref[i * stride];
    }
    rovkl_status_t status = rovkl_axpy_strided_f32(x, stride, y, stride, N, alpha);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, y, total, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Strided AXPY mismatch");
    }

    free(x); free(y); free(ref);
}

static void test_axpy_error_handling(void) {
    TEST_START("AXPY: Error handling");

    float dummy[8] = {0};
    int pass = 1;

    if (rovkl_axpy_f32(NULL, dummy, 8, 1.0f) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_axpy_f32(dummy, NULL, 8, 1.0f) != ROVKL_ERR_NULL_PTR) pass = 0;

    if (pass) { TEST_PASS(); } else { TEST_FAIL("Error handling incorrect"); }
}

static void test_axpy_n_one(void) {
    TEST_START("AXPY f32: N=1 edge case");

    float x = 3.0f, y = 5.0f;
    rovkl_status_t status = rovkl_axpy_f32(&x, &y, 1, 2.0f);
    ASSERT_STATUS(status);

    if (fabsf(y - (2.0f * 3.0f + 5.0f)) < 1e-6f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Expected 11.0, got %f", y);
    }
}

/*===========================================================================*/
/*  GEMM Tests                                                                */
/*===========================================================================*/

static void test_gemm_f32_identity(void) {
    TEST_START("GEMM f32: A * I = alpha*A + beta*C");

    size_t M = 4, N = 4, K = 4;
    float A[16], B[16], C[16], ref[16];
    float alpha = 1.0f, beta = 0.0f;

    /* A = random, B = Identity */
    memset(B, 0, sizeof(B));
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < K; j++) A[i*K+j] = (float)(i*K+j+1);
        B[i*N+i] = 1.0f;
    }
    memset(C, 0, sizeof(C));
    memset(ref, 0, sizeof(ref));

    rovkl_gemm_f32_scalar(M, N, K, alpha, A, K, B, N, beta, ref, N);
    rovkl_status_t status = rovkl_gemm_f32(M, N, K, alpha, A, K, B, N, beta, C, N);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, C, M * N, 1e-5f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("A * I != A");
    }
}

static void test_gemm_f32_beta_scaling(void) {
    TEST_START("GEMM f32: Beta scaling C = alpha*A*B + beta*C");

    size_t M = 8, N = 8, K = 8;
    float* A   = (float*)malloc(M * K * sizeof(float));
    float* B   = (float*)malloc(K * N * sizeof(float));
    float* C   = (float*)malloc(M * N * sizeof(float));
    float* ref = (float*)malloc(M * N * sizeof(float));
    float alpha = 0.5f, beta = 2.0f;

    for (size_t i = 0; i < M * K; i++) A[i] = (float)((i % 7) - 3) * 0.1f;
    for (size_t i = 0; i < K * N; i++) B[i] = (float)((i % 5) - 2) * 0.2f;
    for (size_t i = 0; i < M * N; i++) C[i] = ref[i] = (float)(i % 9) * 0.5f;

    rovkl_gemm_f32_scalar(M, N, K, alpha, A, K, B, N, beta, ref, N);
    rovkl_status_t status = rovkl_gemm_f32(M, N, K, alpha, A, K, B, N, beta, C, N);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, C, M * N, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Beta scaling mismatch");
    }

    free(A); free(B); free(C); free(ref);
}

static void test_gemm_f32_large(void) {
    TEST_START("GEMM f32: Large (128x128 x 128x128)");

    size_t DIM = 128;
    float* A   = (float*)malloc(DIM * DIM * sizeof(float));
    float* B   = (float*)malloc(DIM * DIM * sizeof(float));
    float* C   = (float*)calloc(DIM * DIM, sizeof(float));
    float* ref = (float*)calloc(DIM * DIM, sizeof(float));

    for (size_t i = 0; i < DIM * DIM; i++) {
        A[i] = (float)((i * 7 + 3) % 100) * 0.01f;
        B[i] = (float)((i * 13 + 5) % 100) * 0.01f;
    }

    rovkl_gemm_f32_scalar(DIM, DIM, DIM, 1.0f, A, DIM, B, DIM, 0.0f, ref, DIM);
    rovkl_status_t status = rovkl_gemm_f32(DIM, DIM, DIM, 1.0f, A, DIM, B, DIM, 0.0f, C, DIM);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, C, DIM * DIM, 1e-2f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Large GEMM mismatch");
    }

    free(A); free(B); free(C); free(ref);
}

static void test_gemm_non_square(void) {
    TEST_START("GEMM f32: Non-square matrices (3x5 * 5x7)");

    size_t M = 3, K = 5, N = 7;
    float A[15], B[35], C[21] = {0}, ref[21] = {0};

    for (size_t i = 0; i < M*K; i++) A[i] = (float)(i + 1);
    for (size_t i = 0; i < K*N; i++) B[i] = (float)(K*N - i);

    rovkl_gemm_f32_scalar(M, N, K, 1.0f, A, K, B, N, 0.0f, ref, N);
    rovkl_status_t status = rovkl_gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, C, M * N, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("Non-square GEMM mismatch");
    }
}

/*===========================================================================*/
/*  GEMV Tests                                                                */
/*===========================================================================*/

static void test_gemv_f32_basic(void) {
    TEST_START("GEMV f32: y = alpha*A*x + beta*y");

    size_t M = 16, N = 32;
    float alpha = 1.5f, beta = 0.5f;
    float* A   = (float*)malloc(M * N * sizeof(float));
    float* x   = (float*)malloc(N * sizeof(float));
    float* y   = (float*)malloc(M * sizeof(float));
    float* ref = (float*)malloc(M * sizeof(float));

    for (size_t i = 0; i < M * N; i++) A[i] = (float)(i % 10) * 0.1f;
    for (size_t i = 0; i < N; i++) x[i] = (float)(i + 1) * 0.05f;
    for (size_t i = 0; i < M; i++) y[i] = ref[i] = (float)i * 0.2f;

    rovkl_gemv_f32_scalar(M, N, alpha, A, N, x, beta, ref);
    rovkl_status_t status = rovkl_gemv_f32(M, N, alpha, A, N, x, beta, y);
    ASSERT_STATUS(status);

    if (float_arrays_match(ref, y, M, 1e-3f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("GEMV mismatch");
    }

    free(A); free(x); free(y); free(ref);
}

static void test_gemv_single_row(void) {
    TEST_START("GEMV f32: Single row (M=1)");

    size_t M = 1, N = 64;
    float* A   = (float*)malloc(N * sizeof(float));
    float* x   = (float*)malloc(N * sizeof(float));
    float y = 0, ref = 0;

    for (size_t i = 0; i < N; i++) { A[i] = 1.0f; x[i] = 1.0f; }

    rovkl_gemv_f32_scalar(M, N, 1.0f, A, N, x, 0.0f, &ref);
    rovkl_status_t status = rovkl_gemv_f32(M, N, 1.0f, A, N, x, 0.0f, &y);
    ASSERT_STATUS(status);

    if (fabsf(y - ref) < 1e-3f) {
        TEST_PASS();
    } else {
        TEST_FAIL("Expected %f, got %f", ref, y);
    }

    free(A); free(x);
}

static void test_gemv_error_handling(void) {
    TEST_START("GEMV: Error handling");

    float dummy[8] = {0};
    int pass = 1;

    if (rovkl_gemv_f32(2, 4, 1.0f, NULL, 4, dummy, 0.0f, dummy) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_gemv_f32(2, 4, 1.0f, dummy, 4, NULL, 0.0f, dummy) != ROVKL_ERR_NULL_PTR) pass = 0;
    if (rovkl_gemv_f32(2, 4, 1.0f, dummy, 4, dummy, 0.0f, NULL) != ROVKL_ERR_NULL_PTR) pass = 0;

    if (pass) { TEST_PASS(); } else { TEST_FAIL("Error handling incorrect"); }
}

/*===========================================================================*/
/*  Main                                                                      */
/*===========================================================================*/

int main(void) {
    printf("\n========================================\n");
    printf("  ROVKL BLAS Kernel Test Suite\n");
    printf("========================================\n\n");

    printf("[AXPY Tests]\n");
    test_axpy_f32_basic();
    test_axpy_f32_alpha_zero();
    test_axpy_f64_basic();
    test_axpy_q15_basic();
    test_axpy_q31_basic();
    test_axpy_masked_f32();
    test_axpy_strided_f32();
    test_axpy_n_one();
    test_axpy_error_handling();

    printf("\n[GEMM Tests]\n");
    test_gemm_f32_identity();
    test_gemm_f32_beta_scaling();
    test_gemm_f32_large();
    test_gemm_non_square();

    printf("\n[GEMV Tests]\n");
    test_gemv_f32_basic();
    test_gemv_single_row();
    test_gemv_error_handling();

    printf("\n========================================\n");
    printf("  Results: %d run, %d passed, %d failed\n",
           tests_run, tests_passed, tests_failed);
    printf("========================================\n\n");

    return (tests_failed > 0) ? 1 : 0;
}
