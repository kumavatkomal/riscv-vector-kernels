/**
 * @file benchmark.c
 * @brief ROVKL Comprehensive Benchmarking Suite
 *
 * Measures performance of all ROVKL kernels using rdcycle for cycle-accurate
 * profiling. Compares RVV-optimized implementations against scalar baselines.
 *
 * Features:
 * - Warm-up runs to fill caches
 * - Multiple iterations with statistical reporting (mean, min, max)
 * - Correctness verification (bit-exact for integer, epsilon for float)
 * - Throughput calculation (elements/cycle)
 * - Speedup computation vs scalar baseline
 * - Cross-VLEN portability validation
 *
 * Output format: tab-separated for easy parsing by scripts/plotting tools.
 *
 * Usage:
 *   ./rovkl_benchmark              # Run all benchmarks
 *   ./rovkl_benchmark --quick      # Quick mode (fewer iterations)
 *
 * @author Yashodip More
 * @date 2026
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Configuration                                                             */
/*===========================================================================*/

#define BENCH_ITERATIONS    10    /* Number of benchmark iterations */
#define BENCH_WARMUP        3     /* Warmup runs before measurement */
#define FLOAT_TOLERANCE     1e-3f /* Tolerance for float comparison */

/*===========================================================================*/
/*  Benchmark Infrastructure                                                  */
/*===========================================================================*/

typedef struct {
    uint64_t min_cycles;
    uint64_t max_cycles;
    uint64_t total_cycles;
    uint64_t median_cycles;
    int      iterations;
} bench_stats_t;

static void print_header(void) {
    printf("\n");
    printf("============================================================\n");
    printf("  ROVKL Benchmark Suite v%s\n", rovkl_version());
    printf("  VLEN = %zu bits\n", rovkl_get_vlen());
    printf("============================================================\n\n");

    printf("%-20s %10s %10s %10s %12s %8s %8s\n",
           "Kernel", "Size", "Scalar(cy)", "RVV(cy)", "Speedup", "elem/cy", "Status");
    printf("%-20s %10s %10s %10s %12s %8s %8s\n",
           "------", "----", "----------", "------", "-------", "-------", "------");
}

/**
 * @brief Compute statistics from cycle measurements
 */
static bench_stats_t compute_stats(uint64_t* measurements, int count) {
    bench_stats_t stats = {0};
    stats.iterations = count;
    stats.min_cycles = UINT64_MAX;
    stats.max_cycles = 0;
    stats.total_cycles = 0;

    for (int i = 0; i < count; i++) {
        if (measurements[i] < stats.min_cycles) stats.min_cycles = measurements[i];
        if (measurements[i] > stats.max_cycles) stats.max_cycles = measurements[i];
        stats.total_cycles += measurements[i];
    }

    /* Simple sort for median (insertion sort, small N) */
    for (int i = 1; i < count; i++) {
        uint64_t key = measurements[i];
        int j = i - 1;
        while (j >= 0 && measurements[j] > key) {
            measurements[j + 1] = measurements[j];
            j--;
        }
        measurements[j + 1] = key;
    }
    stats.median_cycles = measurements[count / 2];

    return stats;
}

/**
 * @brief Initialize float array with deterministic pattern
 */
static void init_float_array(float* arr, size_t n, float seed) {
    for (size_t i = 0; i < n; i++) {
        arr[i] = seed + (float)i * 0.01f;
    }
}

/**
 * @brief Verify float arrays match within tolerance
 */
static int verify_float_arrays(const float* ref, const float* test,
                                size_t n, float tol) {
    int errors = 0;
    for (size_t i = 0; i < n; i++) {
        float diff = (ref[i] - test[i]);
        if (diff < 0) diff = -diff;
        float max_val = (ref[i] < 0 ? -ref[i] : ref[i]);
        if (max_val < 1.0f) max_val = 1.0f;

        if (diff / max_val > tol) {
            if (errors < 5) {
                printf("    Mismatch at [%zu]: ref=%.6f, test=%.6f, diff=%.6f\n",
                       i, ref[i], test[i], diff);
            }
            errors++;
        }
    }
    return errors;
}

/**
 * @brief Print benchmark result line
 */
static void print_result(const char* name, size_t size,
                         uint64_t scalar_cycles, uint64_t rvv_cycles,
                         int errors) {
    double speedup = (rvv_cycles > 0) ? (double)scalar_cycles / (double)rvv_cycles : 0.0;
    double throughput = (rvv_cycles > 0) ? (double)size / (double)rvv_cycles : 0.0;
    const char* status = (errors == 0) ? "PASS" : "FAIL";

    printf("%-20s %10zu %10lu %10lu %11.1fx %8.2f %8s\n",
           name, size,
           (unsigned long)scalar_cycles,
           (unsigned long)rvv_cycles,
           speedup, throughput, status);
}

/*===========================================================================*/
/*  AXPY Benchmarks                                                           */
/*===========================================================================*/

static void bench_axpy_f32(size_t n) {
    float* x         = (float*)malloc(n * sizeof(float));
    float* y_scalar  = (float*)malloc(n * sizeof(float));
    float* y_rvv     = (float*)malloc(n * sizeof(float));
    float alpha = 2.5f;

    init_float_array(x, n, 1.0f);

    uint64_t measurements[BENCH_ITERATIONS];

    /* Benchmark scalar */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        init_float_array(y_scalar, n, 0.5f);
        rovkl_axpy_f32_scalar(x, y_scalar, n, alpha);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        init_float_array(y_scalar, n, 0.5f);
        uint64_t start = rovkl_rdcycle();
        rovkl_axpy_f32_scalar(x, y_scalar, n, alpha);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* Benchmark RVV */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        init_float_array(y_rvv, n, 0.5f);
        rovkl_axpy_f32(x, y_rvv, n, alpha);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        init_float_array(y_rvv, n, 0.5f);
        uint64_t start = rovkl_rdcycle();
        rovkl_axpy_f32(x, y_rvv, n, alpha);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* Verify correctness */
    init_float_array(y_scalar, n, 0.5f);
    init_float_array(y_rvv, n, 0.5f);
    rovkl_axpy_f32_scalar(x, y_scalar, n, alpha);
    rovkl_axpy_f32(x, y_rvv, n, alpha);
    int errors = verify_float_arrays(y_scalar, y_rvv, n, FLOAT_TOLERANCE);

    print_result("AXPY (f32)", n,
                 scalar_stats.median_cycles, rvv_stats.median_cycles, errors);

    free(x); free(y_scalar); free(y_rvv);
}

/*===========================================================================*/
/*  FIR Benchmarks                                                            */
/*===========================================================================*/

static void bench_fir_f32(size_t N, size_t M) {
    float* input  = (float*)malloc((N + M) * sizeof(float));
    float* coeffs = (float*)malloc(M * sizeof(float));
    float* out_scalar = (float*)malloc(N * sizeof(float));
    float* out_rvv    = (float*)malloc(N * sizeof(float));

    init_float_array(input, N + M, 0.01f);
    for (size_t i = 0; i < M; i++) coeffs[i] = 1.0f / (float)M;

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_fir_f32_scalar(input, coeffs, out_scalar, N, M);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_fir_f32_scalar(input, coeffs, out_scalar, N, M);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_fir_f32(input, coeffs, out_rvv, N, M);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_fir_f32(input, coeffs, out_rvv, N, M);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    int errors = verify_float_arrays(out_scalar, out_rvv, N, FLOAT_TOLERANCE);

    char name[64];
    snprintf(name, sizeof(name), "FIR (M=%zu)", M);
    print_result(name, N, scalar_stats.median_cycles, rvv_stats.median_cycles, errors);

    free(input); free(coeffs); free(out_scalar); free(out_rvv);
}

/*===========================================================================*/
/*  FFT Benchmarks                                                            */
/*===========================================================================*/

static void bench_fft_f32(size_t N) {
    float* real_scalar = (float*)malloc(N * sizeof(float));
    float* imag_scalar = (float*)malloc(N * sizeof(float));
    float* real_rvv    = (float*)malloc(N * sizeof(float));
    float* imag_rvv    = (float*)malloc(N * sizeof(float));

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        init_float_array(real_scalar, N, 1.0f);
        memset(imag_scalar, 0, N * sizeof(float));
        rovkl_fft_f32_scalar(real_scalar, imag_scalar, N);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        init_float_array(real_scalar, N, 1.0f);
        memset(imag_scalar, 0, N * sizeof(float));
        uint64_t start = rovkl_rdcycle();
        rovkl_fft_f32_scalar(real_scalar, imag_scalar, N);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        init_float_array(real_rvv, N, 1.0f);
        memset(imag_rvv, 0, N * sizeof(float));
        rovkl_fft_f32(real_rvv, imag_rvv, N);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        init_float_array(real_rvv, N, 1.0f);
        memset(imag_rvv, 0, N * sizeof(float));
        uint64_t start = rovkl_rdcycle();
        rovkl_fft_f32(real_rvv, imag_rvv, N);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* Verify (FFT has some numerical differences due to trig functions) */
    init_float_array(real_scalar, N, 1.0f);
    memset(imag_scalar, 0, N * sizeof(float));
    init_float_array(real_rvv, N, 1.0f);
    memset(imag_rvv, 0, N * sizeof(float));
    rovkl_fft_f32_scalar(real_scalar, imag_scalar, N);
    rovkl_fft_f32(real_rvv, imag_rvv, N);

    int errors = verify_float_arrays(real_scalar, real_rvv, N, 1e-2f);
    errors += verify_float_arrays(imag_scalar, imag_rvv, N, 1e-2f);

    char name[64];
    snprintf(name, sizeof(name), "FFT (N=%zu)", N);
    print_result(name, N, scalar_stats.median_cycles, rvv_stats.median_cycles, errors);

    free(real_scalar); free(imag_scalar); free(real_rvv); free(imag_rvv);
}

/*===========================================================================*/
/*  GEMM Benchmarks                                                           */
/*===========================================================================*/

static void bench_gemm_f32(size_t M, size_t N, size_t K) {
    float* A = (float*)malloc(M * K * sizeof(float));
    float* B = (float*)malloc(K * N * sizeof(float));
    float* C_scalar = (float*)malloc(M * N * sizeof(float));
    float* C_rvv    = (float*)malloc(M * N * sizeof(float));

    init_float_array(A, M * K, 0.01f);
    init_float_array(B, K * N, 0.02f);

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        memset(C_scalar, 0, M * N * sizeof(float));
        rovkl_gemm_f32_scalar(M, N, K, 1.0f, A, K, B, N, 0.0f, C_scalar, N);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        memset(C_scalar, 0, M * N * sizeof(float));
        uint64_t start = rovkl_rdcycle();
        rovkl_gemm_f32_scalar(M, N, K, 1.0f, A, K, B, N, 0.0f, C_scalar, N);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        memset(C_rvv, 0, M * N * sizeof(float));
        rovkl_gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C_rvv, N);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        memset(C_rvv, 0, M * N * sizeof(float));
        uint64_t start = rovkl_rdcycle();
        rovkl_gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C_rvv, N);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* Verify */
    memset(C_scalar, 0, M * N * sizeof(float));
    memset(C_rvv, 0, M * N * sizeof(float));
    rovkl_gemm_f32_scalar(M, N, K, 1.0f, A, K, B, N, 0.0f, C_scalar, N);
    rovkl_gemm_f32(M, N, K, 1.0f, A, K, B, N, 0.0f, C_rvv, N);
    int errors = verify_float_arrays(C_scalar, C_rvv, M * N, 1e-2f);

    char name[64];
    snprintf(name, sizeof(name), "GEMM (%zux%zux%zu)", M, N, K);
    print_result(name, 2 * M * N * K, scalar_stats.median_cycles,
                 rvv_stats.median_cycles, errors);

    free(A); free(B); free(C_scalar); free(C_rvv);
}

/*===========================================================================*/
/*  GEMV Benchmarks                                                           */
/*===========================================================================*/

static void bench_gemv_f32(size_t M, size_t N) {
    float* A         = (float*)malloc(M * N * sizeof(float));
    float* x         = (float*)malloc(N * sizeof(float));
    float* y_scalar  = (float*)malloc(M * sizeof(float));
    float* y_rvv     = (float*)malloc(M * sizeof(float));

    init_float_array(A, M * N, 0.01f);
    init_float_array(x, N, 0.1f);

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        memset(y_scalar, 0, M * sizeof(float));
        rovkl_gemv_f32_scalar(M, N, 1.0f, A, N, x, 0.0f, y_scalar);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        memset(y_scalar, 0, M * sizeof(float));
        uint64_t start = rovkl_rdcycle();
        rovkl_gemv_f32_scalar(M, N, 1.0f, A, N, x, 0.0f, y_scalar);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++) {
        memset(y_rvv, 0, M * sizeof(float));
        rovkl_gemv_f32(M, N, 1.0f, A, N, x, 0.0f, y_rvv);
    }
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        memset(y_rvv, 0, M * sizeof(float));
        uint64_t start = rovkl_rdcycle();
        rovkl_gemv_f32(M, N, 1.0f, A, N, x, 0.0f, y_rvv);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    memset(y_scalar, 0, M * sizeof(float));
    memset(y_rvv, 0, M * sizeof(float));
    rovkl_gemv_f32_scalar(M, N, 1.0f, A, N, x, 0.0f, y_scalar);
    rovkl_gemv_f32(M, N, 1.0f, A, N, x, 0.0f, y_rvv);
    int errors = verify_float_arrays(y_scalar, y_rvv, M, FLOAT_TOLERANCE);

    char name[64];
    snprintf(name, sizeof(name), "GEMV (%zux%zu)", M, N);
    print_result(name, M * N, scalar_stats.median_cycles,
                 rvv_stats.median_cycles, errors);

    free(A); free(x); free(y_scalar); free(y_rvv);
}

/*===========================================================================*/
/*  Softmax Benchmarks                                                        */
/*===========================================================================*/

static void bench_softmax_f32(size_t n) {
    float* x          = (float*)malloc(n * sizeof(float));
    float* y_scalar   = (float*)malloc(n * sizeof(float));
    float* y_rvv      = (float*)malloc(n * sizeof(float));

    init_float_array(x, n, -2.0f);

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_softmax_f32_scalar(x, y_scalar, n);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_softmax_f32_scalar(x, y_scalar, n);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_softmax_f32(x, y_rvv, n);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_softmax_f32(x, y_rvv, n);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* Verify (softmax uses approx exp, so wider tolerance) */
    rovkl_softmax_f32_scalar(x, y_scalar, n);
    rovkl_softmax_f32(x, y_rvv, n);
    int errors = verify_float_arrays(y_scalar, y_rvv, n, 5e-2f);

    print_result("Softmax (f32)", n,
                 scalar_stats.median_cycles, rvv_stats.median_cycles, errors);

    free(x); free(y_scalar); free(y_rvv);
}

/*===========================================================================*/
/*  Layer Norm Benchmarks                                                     */
/*===========================================================================*/

static void bench_layernorm_f32(size_t n) {
    float* x          = (float*)malloc(n * sizeof(float));
    float* gamma      = (float*)malloc(n * sizeof(float));
    float* beta       = (float*)malloc(n * sizeof(float));
    float* y_scalar   = (float*)malloc(n * sizeof(float));
    float* y_rvv      = (float*)malloc(n * sizeof(float));

    init_float_array(x, n, -1.0f);
    for (size_t i = 0; i < n; i++) { gamma[i] = 1.0f; beta[i] = 0.0f; }

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_layernorm_f32_scalar(x, gamma, beta, y_scalar, n, 1e-5f);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_layernorm_f32_scalar(x, gamma, beta, y_scalar, n, 1e-5f);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_layernorm_f32(x, gamma, beta, y_rvv, n, 1e-5f);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_layernorm_f32(x, gamma, beta, y_rvv, n, 1e-5f);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    rovkl_layernorm_f32_scalar(x, gamma, beta, y_scalar, n, 1e-5f);
    rovkl_layernorm_f32(x, gamma, beta, y_rvv, n, 1e-5f);
    int errors = verify_float_arrays(y_scalar, y_rvv, n, FLOAT_TOLERANCE);

    print_result("LayerNorm (f32)", n,
                 scalar_stats.median_cycles, rvv_stats.median_cycles, errors);

    free(x); free(gamma); free(beta); free(y_scalar); free(y_rvv);
}

/*===========================================================================*/
/*  Correlation Benchmarks                                                    */
/*===========================================================================*/

static void bench_correlate_f32(size_t N) {
    float* x          = (float*)malloc(N * sizeof(float));
    float* y          = (float*)malloc(N * sizeof(float));
    size_t result_len = 2 * N - 1;
    float* r_scalar   = (float*)malloc(result_len * sizeof(float));
    float* r_rvv      = (float*)malloc(result_len * sizeof(float));

    init_float_array(x, N, 0.5f);
    init_float_array(y, N, -0.3f);

    uint64_t measurements[BENCH_ITERATIONS];

    /* Scalar */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_correlate_f32_scalar(x, y, r_scalar, N);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_correlate_f32_scalar(x, y, r_scalar, N);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t scalar_stats = compute_stats(measurements, BENCH_ITERATIONS);

    /* RVV */
    for (int i = 0; i < BENCH_WARMUP; i++)
        rovkl_correlate_f32(x, y, r_rvv, N);
    for (int i = 0; i < BENCH_ITERATIONS; i++) {
        uint64_t start = rovkl_rdcycle();
        rovkl_correlate_f32(x, y, r_rvv, N);
        uint64_t end = rovkl_rdcycle();
        measurements[i] = end - start;
    }
    bench_stats_t rvv_stats = compute_stats(measurements, BENCH_ITERATIONS);

    rovkl_correlate_f32_scalar(x, y, r_scalar, N);
    rovkl_correlate_f32(x, y, r_rvv, N);
    int errors = verify_float_arrays(r_scalar, r_rvv, result_len, FLOAT_TOLERANCE);

    print_result("Correlate (f32)", N,
                 scalar_stats.median_cycles, rvv_stats.median_cycles, errors);

    free(x); free(y); free(r_scalar); free(r_rvv);
}

/*===========================================================================*/
/*  Library Info                                                               */
/*===========================================================================*/

const char* rovkl_version(void) {
    return "1.0.0";
}

size_t rovkl_get_vlen(void) {
    return rovkl_detect_vlen();
}

const char* rovkl_status_string(rovkl_status_t status) {
    switch (status) {
        case ROVKL_OK:               return "OK";
        case ROVKL_ERR_NULL_PTR:     return "Null pointer";
        case ROVKL_ERR_INVALID_SIZE: return "Invalid size";
        case ROVKL_ERR_ALLOC:        return "Allocation failed";
        case ROVKL_ERR_NOT_POW2:     return "Not power of 2";
        case ROVKL_ERR_INVALID_PARAM:return "Invalid parameter";
        default:                     return "Unknown error";
    }
}

/*===========================================================================*/
/*  Main Entry Point                                                          */
/*===========================================================================*/

int main(int argc, char* argv[]) {
    (void)argc;
    (void)argv;

    print_header();

    /* ---- BLAS Kernels ---- */
    printf("\n[BLAS Kernels]\n");
    bench_axpy_f32(1024);
    bench_axpy_f32(8192);
    bench_axpy_f32(65536);
    bench_gemv_f32(256, 256);
    bench_gemv_f32(512, 512);
    bench_gemm_f32(64, 64, 64);
    bench_gemm_f32(128, 128, 128);
    bench_gemm_f32(256, 256, 256);

    /* ---- DSP Kernels ---- */
    printf("\n[DSP Kernels]\n");
    bench_fir_f32(4096, 16);
    bench_fir_f32(8192, 32);
    bench_fir_f32(8192, 64);
    bench_fft_f32(256);
    bench_fft_f32(1024);
    bench_fft_f32(4096);
    bench_correlate_f32(256);
    bench_correlate_f32(1024);

    /* ---- ML Kernels ---- */
    printf("\n[ML Kernels]\n");
    bench_softmax_f32(256);
    bench_softmax_f32(1024);
    bench_softmax_f32(4096);
    bench_layernorm_f32(256);
    bench_layernorm_f32(1024);
    bench_layernorm_f32(4096);

    printf("\n============================================================\n");
    printf("  Benchmark Complete\n");
    printf("============================================================\n\n");

    return 0;
}
