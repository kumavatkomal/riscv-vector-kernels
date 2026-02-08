/**
 * @file gemm.c
 * @brief Optimized GEMM (C = alpha*A*B + beta*C) using RISC-V Vector Extension
 *
 * Implements tiled General Matrix Multiply with vectorized inner product.
 * The algorithm tiles along all three dimensions (M, N, K) for cache
 * efficiency, and vectorizes the N-dimension inner loop using vfmacc.
 *
 * Tile sizes can be auto-tuned via the Python auto-tuner or set
 * at compile time via ROVKL_DEFAULT_TILE_M/N/K macros.
 *
 * Optimization Strategy:
 * - 3-level tiling for L1/L2 cache utilization
 * - Vectorize along N dimension (column direction)
 * - LMUL=8 for maximum SIMD width
 * - Broadcast A[i][k] (scalar-vector multiply) to reduce loads
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Compile-Time Tile Sizes (Override via auto-tuner or CMake)                */
/*===========================================================================*/

#ifndef ROVKL_DEFAULT_TILE_M
#define ROVKL_DEFAULT_TILE_M 64
#endif

#ifndef ROVKL_DEFAULT_TILE_N
#define ROVKL_DEFAULT_TILE_N 128
#endif

#ifndef ROVKL_DEFAULT_TILE_K
#define ROVKL_DEFAULT_TILE_K 64
#endif

/*===========================================================================*/
/*  GEMM Micro-Kernel  (Vectorized N-dimension)                               */
/*===========================================================================*/

/**
 * @brief GEMM micro-kernel: process one tile
 *
 * Computes C[i0:imax, j0:jmax] += A[i0:imax, k0:kmax] * B[k0:kmax, j0:jmax]
 *
 * The inner loop broadcasts A[i][k] as a scalar and multiplies it with
 * a vector of B[k][j:j+vl], accumulating into C[i][j:j+vl].
 * This maximizes reuse of B elements from the vector registers.
 */
static void gemm_microkernel_f32(
    size_t i0, size_t imax,
    size_t j0, size_t jmax,
    size_t k0, size_t kmax,
    float alpha,
    const float* ROVKL_RESTRICT A, size_t lda,
    const float* ROVKL_RESTRICT B, size_t ldb,
    float*       ROVKL_RESTRICT C, size_t ldc
) {
    for (size_t i = i0; i < imax; i++) {
        for (size_t k = k0; k < kmax; k++) {
            /*
             * Broadcast A[i][k] * alpha as scalar.
             * This single value multiplies an entire vector of B elements.
             * register reuse: a_ik stays in a scalar register.
             */
            float a_ik = alpha * A[i * lda + k];

            size_t j = j0;
            while (j < jmax) {
                size_t vl = __riscv_vsetvl_e32m8(jmax - j);

                /* Load B[k, j:j+vl] */
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(&B[k * ldb + j], vl);

                /* Load C[i, j:j+vl] */
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(&C[i * ldc + j], vl);

                /*
                 * FMA: C[i,j] += a_ik * B[k,j]
                 * __riscv_vfmacc_vf: vc = vc + a_ik * vb
                 * Single cycle, max throughput with LMUL=8
                 */
                vc = __riscv_vfmacc_vf_f32m8(vc, a_ik, vb, vl);

                /* Store C[i, j:j+vl] */
                __riscv_vse32_v_f32m8(&C[i * ldc + j], vc, vl);

                j += vl;
            }
        }
    }
}

/*===========================================================================*/
/*  Beta Scaling: C = beta * C                                                */
/*===========================================================================*/

/**
 * @brief Scale matrix C by beta
 *
 * Handles special cases:
 *   beta == 0: zero out C (avoid NaN from 0 * NaN)
 *   beta == 1: no-op
 *   otherwise: C *= beta
 */
static void gemm_scale_c_f32(
    size_t M, size_t N,
    float beta,
    float* ROVKL_RESTRICT C, size_t ldc
) {
    if (beta == 1.0f) return;

    if (beta == 0.0f) {
        /* Zero out C (handle NaN correctly) */
        for (size_t i = 0; i < M; i++) {
            size_t j = 0;
            while (j < N) {
                size_t vl = __riscv_vsetvl_e32m8(N - j);
                vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
                __riscv_vse32_v_f32m8(&C[i * ldc + j], vzero, vl);
                j += vl;
            }
        }
    } else {
        /* Scale C by beta */
        for (size_t i = 0; i < M; i++) {
            size_t j = 0;
            while (j < N) {
                size_t vl = __riscv_vsetvl_e32m8(N - j);
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(&C[i * ldc + j], vl);
                vc = __riscv_vfmul_vf_f32m8(vc, beta, vl);
                __riscv_vse32_v_f32m8(&C[i * ldc + j], vc, vl);
                j += vl;
            }
        }
    }
}

/*===========================================================================*/
/*  Public GEMM API                                                           */
/*===========================================================================*/

rovkl_status_t rovkl_gemm_f32(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc
) {
    ROVKL_CHECK_NULL(A);
    ROVKL_CHECK_NULL(B);
    ROVKL_CHECK_NULL(C);
    ROVKL_CHECK_SIZE(M);
    ROVKL_CHECK_SIZE(N);
    ROVKL_CHECK_SIZE(K);

    if (lda < K || ldb < N || ldc < N) {
        return ROVKL_ERR_INVALID_PARAM;
    }

    /* Step 1: Scale C by beta */
    gemm_scale_c_f32(M, N, beta, C, ldc);

    /* Skip multiplication if alpha is zero */
    if (alpha == 0.0f) return ROVKL_OK;

    /*
     * Step 2: Tiled matrix multiply
     *
     * Tile sizes chosen for typical L1/L2 cache:
     * - TILE_M * TILE_K * 4 bytes (A tile) fits in L1
     * - TILE_K * TILE_N * 4 bytes (B tile) fits in L2
     * - TILE_M * TILE_N * 4 bytes (C tile) fits in L1
     *
     * Default: 64 * 64 * 4 = 16KB (A) + 64 * 128 * 4 = 32KB (B)
     */
    size_t tile_m = ROVKL_DEFAULT_TILE_M;
    size_t tile_n = ROVKL_DEFAULT_TILE_N;
    size_t tile_k = ROVKL_DEFAULT_TILE_K;

    for (size_t i0 = 0; i0 < M; i0 += tile_m) {
        size_t imax = rovkl_min(i0 + tile_m, M);

        for (size_t j0 = 0; j0 < N; j0 += tile_n) {
            size_t jmax = rovkl_min(j0 + tile_n, N);

            for (size_t k0 = 0; k0 < K; k0 += tile_k) {
                size_t kmax = rovkl_min(k0 + tile_k, K);

                /* Process one tile */
                gemm_microkernel_f32(
                    i0, imax, j0, jmax, k0, kmax,
                    alpha, A, lda, B, ldb, C, ldc
                );
            }
        }
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference GEMM                                                     */
/*===========================================================================*/

void rovkl_gemm_f32_scalar(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc
) {
    /* Scale C by beta */
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            C[i * ldc + j] *= beta;
        }
    }

    /* C += alpha * A * B */
    for (size_t i = 0; i < M; i++) {
        for (size_t k = 0; k < K; k++) {
            float a_ik = alpha * A[i * lda + k];
            for (size_t j = 0; j < N; j++) {
                C[i * ldc + j] += a_ik * B[k * ldb + j];
            }
        }
    }
}

/*===========================================================================*/
/*  Profiling Variant                                                         */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

rovkl_status_t rovkl_gemm_f32_profile(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc,
    rovkl_perf_stats_t* stats
) {
    ROVKL_CHECK_NULL(stats);

    uint64_t start_cycles  = rovkl_rdcycle();
    uint64_t start_instret = rovkl_rdinstret();

    rovkl_status_t status = rovkl_gemm_f32(
        M, N, K, alpha, A, lda, B, ldb, beta, C, ldc
    );

    uint64_t end_cycles  = rovkl_rdcycle();
    uint64_t end_instret = rovkl_rdinstret();

    stats->cycles       = end_cycles - start_cycles;
    stats->instructions = end_instret - start_instret;
    /* Total FLOPs for GEMM: 2*M*N*K (multiply + add) */
    stats->n_elements   = 2 * M * N * K;
    stats->throughput   = (stats->cycles > 0)
                        ? (double)stats->n_elements / (double)stats->cycles
                        : 0.0;

    return status;
}

#endif /* ROVKL_ENABLE_PROFILING */
