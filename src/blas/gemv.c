/**
 * @file gemv.c
 * @brief Optimized GEMV (y = alpha*A*x + beta*y) using RISC-V Vector Extension
 *
 * Implements Level-2 BLAS GEMV for float32. Two algorithm variants:
 * 1. Row-major dot-product: vectorize across columns for each row
 * 2. Column-major saxpy: broadcast x[j] and accumulate along rows
 *
 * The row-major variant is default since A is stored row-major.
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  GEMV - Row-major (dot-product variant)                                    */
/*===========================================================================*/

rovkl_status_t rovkl_gemv_f32(
    size_t M, size_t N,
    float alpha,
    const float* ROVKL_RESTRICT A, size_t lda,
    const float* ROVKL_RESTRICT x,
    float beta,
    float* ROVKL_RESTRICT y
) {
    ROVKL_CHECK_NULL(A);
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    ROVKL_CHECK_SIZE(M);
    ROVKL_CHECK_SIZE(N);

    if (lda < N) return ROVKL_ERR_INVALID_PARAM;

    /*
     * y = alpha * A * x + beta * y
     *
     * For each row i:
     *   y[i] = alpha * dot(A[i,:], x) + beta * y[i]
     *
     * This is a reduction over the column dimension N,
     * which we vectorize.
     */
    for (size_t i = 0; i < M; i++) {
        const float* a_row = &A[i * lda];

        /*
         * Compute dot product: A[i,:] . x
         * Using LMUL=8 for max throughput.
         */
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        size_t j = 0;
        while (j < N) {
            size_t vl = __riscv_vsetvl_e32m8(N - j);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a_row[j], vl);
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[j], vl);

            /* acc += A[i,j] * x[j] */
            acc = __riscv_vfmacc_vv_f32m8_tu(acc, va, vx, vl);

            j += vl;
        }

        /* Reduce to scalar */
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(acc, vzero, vlmax);
        float dot = __riscv_vfmv_f(vsum);

        /* y[i] = alpha * dot + beta * y[i] */
        y[i] = alpha * dot + beta * y[i];
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference GEMV                                                     */
/*===========================================================================*/

void rovkl_gemv_f32_scalar(
    size_t M, size_t N,
    float alpha,
    const float* A, size_t lda,
    const float* x,
    float beta,
    float* y
) {
    for (size_t i = 0; i < M; i++) {
        float dot = 0.0f;
        for (size_t j = 0; j < N; j++) {
            dot += A[i * lda + j] * x[j];
        }
        y[i] = alpha * dot + beta * y[i];
    }
}
