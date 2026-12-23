/**
 * @file correlation.c
 * @brief Cross-Correlation and Auto-Correlation using RISC-V Vector Extension
 *
 * Implements signal correlation operations used extensively in DSP
 * applications such as AudioMark (e.g., echo cancellation, pattern matching).
 *
 * Cross-correlation: R_xy[k] = sum(x[n] * y[n+k]) for all valid n
 * Auto-correlation:  R_xx[k] = sum(x[n] * x[n+k]) for k=0..N-1
 *
 * Optimization Strategy:
 * - Vectorized dot product for each lag value
 * - LMUL=8 for maximum throughput on inner loop
 * - VLA design adapts to any VLEN
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Cross-Correlation - RVV Optimized                                         */
/*===========================================================================*/

rovkl_status_t rovkl_correlate_f32(
    const float* ROVKL_RESTRICT x,
    const float* ROVKL_RESTRICT y,
    float*       ROVKL_RESTRICT result,
    size_t N
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    ROVKL_CHECK_NULL(result);
    ROVKL_CHECK_SIZE(N);

    /*
     * Full cross-correlation produces 2*N - 1 outputs.
     * R_xy[k] = sum_{n} x[n] * y[n + k - (N-1)]
     *
     * For lag = -(N-1) to +(N-1), output index = lag + (N-1)
     */
    size_t result_len = 2 * N - 1;

    for (size_t lag_idx = 0; lag_idx < result_len; lag_idx++) {
        /*
         * Convert output index to signed lag value.
         * lag = lag_idx - (N - 1)
         * Range: [-(N-1), +(N-1)]
         */
        int lag = (int)lag_idx - (int)(N - 1);

        /*
         * Determine overlap range between x and shifted y.
         * x[n] is valid for n = 0..N-1
         * y[n + lag] is valid for (n + lag) = 0..N-1, i.e., n = -lag..N-1-lag
         *
         * Overlap: n_start = max(0, -lag), n_end = min(N, N - lag) - 1
         */
        size_t n_start = (lag >= 0) ? 0 : (size_t)(-lag);
        size_t n_end   = (lag >= 0) ? (N - (size_t)lag) : N;
        size_t count   = n_end - n_start;

        if (count == 0) {
            result[lag_idx] = 0.0f;
            continue;
        }

        const float* px = x + n_start;
        const float* py = y + n_start + lag;

        /*
         * Vectorized dot product: sum(x[n] * y[n+lag])
         * Using LMUL=8 for maximum throughput.
         */
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        size_t remaining = count;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);

            vfloat32m8_t vx = __riscv_vle32_v_f32m8(px, vl);
            vfloat32m8_t vy = __riscv_vle32_v_f32m8(py, vl);

            acc = __riscv_vfmacc_vv_f32m8_tu(acc, vx, vy, vl);

            px += vl;
            py += vl;
            remaining -= vl;
        }

        /* Reduction to scalar */
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(acc, vzero, vlmax);
        result[lag_idx] = __riscv_vfmv_f(vsum);
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Auto-Correlation - RVV Optimized                                          */
/*===========================================================================*/

rovkl_status_t rovkl_autocorrelate_f32(
    const float* ROVKL_RESTRICT x,
    float*       ROVKL_RESTRICT result,
    size_t N
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(result);
    ROVKL_CHECK_SIZE(N);

    /*
     * Auto-correlation: R_xx[k] = sum_{n=0}^{N-1-k} x[n] * x[n+k]
     *
     * Only compute non-negative lags (k = 0..N-1) since
     * auto-correlation is symmetric: R_xx[-k] = R_xx[k]
     */
    for (size_t k = 0; k < N; k++) {
        size_t count = N - k;

        const float* px = x;
        const float* py = x + k;

        /* Vectorized dot product */
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        size_t remaining = count;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);

            vfloat32m8_t vx = __riscv_vle32_v_f32m8(px, vl);
            vfloat32m8_t vy = __riscv_vle32_v_f32m8(py, vl);

            acc = __riscv_vfmacc_vv_f32m8_tu(acc, vx, vy, vl);

            px += vl;
            py += vl;
            remaining -= vl;
        }

        /* Reduction to scalar */
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(acc, vzero, vlmax);
        result[k] = __riscv_vfmv_f(vsum);
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference Implementations                                          */
/*===========================================================================*/

void rovkl_correlate_f32_scalar(
    const float* x,
    const float* y,
    float*       result,
    size_t N
) {
    size_t result_len = 2 * N - 1;

    for (size_t lag_idx = 0; lag_idx < result_len; lag_idx++) {
        int lag = (int)lag_idx - (int)(N - 1);

        size_t n_start = (lag >= 0) ? 0 : (size_t)(-lag);
        size_t n_end   = (lag >= 0) ? (N - (size_t)lag) : N;

        float acc = 0.0f;
        for (size_t n = n_start; n < n_end; n++) {
            acc += x[n] * y[n + lag];
        }
        result[lag_idx] = acc;
    }
}
