/**
 * @file softmax.c
 * @brief Numerically Stable Softmax using RISC-V Vector Extension
 *
 * Implements softmax: y[i] = exp(x[i] - max(x)) / sum(exp(x[j] - max(x)))
 *
 * Three-pass algorithm for numerical stability:
 * 1. Find max(x) - prevents exp overflow
 * 2. Compute exp(x[i] - max) and running sum
 * 3. Normalize by 1/sum
 *
 * Uses custom vectorized exp approximation (Padé polynomial)
 * for ~10x faster execution than libm expf().
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"
#include <float.h>

/*===========================================================================*/
/*  Softmax - RVV Optimized                                                   */
/*===========================================================================*/

rovkl_status_t rovkl_softmax_f32(
    const float* ROVKL_RESTRICT x,
    float*       ROVKL_RESTRICT y,
    size_t n
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    ROVKL_CHECK_SIZE(n);

    /*====================================================================*/
    /*  Pass 1: Find max(x) for numerical stability                       */
    /*====================================================================*/
    float max_val = -FLT_MAX;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);

        vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);

        /*
         * vfredmax: finds the maximum element in the vector.
         * The scalar accumulator starts at current max_val.
         */
        vfloat32m1_t vscalar = __riscv_vfmv_v_f_f32m1(max_val, 1);
        vfloat32m1_t vmax = __riscv_vfredmax_vs_f32m8_f32m1(vx, vscalar, vl);
        float local_max = __riscv_vfmv_f(vmax);

        if (local_max > max_val) {
            max_val = local_max;
        }

        i += vl;
    }

    /*====================================================================*/
    /*  Pass 2: Compute exp(x[i] - max) and accumulate sum                */
    /*====================================================================*/
    float sum = 0.0f;
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);

        /* Load x and subtract max for numerical stability */
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);
        vx = __riscv_vfsub_vf_f32m8(vx, max_val, vl);

        /*
         * Vectorized exp approximation.
         * Uses polynomial approximation with range reduction for accuracy.
         * ~4% max relative error, sufficient for softmax.
         */
        vfloat32m8_t vexp = rovkl_vfexp_f32m8(vx, vl);

        /* Store exp result for normalization in pass 3 */
        __riscv_vse32_v_f32m8(&y[i], vexp, vl);

        /* Accumulate sum: sum += sum(exp(x - max)) */
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vexp, vzero, vl);
        sum += __riscv_vfmv_f(vsum);

        i += vl;
    }

    /*====================================================================*/
    /*  Pass 3: Normalize by 1/sum                                        */
    /*====================================================================*/
    float inv_sum = 1.0f / sum;
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);

        vfloat32m8_t vy = __riscv_vle32_v_f32m8(&y[i], vl);

        /*
         * Multiply by inverse sum rather than divide.
         * vfmul is much faster than vfdiv on most implementations.
         */
        vy = __riscv_vfmul_vf_f32m8(vy, inv_sum, vl);

        __riscv_vse32_v_f32m8(&y[i], vy, vl);

        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference Softmax                                                  */
/*===========================================================================*/

void rovkl_softmax_f32_scalar(
    const float* x,
    float* y,
    size_t n
) {
    /* Find max */
    float max_val = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    /* Compute exp and sum */
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        y[i] = expf(x[i] - max_val);
        sum += y[i];
    }

    /* Normalize */
    float inv_sum = 1.0f / sum;
    for (size_t i = 0; i < n; i++) {
        y[i] *= inv_sum;
    }
}

/*===========================================================================*/
/*  Profiling Variant                                                         */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

rovkl_status_t rovkl_softmax_f32_profile(
    const float* x,
    float* y,
    size_t n,
    rovkl_perf_stats_t* stats
) {
    ROVKL_CHECK_NULL(stats);

    uint64_t start_cycles  = rovkl_rdcycle();
    uint64_t start_instret = rovkl_rdinstret();

    rovkl_status_t status = rovkl_softmax_f32(x, y, n);

    uint64_t end_cycles  = rovkl_rdcycle();
    uint64_t end_instret = rovkl_rdinstret();

    stats->cycles       = end_cycles - start_cycles;
    stats->instructions = end_instret - start_instret;
    stats->n_elements   = n;
    stats->throughput   = (stats->cycles > 0)
                        ? (double)n / (double)stats->cycles
                        : 0.0;

    return status;
}

#endif /* ROVKL_ENABLE_PROFILING */
