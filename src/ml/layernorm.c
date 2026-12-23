/**
 * @file layernorm.c
 * @brief Layer Normalization using RISC-V Vector Extension
 *
 * Implements Layer Normalization as used in Transformers and modern NNs:
 *   y[i] = gamma[i] * (x[i] - mean) / sqrt(var + eps) + beta[i]
 *
 * Four-pass algorithm:
 * 1. Compute mean = sum(x) / n
 * 2. Compute variance = sum((x - mean)^2) / n
 * 3. Compute inv_std = 1 / sqrt(variance + epsilon)
 * 4. Normalize and apply affine transform: y = gamma * (x - mean) * inv_std + beta
 *
 * Can be fused into fewer passes with Welford's online algorithm,
 * but the separate passes are more vectorization-friendly and
 * numerically stable for large n.
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Layer Normalization - RVV Optimized                                       */
/*===========================================================================*/

rovkl_status_t rovkl_layernorm_f32(
    const float* ROVKL_RESTRICT x,
    const float* ROVKL_RESTRICT gamma,
    const float* ROVKL_RESTRICT beta,
    float*       ROVKL_RESTRICT y,
    size_t n,
    float eps
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(gamma);
    ROVKL_CHECK_NULL(beta);
    ROVKL_CHECK_NULL(y);
    ROVKL_CHECK_SIZE(n);

    /*====================================================================*/
    /*  Pass 1: Compute mean = sum(x) / n                                 */
    /*====================================================================*/
    float sum = 0.0f;
    size_t vlmax = __riscv_vsetvlmax_e32m8();
    {
        vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);
            vacc = __riscv_vfadd_vv_f32m8_tu(vacc, vacc, vx, vl);
            i += vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vzero, vlmax);
        sum = __riscv_vfmv_f(vsum);
    }

    float mean = sum / (float)n;

    /*====================================================================*/
    /*  Pass 2: Compute variance = sum((x - mean)^2) / n                  */
    /*====================================================================*/
    float var_sum = 0.0f;
    {
        vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);

            /* diff = x - mean */
            vfloat32m8_t vdiff = __riscv_vfsub_vf_f32m8(vx, mean, vl);

            /*
             * Accumulate diff^2.
             * vfmacc: acc += diff * diff
             * This computes sum of squares in a single FMA instruction.
             */
            vacc = __riscv_vfmacc_vv_f32m8_tu(vacc, vdiff, vdiff, vl);

            i += vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vzero, vlmax);
        var_sum = __riscv_vfmv_f(vsum);
    }

    float variance = var_sum / (float)n;

    /*
     * Compute inverse standard deviation.
     * Using reciprocal square root to avoid expensive division in the loop.
     * inv_std = 1 / sqrt(variance + epsilon)
     */
    float inv_std = 1.0f / sqrtf(variance + eps);

    /*====================================================================*/
    /*  Pass 3: Normalize and apply affine transform                      */
    /*  y[i] = gamma[i] * (x[i] - mean) * inv_std + beta[i]              */
    /*====================================================================*/
    {
        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);

            /* Load input */
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);

            /* Load gamma and beta parameters */
            vfloat32m8_t vgamma = __riscv_vle32_v_f32m8(&gamma[i], vl);
            vfloat32m8_t vbeta  = __riscv_vle32_v_f32m8(&beta[i], vl);

            /* Normalize: (x - mean) * inv_std */
            vfloat32m8_t vnorm = __riscv_vfsub_vf_f32m8(vx, mean, vl);
            vnorm = __riscv_vfmul_vf_f32m8(vnorm, inv_std, vl);

            /*
             * Affine transform: y = gamma * norm + beta
             * vfmadd: gamma = gamma * norm + beta
             * (overwrites gamma register, but we don't need it anymore)
             */
            vfloat32m8_t vy = __riscv_vfmadd_vv_f32m8(vgamma, vnorm, vbeta, vl);

            __riscv_vse32_v_f32m8(&y[i], vy, vl);

            i += vl;
        }
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference Layer Normalization                                      */
/*===========================================================================*/

void rovkl_layernorm_f32_scalar(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    size_t n,
    float eps
) {
    /* Compute mean */
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += x[i];
    }
    float mean = sum / (float)n;

    /* Compute variance */
    float var_sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float diff = x[i] - mean;
        var_sum += diff * diff;
    }
    float variance = var_sum / (float)n;
    float inv_std = 1.0f / sqrtf(variance + eps);

    /* Normalize with affine transform */
    for (size_t i = 0; i < n; i++) {
        y[i] = gamma[i] * (x[i] - mean) * inv_std + beta[i];
    }
}

/*===========================================================================*/
/*  Profiling Variant                                                         */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

rovkl_status_t rovkl_layernorm_f32_profile(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    size_t n,
    float eps,
    rovkl_perf_stats_t* stats
) {
    ROVKL_CHECK_NULL(stats);

    uint64_t start_cycles  = rovkl_rdcycle();
    uint64_t start_instret = rovkl_rdinstret();

    rovkl_status_t status = rovkl_layernorm_f32(x, gamma, beta, y, n, eps);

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
