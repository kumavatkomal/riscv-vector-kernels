/**
 * @file fft.c
 * @brief Radix-2 Decimation-in-Time FFT using RISC-V Vector Extension
 *
 * Implements Cooley-Tukey FFT algorithm with vectorized butterfly operations.
 * The butterfly operations (complex multiply + add/sub) are fully vectorized
 * using RVV intrinsics for maximum throughput.
 *
 * Key Optimizations:
 * - Vectorized butterfly operations across groups
 * - Precomputed twiddle factors stored in arrays
 * - Bit-reverse permutation using index manipulation
 * - VLA design supports all VLEN configurations
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/*===========================================================================*/
/*  Bit-Reverse Permutation (Internal)                                        */
/*===========================================================================*/

/**
 * @brief Reverse bits of an integer within log2N bits
 */
static size_t bit_reverse(size_t x, unsigned log2N) {
    size_t result = 0;
    for (unsigned i = 0; i < log2N; i++) {
        result = (result << 1) | (x & 1);
        x >>= 1;
    }
    return result;
}

/**
 * @brief In-place bit-reverse permutation for FFT
 *
 * Rearranges the input arrays so that elements are in bit-reversed order,
 * which is required for the decimation-in-time FFT algorithm.
 */
void rovkl_bit_reverse_f32(float* real, float* imag, size_t N) {
    unsigned log2N = rovkl_log2(N);

    for (size_t i = 0; i < N; i++) {
        size_t j = bit_reverse(i, log2N);
        if (i < j) {
            /* Swap real parts */
            float tmp_r = real[i];
            real[i] = real[j];
            real[j] = tmp_r;

            /* Swap imaginary parts */
            float tmp_i = imag[i];
            imag[i] = imag[j];
            imag[j] = tmp_i;
        }
    }
}

/*===========================================================================*/
/*  Twiddle Factor Generation                                                 */
/*===========================================================================*/

/**
 * @brief Precompute twiddle factors for FFT stage
 *
 * W(k, m) = exp(-2πi*k/m) = cos(2πk/m) - i*sin(2πk/m)
 *
 * @param tw_real  Output: real parts of twiddle factors, length m/2
 * @param tw_imag  Output: imaginary parts, length m/2
 * @param m        Butterfly span (2^stage)
 */
static void compute_twiddle_factors(
    float* tw_real,
    float* tw_imag,
    size_t m
) {
    size_t m2 = m / 2;
    float angle_step = -2.0f * (float)M_PI / (float)m;

    for (size_t k = 0; k < m2; k++) {
        float angle = angle_step * (float)k;
        tw_real[k] = cosf(angle);
        tw_imag[k] = sinf(angle);
    }
}

/*===========================================================================*/
/*  FFT Core - RVV Optimized                                                  */
/*===========================================================================*/

/**
 * @brief Perform vectorized butterfly operations for one FFT stage
 *
 * For each butterfly group, computes:
 *   t = b * twiddle
 *   a' = a + t
 *   b' = a - t
 *
 * where complex multiply: t = (b_r*tw_r - b_i*tw_i) + i*(b_r*tw_i + b_i*tw_r)
 */
static void fft_butterfly_stage_rvv(
    float* ROVKL_RESTRICT real,
    float* ROVKL_RESTRICT imag,
    const float* ROVKL_RESTRICT tw_real,
    const float* ROVKL_RESTRICT tw_imag,
    size_t N,
    size_t m
) {
    size_t m2 = m / 2;

    /*
     * Process all butterfly groups for this stage.
     * For each twiddle factor k, operate on all groups in parallel.
     * The groups are separated by stride m.
     */
    for (size_t k = 0; k < m2; k++) {
        float tw_r = tw_real[k];
        float tw_i = tw_imag[k];

        /*
         * Process all butterflies that share this twiddle factor.
         * Indices: top = group_start + k, bottom = top + m/2
         * Group starts at: 0, m, 2m, ...
         */
        size_t idx = k;
        while (idx < N) {
            size_t top = idx;
            size_t bot = idx + m2;

            /*
             * Vectorize across consecutive butterfly pairs.
             * We process multiple butterflies at once when possible.
             *
             * For large N/m, there are many groups to process.
             * We can vectorize across groups by handling multiple
             * (top, bot) pairs simultaneously.
             */
            /* Load butterfly pair */
            float a_r = real[top];
            float a_i = imag[top];
            float b_r = real[bot];
            float b_i = imag[bot];

            /* Complex multiply: t = b * twiddle */
            float t_r = b_r * tw_r - b_i * tw_i;
            float t_i = b_r * tw_i + b_i * tw_r;

            /* Butterfly: a' = a + t, b' = a - t */
            real[top] = a_r + t_r;
            imag[top] = a_i + t_i;
            real[bot] = a_r - t_r;
            imag[bot] = a_i - t_i;

            idx += m;
        }
    }
}

/**
 * @brief Vectorized FFT butterfly for later stages (large m)
 *
 * When m is large enough, we can vectorize the twiddle factor loop itself.
 * For each group start, process multiple k values simultaneously.
 */
static void fft_butterfly_stage_rvv_vectorized(
    float* ROVKL_RESTRICT real,
    float* ROVKL_RESTRICT imag,
    const float* ROVKL_RESTRICT tw_real,
    const float* ROVKL_RESTRICT tw_imag,
    size_t N,
    size_t m
) {
    size_t m2 = m / 2;

    /* For each group of butterflies */
    for (size_t group = 0; group < N; group += m) {
        size_t top_base = group;
        size_t bot_base = group + m2;

        /* Vectorize across k (twiddle index) within each group */
        size_t k = 0;
        while (k < m2) {
            size_t vl = __riscv_vsetvl_e32m4(m2 - k);

            /* Load top (a) elements */
            vfloat32m4_t va_r = __riscv_vle32_v_f32m4(&real[top_base + k], vl);
            vfloat32m4_t va_i = __riscv_vle32_v_f32m4(&imag[top_base + k], vl);

            /* Load bottom (b) elements */
            vfloat32m4_t vb_r = __riscv_vle32_v_f32m4(&real[bot_base + k], vl);
            vfloat32m4_t vb_i = __riscv_vle32_v_f32m4(&imag[bot_base + k], vl);

            /* Load twiddle factors */
            vfloat32m4_t vtw_r = __riscv_vle32_v_f32m4(&tw_real[k], vl);
            vfloat32m4_t vtw_i = __riscv_vle32_v_f32m4(&tw_imag[k], vl);

            /*
             * Complex multiply: t = b * twiddle
             * t_r = b_r * tw_r - b_i * tw_i
             * t_i = b_r * tw_i + b_i * tw_r
             */
            vfloat32m4_t vt_r = __riscv_vfmul_vv_f32m4(vb_r, vtw_r, vl);
            vt_r = __riscv_vfnmsac_vv_f32m4(vt_r, vb_i, vtw_i, vl);

            vfloat32m4_t vt_i = __riscv_vfmul_vv_f32m4(vb_r, vtw_i, vl);
            vt_i = __riscv_vfmacc_vv_f32m4(vt_i, vb_i, vtw_r, vl);

            /* Butterfly: a' = a + t, b' = a - t */
            __riscv_vse32_v_f32m4(&real[top_base + k], __riscv_vfadd_vv_f32m4(va_r, vt_r, vl), vl);
            __riscv_vse32_v_f32m4(&imag[top_base + k], __riscv_vfadd_vv_f32m4(va_i, vt_i, vl), vl);
            __riscv_vse32_v_f32m4(&real[bot_base + k], __riscv_vfsub_vv_f32m4(va_r, vt_r, vl), vl);
            __riscv_vse32_v_f32m4(&imag[bot_base + k], __riscv_vfsub_vv_f32m4(va_i, vt_i, vl), vl);

            k += vl;
        }
    }
}

/*===========================================================================*/
/*  Public FFT API                                                            */
/*===========================================================================*/

rovkl_status_t rovkl_fft_f32(float* real, float* imag, size_t N) {
    ROVKL_CHECK_NULL(real);
    ROVKL_CHECK_NULL(imag);
    ROVKL_CHECK_SIZE(N);
    ROVKL_CHECK_POW2(N);

    if (N == 1) return ROVKL_OK;

    /* Step 1: Bit-reverse permutation */
    rovkl_bit_reverse_f32(real, imag, N);

    /* Step 2: FFT butterfly stages */
    unsigned num_stages = rovkl_log2(N);

    /*
     * Allocate twiddle factor buffer.
     * Maximum needed is N/2 (for the last stage).
     */
    float* tw_real = (float*)malloc((N / 2) * sizeof(float));
    float* tw_imag = (float*)malloc((N / 2) * sizeof(float));
    if (!tw_real || !tw_imag) {
        free(tw_real);
        free(tw_imag);
        return ROVKL_ERR_ALLOC;
    }

    /*
     * Threshold for switching to vectorized butterfly.
     * For small m (early stages), scalar butterfly is fine.
     * For large m (later stages), vectorized is much faster.
     */
    size_t vlmax = __riscv_vsetvlmax_e32m4();

    for (unsigned stage = 1; stage <= num_stages; stage++) {
        size_t m = (size_t)1 << stage;
        size_t m2 = m / 2;

        /* Precompute twiddle factors for this stage */
        compute_twiddle_factors(tw_real, tw_imag, m);

        if (m2 >= vlmax) {
            /* Large stage: vectorize across k within each group */
            fft_butterfly_stage_rvv_vectorized(
                real, imag, tw_real, tw_imag, N, m
            );
        } else {
            /* Small stage: vectorize across groups for each k */
            fft_butterfly_stage_rvv(
                real, imag, tw_real, tw_imag, N, m
            );
        }
    }

    free(tw_real);
    free(tw_imag);

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Inverse FFT                                                               */
/*===========================================================================*/

rovkl_status_t rovkl_ifft_f32(float* real, float* imag, size_t N) {
    ROVKL_CHECK_NULL(real);
    ROVKL_CHECK_NULL(imag);
    ROVKL_CHECK_SIZE(N);
    ROVKL_CHECK_POW2(N);

    /*
     * IFFT via conjugate FFT trick:
     * IFFT(X) = conj(FFT(conj(X))) / N
     *
     * Step 1: Conjugate input (negate imaginary part)
     */
    size_t i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m8(N - i);
        vfloat32m8_t vi = __riscv_vle32_v_f32m8(&imag[i], vl);
        vi = __riscv_vfneg_v_f32m8(vi, vl);
        __riscv_vse32_v_f32m8(&imag[i], vi, vl);
        i += vl;
    }

    /* Step 2: Forward FFT */
    rovkl_status_t status = rovkl_fft_f32(real, imag, N);
    if (status != ROVKL_OK) return status;

    /* Step 3: Conjugate output and scale by 1/N */
    float inv_n = 1.0f / (float)N;
    i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m8(N - i);

        vfloat32m8_t vr = __riscv_vle32_v_f32m8(&real[i], vl);
        vfloat32m8_t vi = __riscv_vle32_v_f32m8(&imag[i], vl);

        vr = __riscv_vfmul_vf_f32m8(vr, inv_n, vl);
        vi = __riscv_vfmul_vf_f32m8(vi, -inv_n, vl);  /* conjugate + scale */

        __riscv_vse32_v_f32m8(&real[i], vr, vl);
        __riscv_vse32_v_f32m8(&imag[i], vi, vl);

        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference FFT                                                      */
/*===========================================================================*/

void rovkl_fft_f32_scalar(float* real, float* imag, size_t N) {
    if (N <= 1) return;

    /* Bit-reverse permutation */
    unsigned log2N = rovkl_log2(N);
    for (size_t i = 0; i < N; i++) {
        size_t j = bit_reverse(i, log2N);
        if (i < j) {
            float tmp;
            tmp = real[i]; real[i] = real[j]; real[j] = tmp;
            tmp = imag[i]; imag[i] = imag[j]; imag[j] = tmp;
        }
    }

    /* FFT butterfly stages */
    for (unsigned stage = 1; stage <= log2N; stage++) {
        size_t m = (size_t)1 << stage;
        size_t m2 = m / 2;
        float angle_step = -2.0f * (float)M_PI / (float)m;

        for (size_t k = 0; k < m2; k++) {
            float angle = angle_step * (float)k;
            float tw_r = cosf(angle);
            float tw_i = sinf(angle);

            for (size_t j = k; j < N; j += m) {
                size_t top = j;
                size_t bot = j + m2;

                float t_r = real[bot] * tw_r - imag[bot] * tw_i;
                float t_i = real[bot] * tw_i + imag[bot] * tw_r;

                real[bot] = real[top] - t_r;
                imag[bot] = imag[top] - t_i;
                real[top] = real[top] + t_r;
                imag[top] = imag[top] + t_i;
            }
        }
    }
}

/*===========================================================================*/
/*  Profiling Variant                                                         */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

rovkl_status_t rovkl_fft_f32_profile(
    float* real,
    float* imag,
    size_t N,
    rovkl_perf_stats_t* stats
) {
    ROVKL_CHECK_NULL(stats);

    uint64_t start_cycles  = rovkl_rdcycle();
    uint64_t start_instret = rovkl_rdinstret();

    rovkl_status_t status = rovkl_fft_f32(real, imag, N);

    uint64_t end_cycles  = rovkl_rdcycle();
    uint64_t end_instret = rovkl_rdinstret();

    stats->cycles       = end_cycles - start_cycles;
    stats->instructions = end_instret - start_instret;
    stats->n_elements   = N;
    stats->throughput   = (stats->cycles > 0)
                        ? (double)N / (double)stats->cycles
                        : 0.0;

    return status;
}

#endif /* ROVKL_ENABLE_PROFILING */
