/**
 * @file fir_filter.c
 * @brief Optimized FIR Filter using RISC-V Vector Extension
 *
 * Implements Finite Impulse Response (FIR) filtering for both float32 and
 * Q15 fixed-point data types. Uses vectorized fused multiply-accumulate
 * (vfmacc) and widening multiply-accumulate (vwmacc) for maximum throughput.
 *
 * Optimization Strategy:
 * - LMUL=4 for f32 (balanced throughput vs register pressure)
 * - LMUL=4 for q15 with widening to LMUL=8 for accumulation
 * - Vector reduction (vfredusum/vredsum) for final accumulation
 * - VLA design: auto-adapts to any VLEN via vsetvl
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Float32 FIR Filter - RVV Optimized                                        */
/*===========================================================================*/

rovkl_status_t rovkl_fir_f32(
    const float* ROVKL_RESTRICT input,
    const float* ROVKL_RESTRICT coeffs,
    float*       ROVKL_RESTRICT output,
    size_t N,
    size_t M
) {
    ROVKL_CHECK_NULL(input);
    ROVKL_CHECK_NULL(coeffs);
    ROVKL_CHECK_NULL(output);
    ROVKL_CHECK_SIZE(N);
    ROVKL_CHECK_SIZE(M);

    for (size_t i = 0; i < N; i++) {
        size_t remaining = M;
        const float* x = input + i;
        const float* h = coeffs;

        /*
         * Initialize accumulator vector to zero.
         * Using m4 for balanced register pressure:
         *   - 8 register groups with LMUL=4
         *   - Good for inner loop with multiple operations
         */
        size_t vlmax = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

        /* Vectorized inner product: acc += x[i+k] * h[k] */
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m4(remaining);

            /* Load input samples x[i+k .. i+k+vl-1] */
            vfloat32m4_t vx = __riscv_vle32_v_f32m4(x, vl);

            /* Load filter coefficients h[k .. k+vl-1] */
            vfloat32m4_t vh = __riscv_vle32_v_f32m4(h, vl);

            /*
             * Fused multiply-accumulate: acc += vx * vh
             * vfmacc: acc = acc + (vx * vh)
             * This is the most critical operation - 1 FMA per cycle
             * on most RVV implementations.
             */
            acc = __riscv_vfmacc_vv_f32m4_tu(acc, vx, vh, vl);

            x += vl;
            h += vl;
            remaining -= vl;
        }

        /*
         * Vector reduction: sum all elements in accumulator to scalar.
         * vfredusum performs ordered floating-point sum reduction.
         *
         * acc_m4 -> reduction -> scalar float
         */
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m4_f32m1(acc, vzero, vlmax);
        output[i] = __riscv_vfmv_f(vsum);
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Q15 Fixed-Point FIR Filter - RVV Optimized                                */
/*===========================================================================*/

rovkl_status_t rovkl_fir_q15(
    const int16_t* ROVKL_RESTRICT input,
    const int16_t* ROVKL_RESTRICT coeffs,
    int16_t*       ROVKL_RESTRICT output,
    size_t N,
    size_t M
) {
    ROVKL_CHECK_NULL(input);
    ROVKL_CHECK_NULL(coeffs);
    ROVKL_CHECK_NULL(output);
    ROVKL_CHECK_SIZE(N);
    ROVKL_CHECK_SIZE(M);

    for (size_t i = 0; i < N; i++) {
        size_t remaining = M;
        const int16_t* x = input + i;
        const int16_t* h = coeffs;

        /*
         * Accumulate in 32-bit to prevent overflow.
         * Q15 * Q15 = Q30, accumulated in int32 (Q30 format).
         * Using LMUL=8 for the widened accumulator.
         */
        size_t vlmax32 = __riscv_vsetvlmax_e32m8();
        vint32m8_t acc = __riscv_vmv_v_x_i32m8(0, vlmax32);

        while (remaining > 0) {
            /*
             * Process at e16m4 granularity.
             * Widening multiply-accumulate: int16 x int16 -> int32
             * Source is LMUL=4, result is LMUL=8 (2x widening)
             */
            size_t vl = __riscv_vsetvl_e16m4(remaining);

            vint16m4_t vx = __riscv_vle16_v_i16m4(x, vl);
            vint16m4_t vh = __riscv_vle16_v_i16m4(h, vl);

            /*
             * vwmacc: widening multiply-accumulate
             * acc(int32) += sext(vx) * sext(vh)
             * This produces Q30 results accumulated in int32.
             */
            acc = __riscv_vwmacc_vv_i32m8_tu(acc, vx, vh, vl);

            x += vl;
            h += vl;
            remaining -= vl;
        }

        /*
         * Reduction: sum all int32 elements to scalar.
         * Then normalize from Q30 to Q15:
         *   result = (sum + round) >> 15
         * With saturation to int16 range.
         */
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m8_i32m1(acc, vzero, vlmax32);
        int32_t sum = __riscv_vmv_x(vsum);

        /* Q30 -> Q15: shift right by 15 with rounding */
        sum = (sum + (1 << 14)) >> 15;

        /* Saturate to Q15 range [-32768, 32767] */
        output[i] = rovkl_sat_q15(sum);
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference Implementations (for validation & benchmarking)          */
/*===========================================================================*/

void rovkl_fir_f32_scalar(
    const float* input,
    const float* coeffs,
    float*       output,
    size_t N,
    size_t M
) {
    for (size_t i = 0; i < N; i++) {
        float acc = 0.0f;
        for (size_t k = 0; k < M; k++) {
            acc += input[i + k] * coeffs[k];
        }
        output[i] = acc;
    }
}

void rovkl_fir_q15_scalar(
    const int16_t* input,
    const int16_t* coeffs,
    int16_t*       output,
    size_t N,
    size_t M
) {
    for (size_t i = 0; i < N; i++) {
        int32_t acc = 0;
        for (size_t k = 0; k < M; k++) {
            acc += (int32_t)input[i + k] * (int32_t)coeffs[k];
        }
        /* Q30 -> Q15 with rounding and saturation */
        acc = (acc + (1 << 14)) >> 15;
        output[i] = rovkl_sat_q15(acc);
    }
}

/*===========================================================================*/
/*  Profiling Variants                                                        */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

rovkl_status_t rovkl_fir_f32_profile(
    const float* input,
    const float* coeffs,
    float*       output,
    size_t N,
    size_t M,
    rovkl_perf_stats_t* stats
) {
    ROVKL_CHECK_NULL(stats);

    uint64_t start_cycles  = rovkl_rdcycle();
    uint64_t start_instret = rovkl_rdinstret();

    rovkl_status_t status = rovkl_fir_f32(input, coeffs, output, N, M);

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
