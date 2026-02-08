/**
 * @file axpy.c
 * @brief AXPY Operations (y = alpha*x + y) using RISC-V Vector Extension
 *
 * Implements Level-1 BLAS AXPY for multiple data types:
 * - Float32 (f32)
 * - Float64 (f64)
 * - Q15 fixed-point (int16_t with saturation)
 * - Q31 fixed-point (int32_t with saturation)
 * - Masked AXPY (vector masking for selective ops)
 * - Strided AXPY (non-contiguous data access)
 *
 * This is the foundation kernel that extends the RISC-V coding challenge
 * solution into a full production-quality multi-variant implementation.
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  Float32 AXPY - RVV Optimized                                              */
/*===========================================================================*/

rovkl_status_t rovkl_axpy_f32(
    const float* ROVKL_RESTRICT x,
    float*       ROVKL_RESTRICT y,
    size_t n,
    float alpha
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    if (n == 0) return ROVKL_OK;

    /* Skip if alpha is zero (y unchanged) */
    if (alpha == 0.0f) return ROVKL_OK;

    size_t i = 0;
    while (i < n) {
        /*
         * LMUL=8: Maximum throughput for simple element-wise operations.
         * Uses all 32 vector registers as 4 groups (src_x, src_y, result, spare).
         * With VLEN=256, processes 64 float32 elements per iteration.
         */
        size_t vl = __riscv_vsetvl_e32m8(n - i);

        vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);
        vfloat32m8_t vy = __riscv_vle32_v_f32m8(&y[i], vl);

        /*
         * Fused multiply-accumulate: vy = vy + alpha * vx
         * __riscv_vfmacc_vf: acc = acc + scalar * vector
         * Single-cycle throughput on most RVV cores.
         */
        vy = __riscv_vfmacc_vf_f32m8(vy, alpha, vx, vl);

        __riscv_vse32_v_f32m8(&y[i], vy, vl);
        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Float64 AXPY - RVV Optimized                                              */
/*===========================================================================*/

rovkl_status_t rovkl_axpy_f64(
    const double* ROVKL_RESTRICT x,
    double*       ROVKL_RESTRICT y,
    size_t n,
    double alpha
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    if (n == 0) return ROVKL_OK;
    if (alpha == 0.0) return ROVKL_OK;

    size_t i = 0;
    while (i < n) {
        /*
         * For f64, LMUL=8 gives half the elements vs f32
         * but maintains maximum register utilization.
         * VLEN=256: 32 elements per iteration.
         */
        size_t vl = __riscv_vsetvl_e64m8(n - i);

        vfloat64m8_t vx = __riscv_vle64_v_f64m8(&x[i], vl);
        vfloat64m8_t vy = __riscv_vle64_v_f64m8(&y[i], vl);

        vy = __riscv_vfmacc_vf_f64m8(vy, alpha, vx, vl);

        __riscv_vse64_v_f64m8(&y[i], vy, vl);
        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Q15 Fixed-Point AXPY - RVV Optimized                                      */
/*===========================================================================*/

rovkl_status_t rovkl_axpy_q15(
    const int16_t* ROVKL_RESTRICT x,
    int16_t*       ROVKL_RESTRICT y,
    size_t n,
    int16_t alpha
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    if (n == 0) return ROVKL_OK;
    if (alpha == 0) return ROVKL_OK;

    size_t i = 0;
    while (i < n) {
        /*
         * Q15 strategy:
         * 1. Load x[i] and y[i] as int16 (LMUL=4)
         * 2. Widening multiply: alpha * x[i] -> int32 (LMUL=8)
         * 3. Add widened y[i] to product
         * 4. Narrowing clip back to int16 with saturation
         *
         * This prevents overflow during intermediate computation.
         */
        size_t vl = __riscv_vsetvl_e16m4(n - i);

        vint16m4_t vx = __riscv_vle16_v_i16m4(&x[i], vl);
        vint16m4_t vy = __riscv_vle16_v_i16m4(&y[i], vl);

        /* Widening multiply: int16 * int16 -> int32 (LMUL doubles) */
        vint32m8_t vprod = __riscv_vwmul_vx_i32m8(vx, alpha, vl);

        /* Add y (widened): int32 + int16 -> int32 */
        vint32m8_t vsum = __riscv_vwadd_wv_i32m8(vprod, vy, vl);

        /*
         * Narrowing clip with saturation: int32 -> int16
         * vnclip: narrow + clip + round
         * Shift amount = 0 (no additional Q-format shift here,
         * because alpha*x is already in Q15*Q15 = Q30 but we
         * treat alpha as a raw integer multiplier)
         *
         * For proper Q15 multiply semantics, shift should be 15.
         * But AXPY uses alpha as a scaling factor, not Q15 fraction.
         */
        vint16m4_t vresult = __riscv_vnclip_wx_i16m4(vsum, 0, __RISCV_VXRM_RNU, vl);

        __riscv_vse16_v_i16m4(&y[i], vresult, vl);
        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Q31 Fixed-Point AXPY - RVV Optimized                                      */
/*===========================================================================*/

rovkl_status_t rovkl_axpy_q31(
    const int32_t* ROVKL_RESTRICT x,
    int32_t*       ROVKL_RESTRICT y,
    size_t n,
    int32_t alpha
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    if (n == 0) return ROVKL_OK;
    if (alpha == 0) return ROVKL_OK;

    size_t i = 0;
    while (i < n) {
        /*
         * Q31 multiply: accumulate in int64 to prevent overflow.
         * LMUL=4 for int32 source -> LMUL=8 for int64 product.
         */
        size_t vl = __riscv_vsetvl_e32m4(n - i);

        vint32m4_t vx = __riscv_vle32_v_i32m4(&x[i], vl);
        vint32m4_t vy = __riscv_vle32_v_i32m4(&y[i], vl);

        /* Widening multiply: int32 * int32 -> int64 */
        vint64m8_t vprod = __riscv_vwmul_vx_i64m8(vx, alpha, vl);

        /* Add y (widened): int64 + int32 -> int64 */
        vint64m8_t vsum = __riscv_vwadd_wv_i64m8(vprod, vy, vl);

        /* Narrowing clip with saturation: int64 -> int32 */
        vint32m4_t vresult = __riscv_vnclip_wx_i32m4(vsum, 0, __RISCV_VXRM_RNU, vl);

        __riscv_vse32_v_i32m4(&y[i], vresult, vl);
        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Masked AXPY - RVV Optimized (Vector Masking)                              */
/*===========================================================================*/

rovkl_status_t rovkl_axpy_masked_f32(
    const float*   ROVKL_RESTRICT x,
    float*         ROVKL_RESTRICT y,
    const uint8_t* ROVKL_RESTRICT mask,
    size_t n,
    float alpha
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    ROVKL_CHECK_NULL(mask);
    if (n == 0) return ROVKL_OK;

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);

        /*
         * Load mask values as uint8, then create a boolean mask.
         * RISC-V V extension uses dedicated mask registers (v0.t).
         * We load the mask bytes and compare != 0 to create a bit mask.
         */
        size_t vl_mask = __riscv_vsetvl_e8m1(n - i);
        vuint8m1_t vmask_raw = __riscv_vle8_v_u8m1(&mask[i], vl_mask);
        vbool8_t vmask = __riscv_vmsne_vx_u8m1_b8(vmask_raw, 0, vl_mask);

        /* Reset vl for f32 operations */
        vl = __riscv_vsetvl_e32m4(n - i);

        /* Load source vectors */
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(&x[i], vl);
        vfloat32m4_t vy = __riscv_vle32_v_f32m4(&y[i], vl);

        /*
         * Masked fused multiply-accumulate:
         * Only elements where mask[i] != 0 are updated.
         * vfmacc with mask: vy[masked] = vy[masked] + alpha * vx[masked]
         * Unmasked elements in vy remain unchanged.
         */
        vy = __riscv_vfmacc_vf_f32m4_m(vmask, vy, alpha, vx, vl);

        __riscv_vse32_v_f32m4(&y[i], vy, vl);
        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Strided AXPY - RVV Optimized                                              */
/*===========================================================================*/

rovkl_status_t rovkl_axpy_strided_f32(
    const float* ROVKL_RESTRICT x,
    size_t stride_x,
    float*       ROVKL_RESTRICT y,
    size_t stride_y,
    size_t n,
    float alpha
) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);
    if (n == 0) return ROVKL_OK;
    if (stride_x == 0 || stride_y == 0) return ROVKL_ERR_INVALID_PARAM;

    /* For unit stride, delegate to optimized contiguous version */
    if (stride_x == 1 && stride_y == 1) {
        return rovkl_axpy_f32(x, y, n, alpha);
    }

    size_t i = 0;
    while (i < n) {
        /*
         * Strided load/store using vlse32/vsse32.
         * stride parameter is in bytes.
         */
        size_t vl = __riscv_vsetvl_e32m4(n - i);

        ptrdiff_t bstride_x = (ptrdiff_t)(stride_x * sizeof(float));
        ptrdiff_t bstride_y = (ptrdiff_t)(stride_y * sizeof(float));

        /* Strided load from x */
        vfloat32m4_t vx = __riscv_vlse32_v_f32m4(&x[i * stride_x], bstride_x, vl);

        /* Strided load from y */
        vfloat32m4_t vy = __riscv_vlse32_v_f32m4(&y[i * stride_y], bstride_y, vl);

        /* FMA: y = y + alpha * x */
        vy = __riscv_vfmacc_vf_f32m4(vy, alpha, vx, vl);

        /* Strided store to y */
        __riscv_vsse32_v_f32m4(&y[i * stride_y], bstride_y, vy, vl);

        i += vl;
    }

    return ROVKL_OK;
}

/*===========================================================================*/
/*  Scalar Reference Implementations                                          */
/*===========================================================================*/

void rovkl_axpy_f32_scalar(
    const float* x,
    float* y,
    size_t n,
    float alpha
) {
    for (size_t i = 0; i < n; i++) {
        y[i] = alpha * x[i] + y[i];
    }
}

void rovkl_axpy_q15_scalar(
    const int16_t* x,
    int16_t* y,
    size_t n,
    int16_t alpha
) {
    for (size_t i = 0; i < n; i++) {
        int32_t product = (int32_t)alpha * (int32_t)x[i];
        int32_t sum = product + (int32_t)y[i];
        /* Saturate to int16 range */
        if (sum > 32767) sum = 32767;
        if (sum < -32768) sum = -32768;
        y[i] = (int16_t)sum;
    }
}

/*===========================================================================*/
/*  Profiling Variant                                                         */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

rovkl_status_t rovkl_axpy_f32_profile(
    const float* x,
    float* y,
    size_t n,
    float alpha,
    rovkl_perf_stats_t* stats
) {
    ROVKL_CHECK_NULL(stats);

    uint64_t start_cycles  = rovkl_rdcycle();
    uint64_t start_instret = rovkl_rdinstret();

    rovkl_status_t status = rovkl_axpy_f32(x, y, n, alpha);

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
