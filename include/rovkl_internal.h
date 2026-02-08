/**
 * @file rovkl_internal.h
 * @brief ROVKL Internal Utilities - NOT part of the public API
 *
 * This header contains internal helper macros, functions, and utilities
 * used across ROVKL kernel implementations.
 */

#ifndef ROVKL_INTERNAL_H
#define ROVKL_INTERNAL_H

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*===========================================================================*/
/*  Compiler Hints                                                            */
/*===========================================================================*/

#define ROVKL_INLINE      static inline __attribute__((always_inline))
#define ROVKL_NOINLINE    __attribute__((noinline))
#define ROVKL_ALIGNED(n)  __attribute__((aligned(n)))
#define ROVKL_RESTRICT    __restrict__
#define ROVKL_LIKELY(x)   __builtin_expect(!!(x), 1)
#define ROVKL_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define ROVKL_UNUSED      __attribute__((unused))

/*===========================================================================*/
/*  Parameter Validation                                                      */
/*===========================================================================*/

#define ROVKL_CHECK_NULL(ptr) \
    do { if (ROVKL_UNLIKELY((ptr) == NULL)) return ROVKL_ERR_NULL_PTR; } while(0)

#define ROVKL_CHECK_SIZE(n) \
    do { if (ROVKL_UNLIKELY((n) == 0)) return ROVKL_ERR_INVALID_SIZE; } while(0)

#define ROVKL_CHECK_POW2(n) \
    do { if (ROVKL_UNLIKELY(((n) & ((n) - 1)) != 0)) return ROVKL_ERR_NOT_POW2; } while(0)

/*===========================================================================*/
/*  Fixed-Point Arithmetic Helpers                                            */
/*===========================================================================*/

/** Q15 format: 1 sign bit + 15 fractional bits, range [-1, 1-2^-15] */
#define ROVKL_Q15_SHIFT     15
#define ROVKL_Q15_MAX       ((int16_t)0x7FFF)   /* +0.999969 */
#define ROVKL_Q15_MIN       ((int16_t)0x8000)   /* -1.0      */

/** Q31 format: 1 sign bit + 31 fractional bits */
#define ROVKL_Q31_SHIFT     31
#define ROVKL_Q31_MAX       ((int32_t)0x7FFFFFFF)
#define ROVKL_Q31_MIN       ((int32_t)0x80000000)

/** @brief Saturate int32 to Q15 range */
ROVKL_INLINE int16_t rovkl_sat_q15(int32_t val) {
    if (val > ROVKL_Q15_MAX) return ROVKL_Q15_MAX;
    if (val < ROVKL_Q15_MIN) return ROVKL_Q15_MIN;
    return (int16_t)val;
}

/** @brief Saturate int64 to Q31 range */
ROVKL_INLINE int32_t rovkl_sat_q31(int64_t val) {
    if (val > ROVKL_Q31_MAX) return ROVKL_Q31_MAX;
    if (val < ROVKL_Q31_MIN) return ROVKL_Q31_MIN;
    return (int32_t)val;
}

/** @brief Q15 multiply with rounding: (a * b + 0.5) >> 15 */
ROVKL_INLINE int16_t rovkl_q15_mul(int16_t a, int16_t b) {
    int32_t product = (int32_t)a * (int32_t)b;
    int32_t result  = (product + (1 << 14)) >> 15;
    return rovkl_sat_q15(result);
}

/** @brief Q31 multiply with rounding */
ROVKL_INLINE int32_t rovkl_q31_mul(int32_t a, int32_t b) {
    int64_t product = (int64_t)a * (int64_t)b;
    int64_t result  = (product + ((int64_t)1 << 30)) >> 31;
    return rovkl_sat_q31(result);
}

/*===========================================================================*/
/*  Cycle Counter (rdcycle)                                                   */
/*===========================================================================*/

/**
 * @brief Read the RISC-V cycle counter
 *
 * Uses the rdcycle CSR for cycle-accurate profiling.
 * On simulators (Spike/QEMU), this returns simulated cycle count.
 */
ROVKL_INLINE uint64_t rovkl_rdcycle(void) {
#if defined(__riscv)
    uint64_t cycle;
    __asm__ volatile("rdcycle %0" : "=r"(cycle));
    return cycle;
#else
    /* Fallback for non-RISC-V hosts (e.g., during cross-compiled testing) */
    return 0;
#endif
}

/** @brief Read RISC-V instruction counter */
ROVKL_INLINE uint64_t rovkl_rdinstret(void) {
#if defined(__riscv)
    uint64_t instret;
    __asm__ volatile("rdinstret %0" : "=r"(instret));
    return instret;
#else
    return 0;
#endif
}

/*===========================================================================*/
/*  VLEN Detection                                                            */
/*===========================================================================*/

/**
 * @brief Detect hardware VLEN at runtime using vsetvl
 * @return VLEN in bits
 *
 * Uses vsetvl with maximum AVL to determine the physical vector length.
 * Result is cached after first call.
 */
ROVKL_INLINE size_t rovkl_detect_vlen(void) {
    /* __riscv_vsetvl_e8m8 with max AVL gives us VLEN*LMUL/SEW*8 = VLEN*8/8 = VLEN elements
     * Actually: with e8, m8, max elements = VLEN*8/8 = VLEN bytes
     * VLEN_bits = max_vl_e8m8 * 8 / 8  = max_vl_e8m8
     * Actually: VLMAX = VLEN/SEW * LMUL = VLEN/8 * 8 = VLEN (in bytes)
     * So VLEN_bits = VLMAX_e8m8 * 8 / 8 ... hmm
     *
     * Correct: VLMAX = VLEN * LMUL / SEW
     *   for e8m1:  VLMAX = VLEN / 8
     *   for e8m8:  VLMAX = VLEN * 8 / 8 = VLEN
     * So VLEN_bits = VLMAX_e8m1 * 8
     */
    size_t vl = __riscv_vsetvlmax_e8m1();
    return vl * 8;  /* VLEN in bits */
}

/*===========================================================================*/
/*  Math Helpers                                                              */
/*===========================================================================*/

/**
 * @brief Fast scalar exponential approximation using Schraudolph's method
 * @param x Input value
 * @return Approximate exp(x)
 *
 * For neural network operations where exact exp() is not critical.
 * Maximum relative error ~4% for |x| < 10.
 */
ROVKL_INLINE float rovkl_fast_expf(float x) {
    /* Clamp to avoid overflow/underflow */
    if (x > 88.0f) return INFINITY;
    if (x < -88.0f) return 0.0f;

    /* Schraudolph's algorithm: reinterpret IEEE 754 bits */
    union { float f; int32_t i; } u;
    u.i = (int32_t)(12102203.0f * x + 1065353216.0f);
    return u.f;
}

/**
 * @brief Vectorized exp approximation using polynomial (Padé-like)
 *
 * Uses range reduction + polynomial approximation for exp(x).
 * More accurate than Schraudolph's but still faster than libm.
 *
 * exp(x) = 2^(x/ln2) = 2^n * 2^f  where x/ln2 = n + f, 0 <= f < 1
 *
 * @param vx Input vector
 * @param vl Vector length
 * @return Approximate exp(vx)
 */
ROVKL_INLINE vfloat32m8_t rovkl_vfexp_f32m8(vfloat32m8_t vx, size_t vl) {
    const float ln2     =  0.6931471805599453f;
    const float inv_ln2 =  1.4426950408889634f;
    const float c0      =  1.0f;
    const float c1      =  1.0f;
    const float c2      =  0.5f;
    const float c3      =  0.1666666667f;
    const float c4      =  0.0416666667f;
    const float c5      =  0.0083333333f;

    /* Range reduction: x = n*ln2 + r, |r| <= ln2/2 */
    vfloat32m8_t vn = __riscv_vfmul_vf_f32m8(vx, inv_ln2, vl);

    /* Round to nearest integer (for range reduction) */
    vint32m8_t vni = __riscv_vfcvt_x_f_v_i32m8(vn, vl);
    vfloat32m8_t vnf = __riscv_vfcvt_f_x_v_f32m8(vni, vl);

    /* r = x - n * ln2 */
    vfloat32m8_t vr = __riscv_vfsub_vv_f32m8(vx, __riscv_vfmul_vf_f32m8(vnf, ln2, vl), vl);

    /* Polynomial approximation of exp(r) for |r| <= ln2/2 */
    /* exp(r) ≈ 1 + r + r²/2 + r³/6 + r⁴/24 + r⁵/120 */
    vfloat32m8_t vpoly = __riscv_vfmv_v_f_f32m8(c5, vl);
    vpoly = __riscv_vfmadd_vv_f32m8(vpoly, vr, __riscv_vfmv_v_f_f32m8(c4, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m8(vpoly, vr, __riscv_vfmv_v_f_f32m8(c3, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m8(vpoly, vr, __riscv_vfmv_v_f_f32m8(c2, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m8(vpoly, vr, __riscv_vfmv_v_f_f32m8(c1, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m8(vpoly, vr, __riscv_vfmv_v_f_f32m8(c0, vl), vl);

    /* Clamp n to valid float exponent range to prevent invalid bit patterns */
    vint32m8_t vni_clamped = __riscv_vmax_vx_i32m8(vni, -126, vl);
    vni_clamped = __riscv_vmin_vx_i32m8(vni_clamped, 127, vl);

    /* Scale by 2^n: multiply by 2^n using integer manipulation of float exponent
     * 2^n as float has exponent field = n + 127, so bit pattern = (n+127) << 23 */
    vint32m8_t vexp_bits = __riscv_vadd_vx_i32m8(vni_clamped, 127, vl);
    vexp_bits = __riscv_vsll_vx_i32m8(vexp_bits, 23, vl);
    vfloat32m8_t vscale = __riscv_vreinterpret_v_i32m8_f32m8(vexp_bits);

    /* Result = poly * 2^n, clamped to >= 0 for safety */
    vfloat32m8_t vresult = __riscv_vfmul_vv_f32m8(vpoly, vscale, vl);
    return __riscv_vfmax_vf_f32m8(vresult, 0.0f, vl);
}

/** @brief Vectorized exp for m4 grouping */
ROVKL_INLINE vfloat32m4_t rovkl_vfexp_f32m4(vfloat32m4_t vx, size_t vl) {
    const float ln2     =  0.6931471805599453f;
    const float inv_ln2 =  1.4426950408889634f;
    const float c0      =  1.0f;
    const float c1      =  1.0f;
    const float c2      =  0.5f;
    const float c3      =  0.1666666667f;
    const float c4      =  0.0416666667f;
    const float c5      =  0.0083333333f;

    vfloat32m4_t vn = __riscv_vfmul_vf_f32m4(vx, inv_ln2, vl);
    vint32m4_t vni = __riscv_vfcvt_x_f_v_i32m4(vn, vl);
    vfloat32m4_t vnf = __riscv_vfcvt_f_x_v_f32m4(vni, vl);
    vfloat32m4_t vr = __riscv_vfsub_vv_f32m4(vx, __riscv_vfmul_vf_f32m4(vnf, ln2, vl), vl);

    vfloat32m4_t vpoly = __riscv_vfmv_v_f_f32m4(c5, vl);
    vpoly = __riscv_vfmadd_vv_f32m4(vpoly, vr, __riscv_vfmv_v_f_f32m4(c4, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m4(vpoly, vr, __riscv_vfmv_v_f_f32m4(c3, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m4(vpoly, vr, __riscv_vfmv_v_f_f32m4(c2, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m4(vpoly, vr, __riscv_vfmv_v_f_f32m4(c1, vl), vl);
    vpoly = __riscv_vfmadd_vv_f32m4(vpoly, vr, __riscv_vfmv_v_f_f32m4(c0, vl), vl);

    vint32m4_t vni_clamped = __riscv_vmax_vx_i32m4(vni, -126, vl);
    vni_clamped = __riscv_vmin_vx_i32m4(vni_clamped, 127, vl);

    vint32m4_t vexp_bits = __riscv_vadd_vx_i32m4(vni_clamped, 127, vl);
    vexp_bits = __riscv_vsll_vx_i32m4(vexp_bits, 23, vl);
    vfloat32m4_t vscale = __riscv_vreinterpret_v_i32m4_f32m4(vexp_bits);

    vfloat32m4_t vresult = __riscv_vfmul_vv_f32m4(vpoly, vscale, vl);
    return __riscv_vfmax_vf_f32m4(vresult, 0.0f, vl);
}

/*===========================================================================*/
/*  Utility Helpers                                                           */
/*===========================================================================*/

/** @brief Check if n is a power of 2 */
ROVKL_INLINE int rovkl_is_power_of_2(size_t n) {
    return (n != 0) && ((n & (n - 1)) == 0);
}

/** @brief Compute floor(log2(n)) for positive n */
ROVKL_INLINE unsigned rovkl_log2(size_t n) {
    unsigned k = 0;
    while (n >>= 1) k++;
    return k;
}

/** @brief Minimum of two size_t values */
ROVKL_INLINE size_t rovkl_min(size_t a, size_t b) {
    return (a < b) ? a : b;
}

/** @brief Maximum of two size_t values */
ROVKL_INLINE size_t rovkl_max(size_t a, size_t b) {
    return (a > b) ? a : b;
}

/** @brief Compute absolute difference of two float values */
ROVKL_INLINE float rovkl_absf(float x) {
    return (x < 0.0f) ? -x : x;
}

/*===========================================================================*/
/*  Internal Forward Declarations                                             */
/*===========================================================================*/

/** @brief Bit-reverse permutation for FFT (internal) */
void rovkl_bit_reverse_f32(float* real, float* imag, size_t N);

/** @brief im2col transformation for Conv2D (internal) */
void rovkl_im2col_f32(
    const float* input, float* col_buffer,
    size_t H, size_t W, size_t C_in,
    size_t Kh, size_t Kw,
    size_t stride, size_t padding,
    size_t H_out, size_t W_out
);

#ifdef __cplusplus
}
#endif

#endif /* ROVKL_INTERNAL_H */
