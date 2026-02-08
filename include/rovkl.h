/**
 * @file rovkl.h
 * @brief ROVKL - RISC-V Optimized Vector Kernel Library
 * @version 1.0.0
 * @author Yashodip More
 *
 * Production-ready DSP & ML kernels with auto-tuning for RISC-V Vector Extension.
 *
 * Features:
 * - Vector-Length Agnostic (VLA) design - portable across VLEN=128 to 1024+
 * - LMUL-aware optimizations
 * - Fixed-point (Q15, Q31) and floating-point support
 * - Runtime auto-tuning with configuration caching
 * - Cycle-accurate benchmarking support
 *
 * @code{.c}
 * #include <rovkl.h>
 *
 * float x[1024], y[1024];
 * // ... initialize x, y ...
 * rovkl_axpy_f32(x, y, 1024, 2.5f);  // y = 2.5*x + y
 * @endcode
 */

#ifndef ROVKL_H
#define ROVKL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*===========================================================================*/
/*  Library Information                                                       */
/*===========================================================================*/

/** @brief Get library version string */
const char* rovkl_version(void);

/** @brief Detect hardware VLEN in bits at runtime */
size_t rovkl_get_vlen(void);

/*===========================================================================*/
/*  Return Codes                                                              */
/*===========================================================================*/

typedef enum {
    ROVKL_OK               =  0,  /**< Success                          */
    ROVKL_ERR_NULL_PTR     = -1,  /**< Null pointer argument            */
    ROVKL_ERR_INVALID_SIZE = -2,  /**< Invalid size parameter           */
    ROVKL_ERR_ALLOC        = -3,  /**< Memory allocation failure        */
    ROVKL_ERR_NOT_POW2     = -4,  /**< Size must be power of 2          */
    ROVKL_ERR_INVALID_PARAM = -5, /**< Invalid parameter                */
} rovkl_status_t;

/** @brief Convert status code to human-readable string */
const char* rovkl_status_string(rovkl_status_t status);

/*===========================================================================*/
/*  Performance Profiling                                                     */
/*===========================================================================*/

#ifdef ROVKL_ENABLE_PROFILING

/** @brief Performance statistics structure */
typedef struct {
    uint64_t cycles;         /**< Total CPU cycles consumed            */
    uint64_t instructions;   /**< Estimated instruction count          */
    double   throughput;     /**< Elements processed per cycle         */
    size_t   n_elements;     /**< Number of elements processed         */
} rovkl_perf_stats_t;

#endif /* ROVKL_ENABLE_PROFILING */

/*===========================================================================*/
/*  DSP Kernels                                                               */
/*===========================================================================*/

/**
 * @defgroup dsp DSP Kernels
 * @brief Signal processing operations optimized with RVV intrinsics
 * @{
 */

/*--- FIR Filter ---*/

/**
 * @brief FIR filter (float32) using RVV fused multiply-accumulate
 *
 * Computes y[i] = sum(h[k] * x[i+k]) for k=0..M-1
 *
 * @param[in]  input   Input signal array, length >= N + M - 1
 * @param[in]  coeffs  Filter coefficients array, length M
 * @param[out] output  Output signal array, length N
 * @param[in]  N       Number of output samples
 * @param[in]  M       Filter order (number of taps)
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_fir_f32(
    const float*  input,
    const float*  coeffs,
    float*        output,
    size_t        N,
    size_t        M
);

/**
 * @brief FIR filter (Q15 fixed-point) with saturation
 *
 * Performs Q15 FIR filtering with widening multiply-accumulate
 * and saturating narrow back to Q15.
 *
 * @param[in]  input   Input signal (Q15), length >= N + M - 1
 * @param[in]  coeffs  Filter coefficients (Q15), length M
 * @param[out] output  Output signal (Q15), length N
 * @param[in]  N       Number of output samples
 * @param[in]  M       Filter order (number of taps)
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_fir_q15(
    const int16_t* input,
    const int16_t* coeffs,
    int16_t*       output,
    size_t         N,
    size_t         M
);

/** @brief Scalar reference FIR filter (float32) for validation */
void rovkl_fir_f32_scalar(
    const float* input, const float* coeffs,
    float* output, size_t N, size_t M
);

/** @brief Scalar reference FIR filter (Q15) for validation */
void rovkl_fir_q15_scalar(
    const int16_t* input, const int16_t* coeffs,
    int16_t* output, size_t N, size_t M
);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_fir_f32_profile(
    const float* input, const float* coeffs,
    float* output, size_t N, size_t M,
    rovkl_perf_stats_t* stats
);
#endif

/*--- FFT ---*/

/**
 * @brief Radix-2 DIT FFT (float32) using RVV butterfly operations
 *
 * Computes in-place FFT using Cooley-Tukey algorithm with vectorized
 * butterfly operations and twiddle factor computation.
 *
 * @param[in,out] real  Real part of signal, length N (modified in-place)
 * @param[in,out] imag  Imaginary part of signal, length N (modified in-place)
 * @param[in]     N     FFT size (must be power of 2)
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_fft_f32(float* real, float* imag, size_t N);

/**
 * @brief Inverse FFT (float32)
 *
 * @param[in,out] real  Real part, length N (modified in-place)
 * @param[in,out] imag  Imaginary part, length N (modified in-place)
 * @param[in]     N     FFT size (must be power of 2)
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_ifft_f32(float* real, float* imag, size_t N);

/** @brief Scalar reference FFT for validation */
void rovkl_fft_f32_scalar(float* real, float* imag, size_t N);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_fft_f32_profile(
    float* real, float* imag, size_t N,
    rovkl_perf_stats_t* stats
);
#endif

/*--- Correlation ---*/

/**
 * @brief Cross-correlation (float32)
 *
 * Computes R_xy[k] = sum(x[n] * y[n+k])
 *
 * @param[in]  x       First signal, length N
 * @param[in]  y       Second signal, length N
 * @param[out] result  Correlation result, length 2*N-1
 * @param[in]  N       Signal length
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_correlate_f32(
    const float* x,
    const float* y,
    float*       result,
    size_t       N
);

/**
 * @brief Auto-correlation (float32)
 *
 * @param[in]  x       Input signal, length N
 * @param[out] result  Auto-correlation result, length N
 * @param[in]  N       Signal length
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_autocorrelate_f32(
    const float* x,
    float*       result,
    size_t       N
);

/** @brief Scalar reference correlation */
void rovkl_correlate_f32_scalar(
    const float* x, const float* y,
    float* result, size_t N
);

/** @} */ /* end of dsp group */

/*===========================================================================*/
/*  BLAS Kernels                                                              */
/*===========================================================================*/

/**
 * @defgroup blas BLAS Kernels
 * @brief Basic Linear Algebra Subprograms optimized with RVV
 * @{
 */

/*--- AXPY ---*/

/**
 * @brief AXPY (float32): y = alpha * x + y
 *
 * @param[in]     x      Input vector, length n
 * @param[in,out] y      Input/output vector, length n
 * @param[in]     n      Vector length
 * @param[in]     alpha  Scalar multiplier
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_axpy_f32(
    const float* x, float* y, size_t n, float alpha
);

/**
 * @brief AXPY (float64): y = alpha * x + y
 */
rovkl_status_t rovkl_axpy_f64(
    const double* x, double* y, size_t n, double alpha
);

/**
 * @brief AXPY (Q15 fixed-point): y = alpha * x + y with saturation
 */
rovkl_status_t rovkl_axpy_q15(
    const int16_t* x, int16_t* y, size_t n, int16_t alpha
);

/**
 * @brief AXPY (Q31 fixed-point): y = alpha * x + y with saturation
 */
rovkl_status_t rovkl_axpy_q31(
    const int32_t* x, int32_t* y, size_t n, int32_t alpha
);

/**
 * @brief Masked AXPY (float32): y[i] = alpha*x[i]+y[i] where mask[i]==1
 *
 * Uses RISC-V Vector masking to selectively process elements.
 *
 * @param[in]     x      Input vector, length n
 * @param[in,out] y      Input/output vector, length n
 * @param[in]     mask   Boolean mask array, length n (0 or 1)
 * @param[in]     n      Vector length
 * @param[in]     alpha  Scalar multiplier
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_axpy_masked_f32(
    const float* x, float* y, const uint8_t* mask,
    size_t n, float alpha
);

/**
 * @brief Strided AXPY (float32): y[i*sy] = alpha*x[i*sx] + y[i*sy]
 *
 * @param[in]     x         Input vector
 * @param[in]     stride_x  Stride for x
 * @param[in,out] y         Input/output vector
 * @param[in]     stride_y  Stride for y
 * @param[in]     n         Number of elements
 * @param[in]     alpha     Scalar multiplier
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_axpy_strided_f32(
    const float* x, size_t stride_x,
    float*       y, size_t stride_y,
    size_t       n, float alpha
);

/** @brief Scalar reference AXPY (float32) */
void rovkl_axpy_f32_scalar(const float* x, float* y, size_t n, float alpha);

/** @brief Scalar reference AXPY (Q15) */
void rovkl_axpy_q15_scalar(const int16_t* x, int16_t* y, size_t n, int16_t alpha);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_axpy_f32_profile(
    const float* x, float* y, size_t n, float alpha,
    rovkl_perf_stats_t* stats
);
#endif

/*--- GEMM ---*/

/**
 * @brief GEMM (float32): C = alpha * A * B + beta * C
 *
 * Tiled algorithm with vectorized inner product using vfmacc.
 * Tile sizes are auto-tuned based on cache size and VLEN.
 *
 * @param[in]     M     Rows of A and C
 * @param[in]     N     Columns of B and C
 * @param[in]     K     Columns of A / rows of B
 * @param[in]     alpha Scalar multiplier for A*B
 * @param[in]     A     Matrix A, row-major, M x K
 * @param[in]     lda   Leading dimension of A (>= K)
 * @param[in]     B     Matrix B, row-major, K x N
 * @param[in]     ldb   Leading dimension of B (>= N)
 * @param[in]     beta  Scalar multiplier for C
 * @param[in,out] C     Matrix C, row-major, M x N
 * @param[in]     ldc   Leading dimension of C (>= N)
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_gemm_f32(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc
);

/** @brief Scalar reference GEMM */
void rovkl_gemm_f32_scalar(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc
);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_gemm_f32_profile(
    size_t M, size_t N, size_t K,
    float alpha,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float beta,
    float* C, size_t ldc,
    rovkl_perf_stats_t* stats
);
#endif

/*--- GEMV ---*/

/**
 * @brief GEMV (float32): y = alpha * A * x + beta * y
 *
 * @param[in]     M     Rows of A
 * @param[in]     N     Columns of A
 * @param[in]     alpha Scalar multiplier
 * @param[in]     A     Matrix A, row-major, M x N
 * @param[in]     lda   Leading dimension of A (>= N)
 * @param[in]     x     Input vector, length N
 * @param[in]     beta  Scalar multiplier for y
 * @param[in,out] y     Output vector, length M
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_gemv_f32(
    size_t M, size_t N,
    float alpha,
    const float* A, size_t lda,
    const float* x,
    float beta,
    float* y
);

/** @brief Scalar reference GEMV */
void rovkl_gemv_f32_scalar(
    size_t M, size_t N,
    float alpha,
    const float* A, size_t lda,
    const float* x,
    float beta,
    float* y
);

/** @} */ /* end of blas group */

/*===========================================================================*/
/*  ML Kernels                                                                */
/*===========================================================================*/

/**
 * @defgroup ml ML Kernels
 * @brief Machine learning operations optimized with RVV
 * @{
 */

/*--- Conv2D ---*/

/**
 * @brief 2D Convolution (float32) using im2col + GEMM strategy
 *
 * Computes output = conv2d(input, kernel) with optional padding and stride.
 * Internally uses im2col transformation followed by optimized GEMM.
 *
 * @param[in]  input    Input tensor [H, W, C_in]
 * @param[in]  kernel   Kernel tensor [Kh, Kw, C_in, C_out]
 * @param[out] output   Output tensor [H_out, W_out, C_out]
 * @param[in]  H        Input height
 * @param[in]  W        Input width
 * @param[in]  C_in     Input channels
 * @param[in]  Kh       Kernel height
 * @param[in]  Kw       Kernel width
 * @param[in]  C_out    Output channels
 * @param[in]  stride   Convolution stride
 * @param[in]  padding  Zero-padding amount
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_conv2d_f32(
    const float* input,
    const float* kernel,
    float*       output,
    size_t H, size_t W, size_t C_in,
    size_t Kh, size_t Kw,
    size_t C_out,
    size_t stride,
    size_t padding
);

/** @brief Scalar reference Conv2D */
void rovkl_conv2d_f32_scalar(
    const float* input,
    const float* kernel,
    float* output,
    size_t H, size_t W, size_t C_in,
    size_t Kh, size_t Kw,
    size_t C_out,
    size_t stride,
    size_t padding
);

/*--- Softmax ---*/

/**
 * @brief Numerically stable softmax (float32)
 *
 * y[i] = exp(x[i] - max(x)) / sum(exp(x[j] - max(x)))
 *
 * @param[in]  x  Input array, length n
 * @param[out] y  Output array, length n
 * @param[in]  n  Array length
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_softmax_f32(const float* x, float* y, size_t n);

/** @brief Scalar reference softmax */
void rovkl_softmax_f32_scalar(const float* x, float* y, size_t n);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_softmax_f32_profile(
    const float* x, float* y, size_t n,
    rovkl_perf_stats_t* stats
);
#endif

/*--- Layer Normalization ---*/

/**
 * @brief Layer Normalization (float32)
 *
 * y[i] = gamma[i] * (x[i] - mean) / sqrt(var + eps) + beta[i]
 *
 * @param[in]  x      Input array, length n
 * @param[in]  gamma  Scale parameters, length n
 * @param[in]  beta   Shift parameters, length n
 * @param[out] y      Output array, length n
 * @param[in]  n      Array length
 * @param[in]  eps    Epsilon for numerical stability (e.g. 1e-5)
 * @return ROVKL_OK on success
 */
rovkl_status_t rovkl_layernorm_f32(
    const float* x,
    const float* gamma,
    const float* beta,
    float*       y,
    size_t       n,
    float        eps
);

/** @brief Scalar reference layer normalization */
void rovkl_layernorm_f32_scalar(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    size_t n,
    float eps
);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_layernorm_f32_profile(
    const float* x, const float* gamma, const float* beta,
    float* y, size_t n, float eps,
    rovkl_perf_stats_t* stats
);
#endif

/** @} */ /* end of ml group */

#ifdef __cplusplus
}
#endif

#endif /* ROVKL_H */
