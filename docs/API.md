# ROVKL API Reference

> **RISC-V Optimized Vector Kernel Library** — Complete API Documentation

---

## Table of Contents

- [Overview](#overview)
- [Data Types & Constants](#data-types--constants)
- [Error Handling](#error-handling)
- [DSP Kernels](#dsp-kernels)
  - [FIR Filter](#fir-filter)
  - [FFT / IFFT](#fft--ifft)
  - [Correlation](#correlation)
- [BLAS Kernels](#blas-kernels)
  - [AXPY](#axpy)
  - [GEMM](#gemm)
  - [GEMV](#gemv)
- [ML Kernels](#ml-kernels)
  - [Conv2D](#conv2d)
  - [Softmax](#softmax)
  - [LayerNorm](#layernorm)
- [Profiling API](#profiling-api)
- [Utility Functions](#utility-functions)

---

## Overview

ROVKL provides hardware-accelerated numerical kernels using RISC-V Vector Extension v1.0. All functions follow a consistent API pattern:

```c
rovkl_status_t rovkl_<operation>_<datatype>(params...);
```

**Key Design Principles:**
- **VLA (Vector-Length Agnostic):** Works across any VLEN (128/256/512/1024+)
- **Zero allocation:** No heap allocation inside kernels; caller owns all buffers
- **Deterministic:** Consistent results across runs for same inputs
- **Fail-fast:** All pointer/size validations before computation

---

## Data Types & Constants

### `rovkl_status_t`

```c
typedef enum {
    ROVKL_OK              = 0,   // Success
    ROVKL_ERR_NULL_PTR    = -1,  // NULL pointer argument
    ROVKL_ERR_INVALID_SIZE= -2,  // Invalid size parameter (0, negative, etc.)
    ROVKL_ERR_ALLOC       = -3,  // Memory allocation failure (internal)
    ROVKL_ERR_NOT_POW2    = -4,  // FFT requires power-of-2 size
    ROVKL_ERR_INVALID_PARAM = -5 // Generic invalid parameter
} rovkl_status_t;
```

### `rovkl_perf_stats_t`

```c
typedef struct {
    uint64_t cycles;       // CPU cycles consumed
    uint64_t instructions; // Instructions retired
    double   throughput;   // Elements per cycle
    size_t   n_elements;   // Total elements processed
} rovkl_perf_stats_t;
```

### Fixed-Point Formats

| Type | C Type  | Range | Resolution | Use Case |
|------|---------|-------|------------|----------|
| Q15  | int16_t | [-1, +1) | 2^-15 ≈ 3.05e-5 | DSP, audio processing |
| Q31  | int32_t | [-1, +1) | 2^-31 ≈ 4.66e-10 | High-precision fixed-point |

---

## Error Handling

All ROVKL functions return `rovkl_status_t`. Always check return values:

```c
rovkl_status_t status = rovkl_fir_f32(input, coeffs, output, N, M);
if (status != ROVKL_OK) {
    fprintf(stderr, "Error: %s\n", rovkl_status_string(status));
    // handle error
}
```

**Common error conditions:**
- `ROVKL_ERR_NULL_PTR` — Any input/output pointer is `NULL`
- `ROVKL_ERR_INVALID_SIZE` — Zero-length arrays or invalid dimensions
- `ROVKL_ERR_NOT_POW2` — FFT size not a power of 2

---

## DSP Kernels

### FIR Filter

#### `rovkl_fir_f32`

Finite Impulse Response filter for float32 data.

```c
rovkl_status_t rovkl_fir_f32(
    const float* input,    // Input signal [N + M - 1]
    const float* coeffs,   // Filter coefficients [M]
    float*       output,   // Output signal [N]
    size_t       n,        // Output length
    size_t       num_taps  // Number of filter taps (M)
);
```

**Algorithm:** Direct-form FIR using `vfmacc` + `vfredusum` for dot products.

**LMUL:** 4 (balances register usage vs. throughput)

**Example:**
```c
#define N 1024
#define M 32
float input[N + M], coeffs[M], output[N];
// ... fill input and coeffs ...
rovkl_fir_f32(input, coeffs, output, N, M);
```

#### `rovkl_fir_q15`

FIR filter for Q15 fixed-point data.

```c
rovkl_status_t rovkl_fir_q15(
    const int16_t* input,
    const int16_t* coeffs,
    int16_t*       output,
    size_t         n,
    size_t         num_taps
);
```

**Algorithm:** Widening multiply-accumulate (`vwmul`/`vwadd`) in Q30, then narrow with rounding shift and saturation to Q15.

---

### FFT / IFFT

#### `rovkl_fft_f32`

In-place Radix-2 Decimation-in-Time FFT.

```c
rovkl_status_t rovkl_fft_f32(
    float* real,  // Real part [N] (in-place)
    float* imag,  // Imaginary part [N] (in-place)
    size_t n      // FFT size (must be power of 2)
);
```

**Algorithm:** Bit-reverse permutation → precomputed twiddle factors → butterfly stages with vectorized operations for large stages.

**Constraints:** `n` must be a power of 2, minimum 2.

#### `rovkl_ifft_f32`

Inverse FFT via conjugate method.

```c
rovkl_status_t rovkl_ifft_f32(
    float* real,
    float* imag,
    size_t n
);
```

**Example: Round-trip**
```c
float real[256], imag[256] = {0};
// Fill real[] with signal...
rovkl_fft_f32(real, imag, 256);   // Forward
rovkl_ifft_f32(real, imag, 256);  // Inverse -> recovers original
```

---

### Correlation

#### `rovkl_correlate_f32`

Full cross-correlation of two signals.

```c
rovkl_status_t rovkl_correlate_f32(
    const float* x,       // Signal x [N]
    const float* y,       // Signal y [N]
    float*       result,  // Output [2*N - 1]
    size_t       n
);
```

**Output length:** `2*N - 1` (full correlation from lag `-(N-1)` to `+(N-1)`)

#### `rovkl_autocorrelate_f32`

Auto-correlation (correlation of signal with itself).

```c
rovkl_status_t rovkl_autocorrelate_f32(
    const float* x,
    float*       result,  // Output [N]
    size_t       n
);
```

**Property:** `result[0]` is always the maximum (signal energy).

---

## BLAS Kernels

### AXPY

**Operation:** `y = alpha * x + y`

#### Float32

```c
rovkl_status_t rovkl_axpy_f32(float alpha, const float* x, float* y, size_t n);
```

#### Float64

```c
rovkl_status_t rovkl_axpy_f64(double alpha, const double* x, double* y, size_t n);
```

#### Q15 / Q31

```c
rovkl_status_t rovkl_axpy_q15(int16_t alpha, const int16_t* x, int16_t* y, size_t n);
rovkl_status_t rovkl_axpy_q31(int32_t alpha, const int32_t* x, int32_t* y, size_t n);
```

#### Masked

```c
rovkl_status_t rovkl_axpy_masked_f32(
    float           alpha,
    const float*    x,
    float*          y,
    const uint32_t* mask,  // mask[i] != 0 means update y[i]
    size_t          n
);
```

#### Strided

```c
rovkl_status_t rovkl_axpy_strided_f32(
    float        alpha,
    const float* x,
    float*       y,
    size_t       n,
    size_t       stride  // Element stride in units of float
);
```

**LMUL:** 8 for all standard variants (maximum throughput)

---

### GEMM

**Operation:** `C = alpha * A * B + beta * C`

```c
rovkl_status_t rovkl_gemm_f32(
    const float* A,     // [M x K] row-major
    const float* B,     // [K x N] row-major
    float*       C,     // [M x N] row-major
    size_t       M,
    size_t       N,
    size_t       K,
    float        alpha,
    float        beta
);
```

**Algorithm:** Tiled with configurable tile sizes (default: TILE_M=64, TILE_N=128, TILE_K=64). Micro-kernel broadcasts `alpha * A[i][k]` as scalar factor into vectorized B row.

**Example:**
```c
float A[64*128], B[128*256], C[64*256];
// Fill A, B...
memset(C, 0, sizeof(C));
rovkl_gemm_f32(A, B, C, 64, 256, 128, 1.0f, 0.0f);
```

---

### GEMV

**Operation:** `y = alpha * A * x + beta * y`

```c
rovkl_status_t rovkl_gemv_f32(
    const float* A,     // [M x N] row-major
    const float* x,     // [N]
    float*       y,     // [M]
    size_t       M,
    size_t       N,
    float        alpha,
    float        beta
);
```

**Algorithm:** Row-major dot-product, one row of `A` × `x` per output element.

---

## ML Kernels

### Conv2D

**Operation:** 2D Convolution (NCHW layout) using im2col + GEMM strategy.

```c
rovkl_status_t rovkl_conv2d_f32(
    const float* input,   // [Cin x H x W]
    const float* kernel,  // [Cout x Cin x K x K]
    const float* bias,    // [Cout]
    float*       output,  // [Cout x Ho x Wo]
    size_t H, size_t W,
    size_t Cin, size_t Cout, size_t K,
    size_t padding, size_t stride
);
```

**Output dimensions:**
- `Ho = (H + 2*padding - K) / stride + 1`
- `Wo = (W + 2*padding - K) / stride + 1`

**Algorithm:**
1. `im2col`: Unfold input to column matrix [Cin*K*K × Ho*Wo]
2. GEMM: kernel_matrix[Cout × Cin*K*K] × col_matrix → output
3. Add bias

**Example:**
```c
size_t Ho = (32 + 2*1 - 3) / 1 + 1;  // = 32
size_t Wo = (32 + 2*1 - 3) / 1 + 1;  // = 32
float input[3*32*32], kernel[16*3*3*3], bias[16], output[16*32*32];
rovkl_conv2d_f32(input, kernel, bias, output, 32, 32, 3, 16, 3, 1, 1);
```

---

### Softmax

**Operation:** `output[i] = exp(input[i] - max) / sum(exp(input - max))`

```c
rovkl_status_t rovkl_softmax_f32(
    const float* input,   // [N]
    float*       output,  // [N]
    size_t       n
);
```

**Algorithm:** Three-pass numerically stable:
1. Find `max` via `vfredmax`
2. Compute `exp(x - max)` and accumulate `sum`
3. Normalize: `output = exp_val * (1.0 / sum)`

**Properties guaranteed:**
- All outputs ∈ [0, 1]
- Sum of outputs = 1.0 (within floating-point tolerance)
- Input ordering preserved

---

### LayerNorm

**Operation:** `output = gamma * (input - mean) / sqrt(var + eps) + beta`

```c
rovkl_status_t rovkl_layernorm_f32(
    const float* input,   // [N]
    const float* gamma,   // [N] scale
    const float* beta,    // [N] shift
    float*       output,  // [N]
    size_t       n,
    float        epsilon  // Typically 1e-5
);
```

**Algorithm:** Four-pass:
1. Compute mean via `vfredusum`
2. Compute variance via `vfmacc` on (x - mean)²
3. Compute `inv_std = 1.0 / sqrt(var + eps)`
4. Affine transform: `gamma * (x - mean) * inv_std + beta`

---

## Profiling API

When compiled with `-DROVKL_ENABLE_PROFILING=ON`:

```c
rovkl_status_t rovkl_fir_f32_profile(
    const float* input, const float* coeffs, float* output,
    size_t n, size_t num_taps,
    rovkl_perf_stats_t* stats
);

rovkl_status_t rovkl_softmax_f32_profile(
    const float* input, float* output, size_t n,
    rovkl_perf_stats_t* stats
);

// ... similar _profile variants for other kernels
```

**Usage:**
```c
rovkl_perf_stats_t stats;
rovkl_axpy_f32_profile(2.0f, x, y, N, &stats);
printf("Cycles: %lu, Throughput: %.2f elem/cycle\n",
       stats.cycles, stats.throughput);
```

Profiling reads `rdcycle` and `rdinstret` CSRs for cycle-accurate measurement.

---

## Utility Functions

### `rovkl_version`

```c
const char* rovkl_version(void);
```

Returns version string (e.g., `"0.1.0"`).

### `rovkl_get_vlen`

```c
size_t rovkl_get_vlen(void);
```

Returns the hardware vector register length (VLEN) in bits. Uses `vsetvlmax_e8m1()` to probe runtime VLEN.

### `rovkl_status_string`

```c
const char* rovkl_status_string(rovkl_status_t status);
```

Returns human-readable error string for a status code.

---

## Scalar Reference Functions

Every kernel has a scalar reference implementation for validation:

```c
// Pattern: rovkl_<operation>_<datatype>_scalar(...)
rovkl_fir_f32_scalar(input, coeffs, output, n, num_taps);
rovkl_fft_f32_scalar(real, imag, n);
rovkl_axpy_f32_scalar(alpha, x, y, n);
rovkl_gemm_f32_scalar(A, B, C, M, N, K, alpha, beta);
rovkl_softmax_f32_scalar(input, output, n);
rovkl_layernorm_f32_scalar(input, gamma, beta, output, n, epsilon);
// ... etc.
```

These use no vector instructions and serve as ground truth for correctness testing.

---

## Thread Safety

- All functions are **reentrant** — no global state is modified
- Different calls can operate on **different buffers** concurrently
- Calls on the **same buffer** are NOT thread-safe (caller must synchronize)

---

## Memory Layout

| Operation | Layout | Convention |
|-----------|--------|------------|
| GEMM/GEMV | Row-major | `A[i*K + j]` |
| Conv2D | NCHW | `input[c*H*W + h*W + w]` |
| All 1D | Contiguous | Sequential float/int arrays |

---

*Generated for ROVKL v0.1.0 — RISC-V Optimized Vector Kernel Library*
