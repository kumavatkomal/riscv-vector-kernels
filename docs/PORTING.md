# ROVKL Porting Guide

> How to add new kernels, support new data types, and adapt to new hardware.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Adding a New Kernel](#adding-a-new-kernel)
- [Adding a New Data Type](#adding-a-new-data-type)
- [VLA Design Patterns](#vla-design-patterns)
- [Testing Checklist](#testing-checklist)
- [Coding Standards](#coding-standards)
- [Common Pitfalls](#common-pitfalls)

---

## Architecture Overview

```
include/
├── rovkl.h           # Public API (all user-facing declarations)
├── rovkl_internal.h  # Internal helpers (macros, inline functions)
└── rovkl_config.h.in # CMake-configured build options

src/
├── dsp/              # DSP kernels (FIR, FFT, Correlation)
├── blas/             # BLAS kernels (AXPY, GEMM, GEMV)
└── ml/               # ML kernels (Conv2D, Softmax, LayerNorm)

tests/
├── test_dsp.c        # DSP test suite
├── test_blas.c       # BLAS test suite
└── test_ml.c         # ML test suite
```

**Principle:** Each kernel file is self-contained — it includes the vectorized implementation, scalar reference, and profiling variant.

---

## Adding a New Kernel

### Step-by-Step Example: Adding `rovkl_relu_f32`

#### 1. Declare in `include/rovkl.h`

```c
/* ---- Activation Kernels ---- */

/**
 * @brief Element-wise ReLU: output[i] = max(0, input[i])
 */
rovkl_status_t rovkl_relu_f32(const float* input, float* output, size_t n);

/** Scalar reference */
void rovkl_relu_f32_scalar(const float* input, float* output, size_t n);

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_relu_f32_profile(
    const float* input, float* output, size_t n,
    rovkl_perf_stats_t* stats);
#endif
```

#### 2. Implement in `src/ml/relu.c`

```c
#include "rovkl.h"
#include "rovkl_internal.h"
#include <riscv_vector.h>

/* ---- Vectorized Implementation ---- */

rovkl_status_t rovkl_relu_f32(const float* input, float* output, size_t n) {
    ROVKL_CHECK_NULL(input);
    ROVKL_CHECK_NULL(output);
    if (n == 0) return ROVKL_OK;

    const float zero = 0.0f;
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(input + i, vl);
        vfloat32m8_t vy = __riscv_vfmax_vf_f32m8(vx, zero, vl);
        __riscv_vse32_v_f32m8(output + i, vy, vl);
        i += vl;
    }
    return ROVKL_OK;
}

/* ---- Scalar Reference ---- */

void rovkl_relu_f32_scalar(const float* input, float* output, size_t n) {
    for (size_t i = 0; i < n; i++) {
        output[i] = (input[i] > 0.0f) ? input[i] : 0.0f;
    }
}

/* ---- Profiling Variant ---- */

#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_relu_f32_profile(
    const float* input, float* output, size_t n,
    rovkl_perf_stats_t* stats)
{
    ROVKL_CHECK_NULL(stats);
    uint64_t c0 = rovkl_rdcycle();
    uint64_t i0 = rovkl_rdinstret();

    rovkl_status_t status = rovkl_relu_f32(input, output, n);

    uint64_t c1 = rovkl_rdcycle();
    uint64_t i1 = rovkl_rdinstret();
    stats->cycles      = c1 - c0;
    stats->instructions = i1 - i0;
    stats->n_elements  = n;
    stats->throughput   = (double)n / (double)(c1 - c0);
    return status;
}
#endif
```

#### 3. Register Source in `CMakeLists.txt`

Add to the `set(ROVKL_SOURCES ...)` list:

```cmake
set(ROVKL_SOURCES
    # ... existing sources ...
    src/ml/relu.c
)
```

#### 4. Add Tests in `tests/test_ml.c`

```c
static void test_relu_basic(void) {
    TEST_START("ReLU: Basic correctness");
    float input[8]  = {-3, -1, 0, 0.5, 1, -2, 3, -0.1};
    float output[8] = {0};
    float expect[8] = { 0,  0, 0, 0.5, 1,  0, 3,    0};

    rovkl_relu_f32(input, output, 8);
    if (float_arrays_match(expect, output, 8, 1e-6f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("ReLU basic mismatch");
    }
}

static void test_relu_vs_scalar(void) {
    TEST_START("ReLU: RVV vs Scalar");
    size_t N = 1024;
    float* input  = (float*)malloc(N * sizeof(float));
    float* ref    = (float*)malloc(N * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; i++) input[i] = (float)((int)i - 512) * 0.01f;

    rovkl_relu_f32_scalar(input, ref, N);
    rovkl_relu_f32(input, output, N);

    if (float_arrays_match(ref, output, N, 1e-6f)) {
        TEST_PASS();
    } else {
        TEST_FAIL("ReLU RVV vs scalar mismatch");
    }
    free(input); free(ref); free(output);
}
```

#### 5. Add Benchmark (optional)

Add a benchmark function in `benchmark/benchmark.c` following the existing pattern.

#### 6. Document

Add the new kernel to `docs/API.md` with signature, algorithm description, and example.

---

## Adding a New Data Type

### Example: Adding f16 (half-precision)

#### 1. Feature Flag

In `CMakeLists.txt`:
```cmake
option(ROVKL_ENABLE_F16 "Enable float16 kernels" OFF)
```

In `include/rovkl_config.h.in`:
```c
#cmakedefine ROVKL_ENABLE_F16
```

#### 2. API Declaration

```c
#ifdef ROVKL_ENABLE_F16
rovkl_status_t rovkl_axpy_f16(_Float16 alpha, const _Float16* x, _Float16* y, size_t n);
#endif
```

#### 3. Implementation

Use `e16` element width in RVV intrinsics:

```c
#ifdef ROVKL_ENABLE_F16
rovkl_status_t rovkl_axpy_f16(_Float16 alpha, const _Float16* x, _Float16* y, size_t n) {
    ROVKL_CHECK_NULL(x);
    ROVKL_CHECK_NULL(y);

    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e16m8(n - i);
        vfloat16m8_t vx = __riscv_vle16_v_f16m8(x + i, vl);
        vfloat16m8_t vy = __riscv_vle16_v_f16m8(y + i, vl);
        vy = __riscv_vfmacc_vf_f16m8(vy, alpha, vx, vl);
        __riscv_vse16_v_f16m8(y + i, vy, vl);
        i += vl;
    }
    return ROVKL_OK;
}
#endif
```

#### 4. Guard with Feature Flag

All f16 code must be inside `#ifdef ROVKL_ENABLE_F16` blocks.

---

## VLA Design Patterns

### Pattern 1: Simple Streaming (AXPY, ReLU, Softmax)

```c
for (size_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m8(n - i);
    // Load, compute, store
    i += vl;
}
```

**When to use:** Element-wise operations, map operations.

### Pattern 2: Reduction (Dot product, Sum)

```c
vfloat32m1_t vsum = __riscv_vfmv_s_f_f32m1(0.0f, 1);
for (size_t i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t vx = __riscv_vle32_v_f32m8(x + i, vl);
    vfloat32m8_t vy = __riscv_vle32_v_f32m8(y + i, vl);
    vfloat32m8_t vprod = __riscv_vfmul_vv_f32m8(vx, vy, vl);
    vsum = __riscv_vfredusum_vs_f32m8_f32m1(vprod, vsum, vl);
    i += vl;
}
float result = __riscv_vfmv_f_s_f32m1(vsum);
```

**When to use:** Dot products, norms, statistical moments.

### Pattern 3: Tiled Computation (GEMM)

```c
for (size_t i0 = 0; i0 < M; i0 += TILE_M) {
    for (size_t j0 = 0; j0 < N; j0 += TILE_N) {
        for (size_t k0 = 0; k0 < K; k0 += TILE_K) {
            // Micro-kernel: vectorize innermost loop
            size_t tile_m = MIN(TILE_M, M - i0);
            size_t tile_n = MIN(TILE_N, N - j0);
            size_t tile_k = MIN(TILE_K, K - k0);
            gemm_microkernel(A, B, C, i0, j0, k0,
                            tile_m, tile_n, tile_k, ...);
        }
    }
}
```

**When to use:** Matrix-matrix operations, 2D convolutions.

### Pattern 4: Multi-Pass (LayerNorm, Softmax)

```c
// Pass 1: Reduce
float max = -INFINITY;
for (...) { max = fmaxf(max, ...); }

// Pass 2: Transform + Reduce
float sum = 0;
for (...) { exp_val = exp(x - max); sum += exp_val; }

// Pass 3: Normalize
for (...) { output[i] = exp_val / sum; }
```

**When to use:** Operations requiring global statistics before element-wise transform.

---

## Testing Checklist

When adding a new kernel, ensure:

- [ ] **Correctness:** RVV output matches scalar reference within tolerance
- [ ] **Edge cases:**
  - N = 0 → returns OK (or appropriate status)
  - N = 1 → handles single element
  - N not multiple of VLEN → VLA handles remainder
  - Very large N (4096+) → no overflow in indexing
- [ ] **Error handling:**
  - NULL pointers → ROVKL_ERR_NULL_PTR
  - Invalid sizes → ROVKL_ERR_INVALID_SIZE
  - Domain-specific checks (e.g., power-of-2 for FFT)
- [ ] **Numerical stability:**
  - Large input values → no NaN/Inf in output
  - Small input values → no denormal issues
  - Mixed positive/negative → correct signs
- [ ] **Fixed-point (if applicable):**
  - Saturation behavior at Q15/Q31 limits
  - Rounding difference ≤ 1 LSB vs reference
- [ ] **Memory:**
  - No heap allocation inside kernel (or document if unavoidable)
  - All temporary buffers caller-provided or stack-allocated
- [ ] **Performance:**
  - Benchmark at multiple sizes
  - Speedup > 1× over scalar (sanity check)
  - Profile variant compiles and reports meaningful stats

---

## Coding Standards

### Naming Convention

```
rovkl_<operation>_<datatype>[_<variant>]

Examples:
  rovkl_axpy_f32          # Standard
  rovkl_axpy_f32_scalar   # Scalar reference
  rovkl_axpy_f32_profile  # Profiling variant
  rovkl_axpy_masked_f32   # Variant: masked
  rovkl_axpy_strided_f32  # Variant: strided
```

### File Organization

```c
/* File header comment */

#include "rovkl.h"
#include "rovkl_internal.h"
#include <riscv_vector.h>

/* ---- Vectorized Implementation ---- */
rovkl_status_t rovkl_kernel_f32(...) { ... }

/* ---- Scalar Reference Implementation ---- */
void rovkl_kernel_f32_scalar(...) { ... }

/* ---- Profiling Variant ---- */
#ifdef ROVKL_ENABLE_PROFILING
rovkl_status_t rovkl_kernel_f32_profile(...) { ... }
#endif
```

### Code Style

- **Indentation:** 4 spaces (no tabs)
- **Line width:** 100 characters max
- **Braces:** K&R style (opening brace on same line)
- **Comments:** `/* C-style */` for multi-line, `//` for single-line
- **Macros:** UPPER_SNAKE_CASE with `ROVKL_` prefix
- **Functions:** lower_snake_case with `rovkl_` prefix
- **Types:** `rovkl_<name>_t` suffix

### Validation Pattern

Every kernel MUST start with validation:

```c
rovkl_status_t rovkl_kernel_f32(const float* input, float* output, size_t n) {
    ROVKL_CHECK_NULL(input);
    ROVKL_CHECK_NULL(output);
    ROVKL_CHECK_SIZE(n);
    // ... computation ...
    return ROVKL_OK;
}
```

---

## Common Pitfalls

### 1. Forgetting `vsetvl` Return Value

```c
// WRONG: Assuming vl equals requested value
size_t vl = n;
vfloat32m8_t v = __riscv_vle32_v_f32m8(ptr, vl);

// CORRECT: Always use vsetvl
size_t vl = __riscv_vsetvl_e32m8(n - i);
vfloat32m8_t v = __riscv_vle32_v_f32m8(ptr + i, vl);
```

### 2. Reduction Accumulator Initialization

```c
// WRONG: Using uninitialized accumulator
vfloat32m1_t sum;
sum = __riscv_vfredusum_vs_f32m8_f32m1(vec, sum, vl);

// CORRECT: Initialize to zero
vfloat32m1_t sum = __riscv_vfmv_s_f_f32m1(0.0f, 1);
sum = __riscv_vfredusum_vs_f32m8_f32m1(vec, sum, vl);
```

### 3. LMUL vs Register Pressure

```c
// Risk: LMUL=8 uses ALL vector registers (v0-v31 as 4 groups)
// Cannot hold more than 4 distinct LMUL=8 vectors simultaneously
// Use lower LMUL when you need more independent vectors

// FIR needs: input vector + coefficient vector + accumulator
// → LMUL=4 (uses v0-v15, v16-v31 free for second operand)
```

### 4. Fixed-Point Overflow

```c
// WRONG: Direct multiply without widening
int16_t result = (int16_t)(a * b);  // Overflows!

// CORRECT: Widen, multiply, narrow
int32_t wide = (int32_t)a * (int32_t)b;  // Q30
int16_t result = rovkl_sat_q15((int16_t)(wide >> 15));  // Back to Q15
```

### 5. Non-Deterministic Reductions

```c
// WARNING: vfredosum is ordered (slower but deterministic)
// WARNING: vfredusum is unordered (faster but non-deterministic across VLEN)
// ROVKL uses vfredusum for performance; document tolerance expectations
```

---

## Hardware-Specific Notes

### Spike Simulator
- VLEN default: 128 (configurable with `--varch=vlen:256,elen:64`)
- No real cycle count (1 cycle per instruction)
- Good for correctness testing, not for performance

### QEMU
- Configurable VLEN: `qemu-riscv64 -cpu rv64,v=true,vlen=512`
- Functional simulation, no accurate cycle model
- Fast execution, good for development

### Real Hardware (Future)
- SiFive P-series, XuanTie C908/C910
- May have different pipeline characteristics
- Auto-tuner should be re-run for each target

---

*ROVKL Porting Guide — v0.1.0*
