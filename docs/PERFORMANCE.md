# ROVKL Performance Guide

> Benchmarking methodology, expected performance, and optimization notes.

---

## Table of Contents

- [Measurement Methodology](#measurement-methodology)
- [Hardware Profiling](#hardware-profiling)
- [Benchmark Results (Template)](#benchmark-results-template)
- [Performance Model](#performance-model)
- [VLEN Portability Analysis](#vlen-portability-analysis)
- [Optimization Techniques](#optimization-techniques)
- [Tuning Guide](#tuning-guide)
- [Known Bottlenecks](#known-bottlenecks)

---

## Measurement Methodology

### Profiling Infrastructure

ROVKL uses RISC-V hardware performance counters (CSRs) for cycle-accurate measurement:

| Counter | CSR | Meaning |
|---------|-----|---------|
| `rdcycle` | `0xC00` | CPU cycles elapsed |
| `rdinstret` | `0xC02` | Instructions retired |

These are read via inline assembly:
```c
static inline uint64_t rovkl_rdcycle(void) {
    uint64_t c;
    __asm__ volatile ("rdcycle %0" : "=r"(c));
    return c;
}
```

### Benchmark Protocol

Each kernel benchmark follows this protocol:

1. **Warmup:** 3 runs (discard results, prime caches)
2. **Measurement:** 10 iterations per size
3. **Statistics:** Min, max, mean, standard deviation
4. **Metric:** Elements processed per cycle = `N / cycles`
5. **Comparison:** RVV kernel vs scalar reference → **speedup factor**

### Running Benchmarks

```bash
# Build
mkdir build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=../cmake/riscv64-gcc.cmake \
         -DROVKL_BUILD_BENCHMARKS=ON \
         -DROVKL_ENABLE_PROFILING=ON
make -j$(nproc)

# Run on Spike
spike --isa=rv64gcv pk benchmark_rovkl

# Run on QEMU
qemu-riscv64 -cpu rv64,v=true,vlen=256 benchmark_rovkl
```

---

## Hardware Profiling

### `_profile` Variants

When compiled with `-DROVKL_ENABLE_PROFILING=ON`, every kernel has a profiling variant:

```c
rovkl_perf_stats_t stats;
rovkl_axpy_f32_profile(2.0f, x, y, 4096, &stats);

printf("Cycles:      %lu\n", stats.cycles);
printf("Instructions:%lu\n", stats.instructions);
printf("Throughput:  %.2f elem/cycle\n", stats.throughput);
printf("IPC:         %.2f\n", (double)stats.instructions / stats.cycles);
```

### Key Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| Throughput | N / cycles | Higher is better |
| IPC | instructions / cycles | ≤ pipeline width |
| Speedup | scalar_cycles / vector_cycles | > VLEN/32 ideal |
| Efficiency | speedup / (VLEN/32) × 100% | > 60% good |

---

## Benchmark Results (Template)

> **Note:** Fill these tables after running on your target hardware.

### AXPY f32

| N | Scalar (cycles) | RVV (cycles) | Speedup | Throughput (elem/cyc) |
|---|-----------------|-------------|---------|----------------------|
| 64 | — | — | — | — |
| 256 | — | — | — | — |
| 1024 | — | — | — | — |
| 4096 | — | — | — | — |
| 16384 | — | — | — | — |

### FIR Filter f32 (M=32)

| N | Scalar (cycles) | RVV (cycles) | Speedup | Throughput |
|---|-----------------|-------------|---------|------------|
| 256 | — | — | — | — |
| 1024 | — | — | — | — |
| 4096 | — | — | — | — |

### FFT f32

| N | Scalar (cycles) | RVV (cycles) | Speedup | Nlog₂N/cycles |
|---|-----------------|-------------|---------|----------------|
| 64 | — | — | — | — |
| 256 | — | — | — | — |
| 1024 | — | — | — | — |
| 4096 | — | — | — | — |

### GEMM f32

| M×N×K | Scalar (cycles) | RVV (cycles) | Speedup | GFLOPS equiv. |
|-------|-----------------|-------------|---------|----------------|
| 32×32×32 | — | — | — | — |
| 64×64×64 | — | — | — | — |
| 128×128×128 | — | — | — | — |
| 256×256×256 | — | — | — | — |

### Softmax f32

| N | Scalar (cycles) | RVV (cycles) | Speedup |
|---|-----------------|-------------|---------|
| 128 | — | — | — |
| 1024 | — | — | — |
| 8192 | — | — | — |

### Conv2D f32 (3x3 kernel, padding=1, stride=1)

| H×W×Cin→Cout | Scalar (cycles) | RVV (cycles) | Speedup |
|---------------|-----------------|-------------|---------|
| 16×16×3→16 | — | — | — |
| 32×32×3→32 | — | — | — |
| 64×64×16→32 | — | — | — |

---

## Performance Model

### Theoretical Peak

For a RISC-V core with VLEN=V bits:

```
Elements per vector register (f32) = V / 32
Elements per LMUL=8 group (f32)    = 8 × V / 32

Peak throughput (AXPY, f32):
  = VLEN / 32 elements per vfmacc instruction
  = VLEN / 32 elem/cycle (at 1 insn/cycle)
```

| VLEN | f32 elems/vreg | LMUL=8 elems | Peak AXPY (elem/cyc) |
|------|---------------|--------------|---------------------|
| 128 | 4 | 32 | 4 |
| 256 | 8 | 64 | 8 |
| 512 | 16 | 128 | 16 |
| 1024 | 32 | 256 | 32 |

### Roofline Analysis

```
Operational Intensity (OI) = FLOPs / Bytes loaded

AXPY:   OI = 2 / (3×4) = 0.167 FLOP/byte  → Memory-bound
GEMM:   OI = 2MNK / (4(MK+KN+MN)) → Compute-bound for large matrices
Softmax:OI = 4N / (2×4N) = 0.5 FLOP/byte  → Memory-bound
FIR:    OI = 2NM / (4(N+M+N)) → Depends on M
```

---

## VLEN Portability Analysis

ROVKL is fully VLA (Vector-Length Agnostic). Performance scaling:

### Scaling Expectations

| Kernel | Scaling Type | Expected Behavior |
|--------|-------------|-------------------|
| AXPY | Linear | 2× VLEN → ~2× speedup |
| FIR | Near-linear | Limited by accumulator reduction |
| FFT | Sub-linear | Butterfly pattern limits vectorization |
| GEMM | Near-linear | Tile size adapts to VLEN |
| Softmax | Linear | Three independent vector loops |
| LayerNorm | Linear | Four independent vector loops |
| Conv2D | Near-linear | Depends on GEMM and im2col |

### Testing Across VLENs

```bash
# Test with different VLEN on QEMU
for vlen in 128 256 512 1024; do
    echo "=== VLEN=$vlen ==="
    qemu-riscv64 -cpu rv64,v=true,vlen=$vlen benchmark_rovkl
done
```

### Auto-Tuner for VLEN-Specific Optimization

```bash
# Run auto-tuner to find optimal parameters per VLEN
python3 autotuner/tuner.py --simulator qemu --all
python3 autotuner/tuner.py --gen-header > include/rovkl_tuned.h
```

---

## Optimization Techniques

### 1. LMUL Selection Strategy

| Kernel | LMUL | Rationale |
|--------|------|-----------|
| AXPY | 8 | Maximum throughput, minimal register state |
| FIR | 4 | Need registers for coefficients + accumulator |
| FFT | 4 | Need real/imag pairs + twiddle factors |
| GEMM | 8 | Need A broadcast + B vector + C accumulator |
| Softmax | 8 | Simple streaming, max throughput |
| LayerNorm | 8 | Simple streaming |
| Correlation | 8 | Large dot products |

### 2. Reduction Patterns

ROVKL uses ordered floating-point reductions for reproducibility:

```c
// Accumulate: vfmacc for vector multiply-add
// Reduce: vfredusum for in-order sum reduction
// This ensures deterministic results across VLEN
vfloat32m1_t sum = vfmv_s_f_f32m1(0.0f, 1);
sum = vfredusum_vs_f32m8_f32m1(acc, sum, vl);
float result = vfmv_f_s_f32m1(sum);
```

### 3. Memory Access Patterns

- **Unit-stride loads** (`vle32`) for contiguous access — highest bandwidth
- **Strided loads** (`vlse32`) for column access in GEMV/GEMM — lower bandwidth
- **Indexed loads** for bit-reverse in FFT — lowest bandwidth, unavoidable
- **Precomputation** of twiddle factors, im2col buffers — trade memory for compute

### 4. Branch Elimination

Vector masked operations eliminate scalar branches:

```c
// Masked AXPY: skip elements where mask == 0
vbool8_t vmask = vmsne_vx_u32m4_b8(vmask_vec, 0, vl);
vy = vfmacc_vf_f32m4_m(vmask, vy, alpha, vx, vl);
```

### 5. Loop Tail Handling

VLA design naturally handles non-multiple-of-VLEN sizes:

```c
for (size_t i = 0; i < n; ) {
    size_t vl = vsetvl_e32m8(n - i);  // Handles remainder
    // ... process vl elements ...
    i += vl;
}
```

---

## Tuning Guide

### Auto-Tuner Parameters

The auto-tuner (`autotuner/tuner.py`) sweeps:

| Parameter | Range | Applies To |
|-----------|-------|------------|
| LMUL | 1, 2, 4, 8 | All kernels |
| Unroll factor | 1, 2, 4 | FIR, AXPY |
| TILE_M | 16, 32, 64, 128 | GEMM |
| TILE_N | 32, 64, 128, 256 | GEMM |
| TILE_K | 16, 32, 64 | GEMM |

### Manual Tuning

Override tile sizes at compile time:

```bash
cmake .. -DROVKL_GEMM_TILE_M=64 -DROVKL_GEMM_TILE_N=256 -DROVKL_GEMM_TILE_K=32
```

Or modify `include/rovkl_config.h.in` and rebuild.

---

## Known Bottlenecks

### FFT
- **Bit-reverse permutation:** Inherently scalar; gathered memory access pattern
- **Small butterfly stages:** Poor vector utilization when stage < VLEN elements
- **Mitigation:** Mixed scalar/vector approach — scalar for stages 0..log₂(VLEN), vectorized for larger stages

### GEMM
- **Tile size vs register pressure:** Larger tiles improve reuse but LMUL=8 uses 8 vector registers
- **B matrix streaming:** Column access pattern may miss cache lines
- **Mitigation:** Tiling with software-managed access pattern

### Conv2D
- **im2col memory overhead:** Creates temporary matrix of size `Cin*K*K × Ho*Wo`
- **Mitigation:** Could implement direct convolution path for small kernels in future

### Correlation
- **O(N²) complexity:** Full cross-correlation requires N² multiply-accumulates
- **Mitigation:** Consider FFT-based correlation for large N in future

---

*ROVKL Performance Guide — v0.1.0*
