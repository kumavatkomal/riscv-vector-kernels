# ROVKL — RISC-V Optimized Vector Kernel Library

<p align="center">
  <strong>Production-grade numerical kernel library leveraging RISC-V Vector Extension v1.0</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#api-overview">API</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#documentation">Docs</a> •
  <a href="#license">License</a>
</p>

---

![Build](https://img.shields.io/badge/build-CMake_3.20+-blue)
![Lang](https://img.shields.io/badge/language-C11-green)
![ISA](https://img.shields.io/badge/ISA-RV64GCV-red)
![License](https://img.shields.io/badge/license-MIT-yellow)
![VLA](https://img.shields.io/badge/design-VLA_(VLEN_agnostic)-purple)

---

## Overview

**ROVKL** is a Vector-Length Agnostic (VLA) kernel library designed from the ground up for the RISC-V Vector Extension (RVV 1.0). It provides highly optimized implementations of fundamental DSP, BLAS, and ML operations — all portable across any VLEN (128/256/512/1024+ bits) without recompilation.

Every kernel includes:
- **Vectorized RVV implementation** using intrinsics for maximum performance
- **Scalar reference implementation** for correctness validation
- **Profiling variant** with `rdcycle`/`rdinstret` hardware counter instrumentation
- **Comprehensive tests** comparing RVV output against scalar ground truth

---

## Features

### DSP Kernels
| Kernel | Data Types | Algorithm |
|--------|-----------|-----------|
| **FIR Filter** | f32, Q15 | Direct-form with `vfmacc`+`vfredusum` reduction |
| **FFT / IFFT** | f32 | Radix-2 DIT with vectorized butterfly stages |
| **Cross-Correlation** | f32 | Full `2N-1` correlation with vectorized dot products |
| **Auto-Correlation** | f32 | Optimized `N`-output self-correlation |

### BLAS Kernels
| Kernel | Data Types | Algorithm |
|--------|-----------|-----------|
| **AXPY** | f32, f64, Q15, Q31 | `y = αx + y` with LMUL=8 |
| **AXPY Masked** | f32 | Predicated update via `vmsne` |
| **AXPY Strided** | f32 | Non-contiguous access via `vlse32`/`vsse32` |
| **GEMM** | f32 | Tiled `C = αAB + βC` with configurable tile sizes |
| **GEMV** | f32 | Row-major dot-product `y = αAx + βy` |

### ML Kernels
| Kernel | Data Types | Algorithm |
|--------|-----------|-----------|
| **Conv2D** | f32 | im2col + GEMM with padding & stride support |
| **Softmax** | f32 | 3-pass numerically stable (max → exp+sum → normalize) |
| **LayerNorm** | f32 | 4-pass (mean → variance → inv_std → affine transform) |

### Tooling
| Tool | Description |
|------|-------------|
| **Auto-Tuner** | Python framework for parameter sweep (LMUL, tile sizes) |
| **Benchmark Suite** | Comprehensive multi-size benchmarking with statistics |
| **CI/CD** | GitHub Actions pipeline with QEMU-based testing |

---

## Architecture

```
riscv-vector-kernels/
├── CMakeLists.txt              # Build system
├── cmake/
│   ├── riscv64-gcc.cmake       # Cross-compilation toolchain
│   └── rovklConfig.cmake.in    # CMake package config
├── include/
│   ├── rovkl.h                 # Public API
│   ├── rovkl_internal.h        # Internal utilities (RVV helpers)
│   └── rovkl_config.h.in       # Build configuration template
├── src/
│   ├── dsp/
│   │   ├── fir_filter.c        # FIR filter (f32, Q15)
│   │   ├── fft.c               # FFT/IFFT (radix-2 DIT)
│   │   └── correlation.c       # Cross/auto correlation
│   ├── blas/
│   │   ├── axpy.c              # AXPY (6 variants)
│   │   ├── gemm.c              # Tiled GEMM
│   │   └── gemv.c              # GEMV
│   └── ml/
│       ├── conv2d.c            # im2col + GEMM conv
│       ├── softmax.c           # Numerically stable softmax
│       └── layernorm.c         # Layer normalization
├── tests/
│   ├── test_dsp.c              # 11 DSP tests
│   ├── test_blas.c             # 16 BLAS tests
│   └── test_ml.c               # 16 ML tests
├── benchmark/
│   └── benchmark.c             # Multi-kernel benchmark suite
├── autotuner/
│   ├── tuner.py                # Auto-tuning framework
│   └── configs/                # Cached tuning results
├── docs/
│   ├── API.md                  # Complete API reference
│   ├── PERFORMANCE.md          # Benchmarking guide
│   └── PORTING.md              # Kernel development guide
└── .github/
    └── workflows/
        └── ci.yml              # CI/CD pipeline
```

---

## Quick Start

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| **riscv64-unknown-elf-gcc** | 13+ | Cross-compiler with RVV 1.0 intrinsics |
| **CMake** | 3.20+ | Build system |
| **Spike** | latest | RISC-V ISA simulator |
| **QEMU** | 8.0+ | User-mode RISC-V emulator |
| **Python** | 3.10+ | Auto-tuner (optional) |

### Install RISC-V Toolchain

```bash
# Option 1: Build from source
git clone https://github.com/riscv-collab/riscv-gnu-toolchain
cd riscv-gnu-toolchain
./configure --prefix=/opt/riscv --enable-multilib
make -j$(nproc)
export PATH=/opt/riscv/bin:$PATH

# Option 2: Ubuntu package (if available)
sudo apt install gcc-riscv64-unknown-elf
```

### Build

```bash
cd riscv-vector-kernels
mkdir build && cd build

# Configure
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=../cmake/riscv64-gcc.cmake \
    -DROVKL_BUILD_TESTS=ON \
    -DROVKL_BUILD_BENCHMARKS=ON \
    -DROVKL_ENABLE_PROFILING=ON \
    -DCMAKE_BUILD_TYPE=Release

# Build
make -j$(nproc)
```

### Run Tests

```bash
# Using Spike
spike --isa=rv64gcv pk test_dsp
spike --isa=rv64gcv pk test_blas
spike --isa=rv64gcv pk test_ml

# Using QEMU (configurable VLEN)
qemu-riscv64 -cpu rv64,v=true,vlen=256 test_dsp
qemu-riscv64 -cpu rv64,v=true,vlen=256 test_blas
qemu-riscv64 -cpu rv64,v=true,vlen=256 test_ml
```

### Run Benchmarks

```bash
spike --isa=rv64gcv pk benchmark_rovkl
# or
qemu-riscv64 -cpu rv64,v=true,vlen=512 benchmark_rovkl
```

---

## API Overview

All functions follow a consistent signature pattern:

```c
#include "rovkl.h"

// Every function returns a status code
rovkl_status_t status = rovkl_<operation>_<datatype>(params...);
if (status != ROVKL_OK) {
    printf("Error: %s\n", rovkl_status_string(status));
}
```

### Quick Examples

```c
/* AXPY: y = 2.5 * x + y */
float x[1024], y[1024];
rovkl_axpy_f32(2.5f, x, y, 1024);

/* FFT: In-place 1024-point */
float real[1024], imag[1024];
rovkl_fft_f32(real, imag, 1024);

/* GEMM: C = A * B */
float A[64*128], B[128*256], C[64*256];
rovkl_gemm_f32(A, B, C, 64, 256, 128, 1.0f, 0.0f);

/* Softmax */
float logits[10], probs[10];
rovkl_softmax_f32(logits, probs, 10);

/* Profiling */
rovkl_perf_stats_t stats;
rovkl_axpy_f32_profile(2.5f, x, y, 1024, &stats);
printf("%.2f elements/cycle\n", stats.throughput);
```

See [docs/API.md](docs/API.md) for the complete reference.

---

## Benchmarks

### Test Across Multiple VLENs

```bash
for vlen in 128 256 512 1024; do
    echo "=== VLEN=$vlen ==="
    qemu-riscv64 -cpu rv64,v=true,vlen=$vlen benchmark_rovkl
done
```

### Auto-Tuner

Find optimal kernel parameters for your target:

```bash
cd autotuner
python3 tuner.py --simulator qemu --all --test-size 4096
python3 tuner.py --gen-header > ../include/rovkl_tuned.h
```

See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for detailed benchmarking methodology and expected results.

---

## Documentation

| Document | Description |
|----------|-------------|
| [docs/API.md](docs/API.md) | Complete API reference with signatures, algorithms, and examples |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Benchmarking methodology, roofline analysis, VLEN scaling |
| [docs/PORTING.md](docs/PORTING.md) | Step-by-step guide for adding new kernels and data types |

---

## Design Principles

1. **Vector-Length Agnostic (VLA):** All kernels use `vsetvl` dynamically — zero hardcoded vector lengths. Works on any VLEN without recompilation.

2. **Zero Internal Allocation:** Kernels never call `malloc`. Caller owns all memory. Exception: Conv2D's `im2col` buffer (documented, allocated via `calloc`).

3. **Fail-Fast Validation:** Every function validates all pointers and sizes before touching data. Clear error codes for every failure mode.

4. **Scalar Reference Parity:** Every vectorized kernel has a scalar counterpart. Tests validate bit-level (integer) or tolerance-based (float) equivalence.

5. **RVV 1.0 Intrinsics Only:** No inline assembly. Uses the standard C intrinsics API (`riscv_vector.h`) for portability across compilers.

---

## Build Options

| CMake Option | Default | Description |
|-------------|---------|-------------|
| `ROVKL_BUILD_TESTS` | ON | Build test executables |
| `ROVKL_BUILD_BENCHMARKS` | OFF | Build benchmark executable |
| `ROVKL_BUILD_SHARED` | OFF | Build shared library (.so) |
| `ROVKL_ENABLE_PROFILING` | OFF | Enable `_profile` variants |
| `ROVKL_ENABLE_Q15` | ON | Enable Q15 fixed-point kernels |
| `ROVKL_ENABLE_Q31` | ON | Enable Q31 fixed-point kernels |
| `ROVKL_ENABLE_F64` | ON | Enable float64 kernels |
| `ROVKL_GEMM_TILE_M` | 64 | GEMM tile size M |
| `ROVKL_GEMM_TILE_N` | 128 | GEMM tile size N |
| `ROVKL_GEMM_TILE_K` | 64 | GEMM tile size K |

---

## Contributing

1. Read [docs/PORTING.md](docs/PORTING.md) for the kernel development workflow
2. Follow the naming convention: `rovkl_<op>_<dtype>[_<variant>]`
3. Include scalar reference + tests + profiling variant
4. Run the full test suite before submitting

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- RISC-V Vector Extension specification: [github.com/riscv/riscv-v-spec](https://github.com/riscv/riscv-v-spec)
- RISC-V Vector Intrinsics: [github.com/riscv-non-isa/rvv-intrinsic-doc](https://github.com/riscv-non-isa/rvv-intrinsic-doc)
- RISC-V GNU Toolchain: [github.com/riscv-collab/riscv-gnu-toolchain](https://github.com/riscv-collab/riscv-gnu-toolchain)

---

*Built for the RISC-V Mentorship Program — Production-grade systems programming with RVV 1.0*
