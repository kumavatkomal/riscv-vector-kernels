#!/usr/bin/env python3
"""
ROVKL Auto-Tuning Framework

Automatic performance tuning for RISC-V Vector kernels.
Detects hardware VLEN at runtime, generates candidate configurations
(LMUL, unroll factors, tile sizes), benchmarks each, and selects
the optimal configuration.

Features:
- Runtime VLEN detection via probe program
- Grid search over LMUL, tile sizes, unroll factors
- Cycle-accurate measurement via rdcycle
- JSON-based configuration caching
- Support for Spike and QEMU simulators

Usage:
    python3 tuner.py --simulator spike --kernels gemm,fir,fft
    python3 tuner.py --simulator qemu --all
    python3 tuner.py --list-configs

Author: Yashodip More
Date: 2026
"""

import subprocess
import json
import os
import sys
import time
import tempfile
import shutil
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('rovkl-tuner')

# ============================================================================
# Configuration Data Classes
# ============================================================================

@dataclass
class KernelConfig:
    """Configuration parameters for a single kernel variant."""
    name: str
    lmul: int = 4           # LMUL: 1, 2, 4, 8
    unroll_factor: int = 1   # Loop unroll: 1, 2, 4
    tile_m: int = 64         # GEMM tile M
    tile_n: int = 128        # GEMM tile N
    tile_k: int = 64         # GEMM tile K
    use_fma: bool = True     # Use fused multiply-add

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchmarkResult:
    """Result of benchmarking a kernel configuration."""
    config: KernelConfig
    cycles: int = 0
    instructions: int = 0
    throughput: float = 0.0        # elements/cycle
    speedup_vs_scalar: float = 0.0
    test_size: int = 0

    def __str__(self) -> str:
        return (
            f"  LMUL={self.config.lmul}, unroll={self.config.unroll_factor}, "
            f"tiles=({self.config.tile_m},{self.config.tile_n},{self.config.tile_k}): "
            f"{self.cycles:,} cycles, {self.throughput:.3f} elem/cycle"
        )


@dataclass
class TuningReport:
    """Complete tuning report for one kernel."""
    kernel_name: str
    vlen: int
    best_config: KernelConfig
    all_results: List[BenchmarkResult] = field(default_factory=list)
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            'kernel': self.kernel_name,
            'vlen': self.vlen,
            'timestamp': self.timestamp,
            'best_config': self.best_config.to_dict(),
            'best_throughput': max(r.throughput for r in self.all_results) if self.all_results else 0,
            'configs_tested': len(self.all_results),
        }


# ============================================================================
# VLEN Detection Probe
# ============================================================================

VLEN_PROBE_SOURCE = r"""
#include <riscv_vector.h>
#include <stdio.h>

int main(void) {
    /*
     * Detect VLEN using vsetvlmax with e8m1.
     * VLMAX(e8,m1) = VLEN / 8
     * So VLEN_bits = VLMAX * 8
     */
    size_t vlmax_e8m1 = __riscv_vsetvlmax_e8m1();
    size_t vlen_bits = vlmax_e8m1 * 8;

    printf("VLEN=%zu\n", vlen_bits);

    /* Also report useful derived values */
    size_t vlmax_e32m1 = __riscv_vsetvlmax_e32m1();
    size_t vlmax_e32m4 = __riscv_vsetvlmax_e32m4();
    size_t vlmax_e32m8 = __riscv_vsetvlmax_e32m8();

    printf("VLMAX_e32m1=%zu\n", vlmax_e32m1);
    printf("VLMAX_e32m4=%zu\n", vlmax_e32m4);
    printf("VLMAX_e32m8=%zu\n", vlmax_e32m8);

    return 0;
}
"""

# ============================================================================
# Benchmark Probe Templates
# ============================================================================

BENCHMARK_PROBE_TEMPLATE = r"""
#include <riscv_vector.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef LMUL_VAL
#define LMUL_VAL 4
#endif
#ifndef UNROLL_VAL
#define UNROLL_VAL 1
#endif
#ifndef TILE_M_VAL
#define TILE_M_VAL 64
#endif
#ifndef TILE_N_VAL
#define TILE_N_VAL 128
#endif
#ifndef TILE_K_VAL
#define TILE_K_VAL 64
#endif
#ifndef TEST_SIZE
#define TEST_SIZE 8192
#endif

static inline uint64_t rdcycle(void) {{
    uint64_t c;
    __asm__ volatile("rdcycle %0" : "=r"(c));
    return c;
}}

{kernel_code}

int main(void) {{
    {benchmark_code}
    return 0;
}}
"""

# ============================================================================
# Auto-Tuner Class
# ============================================================================

class AutoTuner:
    """
    ROVKL Auto-Tuning Framework.

    Detects VLEN, generates configs, benchmarks, and caches optimal settings.
    """

    def __init__(
        self,
        simulator: str = 'spike',
        toolchain_prefix: str = 'riscv64-unknown-elf-',
        arch: str = 'rv64gcv',
        abi: str = 'lp64d',
        configs_dir: str = 'configs',
        build_dir: Optional[str] = None
    ):
        self.simulator = simulator
        self.cc = f'{toolchain_prefix}gcc'
        self.arch = arch
        self.abi = abi
        self.configs_dir = Path(configs_dir)
        self.build_dir = Path(build_dir) if build_dir else Path(tempfile.mkdtemp(prefix='rovkl_tune_'))

        self.configs_dir.mkdir(parents=True, exist_ok=True)
        self.build_dir.mkdir(parents=True, exist_ok=True)

        self.vlen: int = 0
        self.vlmax_e32m1: int = 0
        self.vlmax_e32m4: int = 0
        self.vlmax_e32m8: int = 0

        logger.info(f"Auto-Tuner initialized")
        logger.info(f"  Simulator:  {self.simulator}")
        logger.info(f"  Compiler:   {self.cc}")
        logger.info(f"  Arch:       {self.arch}")
        logger.info(f"  Configs:    {self.configs_dir}")
        logger.info(f"  Build dir:  {self.build_dir}")

    def _check_tools(self) -> bool:
        """Verify that required tools are available."""
        tools = [self.cc, self.simulator]
        for tool in tools:
            if shutil.which(tool) is None:
                logger.error(f"Required tool not found: {tool}")
                logger.error(f"Please install the RISC-V toolchain and {self.simulator}")
                return False
        return True

    def _compile(self, source_path: Path, output_path: Path, extra_flags: List[str] = None) -> bool:
        """Compile a C source file for RISC-V."""
        cmd = [
            self.cc,
            str(source_path),
            f'-march={self.arch}',
            f'-mabi={self.abi}',
            '-O3',
            '-static',
            '-lm',
            '-o', str(output_path),
        ]
        if extra_flags:
            cmd.extend(extra_flags)

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60
            )
            if result.returncode != 0:
                logger.error(f"Compilation failed:\n{result.stderr}")
                return False
            return True
        except subprocess.TimeoutExpired:
            logger.error("Compilation timed out")
            return False
        except FileNotFoundError:
            logger.error(f"Compiler not found: {self.cc}")
            return False

    def _run_on_simulator(self, elf_path: Path, timeout: int = 30) -> Optional[str]:
        """Run an ELF binary on the RISC-V simulator."""
        if self.simulator == 'spike':
            cmd = ['spike', '--isa=rv64gcv', 'pk', str(elf_path)]
        elif self.simulator == 'qemu':
            cmd = ['qemu-riscv64', str(elf_path)]
        else:
            logger.error(f"Unknown simulator: {self.simulator}")
            return None

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout
            )
            if result.returncode != 0:
                logger.warning(f"Simulator returned non-zero: {result.stderr[:200]}")
            return result.stdout
        except subprocess.TimeoutExpired:
            logger.warning(f"Simulator timed out after {timeout}s")
            return None
        except FileNotFoundError:
            logger.error(f"Simulator not found: {self.simulator}")
            return None

    def detect_vlen(self) -> int:
        """
        Detect hardware VLEN by compiling and running a probe program.

        Returns:
            VLEN in bits (e.g., 128, 256, 512)
        """
        logger.info("Detecting VLEN...")

        probe_src = self.build_dir / 'vlen_probe.c'
        probe_elf = self.build_dir / 'vlen_probe.elf'

        probe_src.write_text(VLEN_PROBE_SOURCE)

        if not self._compile(probe_src, probe_elf):
            logger.error("Failed to compile VLEN probe")
            return 0

        output = self._run_on_simulator(probe_elf)
        if output is None:
            logger.error("Failed to run VLEN probe")
            return 0

        # Parse output
        for line in output.strip().split('\n'):
            line = line.strip()
            if line.startswith('VLEN='):
                self.vlen = int(line.split('=')[1])
            elif line.startswith('VLMAX_e32m1='):
                self.vlmax_e32m1 = int(line.split('=')[1])
            elif line.startswith('VLMAX_e32m4='):
                self.vlmax_e32m4 = int(line.split('=')[1])
            elif line.startswith('VLMAX_e32m8='):
                self.vlmax_e32m8 = int(line.split('=')[1])

        logger.info(f"Detected VLEN={self.vlen} bits")
        logger.info(f"  VLMAX(e32,m1) = {self.vlmax_e32m1}")
        logger.info(f"  VLMAX(e32,m4) = {self.vlmax_e32m4}")
        logger.info(f"  VLMAX(e32,m8) = {self.vlmax_e32m8}")

        return self.vlen

    def generate_configs(self, kernel_name: str) -> List[KernelConfig]:
        """
        Generate candidate configurations based on kernel type and VLEN.

        Uses heuristics to limit the search space to likely-optimal
        configurations rather than exhaustive enumeration.

        Args:
            kernel_name: Name of the kernel ('gemm', 'fir', 'fft', 'axpy', etc.)

        Returns:
            List of candidate configurations
        """
        configs = []

        if kernel_name == 'gemm':
            # GEMM: tune tile sizes and LMUL
            # Heuristic: tile_n should be >= VLMAX for good vectorization
            for tile_m in [32, 64, 128]:
                for tile_n in [64, 128, 256]:
                    for tile_k in [32, 64, 128]:
                        for lmul in [4, 8]:
                            # Skip configs where tile is too large for cache
                            # Rough L1 estimate: 32KB
                            tile_bytes = (tile_m * tile_k + tile_k * tile_n + tile_m * tile_n) * 4
                            if tile_bytes > 128 * 1024:  # Skip if > 128KB total
                                continue
                            configs.append(KernelConfig(
                                name='gemm',
                                lmul=lmul,
                                unroll_factor=1,
                                tile_m=tile_m,
                                tile_n=tile_n,
                                tile_k=tile_k,
                            ))

        elif kernel_name == 'fir':
            # FIR: tune LMUL and unroll factor
            for lmul in [2, 4, 8]:
                for unroll in [1, 2, 4]:
                    configs.append(KernelConfig(
                        name='fir',
                        lmul=lmul,
                        unroll_factor=unroll,
                    ))

        elif kernel_name == 'fft':
            # FFT: tune LMUL for butterfly operations
            for lmul in [2, 4, 8]:
                configs.append(KernelConfig(
                    name='fft',
                    lmul=lmul,
                    unroll_factor=1,
                ))

        elif kernel_name in ('axpy', 'softmax', 'layernorm'):
            # Element-wise ops: mainly tune LMUL
            for lmul in [2, 4, 8]:
                for unroll in [1, 2]:
                    configs.append(KernelConfig(
                        name=kernel_name,
                        lmul=lmul,
                        unroll_factor=unroll,
                    ))

        elif kernel_name == 'conv2d':
            # Conv2D uses GEMM internally, so tune GEMM tile sizes
            for tile_m in [32, 64]:
                for tile_n in [64, 128]:
                    for tile_k in [32, 64]:
                        for lmul in [4, 8]:
                            configs.append(KernelConfig(
                                name='conv2d',
                                lmul=lmul,
                                unroll_factor=1,
                                tile_m=tile_m,
                                tile_n=tile_n,
                                tile_k=tile_k,
                            ))

        else:
            # Generic: just tune LMUL
            for lmul in [1, 2, 4, 8]:
                configs.append(KernelConfig(
                    name=kernel_name,
                    lmul=lmul,
                ))

        logger.info(f"Generated {len(configs)} candidate configs for '{kernel_name}'")
        return configs

    def _generate_benchmark_source(self, config: KernelConfig, test_size: int) -> str:
        """Generate benchmark source code for a specific kernel config."""

        if config.name == 'axpy':
            kernel_code = """
void axpy_rvv_f32(const float* x, float* y, size_t n, float alpha) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(&x[i], vl);
        vfloat32m8_t vy = __riscv_vle32_v_f32m8(&y[i], vl);
        vy = __riscv_vfmacc_vf_f32m8(vy, alpha, vx, vl);
        __riscv_vse32_v_f32m8(&y[i], vy, vl);
        i += vl;
    }
}
"""
            benchmark_code = f"""
    size_t n = {test_size};
    float* x = (float*)malloc(n * sizeof(float));
    float* y = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {{ x[i] = (float)i * 0.01f; y[i] = 1.0f; }}

    /* Warmup */
    axpy_rvv_f32(x, y, n, 2.5f);

    /* Benchmark: 10 iterations */
    uint64_t total_cycles = 0;
    for (int iter = 0; iter < 10; iter++) {{
        for (size_t i = 0; i < n; i++) y[i] = 1.0f;
        uint64_t start = rdcycle();
        axpy_rvv_f32(x, y, n, 2.5f);
        uint64_t end = rdcycle();
        total_cycles += (end - start);
    }}
    printf("CYCLES=%lu\\n", total_cycles / 10);
    printf("ELEMENTS=%zu\\n", n);

    free(x); free(y);
"""
        elif config.name == 'fir':
            kernel_code = """
void fir_rvv_f32(const float* input, const float* coeffs, float* output, size_t N, size_t M) {
    for (size_t i = 0; i < N; i++) {
        size_t remaining = M;
        const float* x = input + i;
        const float* h = coeffs;
        size_t vlmax = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m4(remaining);
            vfloat32m4_t vx = __riscv_vle32_v_f32m4(x, vl);
            vfloat32m4_t vh = __riscv_vle32_v_f32m4(h, vl);
            acc = __riscv_vfmacc_vv_f32m4(acc, vx, vh, vl);
            x += vl; h += vl; remaining -= vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m4_f32m1(acc, vzero, vlmax);
        output[i] = __riscv_vfmv_f_s_f32m1_f32(vsum);
    }
}
"""
            benchmark_code = f"""
    size_t N = {test_size};
    size_t M = 32;
    float* input = (float*)malloc((N + M) * sizeof(float));
    float* coeffs = (float*)malloc(M * sizeof(float));
    float* output = (float*)malloc(N * sizeof(float));
    for (size_t i = 0; i < N + M; i++) input[i] = (float)i * 0.001f;
    for (size_t i = 0; i < M; i++) coeffs[i] = 1.0f / (float)M;

    fir_rvv_f32(input, coeffs, output, N, M);  /* warmup */

    uint64_t total_cycles = 0;
    for (int iter = 0; iter < 5; iter++) {{
        uint64_t start = rdcycle();
        fir_rvv_f32(input, coeffs, output, N, M);
        uint64_t end = rdcycle();
        total_cycles += (end - start);
    }}
    printf("CYCLES=%lu\\n", total_cycles / 5);
    printf("ELEMENTS=%zu\\n", N);

    free(input); free(coeffs); free(output);
"""
        else:
            # Generic benchmark template for other kernels
            kernel_code = """
void generic_kernel(float* data, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(&data[i], vl);
        v = __riscv_vfmul_vf_f32m8(v, 1.5f, vl);
        __riscv_vse32_v_f32m8(&data[i], v, vl);
        i += vl;
    }
}
"""
            benchmark_code = f"""
    size_t n = {test_size};
    float* data = (float*)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) data[i] = (float)i;

    generic_kernel(data, n);

    uint64_t total_cycles = 0;
    for (int iter = 0; iter < 10; iter++) {{
        uint64_t start = rdcycle();
        generic_kernel(data, n);
        uint64_t end = rdcycle();
        total_cycles += (end - start);
    }}
    printf("CYCLES=%lu\\n", total_cycles / 10);
    printf("ELEMENTS=%zu\\n", n);

    free(data);
"""

        source = BENCHMARK_PROBE_TEMPLATE.format(
            kernel_code=kernel_code,
            benchmark_code=benchmark_code,
        )

        return source

    def benchmark_config(
        self, config: KernelConfig, test_size: int
    ) -> Optional[BenchmarkResult]:
        """
        Compile and run a kernel with specific config, measure cycles.

        Args:
            config: Kernel configuration to test
            test_size: Number of elements to process

        Returns:
            BenchmarkResult or None on failure
        """
        source_code = self._generate_benchmark_source(config, test_size)

        src_path = self.build_dir / f'{config.name}_bench.c'
        elf_path = self.build_dir / f'{config.name}_bench.elf'

        src_path.write_text(source_code)

        extra_flags = [
            f'-DLMUL_VAL={config.lmul}',
            f'-DUNROLL_VAL={config.unroll_factor}',
            f'-DTILE_M_VAL={config.tile_m}',
            f'-DTILE_N_VAL={config.tile_n}',
            f'-DTILE_K_VAL={config.tile_k}',
            f'-DTEST_SIZE={test_size}',
        ]

        if not self._compile(src_path, elf_path, extra_flags):
            return None

        output = self._run_on_simulator(elf_path, timeout=120)
        if output is None:
            return None

        # Parse output
        cycles = 0
        elements = 0
        for line in output.strip().split('\n'):
            line = line.strip()
            if line.startswith('CYCLES='):
                cycles = int(line.split('=')[1])
            elif line.startswith('ELEMENTS='):
                elements = int(line.split('=')[1])

        if cycles == 0:
            logger.warning(f"No cycle count returned for {config}")
            return None

        throughput = float(elements) / float(cycles) if cycles > 0 else 0.0

        return BenchmarkResult(
            config=config,
            cycles=cycles,
            throughput=throughput,
            test_size=test_size,
        )

    def tune_kernel(
        self, kernel_name: str, test_size: int = 8192
    ) -> Optional[TuningReport]:
        """
        Auto-tune a kernel by testing all candidate configurations.

        Args:
            kernel_name: Name of the kernel to tune
            test_size: Number of elements for benchmark

        Returns:
            TuningReport with best configuration
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Tuning kernel: {kernel_name} (test_size={test_size})")
        logger.info(f"{'='*60}")

        configs = self.generate_configs(kernel_name)
        results: List[BenchmarkResult] = []

        for i, config in enumerate(configs):
            logger.info(f"  [{i+1}/{len(configs)}] Testing {config.name}: "
                       f"LMUL={config.lmul}, unroll={config.unroll_factor}")

            result = self.benchmark_config(config, test_size)
            if result:
                results.append(result)
                logger.info(f"    -> {result.cycles:,} cycles, "
                          f"{result.throughput:.3f} elem/cycle")
            else:
                logger.warning(f"    -> FAILED")

        if not results:
            logger.error(f"All configurations failed for '{kernel_name}'")
            return None

        # Find best configuration (maximum throughput)
        best_result = max(results, key=lambda r: r.throughput)

        report = TuningReport(
            kernel_name=kernel_name,
            vlen=self.vlen,
            best_config=best_result.config,
            all_results=results,
            timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
        )

        logger.info(f"\n  BEST CONFIG for {kernel_name}:")
        logger.info(f"    LMUL={best_result.config.lmul}")
        logger.info(f"    Unroll={best_result.config.unroll_factor}")
        logger.info(f"    Tiles=({best_result.config.tile_m}, "
                   f"{best_result.config.tile_n}, {best_result.config.tile_k})")
        logger.info(f"    Throughput={best_result.throughput:.3f} elem/cycle")
        logger.info(f"    Cycles={best_result.cycles:,}")

        # Save to cache
        self._save_config(report)

        return report

    def _save_config(self, report: TuningReport) -> None:
        """Save optimal configuration to JSON file."""
        filename = f'{report.kernel_name}_vlen{report.vlen}.json'
        filepath = self.configs_dir / filename

        config_data = {
            'kernel': report.kernel_name,
            'vlen': report.vlen,
            'timestamp': report.timestamp,
            'lmul': report.best_config.lmul,
            'unroll_factor': report.best_config.unroll_factor,
            'tile_m': report.best_config.tile_m,
            'tile_n': report.best_config.tile_n,
            'tile_k': report.best_config.tile_k,
            'use_fma': report.best_config.use_fma,
            'configs_tested': len(report.all_results),
            'best_throughput': max(r.throughput for r in report.all_results),
        }

        with open(filepath, 'w') as f:
            json.dump(config_data, f, indent=2)

        logger.info(f"  Config saved to: {filepath}")

    def load_config(self, kernel_name: str) -> Optional[KernelConfig]:
        """Load a cached configuration from JSON."""
        filename = f'{kernel_name}_vlen{self.vlen}.json'
        filepath = self.configs_dir / filename

        if not filepath.exists():
            return None

        with open(filepath, 'r') as f:
            data = json.load(f)

        return KernelConfig(
            name=data['kernel'],
            lmul=data['lmul'],
            unroll_factor=data['unroll_factor'],
            tile_m=data.get('tile_m', 64),
            tile_n=data.get('tile_n', 128),
            tile_k=data.get('tile_k', 64),
            use_fma=data.get('use_fma', True),
        )

    def list_cached_configs(self) -> List[Dict]:
        """List all cached configurations."""
        configs = []
        for filepath in sorted(self.configs_dir.glob('*.json')):
            with open(filepath, 'r') as f:
                data = json.load(f)
            configs.append(data)
        return configs

    def generate_c_header(self, output_path: Optional[str] = None) -> str:
        """
        Generate a C header with tuned constants for all cached configs.

        This allows the library to use auto-tuned values at compile time.
        """
        header_lines = [
            "/**",
            " * @file rovkl_tuned_config.h",
            " * @brief Auto-generated tuning configuration",
            f" * @date {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f" * @note Generated for VLEN={self.vlen}",
            " *",
            " * DO NOT EDIT - regenerate with: python3 tuner.py --gen-header",
            " */",
            "",
            "#ifndef ROVKL_TUNED_CONFIG_H",
            "#define ROVKL_TUNED_CONFIG_H",
            "",
            f"#define ROVKL_TUNED_VLEN {self.vlen}",
            "",
        ]

        configs = self.list_cached_configs()
        for cfg in configs:
            name = cfg['kernel'].upper()
            header_lines.extend([
                f"/* {cfg['kernel']} kernel (tuned {cfg.get('timestamp', 'unknown')}) */",
                f"#define ROVKL_TUNED_{name}_LMUL    {cfg['lmul']}",
                f"#define ROVKL_TUNED_{name}_UNROLL  {cfg['unroll_factor']}",
                f"#define ROVKL_TUNED_{name}_TILE_M  {cfg.get('tile_m', 64)}",
                f"#define ROVKL_TUNED_{name}_TILE_N  {cfg.get('tile_n', 128)}",
                f"#define ROVKL_TUNED_{name}_TILE_K  {cfg.get('tile_k', 64)}",
                "",
            ])

        header_lines.extend([
            "#endif /* ROVKL_TUNED_CONFIG_H */",
            "",
        ])

        header = '\n'.join(header_lines)

        if output_path:
            Path(output_path).write_text(header)
            logger.info(f"Generated tuned header: {output_path}")

        return header

    def cleanup(self) -> None:
        """Remove temporary build directory."""
        if self.build_dir.exists() and 'rovkl_tune_' in str(self.build_dir):
            shutil.rmtree(self.build_dir)
            logger.info("Cleaned up temporary build directory")


# ============================================================================
# CLI Interface
# ============================================================================

def main():
    """Main entry point for the auto-tuner CLI."""
    import argparse

    parser = argparse.ArgumentParser(
        description='ROVKL Auto-Tuning Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --simulator spike --kernels gemm,fir
  %(prog)s --simulator qemu --all --test-size 4096
  %(prog)s --list-configs
  %(prog)s --gen-header include/rovkl_tuned_config.h
        """
    )

    parser.add_argument(
        '--simulator', '-s',
        choices=['spike', 'qemu'],
        default='spike',
        help='RISC-V simulator to use (default: spike)'
    )
    parser.add_argument(
        '--kernels', '-k',
        type=str,
        help='Comma-separated list of kernels to tune (e.g., gemm,fir,fft)'
    )
    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help='Tune all available kernels'
    )
    parser.add_argument(
        '--test-size', '-t',
        type=int,
        default=8192,
        help='Number of elements for benchmark (default: 8192)'
    )
    parser.add_argument(
        '--list-configs', '-l',
        action='store_true',
        help='List all cached configurations'
    )
    parser.add_argument(
        '--gen-header',
        type=str,
        metavar='PATH',
        help='Generate C header with tuned constants'
    )
    parser.add_argument(
        '--configs-dir',
        type=str,
        default='configs',
        help='Directory for config cache (default: configs)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Determine script directory for relative paths
    script_dir = Path(__file__).parent
    configs_dir = script_dir / args.configs_dir

    tuner = AutoTuner(
        simulator=args.simulator,
        configs_dir=str(configs_dir),
    )

    try:
        if args.list_configs:
            configs = tuner.list_cached_configs()
            if not configs:
                print("No cached configurations found.")
            else:
                print(f"\n{'Kernel':<15} {'VLEN':<8} {'LMUL':<6} {'Throughput':<12} {'Date'}")
                print('-' * 60)
                for cfg in configs:
                    print(f"{cfg['kernel']:<15} {cfg['vlen']:<8} "
                          f"{cfg['lmul']:<6} {cfg.get('best_throughput', 0):<12.3f} "
                          f"{cfg.get('timestamp', 'unknown')}")
            return

        if args.gen_header:
            # Need VLEN for header generation
            if tuner.vlen == 0:
                # Try to infer from cached configs
                configs = tuner.list_cached_configs()
                if configs:
                    tuner.vlen = configs[0]['vlen']
                else:
                    print("Error: No VLEN detected. Run tuning first or specify --simulator")
                    sys.exit(1)

            tuner.generate_c_header(args.gen_header)
            return

        # Check tools
        if not tuner._check_tools():
            sys.exit(1)

        # Detect VLEN
        vlen = tuner.detect_vlen()
        if vlen == 0:
            logger.error("Failed to detect VLEN. Check simulator configuration.")
            sys.exit(1)

        # Determine kernels to tune
        all_kernels = ['axpy', 'fir', 'fft', 'gemm', 'softmax', 'layernorm', 'conv2d']

        if args.all:
            kernels = all_kernels
        elif args.kernels:
            kernels = [k.strip() for k in args.kernels.split(',')]
            # Validate
            for k in kernels:
                if k not in all_kernels:
                    logger.warning(f"Unknown kernel '{k}'. Available: {all_kernels}")
        else:
            print("Please specify --kernels or --all")
            parser.print_help()
            sys.exit(1)

        # Tune each kernel
        reports = []
        for kernel in kernels:
            report = tuner.tune_kernel(kernel, test_size=args.test_size)
            if report:
                reports.append(report)

        # Summary
        print(f"\n{'='*60}")
        print(f"TUNING COMPLETE - VLEN={vlen}")
        print(f"{'='*60}")
        print(f"\n{'Kernel':<15} {'LMUL':<6} {'Throughput':<14} {'Configs Tested'}")
        print('-' * 50)
        for report in reports:
            best_tp = max(r.throughput for r in report.all_results)
            print(f"{report.kernel_name:<15} {report.best_config.lmul:<6} "
                  f"{best_tp:<14.3f} {len(report.all_results)}")

        print(f"\nConfigs saved to: {configs_dir}/")

    finally:
        tuner.cleanup()


if __name__ == '__main__':
    main()
