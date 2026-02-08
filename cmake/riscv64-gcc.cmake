###############################################################################
# ROVKL - RISC-V Cross-Compilation Toolchain File
#
# Usage:
#   cmake .. -DCMAKE_TOOLCHAIN_FILE=../cmake/riscv64-gcc.cmake
###############################################################################

set(CMAKE_SYSTEM_NAME      Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_CROSSCOMPILING   TRUE)

# Toolchain prefix (Ubuntu riscv64-linux-gnu cross-compiler)
set(CROSS_PREFIX "riscv64-linux-gnu-" CACHE STRING "RISC-V toolchain prefix")

# Compilers - use GCC-14 explicitly
set(CMAKE_C_COMPILER   "${CROSS_PREFIX}gcc-14")
set(CMAKE_CXX_COMPILER "${CROSS_PREFIX}g++-14")
set(CMAKE_ASM_COMPILER "${CROSS_PREFIX}as")
set(CMAKE_AR           "${CROSS_PREFIX}ar")
set(CMAKE_RANLIB       "${CROSS_PREFIX}ranlib")
set(CMAKE_OBJCOPY      "${CROSS_PREFIX}objcopy")
set(CMAKE_OBJDUMP      "${CROSS_PREFIX}objdump")
set(CMAKE_SIZE         "${CROSS_PREFIX}size")

# RISC-V specific architecture flags
set(RISCV_ARCH "rv64gcv"  CACHE STRING "RISC-V ISA string (must include 'v' for vector)")
set(RISCV_ABI  "lp64d"    CACHE STRING "RISC-V ABI")

set(CMAKE_C_FLAGS_INIT   "-march=${RISCV_ARCH} -mabi=${RISCV_ABI}")
set(CMAKE_CXX_FLAGS_INIT "-march=${RISCV_ARCH} -mabi=${RISCV_ABI}")

# Sysroot for riscv64-linux-gnu
# NOTE: Don't set CMAKE_SYSROOT - the cross-compiler knows its own sysroot.
# Setting it explicitly causes double-prefixed library paths.
# set(RISCV_SYSROOT "/usr/riscv64-linux-gnu" CACHE PATH "RISC-V sysroot")

# Search paths
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Don't try to run test executables during cmake configuration
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
