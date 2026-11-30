#!/usr/bin/env bash
# Compile each kernel in scripts/kernel_instances/ to a cubin for every arch the JIT targets, so
# arch-specific breaks fail without a GPU. Each instance is one config copied from the source the
# generators in csrc/jit_kernels/impls/ emit, so code only other configs reach is not checked.
# Kernel headers that no instance includes are compiled include-only, which misses errors in templates.
# Needs nvcc on PATH or in $CUDA_HOME/bin.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
instances=$root/scripts/kernel_instances
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
nvcc=${CUDA_HOME:+$CUDA_HOME/bin/}nvcc
export root tmp nvcc

# Copy of the JIT flags in third-party/deep_jit/include/deep_jit/backend/cuda/options.hpp and csrc/runtime/jit.hpp
compile() {
    local name
    name=$(basename "$1" .cu).sm_$2
    if "$nvcc" "$1" --cubin -o "$tmp/$name.cubin" --gpu-architecture="sm_$2" \
        -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 \
        -std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts \
        --expt-relaxed-constexpr --expt-extended-lambda \
        --diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi \
        --include-path "$root/deep_gemm/include" --include-path "$root/third-party/cutlass/include" \
        > "$tmp/$name.log" 2>&1; then
        echo "PASS $name"
    else
        echo "FAIL $name"
        cat "$tmp/$name.log"
        return 1
    fi
}
export -f compile

# deep_jit uses `<cc>a` below SM100 and `<cc>f` from SM100 on; the stochastic rounding epilogues in
# csrc/jit_kernels/impls/epilogue_class.hpp need `<cc>a`
archs() {
    case $1 in
        *.stochastic_round.cu) echo "100a 103a" ;;
        sm90_*)  echo "90a" ;;
        sm100_*) echo "100f 103f" ;;
        sm120_*) echo "120f 121f" ;;
        smxx_*)  echo "90a 100f 103f 120f 121f" ;;
        *) echo "No target arch for $1" >&2; return 1 ;;
    esac
}

{
    for tu in "$instances"/*.cu; do
        tu_archs=$(archs "$(basename "$tu")")
        for arch in $tu_archs; do
            echo "$tu $arch"
        done
    done
    for header in "$root"/deep_gemm/include/deep_gemm/impls/*.cuh; do
        header=$(basename "$header")
        grep -qs "<deep_gemm/impls/$header>" "$instances"/*.cu && continue
        echo "#include <deep_gemm/impls/$header>" > "$tmp/${header%.cuh}.cu"
        header_archs=$(archs "$header")
        for arch in $header_archs; do
            echo "$tmp/${header%.cuh}.cu $arch"
        done
    done
} | xargs -P "$(nproc)" -L1 bash -c 'compile "$@"' _
