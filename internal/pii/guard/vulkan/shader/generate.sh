#!/bin/sh
# Rebuild all shaders with glslang 16.2.0 and SPIRV-Tools 2026.1.
# Run with --check to compare the checked-in SPIR-V without rewriting it.
set -eu
cd "$(dirname "$0")"
# Keep compiler-generated SPIR-V deterministic across rebuilds. The tools
# are only needed by contributors regenerating or checking the shaders.
case "$(glslangValidator --version | head -n 1)" in
    *:16.2.0) ;;
    *) echo 'glslang 16.2.0 is required to reproduce the embedded shaders' >&2; exit 1 ;;
esac
out=$(mktemp)
trap 'rm -f "$out"' EXIT
build() {
    dst=$1
    shift
    case "$dst" in
        matmul_coop.spv|matmul_coop_64.spv|matmul_fp16_64.spv|matmul_fp16_64_gelu.spv|matmul_fp16_32x64.spv|matmul_fp16_32x64_f32out.spv|flash_attention_coop.spv|layernorm_sg.spv|layernorm_sg_fp16.spv|embed_fp16.spv) target=vulkan1.2 ;;
        *) target=vulkan1.0 ;;
    esac
    glslangValidator -V --target-env "$target" -g0 -o "$out" "$@"
    spirv-opt -O "$out" -o "$out"
    spirv-val --target-env "$target" "$out"
    case "$mode" in
        --check) cmp "$out" "$dst" ;;
        '') cp "$out" "$dst"; chmod 644 "$dst" ;;
        *) echo "usage: sh generate.sh [--check]" >&2; exit 2 ;;
    esac
}
mode=${1:-}
for src in *.comp; do
    build "${src%.comp}.spv" "$src"
done
build quantized.spv -DQUANTIZED=1 matmul.comp
build quantize_packed.spv -DPACKED=1 quantize.comp
build matmul_fp16_64_gelu.spv -DFUSE_GELU=1 matmul_fp16_64.comp
build matmul_fp16_32x64_f32out.spv -DOUTPUT_FP32=1 matmul_fp16_32x64.comp
build matmul_generic_64_gelu.spv -DFUSE_GELU=1 matmul_generic_64.comp
