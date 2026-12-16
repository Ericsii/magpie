#!/bin/sh
# Rebuild all shaders with glslang 16.2.0 and SPIRV-Tools 2026.1.
# Run with --check to compare the checked-in SPIR-V without rewriting it.
set -eu
cd "$(dirname "$0")"
out=$(mktemp)
trap 'rm -f "$out"' EXIT
for src in *.comp; do
    dst=${src%.comp}.spv
    glslangValidator -V --target-env vulkan1.0 -g0 -o "$out" "$src"
    spirv-val --target-env vulkan1.0 "$out"
    case "${1:-}" in
        --check) cmp "$out" "$dst" ;;
        '') cp "$out" "$dst"; chmod 644 "$dst" ;;
        *) echo "usage: sh generate.sh [--check]" >&2; exit 2 ;;
    esac
done
