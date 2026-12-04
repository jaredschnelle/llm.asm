#!/bin/bash
# Rebuild reference vectors from Chevron's actual host lookup and the QEngine checkpoint.
set -euo pipefail
chevron=$(realpath "${1:?Chevron checkout}")
model=$(realpath "${2:?QEngine model directory}")
out=$(realpath -m "${3:?new output directory}")
reference=$(realpath "$(dirname "$0")/ple_reference.cpp")
[[ ! -e $out ]]
tmp=$(mktemp -d)
trap 'rm -f "$tmp/ple_chevron_row.inc" "$tmp/ple_reference"; rmdir "$tmp"' EXIT
sed -n '/^void ngram_row(/,/^}/p' "$chevron/engine/src/flash/flash_capi.cpp" > "$tmp/ple_chevron_row.inc"
printf '%s  %s\n' bcfcf33742805dfccad59225f3511c1176d4551704c72eb9d76b31d87b9a8b94 "$tmp/ple_chevron_row.inc" \
    064d0fe86ae0ab7dff91c5c8651211686ae2e5bed73c78faa653cc902a755e8c "$chevron/bin/libqflash.so" | sha256sum -c -
nvcc -x cu -std=c++17 -arch=sm_86 -I"$chevron/engine/src" -I"$tmp" -L"$chevron/bin" \
    -Xlinker -rpath -Xlinker "$chevron/bin" "$reference" -lqflash -o "$tmp/ple_reference"
"$tmp/ple_reference" "$model" "$out"
