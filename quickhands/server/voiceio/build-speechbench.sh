#!/bin/sh
# Compiles the speechbench engine-comparison tool. Usage: build-speechbench.sh [OUTPUT], default build/speechbench here
set -eu

here="$(cd "$(dirname "$0")" && pwd)"
output="${1:-$here/build/speechbench}"

if ! command -v swiftc >/dev/null 2>&1; then
    echo "build-speechbench.sh: swiftc not found, install the Xcode command line tools with: xcode-select --install" >&2
    exit 1
fi

mkdir -p "$(dirname "$output")"
swiftc -O -o "$output" "$here/speechbench.swift"
