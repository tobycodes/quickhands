#!/bin/sh
# Compiles the voiceio helper. Usage: build.sh [OUTPUT], default ~/.quickhands/voice/bin/voiceio
set -eu

output="${1:-$HOME/.quickhands/voice/bin/voiceio}"
source_file="$(cd "$(dirname "$0")" && pwd)/voiceio.swift"

if ! command -v swiftc >/dev/null 2>&1; then
    echo "build.sh: swiftc not found, install the Xcode command line tools with: xcode-select --install" >&2
    exit 1
fi

mkdir -p "$(dirname "$output")"
# Build beside the target and rename, so a running helper is never replaced by a half-written binary.
swiftc -O -o "$output.tmp" "$source_file"
mv -f "$output.tmp" "$output"
