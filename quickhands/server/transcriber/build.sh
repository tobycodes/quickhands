#!/bin/sh
# Builds the quickhands-transcribe helper. Usage: build.sh [OUTPUT], default ~/.quickhands/voice/bin/quickhands-transcribe
set -eu

output="${1:-$HOME/.quickhands/voice/bin/quickhands-transcribe}"
package="$(cd "$(dirname "$0")" && pwd)"
# Outside the plugin folder, which a plugin update replaces, so FluidAudio isn't fetched and compiled again.
scratch="$(dirname "$output")/quickhands-transcribe.build"

if ! command -v swift >/dev/null 2>&1; then
    echo "build.sh: swift not found, install the Xcode command line tools with: xcode-select --install" >&2
    exit 1
fi

mkdir -p "$(dirname "$output")"
swift build -c release --package-path "$package" --scratch-path "$scratch" --product quickhands-transcribe
# Copy beside the target and rename, so a running helper is never replaced by a half-written binary.
cp "$scratch/release/quickhands-transcribe" "$output.tmp"
mv -f "$output.tmp" "$output"
