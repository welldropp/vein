#!/usr/bin/env bash
# Builds the files of a release for this machine into dist/:
#
#   vein_cv-VERSION-py3-none-PLATFORM.whl   the Python package
#   vein-VERSION-SYSTEM.tar.gz              the command, libvein, vein.h and the C example
#   vein-VERSION-wasm.tar.gz                vein.wasm, vein.mjs and its types (made on Linux x86-64)
#
# It uploads nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' sdk/python/vein/__init__.py)
system=$(uname -s | tr A-Z a-z)-$(uname -m)
library=libvein.so
[ "$(uname -s)" = Darwin ] && library=libvein.dylib
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p build dist
home=$(dirname "$(python3 -c 'import os, shutil; print(os.path.realpath(shutil.which("blood")))')")
while [ "$home" != / ] && [ ! -f "$home/THIRD-PARTY-NOTICES.md" ]; do home=$(dirname "$home"); done

licences() {
    cp LICENSE THIRD_PARTY_LICENSES.md "$1"
    mkdir "$1/blood" && cp "$home/LICENSE" "$home/THIRD-PARTY-NOTICES.md" "$home/UNICODE-LICENSE.txt" "$1/blood"
}

blood build vein.native --emit cdylib -o "build/$library"
blood build vein.cli.main -o build/vein
python3 -m pip wheel -q --no-deps --no-build-isolation -w dist sdk/python

native=$work/vein-$version-$system
mkdir -p "$native/bin" "$native/lib" "$native/include"
cp build/vein "$native/bin"
cp "build/$library" "$native/lib"
cp sdk/include/vein.h sdk/include/vein_queries.h "$native/include"
cp examples/c/detect.c "$native"
licences "$native"
tar -C "$work" -czf "dist/vein-$version-$system.tar.gz" "vein-$version-$system"

if [ "$system" = linux-x86_64 ]; then
    blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o build/vein.wasm
    web=$work/vein-$version-wasm
    mkdir "$web"
    cp build/vein.wasm sdk/wasm/vein.mjs sdk/wasm/vein.d.ts "$web"
    licences "$web"
    tar -C "$work" -czf "dist/vein-$version-wasm.tar.gz" "vein-$version-wasm"
fi

# Try what came out, away from this folder.
tar -C "$work" -xzf "dist/vein-$version-$system.tar.gz"
"$native/bin/vein" --version
cc -I"$native/include" "$native/detect.c" "$native/lib/$library" -o "$work/detect"
ls -l dist
