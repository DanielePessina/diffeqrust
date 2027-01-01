#!/bin/sh
# Builds the library and puts it where the Python package looks for it.
set -eu
cd "$(dirname "$0")"
# On x86-64, Rust makes code for every such processor since 2003, and there each multiply-add is a call of a function. Those since about 2013 have an
# instruction for it, and for four numbers at once. If this one has, use them. `_core.py` checks that the library runs where it is loaded.
if [ "$(uname -m)" = x86_64 ] && [ -z "${RUSTFLAGS+set}" ] && [ -r /proc/cpuinfo ]; then
    has() { grep -m1 '^flags' /proc/cpuinfo | grep -qw "$1"; }
    if has avx2 && has fma && has bmi1 && has bmi2 && has f16c && has abm && has movbe; then
        export RUSTFLAGS="-C target-cpu=x86-64-v3"
    fi
fi
cargo build --release -p bde_capi
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
cp "target/release/libbde_capi.$ext" python/diffeqrust/
