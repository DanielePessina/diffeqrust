#!/bin/sh
# Builds the library and puts it where the Python package looks for it.
set -eu
cd "$(dirname "$0")"
cargo build --release -p bde_capi
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
cp "target/release/libbde.$ext" python/diffeqrust/
