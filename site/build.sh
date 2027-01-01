#!/bin/sh
# Makes the web pages of docs/ in build/site, from nothing, so that none is left of a page that is gone.
# To look at them: python3 -m http.server -d build/site, then http://localhost:8000. Search and the live plots need that server.
# Needs Blood, on the PATH or where its installer puts it (the version is in workspace.blood), and Rust with its target for the browser:
# rustup target add wasm32-unknown-unknown
set -eu
cd "$(dirname "$0")"
PATH="$PATH:$HOME/.blood/bin"
mkdir -p ../build
rm -rf ../build/site

# The linker for WebAssembly comes with Rust.
host=$(rustc -vV | sed -n 's/^host: //p')
BLOOD_WASM_LD="$(rustc --print sysroot)/lib/rustlib/$host/bin/gcc-ld/wasm-ld"
export BLOOD_WASM_LD

cargo build --release --locked --quiet --manifest-path live/Cargo.toml --target wasm32-unknown-unknown --target-dir ../build/live
blood build web.docs.search.bw_call -o ../build/search.wasm --emit cdylib --target wasm32-unknown-unknown --opt z
blood build site.main -o ../build/make_site
../build/make_site ../docs . ../build ../build/site
