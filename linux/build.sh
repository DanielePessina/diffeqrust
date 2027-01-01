#!/bin/bash
# One checkout of #22 in $ALL/pr22, with names for perf.
set -euo pipefail
mkdir -p "$ALL"
git fetch -q origin
git worktree add -q --detach "$ALL/pr22" origin/10wh/x86-default
cd "$ALL/pr22"
RUSTFLAGS="-C target-cpu=x86-64-v3" CARGO_PROFILE_RELEASE_DEBUG=1 cargo build --release -q -p bde_capi -p quick
cp target/release/libbde.so python/diffeqrust/; cp target/release/quick quick
