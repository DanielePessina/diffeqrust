#!/bin/bash
# Checkouts of #22 in $ALL: as it is, and with two trials for threads. With names for perf.
set -euo pipefail
here=$PWD
mkdir -p "$ALL"
git fetch -q origin
for name in pr22 caller pool; do
    [ $name = pr22 ] || [ "$1" = threads ] || continue
    git worktree add -q --detach "$ALL/$name" origin/10wh/x86-default
    (cd "$ALL/$name"; [ $name = pr22 ] || git apply "$here/linux/$name.patch"
     RUSTFLAGS="-C target-cpu=x86-64-v3" CARGO_PROFILE_RELEASE_DEBUG=1 CARGO_TARGET_DIR="$ALL/target" cargo build --release -q -p bde_capi -p quick
     cp "$ALL/target/release/libbde.so" python/diffeqrust/; cp "$ALL/target/release/quick" quick)
done
