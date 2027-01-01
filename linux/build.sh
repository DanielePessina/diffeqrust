#!/bin/bash
# A checkout for each build, in $ALL. Those with -v3 use the option that #22 sets.
set -euo pipefail
mkdir -p "$ALL"
make() { # name, branch, flags
    git worktree add -q --detach "$ALL/$1" "origin/$2"
    (cd "$ALL/$1" && RUSTFLAGS="$3" CARGO_TARGET_DIR="$ALL/target-${1##*-}" cargo build --release -q -p bde_capi -p quick
     cp "$ALL/target-${1##*-}/release/libbde.so" python/diffeqrust/; cp "$ALL/target-${1##*-}/release/quick" quick)
}
make main main ""
if [ "$1" != 22 ]; then make "pr$1" "$2" ""; make "pr$1-v3" "$2" "-C target-cpu=x86-64-v3"; fi
git worktree add -q --detach "$ALL/pr22" origin/10wh/x86-default
cd "$ALL/pr22" && ./build.sh && RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release -q -p quick && cp target/release/quick quick
