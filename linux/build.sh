#!/bin/bash
# A checkout for each build, in $ALL. Those with -v3 use the option that #22 sets.
set -euo pipefail
mkdir -p "$ALL"
make() { # name, branch, flags
    git worktree add -q --detach "$ALL/$1" "origin/$2"
    (cd "$ALL/$1" && RUSTFLAGS="$3" CARGO_TARGET_DIR="$ALL/target-$1" cargo build --release -q -p bde_capi -p quick
     cp "$ALL/target-$1/release/libbde.so" python/diffeqrust/; cp "$ALL/target-$1/release/quick" quick)
}
git fetch -q origin
make pr22 10wh/x86-default "-C target-cpu=x86-64-v3"
make native 10wh/x86-default "-C target-cpu=native"
make wide 10wh/x86-default "-C target-cpu=native -C target-feature=-prefer-256-bit"
