# Sparse LU

An implicit method solves linear systems with the matrix `M - h J` in every step. In a large model, most entries of that matrix are zero, always in the same places: it is **sparse**, with a fixed **pattern**. An **LU factorisation** writes it as a lower triangle `L` times an upper triangle `U`. After that, a solve is cheap. In large models, factorisations are most of the work, so `crates/lu` is made for them.

## The idea

- **Plan once per model.** The pattern does not change, so the order of the work is worked out once: `plan.rs`.
- **Few new entries.** Eliminating a column can put numbers where zeros were. The order of the columns decides how many. `lu::best_order` tries two ways, and keeps the better one: minimum degree (`order.rs`), which takes a column with few neighbours next, and nested dissection (`dissect.rs`), which cuts the graph of the matrix in two parts, again and again.
- **Dense blocks.** Columns with entries in the same rows are eliminated together, in a small full matrix. This is the multifrontal method. The time then goes into products of full matrices, which processors do well (`factor.rs`, `kernels.rs`).

The papers are named at the top of each file.

## Special cases

- **Up to 6 states**, looking for zeros takes longer than computing with them: the matrix is one full block, with short code of its own (`tiny.rs`).
- **Large blocks** can go to a LAPACK on the computer: `LuFactors::factor_with` hands them to a `Library`, which does the steps of the trait `FullBlocks` (`library.rs`). From Python on a Mac that is Apple's Accelerate. `BDF(accelerate=False)` keeps everything in our code.
- **Four matrices at once** (`batch.rs`), one in each lane of a SIMD register, for batches with Rodas5P.
- **Complex matrices** (`complex.rs`) for Radau, **up to sixteen right sides at once** (`many.rs`) for sensitivities, and the **transposed matrix** (`transpose.rs`) for going backwards.

## What to keep in mind

`lu` swaps rows only inside a block, and the version for four matrices never does. For some matrices that makes a solution inaccurate, or a factorisation fail. Newton's method corrects that by itself, as each round solves for what is still missing. Rosenbrock methods solve only once, so they check: after the first stage of a step, what is left in each row has to be small next to the terms of that row, or next to the error allowed in its state (`LinearSystem.solved`). If it is not, every stage of that step is corrected once. If corrections do not shrink, the solver takes a shorter step.
