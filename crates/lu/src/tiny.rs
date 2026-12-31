//! Short code for a very small matrix, which is one full block: no panels, no other blocks, no library.

/// A matrix up to this size is one full block: looking for zeros takes longer than computing with them.
pub(crate) const TINY: usize = 6;

/// Puts L and U in the place of the full matrix `u`. False if a pivot is zero or not finite.
pub(crate) fn eliminate_tiny(u: &mut [f64], swap: &mut [usize], inv: &mut [f64]) -> bool {
    let n = inv.len();
    for k in 0..n {
        let (above, rest) = u.split_at_mut((k + 1) * n);
        let pivot = &mut above[k * n..];
        // The pivot: the largest number left in this column.
        let (mut best, mut most) = (k, pivot[k].abs());
        for (i, row) in rest.chunks_exact(n).enumerate() {
            let size = row[k].abs();
            if size > most {
                (best, most) = (k + 1 + i, size);
            }
        }
        if !(most > 0.0 && most.is_finite()) {
            return false;
        }
        swap[k] = best;
        if best != k {
            pivot.swap_with_slice(&mut rest[(best - k - 1) * n..(best - k) * n]);
        }
        // Subtract multiples of its row from the rows below, and keep those multiples.
        inv[k] = 1.0 / pivot[k];
        for row in rest.chunks_exact_mut(n) {
            let by = row[k] * inv[k];
            row[k] = by;
            for (x, p) in row[k + 1..].iter_mut().zip(&pivot[k + 1..]) {
                *x = (-by).mul_add(*p, *x);
            }
        }
    }
    true
}

/// Solves with those L and U: puts the solution in the place of `b`, whose number `perm[i]` is eliminated as number `i`.
pub(crate) fn solve_tiny(b: &mut [f64], perm: &[usize], u: &[f64], swap: &[usize], inv: &[f64]) {
    // With a size that the compiler knows, the loops below become straight code.
    match b.len() {
        1 => solve_of::<1>(b, perm, u, swap, inv),
        2 => solve_of::<2>(b, perm, u, swap, inv),
        3 => solve_of::<3>(b, perm, u, swap, inv),
        4 => solve_of::<4>(b, perm, u, swap, inv),
        5 => solve_of::<5>(b, perm, u, swap, inv),
        TINY => solve_of::<TINY>(b, perm, u, swap, inv),
        n => unreachable!("{n} unknowns are not few"),
    }
}

fn solve_of<const N: usize>(b: &mut [f64], perm: &[usize], u: &[f64], swap: &[usize], inv: &[f64]) {
    let (perm, swap, inv, u) = (&perm[..N], &swap[..N], &inv[..N], &u[..N * N]);
    let mut x = [0.0; N];
    for i in 0..N {
        x[i] = b[perm[i]];
    }
    for k in 0..N {
        x.swap(k, swap[k]);
    }
    // Forward with L, then backward with U. The unknown that was found last comes last in each sum, so that nothing else waits for it.
    for i in 1..N {
        for j in 0..i {
            x[i] = (-u[i * N + j]).mul_add(x[j], x[i]);
        }
    }
    for i in (0..N).rev() {
        for j in (i + 1..N).rev() {
            x[i] = (-u[i * N + j]).mul_add(x[j], x[i]);
        }
        x[i] *= inv[i];
    }
    for i in 0..N {
        b[perm[i]] = x[i];
    }
}
