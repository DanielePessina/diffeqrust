//! Large full blocks can go to a library on the computer, such as Apple's Accelerate, which is faster there.
//! This crate does not know which one: whoever uses it says how the three steps are done.

use crate::factor::LuFactors;
use crate::plan::SymbolicLu;
use std::sync::Arc;

/// What a library for full matrices does with one block of `w` columns, which has `r` more columns to its right and `r` rows below.
pub trait FullBlocks: Send + Sync {
    /// Puts L, with ones on its diagonal, and U in the place of the `w` by `w` matrix `square`, which is column after column. `swap[k]` becomes the row,
    /// counted from 0, that step `k` swapped with its own. False if a pivot is zero.
    fn eliminate(&self, square: &mut [f64], swap: &mut [usize]) -> bool;

    /// The rest of the block, with the L and U in `square`: `right` becomes one over L times `right`, and `below` becomes `below` times one over U.
    /// `right` has `w` rows of `r` numbers, which begin `step` numbers apart; `below` has `r` rows of `w`.
    fn divide(&self, square: &[f64], right: &mut [f64], step: usize, below: &mut [f64], w: usize, r: usize);

    /// Subtracts `below` times `right` from the `r` by `r` matrix `left_over`, which is row after row.
    fn subtract(&self, below: &[f64], right: &[f64], step: usize, left_over: &mut [f64], w: usize, r: usize);
}

/// Such a library, for the blocks that take at least as much work as a full matrix of size `from`.
#[derive(Clone)]
pub struct Library {
    pub from: usize,
    pub blocks: Arc<dyn FullBlocks>,
}

impl Library {
    /// Whether the library gets a block with `w` columns and `r` rows below.
    pub(crate) fn takes(&self, w: usize, r: usize) -> bool {
        w * (w + r) * (w + r) >= self.from.pow(3)
    }
}

impl LuFactors {
    /// As `eliminate`, by the library.
    pub(crate) fn eliminate_outside(&mut self, p: &SymbolicLu, b: usize, library: &dyn FullBlocks) -> bool {
        let (col, w, below) = p.block(b);
        let r = below.len();
        let step = w + r;
        let u = &mut self.u[p.u_at[b]..p.u_at[b + 1]];
        let swap = &mut self.swap[col..col + w];
        // The square part goes by columns.
        if self.square.len() < w * w {
            self.square = vec![0.0; w * w];
        }
        let square = &mut self.square[..w * w];
        turn(square, w, u, step, w);
        if !library.eliminate(square, swap) {
            return false;
        }
        if r > 0 {
            // The same swaps to its right.
            for (k, &with) in swap.iter().enumerate() {
                if with != k {
                    let (above, rest) = u.split_at_mut(with * step);
                    above[k * step + w..(k + 1) * step].swap_with_slice(&mut rest[w..step]);
                }
            }
            let l = &mut self.l[p.l_at[b]..p.l_at[b + 1]];
            library.divide(square, &mut u[w..], step, l, w, r);
            library.subtract(l, &u[w..], step, &mut self.s[p.s_at[b]..p.s_at[b] + r * r], w, r);
        }
        // The square part comes back.
        turn(u, step, square, w, w);
        invert_pivots(&mut self.inv[col..col + w], u, step)
    }

    /// A full matrix `a`, column after column, is already as the library wants it.
    pub(crate) fn eliminate_full(&mut self, p: &SymbolicLu, a: &[f64], library: &dyn FullBlocks) -> bool {
        self.square.clear();
        self.square.extend_from_slice(a);
        if !library.eliminate(&mut self.square, &mut self.swap) {
            return false;
        }
        turn(&mut self.u, p.n, &self.square, p.n, p.n);
        invert_pivots(&mut self.inv, &self.u, p.n)
    }
}

/// Puts one over each pivot of U, whose rows begin `step` numbers apart, in `inv`. False if one is not finite.
fn invert_pivots(inv: &mut [f64], u: &[f64], step: usize) -> bool {
    inv.iter_mut().enumerate().all(|(k, inv)| {
        *inv = 1.0 / u[k * step + k];
        inv.is_finite()
    })
}

/// Turns an `n` by `n` matrix: rows become columns. Small squares at a time, which is kinder to the cache.
pub(crate) fn turn(out: &mut [f64], out_step: usize, a: &[f64], a_step: usize, n: usize) {
    const SIDE: usize = 8;
    for i0 in (0..n).step_by(SIDE) {
        for j0 in (0..n).step_by(SIDE) {
            for i in i0..n.min(i0 + SIDE) {
                let row = &a[i * a_step..][..n];
                for j in j0..n.min(j0 + SIDE) {
                    out[j * out_step + i] = row[j];
                }
            }
        }
    }
}
