//! Sparse LU of a complex matrix, for a plan made by `plan`. Radau IIA needs one per step.
//!
//! The steps are those of `factor.rs`. Real and imaginary parts are kept apart, because then a complex
//! product is two real ones with twice as many inner terms, and the real kernel can do both:
//! `re C -= [re A, -im A] [re B; im B]` and `im C -= [im A, re A] [re B; im B]`.

use crate::factor::{LuFactors, PANEL, WIDE_PANEL, dot};
use crate::kernels::{BROAD, DEPTH, TALL, pack_a, pack_b, sub_packed, sub_small};
use crate::plan::SymbolicLu;
use crate::simd::F64x4;

/// Half as many columns as a real product may have, since each counts twice.
const HALF_DEPTH: usize = DEPTH / 2;

/// The real and imaginary parts of L, U and one over the pivots. The swaps are in `re`.
/// `re.pb` holds a packed B, `re.pa` and `im.pa` the two packed forms of A.
#[derive(Clone)]
pub struct ComplexLuFactors {
    pub(crate) re: LuFactors,
    pub(crate) im: LuFactors,
}

impl ComplexLuFactors {
    pub fn new(p: &SymbolicLu) -> ComplexLuFactors {
        ComplexLuFactors { re: LuFactors::new(p), im: LuFactors::new(p) }
    }

    /// Factors the matrix `re + i im`, whose entries are in the order of the pattern given to `plan`. As with
    /// `LuFactors`, rows are only swapped inside a block. False if a pivot is zero or not finite.
    pub fn factor(&mut self, p: &SymbolicLu, re: &[f64], im: &[f64]) -> bool {
        assert!(re.len() == p.entries && im.len() == p.entries);
        // Collect the numbers of each block, then eliminate its columns.
        (0..p.blocks).all(|b| {
            self.re.assemble(p, re, b);
            self.im.assemble(p, im, b);
            self.eliminate(p, b)
        })
    }

    /// Eliminates the columns of block `b`, on the two levels of the real `eliminate`.
    fn eliminate(&mut self, p: &SymbolicLu, b: usize) -> bool {
        let (col, w, below) = p.block(b);
        let r = below.len();
        let step = w + r;
        let ComplexLuFactors { re, im } = self;
        let (u_mine, l_mine) = (p.u_at[b]..p.u_at[b + 1], p.l_at[b]..p.l_at[b + 1]);
        let (u, u_im) = (&mut re.u[u_mine.clone()], &mut im.u[u_mine]);
        let (l, l_im) = (&mut re.l[l_mine.clone()], &mut im.l[l_mine]);
        let (inv, inv_im) = (&mut re.inv[col..col + w], &mut im.inv[col..col + w]);
        let swap = &mut re.swap[col..col + w];
        let mut packed = Packed { a: &mut re.pa, a_im: &mut im.pa, b: &mut re.pb };
        // One wide panel of columns after another.
        for from in (0..w).step_by(WIDE_PANEL) {
            let end = w.min(from + WIDE_PANEL);
            // Inside it, one narrow panel after another.
            for k0 in (from..end).step_by(PANEL) {
                let k1 = end.min(k0 + PANEL);
                // Eliminate the narrow panel, also in the rows below the block.
                if !pivots(u, u_im, swap, inv, inv_im, step, k0, k1) {
                    return false;
                }
                for (row, row_im) in l.chunks_exact_mut(w).zip(l_im.chunks_exact_mut(w)) {
                    divide(row, row_im, u, u_im, step, inv, inv_im, k0, k1);
                }
                // Update the rest of the wide panel: U, then L.
                if k1 < end {
                    upper_rows(u, u_im, step, k0, k1, k1, end - k1);
                    let depth = k1 - k0;
                    packed.pack_b(u, u_im, k0 * step + k1, step, depth, end - k1);
                    packed.sub_from(u, u_im, k1 * step + k1, k1 * step + k0, step, w - k1, depth, end - k1);
                    if r > 0 {
                        packed.sub_from(l, l_im, k1, k0, w, r, depth, end - k1);
                    }
                }
            }
            // The rows of these pivots, to the right of `end`.
            let n = step - end;
            if n == 0 {
                break;
            }
            for k0 in (from..end).step_by(PANEL) {
                let k1 = end.min(k0 + PANEL);
                upper_rows(u, u_im, step, k0, k1, end, n);
                if k1 < end {
                    packed.pack_b(u, u_im, k0 * step + end, step, k1 - k0, n);
                    packed.sub_from(u, u_im, k1 * step + end, k1 * step + k0, step, end - k1, k1 - k0, n);
                }
            }
            // Update the columns after the wide panel: U, then L.
            if end < w {
                let depth = end - from;
                packed.pack_b(u, u_im, from * step + end, step, depth, n);
                packed.sub_from(u, u_im, end * step + end, end * step + from, step, w - end, depth, n);
                if r > 0 {
                    packed.sub_from(l, l_im, end, from, w, r, depth, w - end);
                }
            }
        }
        // What is left for the parent block: subtract L times U.
        if r == 0 {
            return true;
        }
        let s_mine = p.s_at[b]..p.s_at[b] + r * r;
        let (s, s_im) = (&mut re.s[s_mine.clone()], &mut im.s[s_mine]);
        if w < 8 || r < 8 {
            // For small blocks, as four real products.
            let minus = &mut packed.a[..r * w];
            for (to, x) in minus.iter_mut().zip(&*l_im) {
                *to = -x;
            }
            sub_small(s, r, l, w, &u[w..], step, r, w, r);
            sub_small(s, r, minus, w, &u_im[w..], step, r, w, r);
            sub_small(s_im, r, l, w, &u_im[w..], step, r, w, r);
            sub_small(s_im, r, l_im, w, &u[w..], step, r, w, r);
            return true;
        }
        // The same for large blocks, in packed pieces.
        for q in (0..w).step_by(HALF_DEPTH) {
            let depth = HALF_DEPTH.min(w - q);
            packed.pack_b(u, u_im, q * step + w, step, depth, r);
            packed.pack_a(&l[q..], &l_im[q..], w, r, depth);
            packed.sub(s, s_im, r, r, depth, r);
        }
        true
    }

    /// Puts the solution of `A x = b` in the place of `b = re + i im`.
    pub fn solve(&mut self, p: &SymbolicLu, re: &mut [f64], im: &mut [f64]) {
        assert!(re.len() == p.n && im.len() == p.n);
        let LuFactors { u, l, swap, inv, x, y, .. } = &mut self.re;
        let LuFactors { u: u_im, l: l_im, inv: inv_im, x: x_im, y: y_im, .. } = &mut self.im;
        // Put `b` in the order of elimination.
        for (k, &i) in p.perm.iter().enumerate() {
            x[k] = re[i];
            x_im[k] = im[i];
        }
        // Forward with L, block by block.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let (u_mine, l_mine) = (p.u_at[d]..p.u_at[d + 1], p.l_at[d]..p.l_at[d + 1]);
            let (u, u_im) = (&u[u_mine.clone()], &u_im[u_mine]);
            let (l, l_im) = (&l[l_mine.clone()], &l_im[l_mine]);
            // The rows below the block come after it.
            let (mine, later) = x[at..].split_at_mut(w);
            let (mine_im, later_im) = x_im[at..].split_at_mut(w);
            for (k, &with) in swap[at..at + w].iter().enumerate() {
                mine.swap(k, with);
                mine_im.swap(k, with);
            }
            // Solve inside the block.
            for i in 1..w {
                let row = i * step..i * step + i;
                let (v, z) = complex_dot(&u[row.clone()], &u_im[row], &mine[..i], &mine_im[..i]);
                mine[i] -= v;
                mine_im[i] -= z;
            }
            // Subtract the result from the rows below the block.
            for ((&i, l), l_im) in rows.iter().zip(l.chunks_exact(w)).zip(l_im.chunks_exact(w)) {
                let (v, z) = complex_dot(l, l_im, mine, mine_im);
                later[i - at - w] -= v;
                later_im[i - at - w] -= z;
            }
        }
        // Backward with U, from the last block to the first.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u_mine = p.u_at[d]..p.u_at[d + 1];
            let (u, u_im) = (&u[u_mine.clone()], &u_im[u_mine]);
            // Collect the later unknowns that this block needs.
            let (y, y_im) = (&mut y[..rows.len()], &mut y_im[..rows.len()]);
            for ((y, y_im), &i) in y.iter_mut().zip(&mut *y_im).zip(rows) {
                *y = x[i];
                *y_im = x_im[i];
            }
            // Solve inside the block, last row first.
            let (mine, mine_im) = (&mut x[at..at + w], &mut x_im[at..at + w]);
            let (inv, inv_im) = (&inv[at..at + w], &inv_im[at..at + w]);
            for (k, (row, row_im)) in u.chunks_exact(step).zip(u_im.chunks_exact(step)).enumerate().rev() {
                let (v, z) = complex_dot(&row[w..], &row_im[w..], y, y_im);
                let (g, h) = complex_dot(&row[k + 1..w], &row_im[k + 1..w], &mine[k + 1..], &mine_im[k + 1..]);
                let (a, b) = (mine[k] - v - g, mine_im[k] - z - h);
                mine[k] = a * inv[k] - b * inv_im[k];
                mine_im[k] = a * inv_im[k] + b * inv[k];
            }
        }
        // Back to the original order.
        for (k, &i) in p.perm.iter().enumerate() {
            re[i] = x[k];
            im[i] = x_im[k];
        }
    }
}

/// Room for the two packed forms of a complex A, and for a complex B.
struct Packed<'a> {
    a: &'a mut [f64],
    a_im: &'a mut [f64],
    b: &'a mut [f64],
}

impl Packed<'_> {
    /// Packs `m` rows of `k` numbers as `[re A, -im A]` and as `[im A, re A]`.
    fn pack_a(&mut self, x: &[f64], x_im: &[f64], step: usize, m: usize, k: usize) {
        pack_a_pair(self.a, x, x_im, -1.0, step, m, k);
        pack_a_pair(self.a_im, x_im, x, 1.0, step, m, k);
    }

    /// Packs `k` rows of `n` numbers from `at` on: the real ones, with the imaginary ones under them.
    fn pack_b(&mut self, x: &[f64], x_im: &[f64], at: usize, step: usize, k: usize, n: usize) {
        for (j, strip) in (0..n).step_by(BROAD).zip(self.b.chunks_exact_mut(2 * BROAD * k)) {
            let have = BROAD.min(n - j);
            let (first, second) = strip.split_at_mut(BROAD * k);
            pack_b(first, &x[at + j..], step, k, have);
            pack_b(second, &x_im[at + j..], step, k, have);
        }
    }

    /// `C -= A B` for what is packed.
    fn sub(&self, c: &mut [f64], c_im: &mut [f64], step: usize, m: usize, k: usize, n: usize) {
        sub_packed(c, step, self.a, self.b, m, 2 * k, n);
        sub_packed(c_im, step, self.a_im, self.b, m, 2 * k, n);
    }

    /// `C -= A B`, where C begins at `to` in `x`, A at `a` in the same numbers, and B is packed.
    fn sub_from(&mut self, x: &mut [f64], x_im: &mut [f64], to: usize, a: usize, step: usize, m: usize, k: usize, n: usize) {
        self.pack_a(&x[a..], &x_im[a..], step, m, k);
        self.sub(&mut x[to..], &mut x_im[to..], step, m, k, n);
    }
}

/// Packs `m` rows of `k` numbers of `x`, each followed by the same row of `y` times `sign`.
fn pack_a_pair(out: &mut [f64], x: &[f64], y: &[f64], sign: f64, step: usize, m: usize, k: usize) {
    for (i, strip) in (0..m).step_by(TALL).zip(out.chunks_exact_mut(2 * TALL * k)) {
        let have = TALL.min(m - i);
        let (first, second) = strip.split_at_mut(TALL * k);
        pack_a(first, &x[i * step..], step, have, k);
        pack_a(second, &y[i * step..], step, have, k);
        if sign < 0.0 {
            for v in second {
                *v = -*v;
            }
        }
    }
}

/// Divides columns `k0..k1` of a row below the block by U.
#[inline]
fn divide(row: &mut [f64], row_im: &mut [f64], u: &[f64], u_im: &[f64], step: usize, inv: &[f64], inv_im: &[f64], k0: usize, k1: usize) {
    let (row, row_im) = (&mut row[..k1], &mut row_im[..k1]);
    for k in k0..k1 {
        let by = row[k] * inv[k] - row_im[k] * inv_im[k];
        let by_im = row[k] * inv_im[k] + row_im[k] * inv[k];
        row[k] = by;
        row_im[k] = by_im;
        let pivot = k * step + k + 1..k * step + k1;
        sub_plain(&mut row[k + 1..], &mut row_im[k + 1..], by, by_im, &u[pivot.clone()], &u_im[pivot]);
    }
}

/// `to -= by * row`. The rounding is not that of `take`, which has fused operations.
#[inline(always)]
fn sub_plain(to: &mut [f64], to_im: &mut [f64], by: f64, by_im: f64, row: &[f64], row_im: &[f64]) {
    for (((x, y), a), b) in to.iter_mut().zip(to_im).zip(row).zip(row_im) {
        *x -= by * a - by_im * b;
        *y -= by * b + by_im * a;
    }
}

/// `to -= by * row` for two rows of U.
#[inline(always)]
fn take(to: &mut [f64], to_im: &mut [f64], by: f64, by_im: f64, row: &[f64], row_im: &[f64]) {
    let (v, w) = (F64x4::splat(by), F64x4::splat(by_im));
    // Four numbers at a time, then the rest.
    let (to, to_rest) = to.as_chunks_mut::<4>();
    let (to_im, to_im_rest) = to_im.as_chunks_mut::<4>();
    let (row, row_rest) = row.as_chunks::<4>();
    let (row_im, row_im_rest) = row_im.as_chunks::<4>();
    for (((to, to_im), a), b) in to.iter_mut().zip(to_im).zip(row).zip(row_im) {
        let (a, b) = (F64x4::from_array(a), F64x4::from_array(b));
        let x = F64x4::fma(-v, a, F64x4::from_array(to));
        let y = F64x4::fma(-v, b, F64x4::from_array(to_im));
        F64x4::fma(w, b, x).write(to);
        F64x4::fma(-w, a, y).write(to_im);
    }
    sub_plain(to_rest, to_im_rest, by, by_im, row_rest, row_im_rest);
}

/// Finds the pivots `k0..k1` of a block and eliminates those columns, but changes only those columns.
fn pivots(u: &mut [f64], u_im: &mut [f64], swap: &mut [usize], inv: &mut [f64], inv_im: &mut [f64], step: usize, k0: usize, k1: usize) -> bool {
    for k in k0..k1 {
        let (above, rest) = u.split_at_mut((k + 1) * step);
        let (above_im, rest_im) = u_im.split_at_mut((k + 1) * step);
        let (pivot, pivot_im) = (&mut above[k * step..], &mut above_im[k * step..]);
        // The pivot. Size is |re| + |im|, as in LAPACK.
        let mut best = k;
        let mut most = pivot[k].abs() + pivot_im[k].abs();
        for (i, (row, row_im)) in rest.chunks_exact(step).zip(rest_im.chunks_exact(step)).enumerate() {
            let size = row[k].abs() + row_im[k].abs();
            if size > most {
                most = size;
                best = k + 1 + i;
            }
        }
        if !(most > 0.0 && most.is_finite()) {
            return false;
        }
        // Swap its row up.
        swap[k] = best;
        if best != k {
            let other = (best - k - 1) * step..(best - k) * step;
            pivot.swap_with_slice(&mut rest[other.clone()]);
            pivot_im.swap_with_slice(&mut rest_im[other]);
        }
        // Scaled by `most`, so that the squares cannot overflow.
        let (a, b) = (pivot[k] / most, pivot_im[k] / most);
        let square = (a * a + b * b) * most;
        let (one_over, one_over_im) = (a / square, -b / square);
        inv[k] = one_over;
        inv_im[k] = one_over_im;
        // Subtract multiples of the pivot row from the rows below, and keep those multiples.
        let (pivot, pivot_im) = (&pivot[k + 1..k1], &pivot_im[k + 1..k1]);
        for (row, row_im) in rest.chunks_exact_mut(step).zip(rest_im.chunks_exact_mut(step)) {
            let (x, y) = (row[k], row_im[k]);
            if x == 0.0 && y == 0.0 {
                continue;
            }
            let (by, by_im) = (x * one_over - y * one_over_im, x * one_over_im + y * one_over);
            row[k] = by;
            row_im[k] = by_im;
            take(&mut row[k + 1..k1], &mut row_im[k + 1..k1], by, by_im, pivot, pivot_im);
        }
    }
    true
}

/// Solves with the unit triangle of the pivots `k0..k1` for `n` columns from `at`.
#[inline]
fn upper_rows(u: &mut [f64], u_im: &mut [f64], step: usize, k0: usize, k1: usize, at: usize, n: usize) {
    for i in k0 + 1..k1 {
        let (above, row) = u.split_at_mut(i * step);
        let (above_im, row_im) = u_im.split_at_mut(i * step);
        let (left, right) = row.split_at_mut(at);
        let (left_im, right_im) = row_im.split_at_mut(at);
        for k in k0..i {
            let from = k * step + at..k * step + at + n;
            take(&mut right[..n], &mut right_im[..n], left[k], left_im[k], &above[from.clone()], &above_im[from]);
        }
    }
}

/// The real and imaginary part of `sum (a + i a_im) (b + i b_im)`.
#[inline]
fn complex_dot(a: &[f64], a_im: &[f64], b: &[f64], b_im: &[f64]) -> (f64, f64) {
    (dot(a, b) - dot(a_im, b_im), dot(a, b_im) + dot(a_im, b))
}
