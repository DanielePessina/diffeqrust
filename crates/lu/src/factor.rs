//! The numbers of a sparse LU, for a pattern that `plan` has prepared.
//! LU writes a matrix as a lower triangle L times an upper triangle U. After that, solving is cheap.

use crate::kernels::{BROAD, DEPTH, add_row, pack_a, pack_b, sub_packed, sub_small};
use crate::library::{Library, turn};
use crate::plan::SymbolicLu;
use crate::simd::F64x4;
use crate::tiny::{TINY, eliminate_tiny, solve_tiny};

/// Columns eliminated together inside a wide block, and how many of them before the rest is touched.
pub(crate) const PANEL: usize = 8;
pub(crate) const WIDE_PANEL: usize = 64;

/// L and U of one matrix, and the scratch memory to compute them. Factoring again allocates nothing.
#[derive(Clone)]
pub struct LuFactors {
    pub(crate) u: Vec<f64>,
    pub(crate) l: Vec<f64>,
    pub(crate) s: Vec<f64>,
    /// The row that each elimination step swapped with its own, counted inside the block.
    pub(crate) swap: Vec<usize>,
    /// One over each pivot.
    pub(crate) inv: Vec<f64>,
    pub(crate) pa: Vec<f64>,
    pub(crate) pb: Vec<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
    /// The same for `solve_many`, empty until then.
    pub(crate) many_x: Vec<F64x4>,
    pub(crate) many_y: Vec<F64x4>,
    /// The square part of a large block on its way to a `Library` and back, empty until then.
    pub(crate) square: Vec<f64>,
}

impl LuFactors {
    pub fn new(p: &SymbolicLu) -> LuFactors {
        let wide = (p.tallest + BROAD) * DEPTH;
        LuFactors {
            u: vec![0.0; p.u_at[p.blocks]],
            l: vec![0.0; p.l_at[p.blocks]],
            s: vec![0.0; p.s_len],
            swap: vec![0; p.n],
            inv: vec![0.0; p.n],
            pa: vec![0.0; wide],
            pb: vec![0.0; wide],
            x: vec![0.0; p.n],
            y: vec![0.0; p.tallest],
            many_x: Vec::new(),
            many_y: Vec::new(),
            square: Vec::new(),
        }
    }

    /// Factors the matrix with the entries `a`, in the order of the pattern given to `plan`. Rows are only
    /// swapped inside a block, so the result can be inaccurate: check a residual. False if a pivot is zero
    /// or not finite.
    pub fn factor(&mut self, p: &SymbolicLu, a: &[f64]) -> bool {
        self.factor_with(p, a, None)
    }

    /// The same, but `library` does the large blocks.
    pub fn factor_with(&mut self, p: &SymbolicLu, a: &[f64], library: Option<&Library>) -> bool {
        assert_eq!(a.len(), p.entries);
        if p.n <= TINY {
            self.u.fill(0.0);
            for (&from, &to) in p.from.iter().zip(&p.to) {
                self.u[to] = a[from];
            }
            return eliminate_tiny(&mut self.u, &mut self.swap, &mut self.inv);
        }
        if p.full {
            return match library {
                Some(library) if library.takes(p.n, 0) => self.eliminate_full(p, a, &*library.blocks),
                _ => {
                    turn(&mut self.u, p.n, a, p.n, p.n);
                    self.eliminate(p, 0)
                }
            };
        }
        // Collect the numbers of each block, then eliminate its columns.
        (0..p.blocks).all(|b| {
            self.assemble(p, a, b);
            let (_, w, below) = p.block(b);
            match library {
                Some(library) if library.takes(w, below.len()) => self.eliminate_outside(p, b, &*library.blocks),
                _ => self.eliminate(p, b),
            }
        })
    }

    /// Sets up the front of block `b` from the matrix and from what the children left.
    pub(crate) fn assemble(&mut self, p: &SymbolicLu, a: &[f64], b: usize) {
        assemble(p, a, b, 0.0, [&mut self.u, &mut self.l, &mut self.s], scatter);
    }

    /// Eliminates the columns of block `b`. False if a pivot is zero or not finite.
    ///
    /// Two levels: the triangles are solved `PANEL` columns at a time, so that almost all the work is in
    /// products, and what is far from the diagonal waits for `WIDE_PANEL` columns, so that it is read less often.
    fn eliminate(&mut self, p: &SymbolicLu, b: usize) -> bool {
        let (col, w, below) = p.block(b);
        let r = below.len();
        let step = w + r;
        let u = &mut self.u[p.u_at[b]..p.u_at[b + 1]];
        let l = &mut self.l[p.l_at[b]..p.l_at[b + 1]];
        let swap = &mut self.swap[col..col + w];
        let inv = &mut self.inv[col..col + w];
        let (pa, pb) = (&mut self.pa, &mut self.pb);
        // One wide panel of columns after another.
        for from in (0..w).step_by(WIDE_PANEL) {
            let end = w.min(from + WIDE_PANEL);
            // Inside it, one narrow panel after another.
            for k0 in (from..end).step_by(PANEL) {
                let k1 = end.min(k0 + PANEL);
                // Eliminate the narrow panel, also in the rows below the block.
                if !pivots(u, swap, inv, step, k0, k1) {
                    return false;
                }
                for row in l.chunks_exact_mut(w) {
                    divide(row, u, step, inv, k0, k1);
                }
                // Update the rest of the wide panel: U, then L.
                if k1 < end {
                    upper_rows(u, step, k0, k1, k1, end - k1);
                    let depth = k1 - k0;
                    pack_b(pb, &u[k0 * step + k1..], step, depth, end - k1);
                    pack_a(pa, &u[k1 * step + k0..], step, w - k1, depth);
                    sub_packed(&mut u[k1 * step + k1..], step, pa, pb, w - k1, depth, end - k1);
                    if r > 0 {
                        pack_a(pa, &l[k0..], w, r, depth);
                        sub_packed(&mut l[k1..], w, pa, pb, r, depth, end - k1);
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
                upper_rows(u, step, k0, k1, end, n);
                if k1 < end {
                    pack_b(pb, &u[k0 * step + end..], step, k1 - k0, n);
                    pack_a(pa, &u[k1 * step + k0..], step, end - k1, k1 - k0);
                    sub_packed(&mut u[k1 * step + end..], step, pa, pb, end - k1, k1 - k0, n);
                }
            }
            // Update the columns after the wide panel: U, then L.
            if end < w {
                let depth = end - from;
                pack_b(pb, &u[from * step + end..], step, depth, n);
                pack_a(pa, &u[end * step + from..], step, w - end, depth);
                sub_packed(&mut u[end * step + end..], step, pa, pb, w - end, depth, n);
                if r > 0 {
                    pack_a(pa, &l[from..], w, r, depth);
                    sub_packed(&mut l[end..], w, pa, pb, r, depth, w - end);
                }
            }
        }
        // What is left for the parent block: subtract L times U.
        if r == 0 {
            return true;
        }
        let s = &mut self.s[p.s_at[b]..][..r * r];
        if w < 8 || r < 8 {
            sub_small(s, r, l, w, &u[w..], step, r, w, r);
            return true;
        }
        // The same for large blocks, in packed pieces.
        for q in (0..w).step_by(DEPTH) {
            let depth = DEPTH.min(w - q);
            pack_a(pa, &l[q..], w, r, depth);
            pack_b(pb, &u[q * step + w..], step, depth, r);
            sub_packed(s, r, pa, pb, r, depth, r);
        }
        true
    }

    /// Puts the solution of `A x = b` in the place of `b`.
    pub fn solve(&mut self, p: &SymbolicLu, b: &mut [f64]) {
        assert_eq!(b.len(), p.n);
        let LuFactors { u, l, swap, inv, x, y, .. } = self;
        if (1..=TINY).contains(&p.n) {
            solve_tiny(b, &p.perm, u, swap, inv);
            return;
        }
        // Put `b` in the order of elimination.
        for (x, &i) in x.iter_mut().zip(&p.perm) {
            *x = b[i];
        }
        // Forward with L, block by block.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let l = &l[p.l_at[d]..p.l_at[d + 1]];
            if w == 1 {
                // One column, as in most blocks of a very sparse matrix: no swaps, nothing inside.
                let z = x[at];
                for (&i, l) in rows.iter().zip(l) {
                    x[i] -= l * z;
                }
                continue;
            }
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            let step = w + rows.len();
            let mine = &mut x[at..at + w];
            // As in LAPACK, the swaps moved whole rows, so they all come first.
            for (k, &with) in swap[at..at + w].iter().enumerate() {
                mine.swap(k, with);
            }
            // Solve inside the block.
            for i in 1..w {
                mine[i] -= dot(&u[i * step..][..i], &mine[..i]);
            }
            if w == 2 {
                let (one, two) = (mine[0], mine[1]);
                for (&i, l) in rows.iter().zip(l.as_chunks::<2>().0) {
                    x[i] -= l[0] * one + l[1] * two;
                }
                continue;
            }
            // Subtract the result from the rows below the block.
            for (y, l) in y.iter_mut().zip(l.chunks_exact(w)) {
                *y = dot(l, mine);
            }
            for (&i, y) in rows.iter().zip(&*y) {
                x[i] -= y;
            }
        }
        // Backward with U, from the last block to the first.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            let step = w + rows.len();
            if w == 1 {
                let mut sum = x[at];
                for (&i, u) in rows.iter().zip(&u[1..]) {
                    sum -= u * x[i];
                }
                x[at] = sum * inv[at];
                continue;
            }
            if w == 2 {
                let (first, second) = u.split_at(step);
                let (mut one, mut two) = (x[at], x[at + 1]);
                for ((&i, u), v) in rows.iter().zip(&first[2..]).zip(&second[2..]) {
                    let z = x[i];
                    one -= u * z;
                    two -= v * z;
                }
                two *= inv[at + 1];
                x[at + 1] = two;
                x[at] = (one - first[1] * two) * inv[at];
                continue;
            }
            // Collect the later unknowns that this block needs.
            let y = &mut y[..rows.len()];
            for (y, &i) in y.iter_mut().zip(rows) {
                *y = x[i];
            }
            // Solve inside the block, last row first.
            let mine = &mut x[at..at + w];
            let inv = &inv[at..at + w];
            for (k, row) in u.chunks_exact(step).enumerate().rev() {
                let sum = dot(&row[w..], y) + dot(&row[k + 1..w], &mine[k + 1..]);
                mine[k] = (mine[k] - sum) * inv[k];
            }
        }
        // Back to the original order.
        for (&x, &i) in x.iter().zip(&p.perm) {
            b[i] = x;
        }
    }
}

/// Sets up the front of block `b` from the matrix and from what the children left. `T` is a number, or that of each of four matrices, and
/// `scatter` adds a row of a child to one of its parent.
#[inline]
pub(crate) fn assemble<T: Copy>(
    p: &SymbolicLu,
    a: &[T],
    b: usize,
    zero: T,
    [u, l, s]: [&mut [T]; 3],
    scatter: impl Fn(&mut [T], &[T], &[usize], usize),
) {
    let (_, w, below) = p.block(b);
    let r = below.len();
    let step = w + r;
    let s_mine = p.s_at[b]..p.s_at[b] + r * r;
    // Start from zeros.
    u[p.u_at[b]..p.u_at[b + 1]].fill(zero);
    l[p.l_at[b]..p.l_at[b + 1]].fill(zero);
    s[s_mine.clone()].fill(zero);
    // Put in the entries of the matrix.
    let u_len = u.len();
    let entries = p.entry_at[b]..p.entry_at[b + 1];
    for (&from, &to) in p.from[entries.clone()].iter().zip(&p.to[entries]) {
        if to < u_len {
            u[to] = a[from];
        } else {
            l[to - u_len] = a[from];
        }
    }
    // Add what each child block left.
    let u = &mut u[p.u_at[b]..p.u_at[b + 1]];
    let l = &mut l[p.l_at[b]..p.l_at[b + 1]];
    for &c in &p.kids[p.kids_at[b]..p.kids_at[b + 1]] {
        let into = &p.into[p.rows_at[c]..p.rows_at[c + 1]];
        let rc = into.len();
        let s_kid = p.s_at[c]..p.s_at[c] + rc * rc;
        let [own, kid] = s.get_disjoint_mut([s_mine.clone(), s_kid]).expect("plan keeps a block apart from its children");
        // The first `m` rows of the child are eliminated here, the others are passed on.
        let m = into.iter().take_while(|&&i| i < w).count();
        let (here, on) = into.split_at(m);
        let (kid_here, kid_on) = kid.split_at(m * rc);
        // Rows that this block eliminates go to U, the others to L and to the part that is passed on.
        for (&i, row) in here.iter().zip(kid_here.chunks_exact(rc)) {
            scatter(&mut u[i * step..][..step], row, into, 0);
        }
        for (&i, row) in on.iter().zip(kid_on.chunks_exact(rc)) {
            let (to_l, to_s) = row.split_at(m);
            scatter(&mut l[(i - w) * w..][..w], to_l, here, 0);
            scatter(&mut own[(i - w) * r..][..r], to_s, on, w);
        }
    }
}

/// Adds each number of a child's row to its place in the parent's, which `into` counts from `start` on.
#[inline]
fn scatter(row: &mut [f64], kid: &[f64], into: &[usize], start: usize) {
    for (x, &i) in kid.iter().zip(into) {
        row[i - start] += x;
    }
}

/// Divides columns `k0..k1` of a row below the block by U.
#[inline]
fn divide(row: &mut [f64], u: &[f64], step: usize, inv: &[f64], k0: usize, k1: usize) {
    let row = &mut row[..k1];
    for k in k0..k1 {
        let by = row[k] * inv[k];
        row[k] = by;
        add_row(&mut row[k + 1..], -by, &u[k * step..][k + 1..k1]);
    }
}

/// Finds the pivots `k0..k1` of a block and eliminates those columns, but changes only those columns.
fn pivots(u: &mut [f64], swap: &mut [usize], inv: &mut [f64], step: usize, k0: usize, k1: usize) -> bool {
    for k in k0..k1 {
        let (above, rest) = u.split_at_mut((k + 1) * step);
        let pivot = &mut above[k * step..];
        // The pivot: the largest number left in this column.
        let mut best = k;
        let mut most = pivot[k].abs();
        for (i, row) in rest.chunks_exact(step).enumerate() {
            let size = row[k].abs();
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
            pivot.swap_with_slice(&mut rest[(best - k - 1) * step..][..step]);
        }
        // Subtract multiples of the pivot row from the rows below, and keep those multiples.
        let one_over = 1.0 / pivot[k];
        inv[k] = one_over;
        let pivot = &pivot[k + 1..k1];
        for row in rest.chunks_exact_mut(step) {
            let by = row[k] * one_over;
            row[k] = by;
            if by != 0.0 {
                add_row(&mut row[k + 1..k1], -by, pivot);
            }
        }
    }
    true
}

/// Solves with the unit triangle of the pivots `k0..k1` for `n` columns from `at`.
#[inline]
fn upper_rows(u: &mut [f64], step: usize, k0: usize, k1: usize, at: usize, n: usize) {
    for i in k0 + 1..k1 {
        let (above, row) = u.split_at_mut(i * step);
        let (left, right) = row.split_at_mut(at);
        for k in k0..i {
            add_row(&mut right[..n], -left[k], &above[k * step + at..][..n]);
        }
    }
}

/// The sum of the products. Both must be as long.
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = F64x4::splat(0.0);
    let mut s1 = s0;
    // Eight numbers at a time, then the rest.
    let (a, a_rest) = a.as_chunks::<8>();
    let (b, b_rest) = b.as_chunks::<8>();
    for (a, b) in a.iter().zip(b) {
        s0 = F64x4::fma(F64x4::load(a, 0), F64x4::load(b, 0), s0);
        s1 = F64x4::fma(F64x4::load(a, 4), F64x4::load(b, 4), s1);
    }
    let (a, a_rest) = a_rest.as_chunks::<4>();
    let (b, b_rest) = b_rest.as_chunks::<4>();
    if let ([a], [b]) = (a, b) {
        s0 = F64x4::fma(F64x4::from_array(a), F64x4::from_array(b), s0);
    }
    let mut sum = (s0 + s1).sum();
    for (a, b) in a_rest.iter().zip(b_rest) {
        sum = a.mul_add(*b, sum);
    }
    sum
}
