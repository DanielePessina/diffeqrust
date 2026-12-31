//! Solving with one matrix and eight right sides at once.
//!
//! A single solve waits for memory and for the last addition of each sum. With eight right sides the processor has
//! enough independent sums to stay busy, and each number of L and U is loaded once for all of them.

use super::*;

/// How many right sides `solve_many` takes.
pub const SIDES: usize = 8;

impl Factors {
    /// Puts the solutions of `A x = b` in the place of the right sides: `b[SIDES * i + c]` is row `i` of side `c`.
    /// `Factors::solve` gives the same but for rounding.
    pub fn solve_many(&mut self, p: &Plan, b: &mut [f64]) {
        assert_eq!(b.len(), SIDES * p.n);
        // The first time, make room.
        if self.many_x.is_empty() {
            self.many_x = vec![[0.0; SIDES]; p.n];
            self.many_y = vec![[0.0; SIDES]; p.tallest];
        }
        let Factors { u, l, swap, inv, many_x: x, many_y: y, .. } = self;
        let b = b.as_chunks_mut::<SIDES>().0;
        // Put `b` in the order of elimination.
        for (x, &i) in x.iter_mut().zip(&p.perm) {
            *x = b[i];
        }
        // Forward with L, block by block.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            let mine = &mut x[at..at + w];
            for (k, &with) in swap[at..at + w].iter().enumerate() {
                mine.swap(k, with);
            }
            // Solve inside the block.
            for i in 1..w {
                let sum = one_sum(&u[i * step..][..i], &mine[..i]);
                subtract(&mut mine[i], sum);
            }
            // Subtract the result from the rows below the block.
            let y = &mut y[..rows.len()];
            sums(y, &l[p.l_at[d]..p.l_at[d + 1]], w, mine);
            for (&i, y) in rows.iter().zip(&*y) {
                subtract(&mut x[i], halves(y));
            }
        }
        // Backward with U, from the last block to the first.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            // Subtract what the later unknowns add.
            if !rows.is_empty() {
                let y = &mut y[..rows.len()];
                for (y, &i) in y.iter_mut().zip(rows) {
                    *y = x[i];
                }
                sub_sums(&mut x[at..at + w], &u[w..], step, y);
            }
            // Solve inside the block, last row first.
            let mine = &mut x[at..at + w];
            for (k, row) in u.chunks_exact(step).enumerate().rev() {
                let sum = one_sum(&row[k + 1..w], &mine[k + 1..]);
                subtract(&mut mine[k], sum);
                scale(&mut mine[k], inv[at + k]);
            }
        }
        // Back to the original order.
        for (x, &i) in x.iter().zip(&p.perm) {
            b[i] = *x;
        }
    }
}

/// A row of eight numbers is two of these.
type Halves = [F64x4; 2];

#[inline(always)]
fn halves(row: &[f64; SIDES]) -> Halves {
    [F64x4::load(row, 0), F64x4::load(row, 4)]
}

#[inline(always)]
fn put_halves(row: &mut [f64; SIDES], [a, b]: Halves) {
    a.store(row, 0);
    b.store(row, 4);
}

#[inline(always)]
fn subtract(from: &mut [f64; SIDES], [a, b]: Halves) {
    let [x, y] = halves(from);
    put_halves(from, [x - a, y - b]);
}

#[inline(always)]
fn scale(row: &mut [f64; SIDES], by: f64) {
    let by = F64x4::splat(by);
    let [x, y] = halves(row);
    put_halves(row, [x * by, y * by]);
}

/// The sum of `a[j]` times row `j` of `x`.
#[inline]
fn one_sum(a: &[f64], x: &[[f64; SIDES]]) -> Halves {
    let mut s0 = F64x4::splat(0.0);
    let mut s1 = s0;
    for (&a, x) in a.iter().zip(x) {
        let v = F64x4::splat(a);
        let [x0, x1] = halves(x);
        s0 = F64x4::fma(v, x0, s0);
        s1 = F64x4::fma(v, x1, s1);
    }
    [s0, s1]
}

/// The same for four rows of `a`, `step` apart.
#[inline]
fn four_sums(a: &[f64], step: usize, x: &[[f64; SIDES]]) -> [Halves; 4] {
    let k = x.len();
    let z = F64x4::splat(0.0);
    let (mut a0, mut a1, mut b0, mut b1) = (z, z, z, z);
    let (mut c0, mut c1, mut d0, mut d1) = (z, z, z, z);
    let [r0, r1, r2, r3] = std::array::from_fn(|i| &a[i * step..][..k]);
    for j in 0..k {
        let [x0, x1] = halves(&x[j]);
        let p = F64x4::splat(r0[j]);
        a0 = F64x4::fma(p, x0, a0);
        a1 = F64x4::fma(p, x1, a1);
        let q = F64x4::splat(r1[j]);
        b0 = F64x4::fma(q, x0, b0);
        b1 = F64x4::fma(q, x1, b1);
        let r = F64x4::splat(r2[j]);
        c0 = F64x4::fma(r, x0, c0);
        c1 = F64x4::fma(r, x1, c1);
        let s = F64x4::splat(r3[j]);
        d0 = F64x4::fma(s, x0, d0);
        d1 = F64x4::fma(s, x1, d1);
    }
    [[a0, a1], [b0, b1], [c0, c1], [d0, d1]]
}

/// `out = A x`. The rows of `a` are `step` apart.
fn sums(out: &mut [[f64; SIDES]], a: &[f64], step: usize, x: &[[f64; SIDES]]) {
    each_sum(out, a, step, x, put_halves);
}

/// `x -= A y`. The rows of `a` are `step` apart.
fn sub_sums(x: &mut [[f64; SIDES]], a: &[f64], step: usize, y: &[[f64; SIDES]]) {
    each_sum(x, a, step, y, subtract);
}

/// Computes `A x`, and gives each row of it to `put`, with the row of `out` that it is for.
#[inline(always)]
fn each_sum(out: &mut [[f64; SIDES]], a: &[f64], step: usize, x: &[[f64; SIDES]], put: impl Fn(&mut [f64; SIDES], Halves)) {
    // Four rows at a time, then the rest.
    let (fours, rest) = out.as_chunks_mut::<4>();
    let done = 4 * fours.len();
    for (i, four) in fours.iter_mut().enumerate() {
        for (row, sum) in four.iter_mut().zip(four_sums(&a[4 * i * step..], step, x)) {
            put(row, sum);
        }
    }
    for (i, row) in rest.iter_mut().enumerate() {
        put(row, one_sum(&a[(done + i) * step..][..x.len()], x));
    }
}
