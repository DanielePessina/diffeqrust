//! Solving with one matrix and four, eight or sixteen right sides at once.
//!
//! A single solve waits for memory and for the last addition of each sum. With more right sides the processor has
//! enough independent sums to stay busy, and each number of L and U is loaded once for all of them.

use crate::factor::LuFactors;
use crate::plan::SymbolicLu;
use crate::simd::F64x4;

/// One row of the right sides: `4 Q` numbers.
pub type Row<const Q: usize> = [F64x4; Q];

impl LuFactors {
    /// Puts the solutions of `A x = b` in the place of the `4 Q` right sides: `b[4 Q i + c]` is row `i` of side `c`. `Q` is 1, 2 or 4.
    /// `LuFactors::solve` gives the same but for rounding.
    pub fn solve_many<const Q: usize>(&mut self, p: &SymbolicLu, b: &mut [f64]) {
        assert_eq!(b.len(), 4 * Q * p.n);
        // Eight sums at once keep the processor busy: as many rows of the matrix as make that many.
        if Q > 2 { self.solve_rows::<Q, 2>(p, b) } else { self.solve_rows::<Q, 4>(p, b) }
    }

    /// The same, with `R` rows of the matrix at once.
    fn solve_rows<const Q: usize, const R: usize>(&mut self, p: &SymbolicLu, b: &mut [f64]) {
        // The first time, make room.
        if self.many_x.len() < Q * p.n {
            self.many_x = vec![F64x4::splat(0.0); Q * p.n];
            self.many_y = vec![F64x4::splat(0.0); Q * p.tallest];
        }
        let LuFactors { u, l, swap, inv, many_x, many_y, .. } = self;
        let (x, y) = (&mut many_x.as_chunks_mut::<Q>().0[..p.n], many_y.as_chunks_mut::<Q>().0);
        let b = b.as_chunks_mut::<4>().0.as_chunks_mut::<Q>().0;
        // Put `b` in the order of elimination.
        for (x, &i) in x.iter_mut().zip(&p.perm) {
            *x = std::array::from_fn(|q| F64x4::from_array(&b[i][q]));
        }
        // Forward with L, block by block.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            let (before, below) = x.split_at_mut(at + w);
            let mine = &mut before[at..];
            for (k, &with) in swap[at..at + w].iter().enumerate() {
                mine.swap(k, with);
            }
            // Solve inside the block.
            for i in 1..w {
                let [sum] = sums(&u[i * step..], step, i, |j| &mine[j]);
                subtract(&mut mine[i], sum);
            }
            // Subtract the result from the rows below the block.
            each_sum::<Q, R>(&l[p.l_at[d]..p.l_at[d + 1]], w, rows.len(), w, |j| &mine[j], |i, sum| subtract(&mut below[rows[i] - at - w], sum));
        }
        // Backward with U, from the last block to the first.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            // Subtract what the later unknowns add.
            let (before, below) = x.split_at_mut(at + w);
            let mine = &mut before[at..];
            if w <= R {
                each_sum::<Q, R>(&u[w..], step, w, rows.len(), |j| &below[rows[j] - at - w], |i, sum| subtract(&mut mine[i], sum));
            } else {
                // They are used several times, so put them next to each other.
                for (y, &i) in y.iter_mut().zip(rows) {
                    *y = below[i - at - w];
                }
                each_sum::<Q, R>(&u[w..], step, w, rows.len(), |j| &y[j], |i, sum| subtract(&mut mine[i], sum));
            }
            // Solve inside the block, last row first.
            for (k, row) in u.chunks_exact(step).enumerate().rev() {
                let [sum] = sums(&row[k + 1..w], step, w - k - 1, |j| &mine[k + 1 + j]);
                let by = F64x4::splat(inv[at + k]);
                mine[k] = std::array::from_fn(|q| (mine[k][q] - sum[q]) * by);
            }
        }
        // Back to the original order.
        for (x, &i) in x.iter().zip(&p.perm) {
            for (x, b) in x.iter().zip(&mut b[i]) {
                x.write(b);
            }
        }
    }
}

#[inline(always)]
fn subtract<const Q: usize>(from: &mut Row<Q>, sum: Row<Q>) {
    for (x, sum) in from.iter_mut().zip(sum) {
        *x = *x - sum;
    }
}

/// `A x` for `R` rows of `a`, which are `step` apart and have `width` numbers. `x(j)` is row `j` of `x`.
#[inline(always)]
fn sums<'a, const Q: usize, const R: usize>(a: &[f64], step: usize, width: usize, x: impl Fn(usize) -> &'a Row<Q>) -> [Row<Q>; R] {
    let mut sums = [[F64x4::splat(0.0); Q]; R];
    let a: [&[f64]; R] = std::array::from_fn(|r| &a[r * step..][..width]);
    for j in 0..width {
        let x = x(j);
        for r in 0..R {
            let by = F64x4::splat(a[r][j]);
            for q in 0..Q {
                sums[r][q] = F64x4::fma(by, x[q], sums[r][q]);
            }
        }
    }
    sums
}

/// Computes `A x` for the `count` rows of `a`, and gives each to `put`. The rest is as in `sums`.
#[inline(always)]
fn each_sum<'a, const Q: usize, const R: usize>(
    a: &[f64],
    step: usize,
    count: usize,
    width: usize,
    x: impl Fn(usize) -> &'a Row<Q>,
    mut put: impl FnMut(usize, Row<Q>),
) {
    // `R` rows at a time, then the rest.
    let whole = count - count % R;
    for i in (0..whole).step_by(R) {
        for (r, sum) in sums::<Q, R>(&a[i * step..], step, width, &x).into_iter().enumerate() {
            put(i + r, sum);
        }
    }
    for i in whole..count {
        let [sum] = sums(&a[i * step..], step, width, &x);
        put(i, sum);
    }
}
