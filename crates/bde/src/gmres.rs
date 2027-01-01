//! GMRES: solves `(I - c J) x = b` with products by `J` only, without factors.
//!
//! Each product adds a direction to the space spanned by `b, J b, J J b, ..`, and `x` is the best vector in it:
//! Y. Saad and M. H. Schultz, SIAM Journal on Scientific and Statistical Computing 7 (1986), 856. How to use it in Newton's
//! method, with the norm of the error test and a tolerance that follows from it: P. N. Brown and A. C. Hindmarsh, Applied
//! Mathematics and Computation 31 (1989), 40.
//!
//! The space is the same for `J` as for `I - c J`, so it is built from `J` alone. And `J` is only ever multiplied, so a difference of two `f` can
//! stand for a product, and then nobody has to make `J`: see `Near`.

use super::*;

/// The most directions. A system that needs more is a failure: the caller has something better to do than to restart.
pub(crate) const DIRECTIONS: usize = 30;

/// `J` by rows, which makes a product faster than by columns.
#[derive(Clone, Default)]
pub(crate) struct ByRows {
    starts: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
    /// Where each value is in the order by columns.
    from: Vec<u32>,
    /// Where the length of the rows changes, from the first row to the end.
    runs: Vec<usize>,
}

impl ByRows {
    fn new(n: usize, p: &Pattern) -> ByRows {
        let mut starts = vec![0; n + 1];
        for &r in &p.rows {
            starts[r + 1] += 1;
        }
        for i in 0..n {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut columns = vec![0; p.rows.len()];
        let mut from = columns.clone();
        for j in 0..n {
            for e in p.column(j) {
                let at = &mut next[p.rows[e]];
                columns[*at] = j as u32;
                from[*at] = e as u32;
                *at += 1;
            }
        }
        let mut runs: Vec<usize> = (0..n).filter(|&i| i == 0 || starts[i + 1] - starts[i] != starts[i] - starts[i - 1]).collect();
        runs.push(n);
        ByRows { starts, columns, values: vec![0.0; from.len()], from, runs }
    }

    /// Takes over the Jacobian in `l`.
    pub(crate) fn renew(&mut self, l: &Linear) {
        if self.starts.len() != l.n + 1 || self.from.len() != l.jac.len() {
            *self = ByRows::new(l.n, &l.model);
        }
        for (v, &e) in self.values.iter_mut().zip(&self.from) {
            *v = l.jac[e as usize];
        }
    }

    /// `out = J x` for `4 Q` columns side by side. Each row is summed up in registers.
    pub(crate) fn times_many<const Q: usize>(&self, x: &[lu::Row<Q>], out: &mut [[[f64; 4]; Q]]) {
        for (ends, out) in self.starts.windows(2).zip(out) {
            let row = ends[0]..ends[1];
            let mut sums = [F64x4::splat(0.0); Q];
            for (&j, &v) in self.columns[row.clone()].iter().zip(&self.values[row]) {
                let (v, x) = (F64x4::splat(v), &x[j as usize]);
                for q in 0..Q {
                    sums[q] = F64x4::fma(v, x[q], sums[q]);
                }
            }
            for (sum, out) in sums.iter().zip(out) {
                sum.write(out);
            }
        }
    }

    /// `out = J x`, each row multiplied by its number in `by`.
    fn times(&self, x: &[f64], by: &[f64], out: &mut [f64]) {
        for run in self.runs.windows(2) {
            let rows = run[0]..run[1];
            let from = self.starts[rows.start];
            let all = from..self.starts[rows.end];
            let part = Run { columns: &self.columns[all.clone()], values: &self.values[all], by: &by[rows.clone()] };
            let out = &mut out[rows.clone()];
            // On a grid all rows have one of these lengths. That the compiler knows it made cahn_hilliard a fifth faster.
            match self.starts[rows.start + 1] - from {
                1 => part.times::<1>(x, out),
                2 => part.times::<2>(x, out),
                3 => part.times::<3>(x, out),
                4 => part.times::<4>(x, out),
                5 => part.times::<5>(x, out),
                6 => part.times::<6>(x, out),
                7 => part.times::<7>(x, out),
                8 => part.times::<8>(x, out),
                9 => part.times::<9>(x, out),
                13 => part.times::<13>(x, out),
                length => part.times_long(length, x, out),
            }
        }
    }
}

/// Rows of one length, next to each other.
struct Run<'a> {
    columns: &'a [u32],
    values: &'a [f64],
    by: &'a [f64],
}

impl Run<'_> {
    fn times<const LENGTH: usize>(&self, x: &[f64], out: &mut [f64]) {
        let (columns, _) = self.columns.as_chunks::<LENGTH>();
        let (values, _) = self.values.as_chunks::<LENGTH>();
        for (((columns, values), by), out) in columns.iter().zip(values).zip(self.by).zip(out) {
            let mut sums = [0.0; 2];
            for k in 0..LENGTH {
                sums[k % 2] = values[k].mul_add(x[columns[k] as usize], sums[k % 2]);
            }
            *out = (sums[0] + sums[1]) * by;
        }
    }

    /// Four sums at a time, as in `column_times`.
    fn times_long(&self, length: usize, x: &[f64], out: &mut [f64]) {
        if length == 0 {
            out.fill(0.0);
            return;
        }
        for (((columns, values), by), out) in self.columns.chunks_exact(length).zip(self.values.chunks_exact(length)).zip(self.by).zip(out) {
            let mut sums = [0.0; 4];
            let (columns, columns_rest) = columns.as_chunks::<4>();
            let (values, values_rest) = values.as_chunks::<4>();
            for (columns, values) in columns.iter().zip(values) {
                for k in 0..4 {
                    sums[k] = values[k].mul_add(x[columns[k] as usize], sums[k]);
                }
            }
            for (&j, v) in columns_rest.iter().zip(values_rest) {
                sums[0] = v.mul_add(x[j as usize], sums[0]);
            }
            *out = ((sums[0] + sums[1]) + (sums[2] + sums[3])) * by;
        }
    }
}

/// `out = J x` for a full `J`, column after column, each row multiplied by its number in `by`. Without indices to read, that is more than twice as fast.
fn full_times(jac: &[f64], x: &[f64], by: &[f64], out: &mut [f64]) {
    let n = x.len();
    out.fill(0.0);
    // Four columns at a time, so that `out` is read and written less often.
    let whole = n - n % 4;
    for (columns, x) in jac.chunks_exact(4 * n).zip(x.as_chunks::<4>().0) {
        let (a, rest) = columns.split_at(n);
        let (b, rest) = rest.split_at(n);
        let (c, d) = rest.split_at(n);
        for ((((out, a), b), c), d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            *out = d.mul_add(x[3], c.mul_add(x[2], b.mul_add(x[1], a.mul_add(x[0], *out))));
        }
    }
    for (column, x) in jac[whole * n..].chunks_exact(n).zip(&x[whole..]) {
        for (out, a) in out.iter_mut().zip(column) {
            *out = a.mul_add(*x, *out);
        }
    }
    for (out, by) in out.iter_mut().zip(by) {
        *out *= by;
    }
}

/// The model near a state, for products by its `J` without a Jacobian: `J x` is about `(f(y + s x) - f(y)) / s`.
///
/// Source: Brown and Hindmarsh, as above. SUNDIALS does the same, also with a change as large as the allowed error: `cvLsDQJtimes` in
/// src/cvodes/cvodes_ls.c of CVODE 7.9.0, BSD-3-Clause, https://github.com/LLNL/sundials. The idea is theirs, the code is ours.
pub(crate) struct Near<'a, P> {
    pub(crate) p: &'a mut P,
    pub(crate) t: f64,
    pub(crate) y: &'a [f64],
    /// `f(t, y)`.
    pub(crate) f: &'a [f64],
    /// Counts the evaluations.
    pub(crate) evals: &'a mut usize,
}

impl<P: Problem> Near<'_, P> {
    /// `out = J x`, each number multiplied by its own in `by`. `x` is a direction of GMRES, with length 1 in units of the allowed error.
    fn times(&mut self, x: &[f64], by: &[f64], room: &mut [f64], out: &mut [f64]) {
        // So far that the root mean square of the change is the allowed error: `f` is nearly straight there, and rounding does not show yet.
        let s = (x.len() as f64).sqrt();
        let write = |moved: &mut [f64]| {
            for ((moved, y), x) in moved.iter_mut().zip(self.y).zip(x) {
                *moved = s.mul_add(*x, *y);
            }
        };
        self.p.rhs_of(self.t, room, write, out);
        *self.evals += 1;
        for ((out, f), by) in out.iter_mut().zip(self.f).zip(by) {
            *out = (*out - f) * by / s;
        }
    }
}

/// The memory of GMRES for one model.
#[derive(Clone, Default)]
pub(crate) struct Gmres {
    /// The Jacobian, in one of these.
    jac: ByRows,
    full: Vec<f64>,
    /// The directions, one state after another. They have length 1 and are perpendicular.
    v: Vec<f64>,
    x: Vec<f64>,
    product: Vec<f64>,
    room: Vec<f64>,
    /// One over `per`: the allowed error in each number.
    allowed: Vec<f64>,
    /// How many products were made, and with how many directions each of them was compared, all together.
    pub(crate) products: usize,
    pub(crate) pairs: usize,
}

impl Gmres {
    /// Makes room for `n` states.
    pub(crate) fn fit(&mut self, n: usize) {
        if self.x.len() != n {
            self.v = vec![0.0; (DIRECTIONS + 1) * n];
            for part in [&mut self.x, &mut self.product, &mut self.room, &mut self.allowed] {
                *part = vec![0.0; n];
            }
        }
    }

    /// Takes over a new Jacobian.
    pub(crate) fn renew(&mut self, l: &Linear) {
        self.full.clear();
        if l.model.is_full() {
            self.full.extend_from_slice(&l.jac);
            return;
        }
        self.jac.renew(l);
    }

    /// Solves `(I / c - J) x = b` in place, until what is left of the right side of `(I - c J) x = c b` is below `enough`. That is measured as the error
    /// of a step is: the root mean square, with each number multiplied by the one in `per`. False if it takes too many directions.
    /// The products are by the Jacobian of `renew`, or with `near` by differences.
    pub(crate) fn solve<P: Problem>(&mut self, mut near: Option<Near<'_, P>>, c: f64, b: &mut [f64], per: &[f64], enough: f64) -> bool {
        let n = b.len();
        let enough = enough * (n as f64).sqrt();
        // The first direction is the right side, in units of the allowed error.
        for i in 0..n {
            self.v[i] = c * per[i] * b[i];
            self.allowed[i] = 1.0 / per[i];
        }
        let size = length(&self.v[..n]);
        if size == 0.0 || !size.is_finite() {
            b.fill(0.0);
            return size == 0.0;
        }
        stretch(&mut self.v[..n], 1.0 / size);
        let mut small = Small::new(size);
        let mut good = false;
        while !good && small.count < DIRECTIONS {
            let k = small.count;
            // The next direction: the product by J of the last one, without what lies along the others.
            for i in 0..n {
                self.x[i] = self.v[k * n + i] * self.allowed[i];
            }
            match &mut near {
                Some(near) => near.times(&self.x, per, &mut self.room, &mut self.product),
                None if self.full.is_empty() => self.jac.times(&self.x, per, &mut self.product),
                None => full_times(&self.full, &self.x, per, &mut self.product),
            }
            self.products += 1;
            self.pairs += k + 1;
            let mut along = [0.0; DIRECTIONS + 1];
            dots(&self.v, &self.product, &mut along[..=k]);
            let back = along.map(|a| -a);
            let (old, new) = self.v.split_at_mut((k + 1) * n);
            sum_up(&mut new[..n], &self.product, old, &back[..=k]);
            let left = length(&new[..n]);
            along[k + 1] = left;
            good = small.add(c, &along) <= enough;
            // If nothing new is left, the solution is exact, and `good`. If it is no number, more directions do not help.
            if left == 0.0 || !left.is_finite() {
                break;
            }
            stretch(&mut new[..n], 1.0 / left);
        }
        // The best sum of the directions, back in the units of the state.
        self.x.fill(0.0);
        sum_up(b, &self.x, &self.v, &small.solve()[..small.count]);
        for i in 0..n {
            b[i] *= self.allowed[i];
        }
        good
    }
}

/// The small least-squares problem of GMRES: which sum of the directions leaves the least. Rotations turn its matrix into a triangle, one
/// column for each direction, and tell on the way how much is left.
struct Small {
    count: usize,
    /// Column `k` of the triangle.
    r: [[f64; DIRECTIONS + 1]; DIRECTIONS],
    turns: [(f64, f64); DIRECTIONS],
    side: [f64; DIRECTIONS + 1],
}

impl Small {
    fn new(size: f64) -> Small {
        let mut side = [0.0; DIRECTIONS + 1];
        side[0] = size;
        Small { count: 0, r: [[0.0; DIRECTIONS + 1]; DIRECTIONS], turns: [(1.0, 0.0); DIRECTIONS], side }
    }

    /// Adds a direction whose product by `J` lies `along` the directions. Returns what is left of the right side.
    fn add(&mut self, c: f64, along: &[f64; DIRECTIONS + 1]) -> f64 {
        let k = self.count;
        // The column of I - c J.
        let mut r = along.map(|a| -c * a);
        r[k] += 1.0;
        for (i, &(cos, sin)) in self.turns[..k].iter().enumerate() {
            (r[i], r[i + 1]) = (cos * r[i] + sin * r[i + 1], cos * r[i + 1] - sin * r[i]);
        }
        // One more rotation makes the number below the diagonal zero.
        let long = r[k].hypot(r[k + 1]);
        let (cos, sin) = (r[k] / long, r[k + 1] / long);
        self.turns[k] = (cos, sin);
        r[k] = long;
        self.r[k] = r;
        (self.side[k], self.side[k + 1]) = (cos * self.side[k], -sin * self.side[k]);
        self.count += 1;
        self.left()
    }

    fn left(&self) -> f64 {
        self.side[self.count].abs()
    }

    /// How much of each direction the solution has.
    fn solve(&self) -> [f64; DIRECTIONS + 1] {
        let mut x = self.side;
        for k in (0..self.count).rev() {
            x[k] /= self.r[k][k];
            for i in 0..k {
                x[i] -= self.r[k][i] * x[k];
            }
        }
        x
    }
}

fn length(x: &[f64]) -> f64 {
    let mut square = [0.0];
    dots(x, x, &mut square);
    square[0].sqrt()
}

fn stretch(x: &mut [f64], by: f64) {
    for v in x {
        *v *= by;
    }
}

/// Puts the product of `x` and each state in `k` in `out`, in one pass.
fn dots(k: &[f64], x: &[f64], out: &mut [f64]) {
    let n = x.len();
    let mut sums = [[F64x4::splat(0.0); 4]; DIRECTIONS + 1];
    let whole = n - n % 16;
    for i in (0..whole).step_by(16) {
        let part = &x[i..i + 16];
        let x4: [F64x4; 4] = std::array::from_fn(|l| F64x4::load(part, 4 * l));
        for (j, sums) in sums[..out.len()].iter_mut().enumerate() {
            let kj = &k[j * n + i..j * n + i + 16];
            for (l, sum) in sums.iter_mut().enumerate() {
                *sum = F64x4::fma(F64x4::load(kj, 4 * l), x4[l], *sum);
            }
        }
    }
    for (j, out) in out.iter_mut().enumerate() {
        let [a, b, c, d] = sums[j];
        *out = ((a + b) + (c + d)).sum();
        for i in whole..n {
            *out += k[j * n + i] * x[i];
        }
    }
}

#[cfg(test)]
#[path = "gmres_tests.rs"]
mod tests;
