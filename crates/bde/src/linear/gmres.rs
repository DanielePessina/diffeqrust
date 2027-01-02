//! GMRES: solves `(I - c J) x = b` with products by `J` only, without factors.
//!
//! Each product adds a direction to the space spanned by `b, J b, J J b, ..`, and `x` is the best vector in it:
//! Y. Saad and M. H. Schultz, SIAM Journal on Scientific and Statistical Computing 7 (1986), 856. How to use it in Newton's
//! method, with the norm of the error test and a tolerance that follows from it: P. N. Brown and A. C. Hindmarsh, Applied
//! Mathematics and Computation 31 (1989), 40.
//!
//! The space is the same for `J` as for `I - c J`, so it is built from `J` alone. And `J` is only ever multiplied, so a difference of two `f` can
//! stand for a product, and then nobody has to make `J`: see `JacobianFreeProduct`.
//!
//! The directions are in single precision: they take most of the memory, and reading them takes much of the time. The solution stays as good as
//! asked, as everything it is judged by is in double precision: N. Lindquist, P. Luszczek and J. Dongarra, IEEE Transactions on Parallel and
//! Distributed Systems 33 (2022), 1027.

use crate::linear::systems::{LinearSystem, sorted};
use crate::problem::{OdeProblem, SparsityPattern};
use lu::F64x4;
use std::mem::take;

/// The most directions. A system that needs more is a failure: the caller has something better to do than to restart.
pub(crate) const DIRECTIONS: usize = 30;

/// A round goes on until this part of its right side is left, and not further. Single precision has seven digits, and the closer the solution, the
/// less perpendicular the directions.
const DEEPEST: f64 = 1e-5;

/// If less than this part of a product is new, most of the new direction is rounding, and not perpendicular to the others. Then what lies along them is
/// taken away once more: J. W. Daniel, W. B. Gragg, L. Kaufman and G. W. Stewart, Mathematics of Computation 30 (1976), 772.
const AGAIN: f64 = 0.1;

/// `J` by rows, which makes a product faster than by columns.
#[derive(Clone, Default)]
pub(crate) struct CsrMatrix {
    starts: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
    /// Where each value is in the order by columns.
    from: Vec<u32>,
    /// Where the length of the rows changes, from the first row to the end.
    runs: Vec<usize>,
}

impl CsrMatrix {
    fn new(n: usize, p: &SparsityPattern) -> CsrMatrix {
        let (starts, order) = sorted(&p.rows, n);
        let column_of: Vec<u32> = (0..n).flat_map(|j| p.column(j).map(move |_| j as u32)).collect();
        let columns = order.iter().map(|&e| column_of[e]).collect();
        let from: Vec<u32> = order.iter().map(|&e| e as u32).collect();
        let mut runs: Vec<usize> = (0..n).filter(|&i| i == 0 || starts[i + 1] - starts[i] != starts[i] - starts[i - 1]).collect();
        runs.push(n);
        CsrMatrix { starts, columns, values: vec![0.0; from.len()], from, runs }
    }

    /// Takes over the Jacobian in `l`.
    pub(crate) fn renew(&mut self, l: &LinearSystem) {
        if self.starts.len() != l.n + 1 || self.from.len() != l.jac.len() {
            *self = CsrMatrix::new(l.n, &l.jac_pattern);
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
pub(crate) struct JacobianFreeProduct<'a, P> {
    pub(crate) p: &'a mut P,
    pub(crate) t: f64,
    pub(crate) y: &'a [f64],
    /// `f(t, y)`.
    pub(crate) f: &'a [f64],
    /// Counts the evaluations.
    pub(crate) evals: &'a mut usize,
}

impl<P: OdeProblem> JacobianFreeProduct<'_, P> {
    /// `out = J x`, each number multiplied by its own in `by`. `x` is a direction of GMRES, with length 1 in units of the allowed error.
    fn times(&mut self, x: impl Iterator<Item = f64>, by: &[f64], room: &mut [f64], out: &mut [f64]) {
        // So far that the root mean square of the change is the allowed error: `f` is nearly straight there, and rounding does not show yet.
        let s = (by.len() as f64).sqrt();
        let write = |moved: &mut [f64]| {
            for ((moved, y), x) in moved.iter_mut().zip(self.y).zip(x) {
                *moved = s.mul_add(x, *y);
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
pub(crate) struct GmresCache {
    /// The Jacobian, in one of these.
    jac: CsrMatrix,
    full: Vec<f64>,
    /// The directions, one state after another. They are perpendicular, and have the lengths that they were made with.
    v: Vec<f32>,
    /// What is still to be solved, in units of the allowed error.
    right: Vec<f64>,
    x: Vec<f64>,
    product: Vec<f64>,
    room: Vec<f64>,
    /// One over `error_weights`: the allowed error in each number.
    allowed: Vec<f64>,
    /// The small problem of a round, and the sums of `dots`. They stay here because to clear all of them took longer than what a small model does in them.
    small: HessenbergLeastSquares,
    sums: Vec<[f32; WIDE]>,
    /// How many products were made, and with how many directions each of them was compared, all together.
    pub(crate) products: usize,
    pub(crate) pairs: usize,
}

impl GmresCache {
    /// Makes room for `n` states.
    pub(crate) fn fit(&mut self, n: usize) {
        if self.x.len() != n {
            self.v = vec![0.0; (DIRECTIONS + 1) * n];
            for part in [&mut self.right, &mut self.x, &mut self.product, &mut self.room, &mut self.allowed] {
                *part = vec![0.0; n];
            }
        }
    }

    /// Takes over a new Jacobian.
    pub(crate) fn renew(&mut self, l: &LinearSystem) {
        self.full.clear();
        if l.jac_pattern.is_full() {
            self.full.extend_from_slice(&l.jac);
            return;
        }
        self.jac.renew(l);
    }

    /// Solves `(I / c - J) x = b` in place, until what is left of the right side of `(I - c J) x = c b` is below `enough`. That is measured as the error
    /// of a step is: the root mean square, with each number multiplied by the one in `error_weights`. False if it takes too many directions.
    /// The products are by the Jacobian of `renew`, or with `near` by differences.
    ///
    /// Nearly always one round of directions does it. Where single precision may not be as good as asked, what is left is computed in double
    /// precision, and is the right side of another round.
    pub(crate) fn solve<P: OdeProblem>(
        &mut self,
        mut near: Option<JacobianFreeProduct<'_, P>>,
        c: f64,
        b: &mut [f64],
        error_weights: &[f64],
        enough: f64,
    ) -> bool {
        let enough = enough * (b.len() as f64).sqrt();
        for (i, b) in b.iter_mut().enumerate() {
            self.right[i] = c * error_weights[i] * *b;
            self.allowed[i] = 1.0 / error_weights[i];
            *b = 0.0;
        }
        let mut size = length(&self.right);
        while size > 0.0 && size.is_finite() {
            let Some(left) = self.round(&mut near, c, error_weights, size, enough) else { return false };
            for ((b, x), allowed) in b.iter_mut().zip(&self.x).zip(&self.allowed) {
                *b += x * allowed;
            }
            if left <= enough {
                return true;
            }
            let before = size;
            size = self.what_is_left(&mut near, c, error_weights);
            if size <= enough {
                return true;
            }
            if size > 0.5 * before {
                return false;
            }
        }
        size == 0.0
    }

    /// Puts the best sum of new directions for the right side `right`, which has the length `size`, in `x`. Returns how much may be left of the right
    /// side, with the rounding of single precision. None if it takes too many directions.
    fn round<P: OdeProblem>(
        &mut self,
        near: &mut Option<JacobianFreeProduct<'_, P>>,
        c: f64,
        error_weights: &[f64],
        size: f64,
        enough: f64,
    ) -> Option<f64> {
        for (v, right) in self.v.iter_mut().zip(&self.right) {
            *v = (right / size) as f32;
        }
        let aim = enough.max(DEEPEST * size);
        let mut small = take(&mut self.small);
        small.start(size);
        // One over the length of each direction, and the length of its product.
        let mut by = [1.0; DIRECTIONS + 1];
        let mut long = [0.0; DIRECTIONS];
        while small.left() > aim || small.count == 0 {
            let k = small.count;
            if k == DIRECTIONS {
                return None;
            }
            let along = self.next_direction(near, c, error_weights, &by[..=k]);
            long[k] = along.iter().map(|a| a * a).sum::<f64>().sqrt();
            if !long[k].is_finite() {
                return None;
            }
            small.add(&along);
            // If nothing new is left, the solution is exact.
            if along[k + 1] == 0.0 {
                break;
            }
            by[k + 1] = 1.0 / along[k + 1];
        }
        let much = small.solve();
        self.x.fill(0.0);
        let scaled: [f64; DIRECTIONS + 1] = std::array::from_fn(|j| much[j] * by[j]);
        add_directions(&mut self.x, &self.v, &scaled[..small.count]);
        let rounding: f64 = (0..small.count).map(|j| much[j].abs() * (1.0 + long[j])).sum();
        let left = small.left() + f64::from(f32::EPSILON) * rounding;
        self.small = small;
        Some(left)
    }

    /// Makes one more direction: the product by `c J` of the last one, without what lies along the others. Returns how much lies along each, and
    /// the length of the new one. `by` is one over the length of each.
    fn next_direction<P: OdeProblem>(
        &mut self,
        near: &mut Option<JacobianFreeProduct<'_, P>>,
        c: f64,
        error_weights: &[f64],
        by: &[f64],
    ) -> [f64; DIRECTIONS + 1] {
        let (n, k) = (error_weights.len(), by.len() - 1);
        let last = self.v[k * n..][..n].iter().zip(&self.allowed).map(|(v, allowed)| f64::from(*v) * by[k] * allowed);
        if let Some(near) = near {
            self.products += 1;
            near.times(last, error_weights, &mut self.room, &mut self.product);
        } else {
            for (x, last) in self.x.iter_mut().zip(last) {
                *x = last;
            }
            self.multiply(near, error_weights);
        }
        let mut along = [0.0; DIRECTIONS + 1];
        let (old, new) = self.v.split_at_mut((k + 1) * n);
        let new = &mut new[..n];
        for c in [c, 1.0] {
            self.pairs += k + 1;
            let (mut more, mut back) = ([0.0; DIRECTIONS + 1], [0.0; DIRECTIONS + 1]);
            dots(old, &self.product, c, &mut self.sums, &mut more[..=k]);
            for j in 0..=k {
                more[j] *= by[j];
                along[j] += more[j];
                back[j] = (-more[j] * by[j]) as f32;
            }
            along[k + 1] = without(new, &self.product, c, old, &back[..=k]);
            if along[k + 1] >= AGAIN * length(&along[..=k]) {
                break;
            }
            for (product, new) in self.product.iter_mut().zip(&*new) {
                *product = f64::from(*new);
            }
        }
        along
    }

    /// `product = J x`, each number multiplied by its own in `error_weights`.
    fn multiply<P: OdeProblem>(&mut self, near: &mut Option<JacobianFreeProduct<'_, P>>, error_weights: &[f64]) {
        self.products += 1;
        match near {
            Some(near) => near.times(self.x.iter().copied(), error_weights, &mut self.room, &mut self.product),
            None if self.full.is_empty() => self.jac.times(&self.x, error_weights, &mut self.product),
            None => full_times(&self.full, &self.x, error_weights, &mut self.product),
        }
    }

    /// Takes `(I - c J) x` from the right side, in double precision. Returns the length of what is left.
    fn what_is_left<P: OdeProblem>(&mut self, near: &mut Option<JacobianFreeProduct<'_, P>>, c: f64, error_weights: &[f64]) -> f64 {
        // As long as a direction, which is what a product by differences expects.
        let long = length(&self.x);
        for ((right, x), allowed) in self.right.iter_mut().zip(&mut self.x).zip(&self.allowed) {
            *right -= *x;
            *x *= allowed / long;
        }
        self.multiply(near, error_weights);
        for (right, product) in self.right.iter_mut().zip(&self.product) {
            *right += c * long * product;
        }
        length(&self.right)
    }
}

/// The small least-squares problem of GMRES: which sum of the directions leaves the least. Rotations turn its matrix into a triangle, one
/// column for each direction, and tell on the way how much is left.
#[derive(Clone, Default)]
struct HessenbergLeastSquares {
    count: usize,
    /// Column `k` of the triangle.
    r: Vec<[f64; DIRECTIONS + 1]>,
    turns: [(f64, f64); DIRECTIONS],
    side: [f64; DIRECTIONS + 1],
}

impl HessenbergLeastSquares {
    /// Without directions, where `size` is the length of the right side.
    fn start(&mut self, size: f64) {
        self.count = 0;
        self.r.clear();
        self.side = [0.0; DIRECTIONS + 1];
        self.side[0] = size;
    }

    /// Adds a direction whose product by `c J` lies `along` the directions.
    fn add(&mut self, along: &[f64; DIRECTIONS + 1]) {
        let k = self.count;
        // The column of I - c J.
        let mut r = along.map(|a| -a);
        r[k] += 1.0;
        for (i, &(cos, sin)) in self.turns[..k].iter().enumerate() {
            (r[i], r[i + 1]) = (cos * r[i] + sin * r[i + 1], cos * r[i + 1] - sin * r[i]);
        }
        // One more rotation makes the number below the diagonal zero.
        let long = r[k].hypot(r[k + 1]);
        let (cos, sin) = (r[k] / long, r[k + 1] / long);
        self.turns[k] = (cos, sin);
        r[k] = long;
        self.r.push(r);
        (self.side[k], self.side[k + 1]) = (cos * self.side[k], -sin * self.side[k]);
        self.count += 1;
    }

    /// What is left of the right side.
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

pub(crate) fn length(x: &[f64]) -> f64 {
    let mut sums = [0.0; WIDE];
    let (parts, rest) = x.as_chunks::<WIDE>();
    for x in parts {
        for l in 0..WIDE {
            sums[l] = x[l].mul_add(x[l], sums[l]);
        }
    }
    (sums.iter().sum::<f64>() + rest.iter().map(|v| v * v).sum::<f64>()).sqrt()
}

/// So many numbers at once in the loops below, which keeps the processor busy.
const WIDE: usize = 32;

/// `WIDE` numbers of the product, times `c`, in single precision.
#[inline(always)]
fn thin(product: &[f64], c: f64) -> [f32; WIDE] {
    let product: &[f64; WIDE] = product.try_into().unwrap();
    product.map(|v| (c * v) as f32)
}

/// Puts the products of `c x` and each direction in `v` in `out`, in one pass. `sums` is room to work in.
fn dots(v: &[f32], x: &[f64], c: f64, sums: &mut Vec<[f32; WIDE]>, out: &mut [f64]) {
    let n = x.len();
    sums.clear();
    sums.resize(out.len(), [0.0; WIDE]);
    let whole = n - n % WIDE;
    for i in (0..whole).step_by(WIDE) {
        let x = thin(&x[i..i + WIDE], c);
        for (j, sums) in sums.iter_mut().enumerate() {
            let v: &[f32; WIDE] = v[j * n + i..j * n + i + WIDE].try_into().unwrap();
            for l in 0..WIDE {
                sums[l] = v[l].mul_add(x[l], sums[l]);
            }
        }
    }
    for (j, out) in out.iter_mut().enumerate() {
        *out = sums[j].iter().map(|&s| f64::from(s)).sum();
        for i in whole..n {
            *out += f64::from(v[j * n + i]) * c * x[i];
        }
    }
}

/// `out = c x + sum_j by_j v_j`. Returns its length.
fn without(out: &mut [f32], x: &[f64], c: f64, v: &[f32], by: &[f32]) -> f64 {
    let n = x.len();
    let mut squares = [0.0f32; WIDE];
    let whole = n - n % WIDE;
    for i in (0..whole).step_by(WIDE) {
        let mut a = thin(&x[i..i + WIDE], c);
        for (j, by) in by.iter().enumerate() {
            let v: &[f32; WIDE] = v[j * n + i..j * n + i + WIDE].try_into().unwrap();
            for l in 0..WIDE {
                a[l] = by.mul_add(v[l], a[l]);
            }
        }
        for l in 0..WIDE {
            squares[l] = a[l].mul_add(a[l], squares[l]);
        }
        out[i..i + WIDE].copy_from_slice(&a);
    }
    let mut sum: f64 = squares.iter().map(|&s| f64::from(s)).sum();
    for i in whole..n {
        let a = by.iter().enumerate().fold((c * x[i]) as f32, |a, (j, by)| by.mul_add(v[j * n + i], a));
        out[i] = a;
        sum += f64::from(a) * f64::from(a);
    }
    sum.sqrt()
}

/// `x += sum_j by_j v_j`
fn add_directions(x: &mut [f64], v: &[f32], by: &[f64]) {
    let n = x.len();
    for (part, x) in x.chunks_mut(512).enumerate() {
        for (j, by) in by.iter().enumerate() {
            for (x, v) in x.iter_mut().zip(&v[j * n + part * 512..]) {
                *x = by.mul_add(f64::from(*v), *x);
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/gmres_tests.rs"]
mod tests;
