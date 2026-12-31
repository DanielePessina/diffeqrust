//! Four matrices with one pattern, factored at once: each SIMD lane holds one of them.
//!
//! Every number below is four numbers side by side, so nothing is lost to short rows. Rows are never
//! swapped, as the four matrices would want different swaps: `solve` needs a check, or Newton's own.

use super::*;

/// How many matrices a `Batch` takes.
pub const LANES: usize = 4;

/// The same number of each of the four matrices.
type Four = [f64; LANES];

#[derive(Clone)]
pub struct Batch {
    u: Vec<Four>,
    l: Vec<Four>,
    s: Vec<Four>,
    inv: Vec<Four>,
    x: Vec<Four>,
    a: Vec<Four>,
    b: Vec<Four>,
}

impl Batch {
    pub fn new(p: &Plan) -> Batch {
        let zeros = |n: usize| vec![[0.0; LANES]; n];
        Batch {
            u: zeros(p.u_at[p.blocks]),
            l: zeros(p.l_at[p.blocks]),
            s: zeros(p.s_len),
            inv: zeros(p.n),
            x: zeros(p.n),
            a: zeros(PANEL * p.tallest),
            b: zeros(PANEL * p.tallest),
        }
    }

    /// Factors four matrices. Number `e` of matrix `m` is `a[4 e + m]`. For each, false if a pivot is zero or not finite.
    pub fn factor(&mut self, p: &Plan, a: &[f64]) -> [bool; 4] {
        assert_eq!(a.len(), LANES * p.entries);
        let a = a.as_chunks::<LANES>().0;
        for b in 0..p.blocks {
            self.assemble(p, a, b);
            self.eliminate(p, b);
        }
        // A matrix is fine if all its pivots were.
        std::array::from_fn(|m| self.inv.iter().all(|inv| inv[m].is_finite()))
    }

    /// Sets up the front of block `b` from the matrices and from what the children left, as for a single matrix.
    fn assemble(&mut self, p: &Plan, a: &[Four], b: usize) {
        let (_, w, below) = p.block(b);
        let r = below.len();
        let step = w + r;
        let s_mine = p.s_at[b]..p.s_at[b] + r * r;
        // Start from zeros.
        self.u[p.u_at[b]..p.u_at[b + 1]].fill([0.0; LANES]);
        self.l[p.l_at[b]..p.l_at[b + 1]].fill([0.0; LANES]);
        self.s[s_mine.clone()].fill([0.0; LANES]);
        // Put in the entries of the matrices.
        let u_len = self.u.len();
        let entries = p.entry_at[b]..p.entry_at[b + 1];
        for (&from, &to) in p.from[entries.clone()].iter().zip(&p.to[entries]) {
            if to < u_len {
                self.u[to] = a[from];
            } else {
                self.l[to - u_len] = a[from];
            }
        }
        // Add what each child block left.
        let u = &mut self.u[p.u_at[b]..p.u_at[b + 1]];
        let l = &mut self.l[p.l_at[b]..p.l_at[b + 1]];
        for &c in &p.kids[p.kids_at[b]..p.kids_at[b + 1]] {
            let into = &p.into[p.rows_at[c]..p.rows_at[c + 1]];
            let rc = into.len();
            let s_kid = p.s_at[c]..p.s_at[c] + rc * rc;
            let [s, kid] = self.s.get_disjoint_mut([s_mine.clone(), s_kid]).expect("plan keeps a block apart from its children");
            let m = into.iter().take_while(|&&i| i < w).count();
            let (here, on) = into.split_at(m);
            let (kid_here, kid_on) = kid.split_at(m * rc);
            for (&i, row) in here.iter().zip(kid_here.chunks_exact(rc)) {
                lane_scatter(&mut u[i * step..][..step], row, into, 0);
            }
            for (&i, row) in on.iter().zip(kid_on.chunks_exact(rc)) {
                let (to_l, to_s) = row.split_at(m);
                lane_scatter(&mut l[(i - w) * w..][..w], to_l, here, 0);
                lane_scatter(&mut s[(i - w) * r..][..r], to_s, on, w);
            }
        }
    }

    /// Eliminates the columns of block `b`, one panel after another.
    fn eliminate(&mut self, p: &Plan, b: usize) {
        let (col, w, below) = p.block(b);
        let r = below.len();
        let step = w + r;
        let u = &mut self.u[p.u_at[b]..p.u_at[b + 1]];
        let l = &mut self.l[p.l_at[b]..p.l_at[b + 1]];
        let inv = &mut self.inv[col..col + w];
        for k0 in (0..w).step_by(PANEL) {
            let k1 = w.min(k0 + PANEL);
            for k in k0..k1 {
                let (above, rest) = u.split_at_mut((k + 1) * step);
                let pivot = &above[k * step..];
                // One over the pivot, which is taken as it is.
                let one_over = F64x4::splat(1.0) / get(&pivot[k]);
                one_over.write(&mut inv[k]);
                // The rest of the panel: rows up to `k1` whole, the others only its columns.
                for (i, row) in rest.chunks_exact_mut(step).enumerate() {
                    let by = get(&row[k]) * one_over;
                    by.write(&mut row[k]);
                    let end = if k + 1 + i < k1 { step } else { k1 };
                    for (x, v) in row[k + 1..end].iter_mut().zip(&pivot[k + 1..end]) {
                        F64x4::fma(-by, get(v), get(x)).write(x);
                    }
                }
                // The rows below the block.
                for row in l.chunks_exact_mut(w) {
                    let by = get(&row[k]) * one_over;
                    by.write(&mut row[k]);
                    for (x, v) in row[k + 1..k1].iter_mut().zip(&pivot[k + 1..k1]) {
                        (get(x) + -by * get(v)).write(x);
                    }
                }
            }
            // Update the columns after the panel: U, then L.
            if k1 < w {
                // `u` holds both factors and the result, so the factors are copied out first.
                let depth = k1 - k0;
                let n = step - k1;
                let (above, rest) = u.split_at_mut(k1 * step);
                for (to, row) in self.a.chunks_exact_mut(depth).zip(rest.chunks_exact(step)) {
                    to.copy_from_slice(&row[k0..k1]);
                }
                for (to, row) in self.b.chunks_exact_mut(n).zip(above[k0 * step..].chunks_exact(step)) {
                    to.copy_from_slice(&row[k1..]);
                }
                lane_rows(&mut rest[k1..], step, &self.a, depth, &self.b, n, w - k1, depth, n);
                if r > 0 {
                    for (to, row) in self.a.chunks_exact_mut(depth).zip(l.chunks_exact(w)) {
                        to.copy_from_slice(&row[k0..k1]);
                    }
                    lane_rows(&mut l[k1..], w, &self.a, depth, &self.b, n, r, depth, w - k1);
                }
            }
        }
        // What is left for the parent block: subtract L times U.
        lane_rows(&mut self.s[p.s_at[b]..][..r * r], r, l, w, &u[w..], step, r, w, r);
    }

    /// Solves with four right sides, one for each matrix, laid out like the matrices.
    pub fn solve(&mut self, p: &Plan, b: &mut [f64]) {
        assert_eq!(b.len(), LANES * p.n);
        let Batch { u, l, inv, x, .. } = self;
        let b = b.as_chunks_mut::<LANES>().0;
        // Put `b` in the order of elimination.
        for (x, &i) in x.iter_mut().zip(&p.perm) {
            *x = b[i];
        }
        // Forward with L, block by block.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            // Solve inside the block.
            let mine = &mut x[at..at + w];
            for i in 1..w {
                sub_dot(get(&mine[i]), &u[i * step..][..i], &mine[..i]).write(&mut mine[i]);
            }
            // Subtract the result from the rows below the block.
            for (&i, l) in rows.iter().zip(l[p.l_at[d]..p.l_at[d + 1]].chunks_exact(w)) {
                sub_dot(get(&x[i]), l, &x[at..at + w]).write(&mut x[i]);
            }
        }
        // Backward with U, from the last block to the first.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            // Solve inside the block, last row first.
            for (k, row) in u[p.u_at[d]..p.u_at[d + 1]].chunks_exact(step).enumerate().rev() {
                let (inside, later) = row.split_at(w);
                let mut z = sub_dot(get(&x[at + k]), &inside[k + 1..], &x[at + k + 1..at + w]);
                for (u, &i) in later.iter().zip(rows) {
                    z = F64x4::fma(-get(u), get(&x[i]), z);
                }
                (z * get(&inv[at + k])).write(&mut x[at + k]);
            }
        }
        // Back to the original order.
        for (x, &i) in x.iter().zip(&p.perm) {
            b[i] = *x;
        }
    }
}

#[inline(always)]
fn get(a: &Four) -> F64x4 {
    F64x4::from_array(a)
}

/// `x` minus the sum of the products of `a` and `b`.
#[inline(always)]
fn sub_dot(mut x: F64x4, a: &[Four], b: &[Four]) -> F64x4 {
    for (a, b) in a.iter().zip(b) {
        x = F64x4::fma(-get(a), get(b), x);
    }
    x
}

/// Adds each number of a child's row to its place in the parent's, which `into` counts from `start` on.
#[inline]
fn lane_scatter(row: &mut [Four], kid: &[Four], into: &[usize], start: usize) {
    for (x, &i) in kid.iter().zip(into) {
        let to = &mut row[i - start];
        (get(to) + get(x)).write(to);
    }
}

/// `C -= A B`, two rows and four columns at a time. C has `m` rows and `n` columns, A has `k` columns; `cs`, `as_` and
/// `bs` are the distances between rows.
fn lane_rows(c: &mut [Four], cs: usize, a: &[Four], as_: usize, b: &[Four], bs: usize, m: usize, k: usize, n: usize) {
    // The columns that fit in tiles.
    let tiled = n - n % 4;
    let mut i = 0;
    while i + 2 <= m {
        let (c0, c1) = c[i * cs..].split_at_mut(cs);
        let (c0, c1) = (&mut c0[..n], &mut c1[..n]);
        let (a0, a1) = (&a[i * as_..][..k], &a[(i + 1) * as_..][..k]);
        // Tiles of two rows and four columns.
        for j in (0..tiled).step_by(4) {
            let (c0, c1) = (&mut c0[j..j + 4], &mut c1[j..j + 4]);
            let (mut x0, mut x1, mut x2, mut x3) = (get(&c0[0]), get(&c0[1]), get(&c0[2]), get(&c0[3]));
            let (mut y0, mut y1, mut y2, mut y3) = (get(&c1[0]), get(&c1[1]), get(&c1[2]), get(&c1[3]));
            for q in 0..k {
                let v = &b[q * bs + j..][..4];
                let s = -get(&a0[q]);
                let t = -get(&a1[q]);
                let (v0, v1, v2, v3) = (get(&v[0]), get(&v[1]), get(&v[2]), get(&v[3]));
                x0 = F64x4::fma(s, v0, x0);
                x1 = F64x4::fma(s, v1, x1);
                x2 = F64x4::fma(s, v2, x2);
                x3 = F64x4::fma(s, v3, x3);
                y0 = F64x4::fma(t, v0, y0);
                y1 = F64x4::fma(t, v1, y1);
                y2 = F64x4::fma(t, v2, y2);
                y3 = F64x4::fma(t, v3, y3);
            }
            x0.write(&mut c0[0]);
            x1.write(&mut c0[1]);
            x2.write(&mut c0[2]);
            x3.write(&mut c0[3]);
            y0.write(&mut c1[0]);
            y1.write(&mut c1[1]);
            y2.write(&mut c1[2]);
            y3.write(&mut c1[3]);
        }
        // The columns left at the edge.
        lane_row(c0, a0, b, bs, tiled);
        lane_row(c1, a1, b, bs, tiled);
        i += 2;
    }
    // The row left at the edge.
    if i < m {
        lane_row(&mut c[i * cs..][..n], &a[i * as_..][..k], b, bs, 0);
    }
}

/// One row of `C -= A B`, from column `from` on.
#[inline(always)]
fn lane_row(c: &mut [Four], a: &[Four], b: &[Four], bs: usize, from: usize) {
    for z in from..c.len() {
        let mut x = get(&c[z]);
        for (q, a) in a.iter().enumerate() {
            x = F64x4::fma(-get(a), get(&b[q * bs + z]), x);
        }
        x.write(&mut c[z]);
    }
}
