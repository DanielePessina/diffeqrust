//! Solving with the transpose of a matrix, from the same factors. Going back through a solve needs this.
//!
//! `Factors::solve` is a chain of simple steps: `x = E3 E2 E1 b`. The transpose is the same chain backwards, each step
//! transposed: `x = E1' E2' E3' b`. L and U are stored by rows, so here a row is added to many unknowns at once,
//! where `solve` sums over a row.

use super::*;

impl Factors {
    /// Puts the solution of `A' x = b` in the place of `b`, where `A'` is the transpose of `A`.
    pub fn solve_transposed(&mut self, p: &Plan, b: &mut [f64]) {
        assert_eq!(b.len(), p.n);
        let Factors { u, l, swap, inv, x, y, .. } = self;
        // Put `b` in the order of elimination.
        for (x, &i) in x.iter_mut().zip(&p.perm) {
            *x = b[i];
        }
        // Forward with the transpose of U, block by block.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let y = &mut y[..rows.len()];
            y.fill(0.0);
            let mine = &mut x[at..at + w];
            for (k, row) in u[p.u_at[d]..p.u_at[d + 1]].chunks_exact(step).enumerate() {
                let v = mine[k] * inv[at + k];
                mine[k] = v;
                // The later unknowns of this block, then what the other blocks get.
                add_row(&mut mine[k + 1..], -v, &row[k + 1..w]);
                add_row(y, -v, &row[w..]);
            }
            for (&i, y) in rows.iter().zip(&*y) {
                x[i] += y;
            }
        }
        // Backward with the transpose of L, from the last block to the first.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            // What the rows below the block add.
            for (&i, l) in rows.iter().zip(l[p.l_at[d]..p.l_at[d + 1]].chunks_exact(w)) {
                let v = x[i];
                add_row(&mut x[at..at + w], -v, l);
            }
            // Inside the block, last row first.
            let u = &u[p.u_at[d]..p.u_at[d + 1]];
            let mine = &mut x[at..at + w];
            for i in (1..w).rev() {
                let v = mine[i];
                add_row(&mut mine[..i], -v, &u[i * step..][..i]);
            }
            // The swaps come last, in the opposite order.
            for (k, &with) in swap[at..at + w].iter().enumerate().rev() {
                mine.swap(k, with);
            }
        }
        // Back to the original order.
        for (&x, &i) in x.iter().zip(&p.perm) {
            b[i] = x;
        }
    }
}

impl Complex {
    /// Puts the solution of `A' x = b` in the place of `b = re + i im`. `A'` is the transpose; nothing is conjugated. The steps are those of
    /// `Factors::solve_transposed`.
    pub fn solve_transposed(&mut self, p: &Plan, re: &mut [f64], im: &mut [f64]) {
        assert!(re.len() == p.n && im.len() == p.n);
        let Factors { u, l, swap, inv, x, y, .. } = &mut self.re;
        let Factors { u: u_im, l: l_im, inv: inv_im, x: x_im, y: y_im, .. } = &mut self.im;
        for (k, &i) in p.perm.iter().enumerate() {
            x[k] = re[i];
            x_im[k] = im[i];
        }
        // Forward with the transpose of U.
        for d in 0..p.blocks {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let u_mine = p.u_at[d]..p.u_at[d + 1];
            let (y, y_im) = (&mut y[..rows.len()], &mut y_im[..rows.len()]);
            y.fill(0.0);
            y_im.fill(0.0);
            let (mine, mine_im) = (&mut x[at..at + w], &mut x_im[at..at + w]);
            for (k, (row, row_im)) in u[u_mine.clone()].chunks_exact(step).zip(u_im[u_mine].chunks_exact(step)).enumerate() {
                let (a, b) = (mine[k], mine_im[k]);
                let v = a * inv[at + k] - b * inv_im[at + k];
                let z = a * inv_im[at + k] + b * inv[at + k];
                mine[k] = v;
                mine_im[k] = z;
                add_complex_row(&mut mine[k + 1..], &mut mine_im[k + 1..], -v, -z, &row[k + 1..w], &row_im[k + 1..w]);
                add_complex_row(y, y_im, -v, -z, &row[w..], &row_im[w..]);
            }
            for ((&i, y), y_im) in rows.iter().zip(&*y).zip(&*y_im) {
                x[i] += y;
                x_im[i] += y_im;
            }
        }
        // Backward with the transpose of L.
        for d in (0..p.blocks).rev() {
            let (at, w, rows) = p.block(d);
            let step = w + rows.len();
            let (u_mine, l_mine) = (p.u_at[d]..p.u_at[d + 1], p.l_at[d]..p.l_at[d + 1]);
            // The rows below the block come after it.
            let (mine, later) = x[at..].split_at_mut(w);
            let (mine_im, later_im) = x_im[at..].split_at_mut(w);
            for ((&i, l), l_im) in rows.iter().zip(l[l_mine.clone()].chunks_exact(w)).zip(l_im[l_mine].chunks_exact(w)) {
                add_complex_row(mine, mine_im, -later[i - at - w], -later_im[i - at - w], l, l_im);
            }
            let (u, u_im) = (&u[u_mine.clone()], &u_im[u_mine]);
            for i in (1..w).rev() {
                let (v, z) = (mine[i], mine_im[i]);
                let row = i * step..i * step + i;
                add_complex_row(&mut mine[..i], &mut mine_im[..i], -v, -z, &u[row.clone()], &u_im[row]);
            }
            for (k, &with) in swap[at..at + w].iter().enumerate().rev() {
                mine.swap(k, with);
                mine_im.swap(k, with);
            }
        }
        for (k, &i) in p.perm.iter().enumerate() {
            re[i] = x[k];
            im[i] = x_im[k];
        }
    }
}

/// `to += by * row`, with complex numbers.
#[inline]
fn add_complex_row(to: &mut [f64], to_im: &mut [f64], by: f64, by_im: f64, row: &[f64], row_im: &[f64]) {
    for (((x, y), a), b) in to.iter_mut().zip(to_im).zip(row).zip(row_im) {
        *x += by * a - by_im * b;
        *y += by * b + by_im * a;
    }
}
