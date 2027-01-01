//! Dense kernels: `C -= A B` on matrices stored row after row.
//! For large products, A and B are first copied ("packed") into the order in which they are read: that is faster.

use crate::simd::F64x4;

/// Rows and columns that the kernel computes at once, and the depth of a packed product.
pub(crate) const TALL: usize = 4;
pub(crate) const BROAD: usize = 12;
pub(crate) const DEPTH: usize = 128;

/// Copies `m` rows of `k` numbers, `step` apart, into strips of four rows, column after column.
pub(crate) fn pack_a(out: &mut [f64], a: &[f64], step: usize, m: usize, k: usize) {
    for (i, strip) in (0..m).step_by(TALL).zip(out.chunks_exact_mut(TALL * k)) {
        let strip = &mut strip.as_chunks_mut::<TALL>().0[..k];
        if i + TALL <= m {
            // Four full rows.
            let [r0, r1, r2, r3] = std::array::from_fn(|x| &a[(i + x) * step..][..k]);
            for q in 0..k {
                strip[q] = [r0[q], r1[q], r2[q], r3[q]];
            }
        } else {
            // The last rows, filled up with zeros.
            for q in 0..k {
                strip[q] = std::array::from_fn(|x| if i + x < m { a[(i + x) * step + q] } else { 0.0 });
            }
        }
    }
}

/// Copies `k` rows of `n` numbers, `step` apart, into strips of twelve columns, row after row.
pub(crate) fn pack_b(out: &mut [f64], b: &[f64], step: usize, k: usize, n: usize) {
    for (j, strip) in (0..n).step_by(BROAD).zip(out.chunks_exact_mut(BROAD * k)) {
        let have = BROAD.min(n - j);
        for (q, to) in strip.as_chunks_mut::<BROAD>().0.iter_mut().enumerate() {
            let from = &b[q * step + j..][..have];
            // Twelve full columns, or the last ones filled up with zeros.
            if let Ok(full) = from.try_into() {
                *to = full;
            } else {
                to[..have].copy_from_slice(from);
                to[have..].fill(0.0);
            }
        }
    }
}

/// `C -= A B` for packed `A` (`m` by `k`) and `B` (`k` by `n`). The rows of C are `step` apart.
pub(crate) fn sub_packed(c: &mut [f64], step: usize, pa: &[f64], pb: &[f64], m: usize, k: usize, n: usize) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // A part of A that stays in the first-level cache next to a strip of B.
    for i0 in (0..m).step_by(48) {
        let i1 = m.min(i0 + 48);
        // One strip of B after another.
        for j in (0..n).step_by(BROAD) {
            let strip = &pb[j * k..(j + BROAD) * k];
            // One tile of C after another. At the edges, only part of a tile counts.
            for i in (i0..i1).step_by(TALL) {
                let a = &pa[i * k..(i + TALL) * k];
                if i + TALL <= m && j + BROAD <= n {
                    tile(&mut c[i * step + j..], step, a, strip);
                } else {
                    let mut edge = [0.0; TALL * BROAD];
                    tile(&mut edge, BROAD, a, strip);
                    let wide = BROAD.min(n - j);
                    for (y, row) in edge.as_chunks::<BROAD>().0.iter().take(m - i).enumerate() {
                        for (to, x) in c[(i + y) * step + j..][..wide].iter_mut().zip(row) {
                            *to += x;
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn row_sub(r: &mut [f64], x: F64x4, y: F64x4, z: F64x4) {
    let r = &mut r[..BROAD];
    (F64x4::load(r, 0) - x).store(r, 0);
    (F64x4::load(r, 4) - y).store(r, 4);
    (F64x4::load(r, 8) - z).store(r, 8);
}

/// Four rows and twelve columns of `C -= A B`.
fn tile(c: &mut [f64], step: usize, pa: &[f64], pb: &[f64]) {
    // The sums for the tile: `a`, `b`, `c` and `d` are its rows.
    let z = F64x4::splat(0.0);
    let (mut a0, mut a1, mut a2) = (z, z, z);
    let (mut b0, mut b1, mut b2) = (z, z, z);
    let (mut c0, mut c1, mut c2) = (z, z, z);
    let (mut d0, mut d1, mut d2) = (z, z, z);
    // Add up the products.
    for (l, v) in pa.as_chunks::<TALL>().0.iter().zip(pb.as_chunks::<BROAD>().0) {
        let x0 = F64x4::load(v, 0);
        let x1 = F64x4::load(v, 4);
        let x2 = F64x4::load(v, 8);
        let r0 = F64x4::splat(l[0]);
        a0 = F64x4::fma(r0, x0, a0);
        a1 = F64x4::fma(r0, x1, a1);
        a2 = F64x4::fma(r0, x2, a2);
        let r1 = F64x4::splat(l[1]);
        b0 = F64x4::fma(r1, x0, b0);
        b1 = F64x4::fma(r1, x1, b1);
        b2 = F64x4::fma(r1, x2, b2);
        let r2 = F64x4::splat(l[2]);
        c0 = F64x4::fma(r2, x0, c0);
        c1 = F64x4::fma(r2, x1, c1);
        c2 = F64x4::fma(r2, x2, c2);
        let r3 = F64x4::splat(l[3]);
        d0 = F64x4::fma(r3, x0, d0);
        d1 = F64x4::fma(r3, x1, d1);
        d2 = F64x4::fma(r3, x2, d2);
    }
    // Subtract the sums from C.
    row_sub(c, a0, a1, a2);
    row_sub(&mut c[step..], b0, b1, b2);
    row_sub(&mut c[2 * step..], c0, c1, c2);
    row_sub(&mut c[3 * step..], d0, d1, d2);
}

/// `C -= A B` without packing, for products with few inner terms. The rows of A have `k` numbers, those of C and B
/// have `n`; `c_step`, `a_step` and `b_step` are the distances between rows.
pub(crate) fn sub_small(c: &mut [f64], c_step: usize, a: &[f64], a_step: usize, b: &[f64], b_step: usize, m: usize, k: usize, n: usize) {
    for i in 0..m {
        sub_row(&mut c[i * c_step..][..n], &a[i * a_step..][..k], b, b_step);
    }
}

/// `row -= l B`
#[inline]
fn sub_row(row: &mut [f64], l: &[f64], b: &[f64], b_step: usize) {
    let n = row.len();
    // Four rows of B at a time.
    let (fours, rest) = l.as_chunks::<4>();
    for (q, l) in fours.iter().enumerate() {
        let [b0, b1, b2, b3] = std::array::from_fn(|x| &b[(4 * q + x) * b_step..][..n]);
        let [s0, s1, s2, s3] = l.map(|x| -x);
        let [v0, v1, v2, v3] = [s0, s1, s2, s3].map(F64x4::splat);
        let mut j = 0;
        while j + 4 <= n {
            let mut x = F64x4::fma(v0, F64x4::load(b0, j), F64x4::load(row, j));
            x = F64x4::fma(v1, F64x4::load(b1, j), x);
            x = F64x4::fma(v2, F64x4::load(b2, j), x);
            x = F64x4::fma(v3, F64x4::load(b3, j), x);
            x.store(row, j);
            j += 4;
        }
        while j < n {
            row[j] += s0 * b0[j] + s1 * b1[j] + s2 * b2[j] + s3 * b3[j];
            j += 1;
        }
    }
    // The rows that are left.
    for (q, l) in rest.iter().enumerate() {
        add_row(row, -l, &b[(4 * fours.len() + q) * b_step..][..n]);
    }
}

/// `to -= by[0] rows[0] + ... + by[3] rows[3]`. Faster than one row after the other, as `to` is read and written only once.
#[inline]
pub(crate) fn subtract_rows(to: &mut [f64], by: [f64; 4], rows: [&[f64]; 4]) {
    let rows = rows.map(|row| &row[..to.len()]);
    let by = by.map(|v| -v);
    let v = by.map(F64x4::splat);
    let parts = rows.map(|row| row.as_chunks::<4>().0);
    let (to, to_rest) = to.as_chunks_mut::<4>();
    let done = 4 * to.len();
    for (i, y) in to.iter_mut().enumerate() {
        let sum = (0..4).fold(F64x4::from_array(y), |sum, k| F64x4::fma(v[k], F64x4::from_array(&parts[k][i]), sum));
        sum.write(y);
    }
    for (i, y) in to_rest.iter_mut().enumerate() {
        *y = (0..4).fold(*y, |sum, k| by[k].mul_add(rows[k][done + i], sum));
    }
}

/// `to += by * row`.
#[inline(always)]
pub(crate) fn add_row(to: &mut [f64], by: f64, row: &[f64]) {
    let v = F64x4::splat(by);
    // Four numbers at a time, then the rest.
    let (to, to_rest) = to.as_chunks_mut::<4>();
    let (row, row_rest) = row.as_chunks::<4>();
    for (y, x) in to.iter_mut().zip(row) {
        F64x4::fma(v, F64x4::from_array(x), F64x4::from_array(y)).write(y);
    }
    for (y, x) in to_rest.iter_mut().zip(row_rest) {
        *y = by.mul_add(*x, *y);
    }
}
