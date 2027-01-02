//! Loops over whole states.

use crate::options::SolverOptions;
use lu::F64x4;

/// `f::<M, N>(...)`, where `N` is the number of states, if there are few: a loop over five states takes longer to start than to run, and with
/// a number that the compiler knows it needs no loop. `N = 0` stands for all other numbers.
macro_rules! for_size {
    ($n:expr, $f:ident::<$($m:ty),*>($($arg:expr),*)) => {
        match $n {
            1 => $f::<$($m,)* 1>($($arg),*),
            2 => $f::<$($m,)* 2>($($arg),*),
            3 => $f::<$($m,)* 3>($($arg),*),
            4 => $f::<$($m,)* 4>($($arg),*),
            5 => $f::<$($m,)* 5>($($arg),*),
            6 => $f::<$($m,)* 6>($($arg),*),
            7 => $f::<$($m,)* 7>($($arg),*),
            8 => $f::<$($m,)* 8>($($arg),*),
            _ => $f::<$($m,)* 0>($($arg),*),
        }
    };
}
pub(crate) use for_size;

/// `out = base + sum_j c_j k_j`, where `k_j` is the `j`-th state stored in `k`. Skips `c_j = 0`, so that a
/// stage which is not used cannot spoil the sum. If `out` is shorter than a state, only this part is computed.
#[inline]
pub(crate) fn sum_up(out: &mut [f64], base: &[f64], k: &[f64], c: &[f64]) {
    let size = if out.len() == base.len() { base.len() } else { 0 };
    for_size!(size, sum_up_of::<>(out, base, k, c))
}

fn sum_up_of<const N: usize>(out: &mut [f64], base: &[f64], k: &[f64], c: &[f64]) {
    // Few states: stage by stage.
    if N > 0 {
        let mut sums = [0.0; N];
        sums.copy_from_slice(base);
        for (j, &cj) in c.iter().enumerate() {
            if cj != 0.0 {
                let kj = &k[j * N..(j + 1) * N];
                for i in 0..N {
                    sums[i] = cj.mul_add(kj[i], sums[i]);
                }
            }
        }
        out.copy_from_slice(&sums);
        return;
    }
    let n = base.len();
    let count = out.len();
    let mut i = 0;
    // Sixteen numbers at a time.
    while i + 16 <= count {
        let b = &base[i..i + 16];
        let mut a0 = F64x4::load(b, 0);
        let mut a1 = F64x4::load(b, 4);
        let mut a2 = F64x4::load(b, 8);
        let mut a3 = F64x4::load(b, 12);
        for (j, &cj) in c.iter().enumerate() {
            if cj == 0.0 {
                continue;
            }
            let v = F64x4::splat(cj);
            let kj = &k[j * n + i..j * n + i + 16];
            a0 = F64x4::fma(v, F64x4::load(kj, 0), a0);
            a1 = F64x4::fma(v, F64x4::load(kj, 4), a1);
            a2 = F64x4::fma(v, F64x4::load(kj, 8), a2);
            a3 = F64x4::fma(v, F64x4::load(kj, 12), a3);
        }
        let to = &mut out[i..i + 16];
        a0.store(to, 0);
        a1.store(to, 4);
        a2.store(to, 8);
        a3.store(to, 12);
        i += 16;
    }
    // Then four at a time.
    while i + 4 <= count {
        let mut a = F64x4::load(base, i);
        for (j, &cj) in c.iter().enumerate() {
            if cj != 0.0 {
                a = F64x4::fma(F64x4::splat(cj), F64x4::load(k, j * n + i), a);
            }
        }
        a.store(out, i);
        i += 4;
    }
    // Then the last few, one by one.
    while i < count {
        let mut sum = base[i];
        for (j, &cj) in c.iter().enumerate() {
            if cj != 0.0 {
                sum = cj.mul_add(k[j * n + i], sum);
            }
        }
        out[i] = sum;
        i += 1;
    }
}

/// As `sum_up`, only for the numbers `which`, and the same to the last bit.
pub(crate) fn sum_up_some(which: &[usize], out: &mut [f64], base: &[f64], k: &[f64], c: &[f64]) {
    for &i in which {
        let slopes = k[i..].iter().step_by(base.len());
        out[i] = c.iter().zip(slopes).fold(base[i], |sum, (&c, &k)| if c != 0.0 { c.mul_add(k, sum) } else { sum });
    }
}

/// `sum_e values_e x[rows_e]`: a column of a sparse matrix times `x`. Four sums at a time, as an addition can start before the last one is done.
#[inline]
pub(crate) fn column_times(rows: &[usize], values: &[f64], x: &[f64]) -> f64 {
    let mut sums = [0.0; 4];
    let (rows, rows_rest) = rows.as_chunks::<4>();
    let (values, values_rest) = values.as_chunks::<4>();
    for (rows, values) in rows.iter().zip(values) {
        for ((sum, &row), value) in sums.iter_mut().zip(rows).zip(values) {
            *sum = value.mul_add(x[row], *sum);
        }
    }
    for (&row, value) in rows_rest.iter().zip(values_rest) {
        sums[0] = value.mul_add(x[row], sums[0]);
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

/// The larger of two errors. If either is not a number, neither is the result: `max` would return the other one, and a
/// step that went wrong would look good.
#[inline]
pub(crate) fn larger(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() { a } else { b }
}

/// RMS of `x`, each component divided by the error allowed there: `atol + rtol max(|a|, |b|)`.
pub(crate) fn scaled_norm(x: &[f64], a: &[f64], b: &[f64], o: SolverOptions<'_>) -> f64 {
    let n = x.len();
    let (a, b) = (&a[..n], &b[..n]);
    let rtol = F64x4::splat(o.rtol);
    let mut lanes = F64x4::splat(0.0);
    let mut i = 0;
    // Sum of squares, four numbers at a time.
    while i + 4 <= n {
        let u = F64x4::load(a, i);
        let v = F64x4::load(b, i);
        let big = F64x4::max(u.abs(), v.abs());
        let r = F64x4::load(x, i) / F64x4::fma(rtol, big, o.floors(i));
        lanes = F64x4::fma(r, r, lanes);
        i += 4;
    }
    let mut sum = lanes.sum();
    // The numbers that are left.
    while i < n {
        let r = x[i] / (o.floor(i) + o.rtol * a[i].abs().max(b[i].abs()));
        sum += r * r;
        i += 1;
    }
    // Root of the mean.
    (sum / n as f64).sqrt()
}

#[inline]
pub(crate) fn copy(to: &mut [f64], from: &[f64]) {
    to[..from.len()].copy_from_slice(from);
}

/// Looks at all numbers, also behind one that is not finite: a loop that may stop early does one at a time, and this one several.
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    xs.iter().fold(true, |so_far, x| so_far & x.is_finite())
}
