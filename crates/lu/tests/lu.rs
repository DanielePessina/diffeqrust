use lu::*;

/// A sparse matrix made from a seed: about `per` entries a column, and `strong` on the diagonal.
struct Made {
    starts: Vec<usize>,
    rows: Vec<usize>,
    vals: Vec<f64>,
}

fn random(n: usize, per: usize, strong: f64, seed: usize) -> Made {
    let mut m = Made { starts: vec![0], rows: vec![], vals: vec![] };
    let mut state = seed as u64;
    for j in 0..n {
        let mut has = vec![false; n];
        has[j] = true;
        for _ in 0..per {
            state = next(state);
            has[(state >> 20) as usize % n] = true;
        }
        for i in 0..n {
            if !has[i] {
                continue;
            }
            state = next(state);
            m.rows.push(i);
            m.vals.push(((state >> 12) % 2001) as f64 / 1000.0 - 1.0 + if i == j { strong } else { 0.0 });
        }
        m.starts.push(m.rows.len());
    }
    m
}

fn next(x: u64) -> u64 {
    x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
}

fn natural(n: usize) -> Vec<usize> {
    (0..n).collect()
}

/// Largest entry of `b - A x`, for the `x` that the factors give.
fn residual(n: usize, m: &Made, order: &[usize]) -> f64 {
    let p = plan(n, &m.starts, &m.rows, order);
    let mut f = LuFactors::new(&p);
    // Twice, as the second time meets the numbers of the first.
    assert!(f.factor(&p, &m.vals));
    assert!(f.factor(&p, &m.vals));
    let right: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let mut x = right.clone();
    f.solve(&p, &mut x);
    let mut b = right.clone();
    for j in 0..n {
        for k in m.starts[j]..m.starts[j + 1] {
            b[m.rows[k]] -= m.vals[k] * x[j];
        }
    }
    let mut worst = b.iter().fold(0.0, |worst: f64, e| worst.max(e.abs()));
    // The transpose: row `j` of it is column `j` of the matrix.
    let mut back = right.clone();
    f.solve_transposed(&p, &mut back);
    for j in 0..n {
        let mut off = right[j];
        for k in m.starts[j]..m.starts[j + 1] {
            off -= m.vals[k] * back[m.rows[k]];
        }
        worst = worst.max(off.abs());
    }
    worst
        .max(error_of_many::<1>(&p, &mut f, &right, &x))
        .max(error_of_many::<2>(&p, &mut f, &right, &x))
        .max(error_of_many::<4>(&p, &mut f, &right, &x))
}

/// `4 Q` at once: the same right side, times 1, 2, 3 and so on.
fn error_of_many<const Q: usize>(p: &SymbolicLu, f: &mut LuFactors, right: &[f64], x: &[f64]) -> f64 {
    let mut many: Vec<f64> = right.iter().flat_map(|b| (1..=4 * Q).map(move |c| c as f64 * b)).collect();
    f.solve_many::<Q>(p, &mut many);
    many.iter().enumerate().fold(0.0, |worst, (at, v)| worst.max((v / (at % (4 * Q) + 1) as f64 - x[at / (4 * Q)]).abs()))
}

#[test]
fn solves_sparse_matrices_of_many_sizes_and_densities() {
    for n in [1, 2, 3, 5, 13, 40, 150] {
        for per in [0, 1, 2, 5] {
            for seed in 1..4 {
                let m = random(n, per, 8.0, seed * 7919 + n);
                assert!(residual(n, &m, &natural(n)) < 1e-11);
            }
        }
    }
}

#[test]
fn a_dense_matrix_needs_swaps_and_more_than_one_panel() {
    // With one block, swapping inside the block is ordinary partial pivoting.
    for n in [31, 32, 33, 64, 131, 200] {
        let m = random(n, 40 * n, 0.0, n);
        assert_eq!(m.rows.len(), n * n);
        assert!(residual(n, &m, &natural(n)) < 1e-8);
    }
}

#[test]
fn the_rows_of_a_dense_matrix_may_come_in_any_order() {
    let n = 64;
    let mut m = random(n, 40 * n, 0.0, n);
    for column in 0..n {
        m.rows[column * n..(column + 1) * n].reverse();
        m.vals[column * n..(column + 1) * n].reverse();
    }
    assert!(residual(n, &m, &natural(n)) < 1e-8);
}

#[test]
fn any_order_of_elimination_gives_the_solution() {
    let n = 90;
    let m = random(n, 3, 8.0, 5);
    let mut order = natural(n);
    let mut state = 99;
    for i in 1..n {
        state = next(state);
        order.swap(i, (state >> 20) as usize % (i + 1));
    }
    assert!(residual(n, &m, &order) < 1e-11);
}

#[test]
fn a_singular_matrix_is_refused() {
    let p = plan(2, &[0, 2, 4], &[0, 1, 0, 1], &[0, 1]);
    let mut f = LuFactors::new(&p);
    assert!(!f.factor(&p, &[1.0, 2.0, 2.0, 4.0]));
    assert!(!f.factor(&p, &[f64::NAN, 2.0, 2.0, 4.0]));
}

#[test]
fn a_batch_gives_what_four_single_factorisations_give() {
    for n in [1, 4, 30, 121] {
        for per in [1, 3, 200] {
            let m = random(n, per, 3.0 * (per + 2) as f64, n + per);
            let p = plan(n, &m.starts, &m.rows, &natural(n));
            // Four different matrices and right sides.
            let value = |e: usize, k: usize| m.vals[e] * (1.0 + (k * (e % 5)) as f64 / 40.0);
            let a: Vec<f64> = (0..LANES * m.vals.len()).map(|i| value(i / LANES, i % LANES)).collect();
            let b: Vec<f64> = (0..LANES * n).map(|i| 1.0 + (i % 11) as f64).collect();
            let mut x = b.clone();
            let mut batch = BatchedLuFactors::new(&p);
            assert_eq!(batch.factor(&p, &a), [true; 4]);
            batch.solve(&p, &mut x);
            let mut single = LuFactors::new(&p);
            for k in 0..LANES {
                let lane = |all: &[f64]| -> Vec<f64> { all.iter().skip(k).step_by(LANES).copied().collect() };
                let mut y = lane(&b);
                assert!(single.factor(&p, &lane(&a)));
                single.solve(&p, &mut y);
                assert!(y.iter().zip(lane(&x)).all(|(y, x)| (y - x).abs() < 1e-11));
            }
        }
    }
}

#[test]
fn a_batch_says_which_matrix_is_singular() {
    let p = plan(1, &[0, 1], &[0], &[0]);
    let mut f = BatchedLuFactors::new(&p);
    assert_eq!(f.factor(&p, &[1.0, 0.0, 2.0, 3.0]), [true, false, true, true]);
}

/// The five-point grid of side `m`. The values do not matter.
fn grid(m: usize) -> Made {
    let mut g = Made { starts: vec![0], rows: vec![], vals: vec![] };
    for i in 0..m {
        for j in 0..m {
            if i > 0 {
                g.rows.push((i - 1) * m + j);
            }
            if j > 0 {
                g.rows.push(i * m + j - 1);
            }
            g.rows.push(i * m + j);
            if j + 1 < m {
                g.rows.push(i * m + j + 1);
            }
            if i + 1 < m {
                g.rows.push((i + 1) * m + j);
            }
            g.starts.push(g.rows.len());
        }
    }
    g
}

fn is_permutation(n: usize, order: &[usize]) -> bool {
    let mut sorted = order.to_vec();
    sorted.sort();
    sorted == natural(n)
}

#[test]
fn minimum_degree_gives_a_permutation_and_little_fill_on_a_grid() {
    let n = 900;
    let g = grid(30);
    let order = minimum_degree(n, &g.starts, &g.rows);
    assert!(is_permutation(n, &order));
    let flops = |order: &[usize]| plan(n, &g.starts, &g.rows, order).flops();
    assert!(flops(&order) * 3.0 < flops(&natural(n)));
}

#[test]
fn nested_dissection_gives_a_permutation_for_any_pattern() {
    // Per column 0 (only the diagonal), 1 (in pieces), 3, and so many that the matrix is dense.
    for n in [1, 2, 3, 40, 300, 700] {
        for per in [0, 1, 3, 10 * n] {
            let m = random(n, per.min(2000), 8.0, n + per);
            let order = nested_dissection(n, &m.starts, &m.rows);
            assert!(is_permutation(n, &order));
            assert_eq!(order, nested_dissection(n, &m.starts, &m.rows));
            assert!(is_permutation(n, &best_order(n, &m.starts, &m.rows)));
            if per < 10 {
                assert!(residual(n, &m, &order) < 1e-11);
            }
        }
    }
    // No entries at all, not even on the diagonal, and no columns.
    for n in [0, 1, 500] {
        let starts = vec![0; n + 1];
        assert!(is_permutation(n, &nested_dissection(n, &starts, &[])));
        assert!(is_permutation(n, &best_order(n, &starts, &[])));
    }
}

#[test]
fn nested_dissection_handles_separate_grids_and_one_column_that_touches_all() {
    // Three grids of side 20 next to each other, then a column with an entry in every row.
    let g = grid(20);
    let n = 1201;
    let mut starts = vec![0];
    let mut rows = vec![];
    for k in 0..3 {
        for j in 0..400 {
            rows.extend(g.rows[g.starts[j]..g.starts[j + 1]].iter().map(|row| 400 * k + row));
            starts.push(rows.len());
        }
    }
    assert!(is_permutation(1200, &nested_dissection(1200, &starts, &rows)));
    rows.extend(0..n);
    starts.push(rows.len());
    let order = nested_dissection(n, &starts, &rows);
    assert!(is_permutation(n, &order));
    // Eliminated early, that column would fill the whole matrix.
    assert!(plan(n, &starts, &rows, &order).flops() < 0.01 * (n * n * n) as f64);
}

#[test]
fn nested_dissection_needs_clearly_fewer_operations_than_minimum_degree_on_a_large_grid() {
    let n = 40000;
    let g = grid(200);
    let order = nested_dissection(n, &g.starts, &g.rows);
    let flops = |order: &[usize]| plan(n, &g.starts, &g.rows, order).flops();
    assert!(flops(&order) < 0.85 * flops(&minimum_degree(n, &g.starts, &g.rows)));
    assert_eq!(best_order(n, &g.starts, &g.rows), order);
}

/// Factors `re + i im` twice, as the second time meets the numbers of the first, and solves.
fn complex_solve(n: usize, m: &Made, im: &[f64], x: &mut [f64], x_im: &mut [f64]) {
    let p = plan(n, &m.starts, &m.rows, &minimum_degree(n, &m.starts, &m.rows));
    let mut f = ComplexLuFactors::new(&p);
    assert!(f.factor(&p, &m.vals, im));
    assert!(f.factor(&p, &m.vals, im));
    f.solve(&p, x, x_im);
}

/// Largest entry of `b - A x` for a complex matrix with random entries in both parts.
fn complex_residual(n: usize, m: &Made) -> f64 {
    let im: Vec<f64> = m.vals.iter().rev().copied().collect();
    let right: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let right_im: Vec<f64> = (0..n).map(|i| 2.0 - (i % 5) as f64).collect();
    let (mut b, mut b_im) = (right.clone(), right_im.clone());
    let (mut x, mut x_im) = (right.clone(), right_im.clone());
    complex_solve(n, m, &im, &mut x, &mut x_im);
    for j in 0..n {
        for k in m.starts[j]..m.starts[j + 1] {
            b[m.rows[k]] -= m.vals[k] * x[j] - im[k] * x_im[j];
            b_im[m.rows[k]] -= m.vals[k] * x_im[j] + im[k] * x[j];
        }
    }
    let mut worst = b.iter().chain(&b_im).fold(0.0, |worst: f64, e| worst.max(e.abs()));
    // The transpose: row `j` of it is column `j` of the matrix.
    let p = plan(n, &m.starts, &m.rows, &minimum_degree(n, &m.starts, &m.rows));
    let mut f = ComplexLuFactors::new(&p);
    assert!(f.factor(&p, &m.vals, &im));
    let (mut x, mut x_im) = (right.clone(), right_im.clone());
    f.solve_transposed(&p, &mut x, &mut x_im);
    for j in 0..n {
        let (mut off, mut off_im) = (right[j], right_im[j]);
        for k in m.starts[j]..m.starts[j + 1] {
            off -= m.vals[k] * x[m.rows[k]] - im[k] * x_im[m.rows[k]];
            off_im -= m.vals[k] * x_im[m.rows[k]] + im[k] * x[m.rows[k]];
        }
        worst = worst.max(off.abs()).max(off_im.abs());
    }
    worst
}

#[test]
fn solves_complex_matrices_sparse_and_dense() {
    for n in [1, 2, 3, 5, 13, 40, 150] {
        for per in [0, 1, 2, 5] {
            for seed in 1..4 {
                assert!(complex_residual(n, &random(n, per, 12.0, seed * 7919 + n)) < 1e-11);
            }
        }
    }
    // One block: these need swaps, more than one panel, and more than one wide panel.
    for n in [7, 8, 9, 31, 64, 65, 131, 200] {
        assert!(complex_residual(n, &random(n, 40 * n, 0.0, n)) < 1e-8);
    }
}

#[test]
fn complex_factors_of_a_real_matrix_give_the_solution_of_real_factors() {
    for n in [1, 30, 121] {
        for per in [1, 3, 200] {
            let m = random(n, per, 3.0 * (per + 2) as f64, n + per);
            let p = plan(n, &m.starts, &m.rows, &natural(n));
            let mut x: Vec<f64> = (0..n).map(|i| 1.0 + (i % 11) as f64).collect();
            let mut y = x.clone();
            let mut real = LuFactors::new(&p);
            assert!(real.factor(&p, &m.vals));
            real.solve(&p, &mut y);
            // The imaginary part of the right side is twice the real part.
            let mut x_im: Vec<f64> = x.iter().map(|x| 2.0 * x).collect();
            complex_solve(n, &m, &vec![0.0; m.vals.len()], &mut x, &mut x_im);
            for i in 0..n {
                assert!((x[i] - y[i]).abs() < 1e-11);
                assert!((x_im[i] - 2.0 * y[i]).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn a_singular_complex_matrix_is_refused_an_imaginary_pivot_is_not() {
    let p = plan(2, &[0, 2, 4], &[0, 1, 0, 1], &[0, 1]);
    let mut f = ComplexLuFactors::new(&p);
    // The second row is i times the first.
    assert!(!f.factor(&p, &[1.0, 0.0, 2.0, 0.0], &[0.0, 1.0, 0.0, 2.0]));
    assert!(!f.factor(&p, &[1.0, 0.0, 0.0, 1.0], &[f64::NAN, 0.0, 0.0, 0.0]));
    assert!(f.factor(&p, &[0.0; 4], &[1.0, 0.0, 0.0, 1.0]));
}

/// What a library does with `FullBlocks`, in the simplest way.
struct Plain;

impl FullBlocks for Plain {
    fn eliminate(&self, square: &mut [f64], swap: &mut [usize]) -> bool {
        let w = swap.len();
        for k in 0..w {
            // The pivot, and the swap of whole rows.
            let best = (k..w).fold(k, |best, i| if square[k * w + i].abs() > square[k * w + best].abs() { i } else { best });
            swap[k] = best;
            for j in 0..w {
                square.swap(j * w + k, j * w + best);
            }
            for i in k + 1..w {
                let by = square[k * w + i] / square[k * w + k];
                square[k * w + i] = by;
                for j in k + 1..w {
                    square[j * w + i] -= by * square[j * w + k];
                }
            }
        }
        true
    }

    fn divide(&self, square: &[f64], right: &mut [f64], step: usize, below: &mut [f64], w: usize, r: usize) {
        for k in 0..w {
            for i in k + 1..w {
                for j in 0..r {
                    right[i * step + j] -= square[k * w + i] * right[k * step + j];
                }
            }
            for row in below.chunks_exact_mut(w) {
                row[k] /= square[k * w + k];
                for j in k + 1..w {
                    row[j] -= row[k] * square[j * w + k];
                }
            }
        }
    }

    fn subtract(&self, below: &[f64], right: &[f64], step: usize, left_over: &mut [f64], w: usize, r: usize) {
        for i in 0..r {
            for j in 0..r {
                for k in 0..w {
                    left_over[i * r + j] -= below[i * w + k] * right[k * step + j];
                }
            }
        }
    }
}

#[test]
fn a_library_for_the_large_blocks_gives_the_same_solution() {
    let library = Library { from: 1, blocks: std::sync::Arc::new(Plain) };
    for n in [1, 5, 7, 40, 121] {
        for per in [2, 5, 200] {
            let m = random(n, per, 3.0, 3 * n + per);
            let p = plan(n, &m.starts, &m.rows, &natural(n));
            let (mut own, mut other) = (LuFactors::new(&p), LuFactors::new(&p));
            assert!(own.factor(&p, &m.vals) && other.factor_with(&p, &m.vals, Some(&library)));
            let mut a: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
            let mut b = a.clone();
            own.solve(&p, &mut a);
            other.solve(&p, &mut b);
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() <= 1e-7 * (1.0 + a.abs()));
            }
        }
    }
}

#[test]
fn a_full_matrix_goes_the_short_way() {
    let library = Library { from: 8, blocks: std::sync::Arc::new(Plain) };
    for n in [5, 9, 40, 121] {
        // The diagonal is no larger than the rest, so rows are swapped.
        let vals: Vec<f64> = (0..n * n).map(|e| (e as f64 * 12.9898).sin() * 43758.5453).map(|v| v.fract()).collect();
        let starts: Vec<usize> = (0..=n).map(|j| j * n).collect();
        let rows: Vec<usize> = (0..n * n).map(|e| e % n).collect();
        let p = plan(n, &starts, &rows, &best_order(n, &starts, &rows));
        let exact: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 / n as f64).collect();
        let b: Vec<f64> = (0..n).map(|i| (0..n).map(|j| vals[j * n + i] * exact[j]).sum()).collect();
        let mut f = LuFactors::new(&p);
        for library in [None, Some(&library)] {
            assert!(f.factor_with(&p, &vals, library));
            let mut x = b.clone();
            f.solve(&p, &mut x);
            assert!(x.iter().zip(&exact).all(|(x, e)| (x - e).abs() < 1e-9));
        }
        // A column of zeros.
        let mut bad = vals.clone();
        bad[(n - 1) * n..].fill(0.0);
        assert!(!f.factor(&p, &bad) && !f.factor_with(&p, &bad, Some(&library)));
    }
}

#[test]
fn a_swap_in_a_block_of_two_columns() {
    // 20 pairs of unknowns with a tiny number first on the diagonal, and 12 more unknowns, of which each pair reads and changes one.
    let (pairs, n) = (20, 52);
    let mut m = Made { starts: vec![0], rows: vec![], vals: vec![] };
    for j in 0..n {
        for i in 0..n {
            let (low, high) = (i.min(j), i.max(j));
            let value = match (low < 2 * pairs, high < 2 * pairs) {
                (true, true) if low / 2 == high / 2 => [1e-3, 3.0, 2.0, 1.0][2 * (i % 2) + j % 2],
                (true, false) if high - 2 * pairs == low / 2 % 12 => 0.1 * (1 + i % 3) as f64,
                (false, false) => {
                    if i == j {
                        8.0
                    } else {
                        0.5
                    }
                }
                _ => continue,
            };
            m.rows.push(i);
            m.vals.push(value);
        }
        m.starts.push(m.rows.len());
    }
    // The last pair joins the 12.
    assert_eq!(plan(n, &m.starts, &m.rows, &natural(n)).blocks(), pairs);
    assert!(residual(n, &m, &natural(n)) < 1e-13);
}
