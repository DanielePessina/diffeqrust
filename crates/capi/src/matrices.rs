//! The derivatives of a model as compiled code, and the columns that are made of them.

use super::border::CompiledFunction;
use bde::SparsityPattern;

/// Code for the entries of a sparse matrix, by columns.
#[derive(Default)]
pub struct CompiledMatrix {
    pub code: CompiledFunction,
    pub pattern: SparsityPattern,
}

/// The derivatives of a function by `t`, by the states and by the parameters. `by_t` gives every value.
#[derive(Default)]
pub struct FunctionDerivatives {
    pub by_t: CompiledFunction,
    pub by_y: CompiledMatrix,
    pub by_p: CompiledMatrix,
}

/// The columns that a solve has behind the state. Column `j` says how the state changes when the parameters `which[e]`
/// move together, each at the speed `weights[e]`, for `e` in `starts[j]..starts[j + 1]`. One parameter with weight 1
/// gives dy/dp. A column without parameters is one by the first state, or by a jump: see `EventSchedule`. `sizes` says how far one can go along each
/// column before something changes by about its own size, for the error test.
#[derive(Clone)]
pub struct SensitivityDirections {
    pub starts: Vec<usize>,
    pub which: Vec<usize>,
    pub weights: Vec<f64>,
    pub sizes: Vec<f64>,
}

impl SensitivityDirections {
    /// One column for each of `n` numbers.
    pub fn each(n: usize) -> SensitivityDirections {
        SensitivityDirections { starts: (0..=n).collect(), which: (0..n).collect(), weights: vec![1.0; n], sizes: vec![] }
    }

    pub fn count(&self) -> usize {
        self.starts.len() - 1
    }

    /// The columns from this one on are those of jumps, without parameters.
    pub fn filled(&self) -> usize {
        self.starts.partition_point(|&start| start < self.which.len())
    }

    /// The one column that goes along all of these at once, at the speeds `by`.
    pub fn together(&self, by: &[f64]) -> SensitivityDirections {
        let speeds = self.starts.windows(2).zip(by).flat_map(|(own, by)| self.weights[own[0]..own[1]].iter().map(move |weight| by * weight));
        SensitivityDirections { starts: vec![0, self.which.len()], which: self.which.clone(), weights: speeds.collect(), sizes: vec![] }
    }

    /// Adds how fast each parameter moves, if the columns go along `by` together.
    pub fn add_speeds(&self, by: &[f64], out: &mut [f64]) {
        for (own, by) in self.starts.windows(2).zip(by) {
            for e in own[0]..own[1] {
                out[self.which[e]] += by * self.weights[e];
            }
        }
    }

    /// Where the columns of `m` have entries, `m` being the derivatives by the parameters, with `n` rows. And for each entry
    /// that goes into a column, one parameter after another, its place among these. None: the columns are those of `m` as they are.
    pub fn pattern(&self, n: usize, m: &SparsityPattern) -> (SparsityPattern, Option<Vec<usize>>) {
        let mut found = SparsityPattern::empty(0);
        let mut place = vec![];
        if m.starts.is_empty() {
            return (found, None);
        }
        let mut used = vec![false; n];
        let mut at = vec![0; n];
        for own in self.starts.windows(2) {
            let rows = || self.which[own[0]..own[1]].iter().flat_map(|&one| &m.rows[m.starts[one]..m.starts[one + 1]]);
            for &i in rows() {
                used[i] = true;
            }
            for i in 0..n {
                if used[i] {
                    at[i] = found.rows.len();
                    found.rows.push(i);
                    used[i] = false;
                }
            }
            place.extend(rows().map(|&i| at[i]));
            found.starts.push(found.rows.len());
        }
        let same = place.len() == m.rows.len() && place.iter().enumerate().all(|(k, &at)| at == k) && self.weights.iter().all(|&w| w == 1.0);
        (found, (!same).then_some(place))
    }
}

impl CompiledMatrix {
    /// The entries at the point in `x`.
    pub fn entries(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.pattern.rows.len()];
        self.code.call(x, &mut out);
        out
    }

    /// Calls `add(j, row, value)` for each entry that goes into wanted column `j`, one parameter after another.
    pub fn each_wanted(&self, x: &[f64], directions: &SensitivityDirections, mut add: impl FnMut(usize, usize, f64)) {
        let v = self.entries(x);
        let SparsityPattern { starts, rows } = &self.pattern;
        for j in 0..directions.filled() {
            for e in directions.starts[j]..directions.starts[j + 1] {
                let one = directions.which[e];
                for k in starts[one]..starts[one + 1] {
                    add(j, rows[k], directions.weights[e] * v[k]);
                }
            }
        }
    }

    /// Adds the wanted columns to those in `out`, which are `apart` numbers from each other. A matrix of one row has columns
    /// of one number.
    pub fn add_columns(&self, x: &[f64], directions: &SensitivityDirections, apart: usize, out: &mut [f64]) {
        self.each_wanted(x, directions, |j, row, value| out[j * apart + row] += value);
    }

    /// Adds the product of `by` and each wanted column to `out`.
    pub fn add_products(&self, x: &[f64], directions: &SensitivityDirections, by: &[f64], out: &mut [f64]) {
        self.each_wanted(x, directions, |j, row, value| out[j] += value * by[row]);
    }

    /// Adds row `i` of the wanted columns to `out`.
    pub fn add_row(&self, i: usize, x: &[f64], directions: &SensitivityDirections, out: &mut [f64]) {
        self.each_wanted(x, directions, |j, row, value| {
            if row == i {
                out[j] += value;
            }
        });
    }

    /// The entries of the wanted columns, in the order that `SensitivityDirections::pattern` gave with `place`.
    pub fn put_columns(&self, x: &[f64], directions: &SensitivityDirections, place: Option<&[usize]>, out: &mut [f64]) {
        let Some(place) = place else {
            // `call` leaves an empty `out` alone.
            self.code.call(x, out);
            return;
        };
        out.fill(0.0);
        let mut next = 0;
        self.each_wanted(x, directions, |_, _, value| {
            out[place[next]] += value;
            next += 1;
        });
    }
}

impl FunctionDerivatives {
    /// Takes the columns through a jump from `y` to `h(t, y, p)`, whose derivatives these are:
    /// `dh/dt shift + dh/dy s + dh/dp`.
    pub fn through(&self, n: usize, x: &[f64], directions: &SensitivityDirections, shift: &[f64], columns: &mut [f64]) {
        let mut by_t = vec![0.0; n];
        self.by_t.call(x, &mut by_t);
        let by_y = self.by_y.entries(x);
        let SparsityPattern { starts, rows } = &self.by_y.pattern;
        let old = columns.to_vec();
        for j in 0..directions.count() {
            for i in 0..n {
                columns[j * n + i] = by_t[i] * shift[j];
            }
            for k in 0..n {
                for e in starts[k]..starts[k + 1] {
                    columns[j * n + rows[e]] += by_y[e] * old[j * n + k];
                }
            }
        }
        self.by_p.add_columns(x, directions, n, columns);
    }
}

/// From the first number to the last: another order would round differently.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y)
}
