//! The linear systems of implicit methods: `(c M - J) x = b`, with `J = df/dy`.

use crate::derivatives::sens::add_jac_times;
use crate::options::SolverOptions;
use crate::problem::{OdeProblem, SparsityPattern};

/// A Jacobian by differences that takes more evaluations than this is worth keeping.
pub(crate) const COSTLY: usize = 10;

#[derive(Clone)]
pub struct LinearSystem {
    pub(crate) n: usize,
    /// The pattern of the model, and of the matrix, which also has the whole diagonal.
    pub(crate) jac_pattern: SparsityPattern,
    pub(crate) matrix_pattern: SparsityPattern,
    /// Where the entries of the model's pattern and the diagonal are in `matrix_pattern`.
    pub(crate) jac_in_matrix: Vec<usize>,
    pub(crate) diagonal_in_matrix: Vec<usize>,
    /// Values in the order of the model's pattern. `mass_matrix` is empty when it is the identity.
    pub(crate) jac: Vec<f64>,
    pub(crate) mass_matrix: Vec<f64>,
    /// The entries of `mass_matrix` that are not zero, for `mass_times`: often only a diagonal.
    pub(crate) mass_pattern: SparsityPattern,
    pub(crate) mass_entries: Vec<f64>,
    /// The mass matrix is singular, so the problem is a DAE.
    pub(crate) is_dae: bool,
    /// The equations without any derivative in them.
    pub(crate) is_constraint: Vec<bool>,
    pub(crate) matrix: Vec<f64>,
    pub(crate) symbolic: lu::SymbolicLu,
    pub(crate) factors: lu::LuFactors,
    /// The first solve with these factors was not `solved`, so each one needs a correction. Only the Rosenbrock methods look: the others solve for
    /// what is left, again and again, and so correct it anyway.
    pub(crate) inexact: bool,
    /// Does the large blocks of the LU. None: our own code does all.
    pub(crate) library: Option<lu::Library>,
    /// `jac` holds a Jacobian made by differences, which helps to choose the steps for the next one.
    pub(crate) differenced: bool,
    /// Empty until `factor_pair` needs them: the factors, and the imaginary part of the matrix.
    pub(crate) complex_factors: Option<lu::ComplexLuFactors>,
    pub(crate) matrix_im: Vec<f64>,
    /// Columns that share no row have the same colour; `column_groups` lists the columns by colour.
    pub(crate) column_groups: Vec<usize>,
    pub(crate) group_starts: Vec<usize>,
    pub(crate) step: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) evals: usize,
    pub(crate) jacobians: usize,
    pub(crate) factorisations: usize,
}

/// What a linear solve may leave of the terms of a row. No factors do better than about a hundred roundings.
pub(crate) fn part_left(rtol: f64) -> f64 {
    (1e-3 * rtol).max(1e-14)
}

/// A linear solve may always leave so much, in units of the error allowed in the state: if each of 8 stages of 100,000 steps does, and all in the same
/// direction, the sum is still below a tenth of that error. Without it, rows whose terms are all next to nothing would fail for no reason.
pub(crate) const NEGLIGIBLE: f64 = 1e-7;

/// The pattern with the diagonal added, where the old entries went, and where the diagonal is.
pub(crate) fn with_diagonal(n: usize, p: &SparsityPattern) -> (SparsityPattern, Vec<usize>, Vec<usize>) {
    let mut starts = vec![0];
    let mut rows = Vec::with_capacity(p.rows.len() + n);
    let mut at = Vec::with_capacity(p.rows.len());
    let mut diagonal = Vec::with_capacity(n);
    for j in 0..n {
        // Copy the column, and note where its entries go.
        let mut found = false;
        for &r in &p.rows[p.column(j)] {
            if r == j {
                found = true;
                diagonal.push(rows.len());
            }
            at.push(rows.len());
            rows.push(r);
        }
        // Add the diagonal entry if it was missing.
        if !found {
            diagonal.push(rows.len());
            rows.push(j);
        }
        starts.push(rows.len());
    }
    (SparsityPattern { starts, rows }, at, diagonal)
}

/// The places of `keys`, sorted by key, where equal keys keep their order, and where each of the `count` keys starts in that list.
pub(crate) fn sorted(keys: &[usize], count: usize) -> (Vec<usize>, Vec<usize>) {
    let mut starts = vec![0; count + 1];
    for &key in keys {
        starts[key + 1] += 1;
    }
    for i in 0..count {
        starts[i + 1] += starts[i];
    }
    let mut next = starts.clone();
    let mut order = vec![0; keys.len()];
    for (place, &key) in keys.iter().enumerate() {
        order[next[key]] = place;
        next[key] += 1;
    }
    (starts, order)
}

/// Colours the columns greedily, those with the most entries first: A. R. Curtis, M. J. D. Powell and
/// J. K. Reid, IMA Journal of Applied Mathematics 13 (1974), 117. Returns `column_groups` and `group_starts`.
pub(crate) fn colours(n: usize, p: &SparsityPattern) -> (Vec<usize>, Vec<usize>) {
    // The same pattern by rows: which columns have an entry in each row.
    let (row_at, entries) = sorted(&p.rows, n);
    let column_of: Vec<usize> = (0..n).flat_map(|j| p.column(j).map(move |_| j)).collect();
    let cols: Vec<usize> = entries.iter().map(|&e| column_of[e]).collect();
    let longest = (0..n).map(|j| p.column(j).len()).max().unwrap_or(0);
    // Sort the columns by their number of entries.
    let mut by_length = vec![vec![]; longest + 1];
    for j in 0..n {
        by_length[p.column(j).len()].push(j);
    }
    let mut colour = vec![n; n];
    let mut taken = vec![n; n + 1];
    let mut count = 0;
    // Give each column the first colour that no column sharing a row with it has.
    for &j in by_length.iter().rev().flatten() {
        for &r in &p.rows[p.column(j)] {
            for &other in &cols[row_at[r]..row_at[r + 1]] {
                taken[colour[other]] = j;
            }
        }
        let mut c = 0;
        while taken[c] == j {
            c += 1;
        }
        colour[j] = c;
        count = count.max(c + 1);
    }
    // List the columns, colour by colour.
    let (group_at, group) = sorted(&colour, count);
    (group, group_at)
}

impl LinearSystem {
    /// Studies the pattern of a model.
    pub fn new<P: OdeProblem>(p: &P) -> LinearSystem {
        let n = p.n_states();
        let model = p.jac_pattern();
        let (all, at, diagonal) = with_diagonal(n, &model);
        // `ready` puts the real plan here.
        let plan = lu::plan(0, &[0], &[], &[]);
        let factors = lu::LuFactors::new(&plan);
        let mut l = LinearSystem {
            n,
            jac_pattern: model,
            matrix_pattern: all,
            jac_in_matrix: at,
            diagonal_in_matrix: diagonal,
            jac: vec![],
            mass_matrix: vec![],
            mass_pattern: SparsityPattern::default(),
            mass_entries: vec![],
            is_dae: false,
            is_constraint: vec![],
            matrix: vec![],
            symbolic: plan,
            factors,
            library: None,
            inexact: false,
            differenced: false,
            complex_factors: None,
            matrix_im: vec![],
            column_groups: vec![],
            group_starts: vec![],
            step: vec![0.0; n],
            y: vec![0.0; n],
            f: vec![0.0; n],
            evals: 0,
            jacobians: 0,
            factorisations: 0,
        };
        // The numbers that belong to this model.
        l.renew(p);
        l
    }

    /// Plans the LU, the first time: the order of elimination, and memory for the factors. The explicit methods never need this, and for a
    /// large full matrix it takes longer than their solve.
    pub(crate) fn ready(&mut self) {
        if self.matrix.len() == self.matrix_pattern.rows.len() {
            return;
        }
        let SparsityPattern { starts, rows } = &self.matrix_pattern;
        self.symbolic = lu::plan(self.n, starts, rows, &lu::best_order(self.n, starts, rows));
        self.factors = lu::LuFactors::new(&self.symbolic);
        self.matrix = vec![0.0; rows.len()];
    }

    /// Goes on to a model with the same pattern but other numbers, as if made for it. Keeps the plan.
    pub(crate) fn renew<P: OdeProblem>(&mut self, p: &P) {
        let nz = self.jac_pattern.rows.len();
        // Forget the old Jacobian, and ask for the mass matrix.
        self.jac = vec![0.0; nz];
        self.differenced = false;
        self.mass_matrix = vec![0.0; nz];
        if !p.mass_matrix(&mut self.mass_matrix) {
            self.mass_matrix = vec![];
        }
        self.find_mass_entries();
        // Which equations have no derivative, and is this a DAE?
        self.is_constraint = vec![!self.mass_matrix.is_empty(); self.n];
        for (&m, &r) in self.mass_matrix.iter().zip(&self.jac_pattern.rows) {
            if m != 0.0 {
                self.is_constraint[r] = false;
            }
        }
        self.is_dae = self.is_constraint.contains(&true);
        if !self.mass_matrix.is_empty() && !self.is_dae {
            self.is_dae = !self.mass_inverts();
        }
        self.factorisations = 0;
    }

    fn find_mass_entries(&mut self) {
        (self.mass_pattern, self.mass_entries) = (SparsityPattern::empty(0), vec![]);
        if self.mass_matrix.is_empty() {
            return;
        }
        for j in 0..self.n {
            for e in self.jac_pattern.column(j).filter(|&e| self.mass_matrix[e] != 0.0) {
                self.mass_pattern.rows.push(self.jac_pattern.rows[e]);
                self.mass_entries.push(self.mass_matrix[e]);
            }
            self.mass_pattern.starts.push(self.mass_entries.len());
        }
    }

    /// Whether `M` can be inverted. The size of each equation does not matter.
    pub(crate) fn mass_inverts(&mut self) -> bool {
        // With `J = 0`.
        if !self.factor(1.0) {
            return false;
        }
        // Multiply a known vector by M, solve, and see whether it comes back.
        let x: Vec<f64> = (0..self.n).map(|i| 1.0 + i as f64 / self.n as f64).collect();
        let mut b = vec![0.0; self.n];
        self.mass_times(&x, &mut b);
        self.solve(&mut b);
        b.iter().zip(&x).all(|(b, x)| (b - x).abs() < 1e-4)
    }

    /// Brings `J` to `(t, y)`, where `fy = f(t, y)`. `o` says which size of a state matters.
    pub fn differentiate<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64], fy: &[f64], o: SolverOptions<'_>) {
        if !self.differentiate_by_model(p, t, y) {
            self.differentiate_by_differences(p, t, y, fy, o);
        }
    }

    /// The same if the model gives its Jacobian, which needs no `f`. False: it does not.
    pub(crate) fn differentiate_by_model<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64]) -> bool {
        let given = p.jac(t, y, &mut self.jac);
        if given {
            self.jacobians += 1;
            self.differenced = false;
        }
        given
    }

    /// The same by differences.
    pub(crate) fn differentiate_by_differences<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64], fy: &[f64], o: SolverOptions<'_>) {
        self.jacobians += 1;
        // The first time, find columns that can be done together.
        let n = self.n;
        if self.column_groups.is_empty() {
            (self.column_groups, self.group_starts) = colours(n, &self.jac_pattern);
        }
        // Relative to the state, or to the size at which a state starts to matter.
        let root = f64::EPSILON.sqrt();
        for i in 0..n {
            let mut matters = if o.rtol > 0.0 { o.floor(i) / o.rtol } else { 1.0 };
            if matters == f64::INFINITY {
                matters = 0.0;
            }
            let d = root * y[i].abs().max(matters);
            self.step[i] = if d > 0.0 { d } else { root };
        }
        // The first time, a rough Jacobian to improve the steps with.
        if !self.differenced {
            self.differences(p, t, y, fy);
        }
        self.differenced = true;
        // The terms of an equation can be much larger than their sum. A step has to be seen next to them:
        // `f` collects their size, and the last Jacobian tells how large a step that takes.
        self.f.fill(0.0);
        for j in 0..n {
            for e in self.jac_pattern.column(j) {
                self.f[self.jac_pattern.rows[e]] += (self.jac[e] * y[j]).abs();
            }
        }
        // Lengthen steps that would be lost in rounding.
        for j in 0..n {
            let mut need = f64::INFINITY;
            for e in self.jac_pattern.column(j) {
                if self.jac[e] != 0.0 {
                    need = need.min(self.f[self.jac_pattern.rows[e]] / self.jac[e].abs());
                }
            }
            self.step[j] = self.step[j].max((root * need).min(1e4 * self.step[j]));
        }
        self.differences(p, t, y, fy);
    }

    /// One difference for each colour, with the steps in `step`.
    pub(crate) fn differences<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64], fy: &[f64]) {
        // The steps that are really taken, after rounding.
        for i in 0..self.n {
            self.y[i] = y[i];
            self.step[i] = (y[i] + self.step[i]) - y[i];
        }
        // Change all states of one colour at once, and see how f changes.
        for ends in self.group_starts.windows(2) {
            let group = &self.column_groups[ends[0]..ends[1]];
            for &j in group {
                self.y[j] += self.step[j];
            }
            p.rhs(t, &self.y, &mut self.f);
            self.evals += 1;
            // Each change of f belongs to only one of these states.
            for &j in group {
                self.y[j] = y[j];
                let by = 1.0 / self.step[j];
                let column = self.jac_pattern.column(j);
                for (out, &r) in self.jac[column.clone()].iter_mut().zip(&self.jac_pattern.rows[column]) {
                    *out = (self.f[r] - fy[r]) * by;
                }
            }
        }
    }

    /// For how many steps the Jacobian may be kept. In a DAE, a constraint needs its exact derivative.
    pub(crate) fn keep(&self, o: SolverOptions<'_>) -> usize {
        if self.is_dae {
            return 0;
        }
        // One evaluation for each colour.
        o.keep_jacobian.unwrap_or(if self.differenced && self.group_starts.len() > COSTLY + 1 { 50 } else { 0 })
    }

    /// Puts `c M - J` in `matrix`.
    pub(crate) fn fill(&mut self, c: f64) {
        // If the model has the whole diagonal, its entries are all there are, in the same order.
        let same = self.jac.len() == self.matrix.len();
        if !same {
            self.matrix.fill(0.0);
        }
        // Without a mass matrix, M is the identity.
        if self.mass_matrix.is_empty() {
            if same {
                for (w, &j) in self.matrix.iter_mut().zip(&self.jac) {
                    *w = -j;
                }
            } else {
                for (&at, &j) in self.jac_in_matrix.iter().zip(&self.jac) {
                    self.matrix[at] = -j;
                }
            }
            for &d in &self.diagonal_in_matrix {
                self.matrix[d] += c;
            }
        } else {
            for ((&at, &j), &m) in self.jac_in_matrix.iter().zip(&self.jac).zip(&self.mass_matrix) {
                self.matrix[at] = c.mul_add(m, -j);
            }
        }
    }

    /// Factors `c M - J`. False if that matrix has no usable factors.
    pub fn factor(&mut self, c: f64) -> bool {
        self.factorisations += 1;
        self.ready();
        self.fill(c);
        self.factors.factor_with(&self.symbolic, &self.matrix, self.library.as_ref())
    }

    /// The diagonal of `M`. None if there is anything next to it.
    pub(crate) fn diagonal_mass(&self) -> Option<Vec<f64>> {
        if self.mass_matrix.is_empty() {
            return Some(vec![1.0; self.n]);
        }
        let mut d = vec![0.0; self.n];
        for j in 0..self.n {
            for e in self.jac_pattern.column(j) {
                if self.mass_matrix[e] == 0.0 {
                    continue;
                }
                if self.jac_pattern.rows[e] != j {
                    return None;
                }
                d[j] = self.mass_matrix[e];
            }
        }
        Some(d)
    }

    /// For a DAE with a diagonal `M`: factors `-J`, but with the rows of the identity for the states that have a rate. So
    /// `solve` keeps those states, and finds the others from the constraints; `solve_transposed` does the reverse for weights.
    pub(crate) fn factor_constraints(&mut self) -> bool {
        self.factorisations += 1;
        self.ready();
        self.matrix.fill(0.0);
        for ((&at, &j), &r) in self.jac_in_matrix.iter().zip(&self.jac).zip(&self.jac_pattern.rows) {
            if self.is_constraint[r] {
                self.matrix[at] = -j;
            }
        }
        for (&d, &bare) in self.diagonal_in_matrix.iter().zip(&self.is_constraint) {
            if !bare {
                self.matrix[d] = 1.0;
            }
        }
        self.factors.factor_with(&self.symbolic, &self.matrix, self.library.as_ref())
    }

    pub fn solve(&mut self, b: &mut [f64]) {
        self.factors.solve(&self.symbolic, b);
    }

    /// With the transpose of the matrix.
    pub(crate) fn solve_transposed(&mut self, b: &mut [f64]) {
        self.factors.solve_transposed(&self.symbolic, b);
    }

    /// For `4 Q` right sides, side by side.
    pub(crate) fn solve_many<const Q: usize>(&mut self, b: &mut [f64]) {
        self.factors.solve_many::<Q>(&self.symbolic, b);
    }

    /// Factors `(a + i b) M - J`, next to the real factors. It uses `matrix`, so for `residual` it must come before `factor`.
    pub fn factor_pair(&mut self, a: f64, b: f64) -> bool {
        self.ready();
        self.factorisations += 1;
        // The real part a M - J, then the imaginary part b M.
        self.fill(a);
        self.matrix_im.clear();
        self.matrix_im.resize(self.matrix.len(), 0.0);
        if self.mass_matrix.is_empty() {
            for &d in &self.diagonal_in_matrix {
                self.matrix_im[d] = b;
            }
        } else {
            for (&at, &m) in self.jac_in_matrix.iter().zip(&self.mass_matrix) {
                self.matrix_im[at] = b * m;
            }
        }
        // The first time, make room for the complex factors.
        let pair = self.complex_factors.get_or_insert_with(|| lu::ComplexLuFactors::new(&self.symbolic));
        pair.factor(&self.symbolic, &self.matrix, &self.matrix_im)
    }

    /// With the factors of `factor_pair`.
    pub fn solve_pair(&mut self, re: &mut [f64], im: &mut [f64]) {
        self.complex_factors.as_mut().expect("`factor_pair` comes first").solve(&self.symbolic, re, im);
    }

    /// With the transpose of that matrix.
    pub(crate) fn solve_pair_transposed(&mut self, re: &mut [f64], im: &mut [f64]) {
        self.complex_factors.as_mut().expect("`factor_pair` comes first").solve_transposed(&self.symbolic, re, im);
    }

    /// `out = M x`.
    pub fn mass_times(&self, x: &[f64], out: &mut [f64]) {
        // Without a mass matrix, M is the identity.
        if self.mass_matrix.is_empty() {
            out[..self.n].copy_from_slice(&x[..self.n]);
            return;
        }
        out.fill(0.0);
        add_jac_times(&self.mass_pattern, &self.mass_entries, &x[..self.n], out);
    }

    /// Puts `b - W x` in `out`, and says whether `x` is exact enough for a relative tolerance: in each row, `b - W x` has to be small next to the terms
    /// of that row. This is the componentwise backward error (M. Arioli, J. W. Demmel and I. S. Duff, SIAM J. Matrix Anal. Appl. 10, 1989, 165-190).
    ///
    /// The factors have limited pivoting, so this has to be looked at. One number for all rows would not do: where a row of a large state is the pivot
    /// of a small one, the small one is what is left between large numbers, and far off while no row looks wrong next to the largest. `sizes` is room for a number for each row.
    ///
    /// Without a mass matrix, a row may also leave `negligible(i)`, whatever its terms are.
    pub fn solved(&self, x: &[f64], b: &[f64], out: &mut [f64], sizes: &mut [f64], rtol: f64, negligible: impl Fn(usize) -> f64) -> bool {
        let (out, sizes) = (&mut out[..self.n], &mut sizes[..self.n]);
        for ((r, size), b) in out.iter_mut().zip(&mut *sizes).zip(b) {
            (*r, *size) = (*b, b.abs());
        }
        for (ends, &xj) in self.matrix_pattern.starts.windows(2).zip(x) {
            let column = ends[0]..ends[1];
            for (&r, &w) in self.matrix_pattern.rows[column.clone()].iter().zip(&self.matrix[column]) {
                let term = w * xj;
                out[r] -= term;
                sizes[r] += term.abs();
            }
        }
        let enough = part_left(rtol);
        let plain = self.mass_matrix.is_empty();
        out.iter().zip(&*sizes).enumerate().all(|(i, (r, size))| r.abs() <= enough * size || plain && r.abs() <= negligible(i))
    }

    /// Puts `b - W x` in `out`.
    pub fn residual(&self, x: &[f64], b: &[f64], out: &mut [f64]) {
        let out = &mut out[..self.n];
        out.copy_from_slice(&b[..self.n]);
        for (ends, &xj) in self.matrix_pattern.starts.windows(2).zip(x) {
            let column = ends[0]..ends[1];
            for (&r, &w) in self.matrix_pattern.rows[column.clone()].iter().zip(&self.matrix[column]) {
                out[r] -= w * xj;
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/plan_tests.rs"]
mod tests;
