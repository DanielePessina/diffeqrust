//! The linear systems of implicit methods: `(c M - J) x = b`, with `J = df/dy`.

use crate::derivatives::sens::add_jac_times;
use crate::options::Options;
use crate::problem::{Pattern, Problem};

/// A Jacobian by differences that takes more evaluations than this is worth keeping.
pub(crate) const COSTLY: usize = 10;

#[derive(Clone)]
pub struct Linear {
    pub(crate) n: usize,
    /// The pattern of the model, and of the matrix, which also has the whole diagonal.
    pub(crate) model: Pattern,
    pub(crate) all: Pattern,
    /// Where the entries of the model's pattern and the diagonal are in `all`.
    pub(crate) at: Vec<usize>,
    pub(crate) diagonal: Vec<usize>,
    /// Values in the order of the model's pattern. `mass` is empty when it is the identity.
    pub(crate) jac: Vec<f64>,
    pub(crate) mass: Vec<f64>,
    /// The mass matrix is singular, so the problem is a DAE.
    pub(crate) singular: bool,
    /// The equations without any derivative in them.
    pub(crate) bare: Vec<bool>,
    pub(crate) w: Vec<f64>,
    pub(crate) plan: lu::Plan,
    pub(crate) factors: lu::Factors,
    /// Does the large blocks of the LU. None: our own code does all.
    pub(crate) library: Option<lu::Library>,
    /// `jac` holds a Jacobian made by differences, which helps to choose the steps for the next one.
    pub(crate) differenced: bool,
    /// Empty until `factor_pair` needs them: the factors, and the imaginary part of the matrix.
    pub(crate) pair: Option<lu::Complex>,
    pub(crate) w_im: Vec<f64>,
    /// Columns that share no row have the same colour; `group` lists the columns by colour.
    pub(crate) group: Vec<usize>,
    pub(crate) group_at: Vec<usize>,
    pub(crate) step: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) evals: usize,
    pub(crate) jacobians: usize,
    pub(crate) factorisations: usize,
}

/// The pattern with the diagonal added, where the old entries went, and where the diagonal is.
pub(crate) fn with_diagonal(n: usize, p: &Pattern) -> (Pattern, Vec<usize>, Vec<usize>) {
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
    (Pattern { starts, rows }, at, diagonal)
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
/// J. K. Reid, IMA Journal of Applied Mathematics 13 (1974), 117. Returns `group` and `group_at`.
pub(crate) fn colours(n: usize, p: &Pattern) -> (Vec<usize>, Vec<usize>) {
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

impl Linear {
    /// Studies the pattern of a model.
    pub fn new<P: Problem>(p: &P) -> Linear {
        let n = p.size();
        let model = p.pattern();
        let (all, at, diagonal) = with_diagonal(n, &model);
        // `ready` puts the real plan here.
        let plan = lu::plan(0, &[0], &[], &[]);
        let factors = lu::Factors::new(&plan);
        let mut l = Linear {
            n,
            model,
            all,
            at,
            diagonal,
            jac: vec![],
            mass: vec![],
            singular: false,
            bare: vec![],
            w: vec![],
            plan,
            factors,
            library: None,
            differenced: false,
            pair: None,
            w_im: vec![],
            group: vec![],
            group_at: vec![],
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
        if self.w.len() == self.all.rows.len() {
            return;
        }
        let Pattern { starts, rows } = &self.all;
        self.plan = lu::plan(self.n, starts, rows, &lu::best_order(self.n, starts, rows));
        self.factors = lu::Factors::new(&self.plan);
        self.w = vec![0.0; rows.len()];
    }

    /// Goes on to a model with the same pattern but other numbers, as if made for it. Keeps the plan.
    pub(crate) fn renew<P: Problem>(&mut self, p: &P) {
        let nz = self.model.rows.len();
        // Forget the old Jacobian, and ask for the mass matrix.
        self.jac = vec![0.0; nz];
        self.differenced = false;
        self.mass = vec![0.0; nz];
        if !p.mass(&mut self.mass) {
            self.mass = vec![];
        }
        // Which equations have no derivative, and is this a DAE?
        self.bare = vec![!self.mass.is_empty(); self.n];
        for (&m, &r) in self.mass.iter().zip(&self.model.rows) {
            if m != 0.0 {
                self.bare[r] = false;
            }
        }
        self.singular = self.bare.contains(&true);
        if !self.mass.is_empty() && !self.singular {
            self.singular = !self.mass_inverts();
        }
        self.factorisations = 0;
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
    pub fn differentiate<P: Problem>(&mut self, p: &mut P, t: f64, y: &[f64], fy: &[f64], o: Options<'_>) {
        self.jacobians += 1;
        // Take the Jacobian of the model, if it gives one.
        if p.jacobian(t, y, &mut self.jac) {
            self.differenced = false;
            return;
        }
        // Otherwise use differences. The first time, find columns that can be done together.
        let n = self.n;
        if self.group.is_empty() {
            (self.group, self.group_at) = colours(n, &self.model);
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
            for e in self.model.column(j) {
                self.f[self.model.rows[e]] += (self.jac[e] * y[j]).abs();
            }
        }
        // Lengthen steps that would be lost in rounding.
        for j in 0..n {
            let mut need = f64::INFINITY;
            for e in self.model.column(j) {
                if self.jac[e] != 0.0 {
                    need = need.min(self.f[self.model.rows[e]] / self.jac[e].abs());
                }
            }
            self.step[j] = self.step[j].max((root * need).min(1e4 * self.step[j]));
        }
        self.differences(p, t, y, fy);
    }

    /// One difference for each colour, with the steps in `step`.
    pub(crate) fn differences<P: Problem>(&mut self, p: &mut P, t: f64, y: &[f64], fy: &[f64]) {
        // The steps that are really taken, after rounding.
        for i in 0..self.n {
            self.y[i] = y[i];
            self.step[i] = (y[i] + self.step[i]) - y[i];
        }
        // Change all states of one colour at once, and see how f changes.
        for ends in self.group_at.windows(2) {
            let group = &self.group[ends[0]..ends[1]];
            for &j in group {
                self.y[j] += self.step[j];
            }
            p.rhs(t, &self.y, &mut self.f);
            self.evals += 1;
            // Each change of f belongs to only one of these states.
            for &j in group {
                self.y[j] = y[j];
                let by = 1.0 / self.step[j];
                let column = self.model.column(j);
                for (out, &r) in self.jac[column.clone()].iter_mut().zip(&self.model.rows[column]) {
                    *out = (self.f[r] - fy[r]) * by;
                }
            }
        }
    }

    /// For how many steps the Jacobian may be kept. In a DAE, a constraint needs its exact derivative.
    pub(crate) fn keep(&self, o: Options<'_>) -> usize {
        if self.singular {
            return 0;
        }
        // One evaluation for each colour.
        o.keep_jacobian.unwrap_or(if self.differenced && self.group_at.len() > COSTLY + 1 { 50 } else { 0 })
    }

    /// Puts `c M - J` in `w`.
    pub(crate) fn fill(&mut self, c: f64) {
        // If the model has the whole diagonal, its entries are all there are, in the same order.
        let same = self.jac.len() == self.w.len();
        if !same {
            self.w.fill(0.0);
        }
        // Without a mass matrix, M is the identity.
        if self.mass.is_empty() {
            if same {
                for (w, &j) in self.w.iter_mut().zip(&self.jac) {
                    *w = -j;
                }
            } else {
                for (&at, &j) in self.at.iter().zip(&self.jac) {
                    self.w[at] = -j;
                }
            }
            for &d in &self.diagonal {
                self.w[d] += c;
            }
        } else {
            for ((&at, &j), &m) in self.at.iter().zip(&self.jac).zip(&self.mass) {
                self.w[at] = c.mul_add(m, -j);
            }
        }
    }

    /// Factors `c M - J`. False if that matrix has no usable factors.
    pub fn factor(&mut self, c: f64) -> bool {
        self.factorisations += 1;
        self.ready();
        self.fill(c);
        self.factors.factor_with(&self.plan, &self.w, self.library.as_ref())
    }

    /// The diagonal of `M`. None if there is anything next to it.
    pub(crate) fn diagonal_mass(&self) -> Option<Vec<f64>> {
        if self.mass.is_empty() {
            return Some(vec![1.0; self.n]);
        }
        let mut d = vec![0.0; self.n];
        for j in 0..self.n {
            for e in self.model.column(j) {
                if self.mass[e] == 0.0 {
                    continue;
                }
                if self.model.rows[e] != j {
                    return None;
                }
                d[j] = self.mass[e];
            }
        }
        Some(d)
    }

    /// For a DAE with a diagonal `M`: factors `-J`, but with the rows of the identity for the states that have a rate. So
    /// `solve` keeps those states, and finds the others from the constraints; `solve_transposed` does the reverse for weights.
    pub(crate) fn factor_constraints(&mut self) -> bool {
        self.factorisations += 1;
        self.ready();
        self.w.fill(0.0);
        for ((&at, &j), &r) in self.at.iter().zip(&self.jac).zip(&self.model.rows) {
            if self.bare[r] {
                self.w[at] = -j;
            }
        }
        for (&d, &bare) in self.diagonal.iter().zip(&self.bare) {
            if !bare {
                self.w[d] = 1.0;
            }
        }
        self.factors.factor_with(&self.plan, &self.w, self.library.as_ref())
    }

    pub fn solve(&mut self, b: &mut [f64]) {
        self.factors.solve(&self.plan, b);
    }

    /// With the transpose of the matrix.
    pub(crate) fn solve_transposed(&mut self, b: &mut [f64]) {
        self.factors.solve_transposed(&self.plan, b);
    }

    /// For `4 Q` right sides, side by side.
    pub(crate) fn solve_many<const Q: usize>(&mut self, b: &mut [f64]) {
        self.factors.solve_many::<Q>(&self.plan, b);
    }

    /// Factors `(a + i b) M - J`, next to the real factors. It uses `w`, so for `residual` it must come before `factor`.
    pub fn factor_pair(&mut self, a: f64, b: f64) -> bool {
        self.ready();
        self.factorisations += 1;
        // The real part a M - J, then the imaginary part b M.
        self.fill(a);
        self.w_im.clear();
        self.w_im.resize(self.w.len(), 0.0);
        if self.mass.is_empty() {
            for &d in &self.diagonal {
                self.w_im[d] = b;
            }
        } else {
            for (&at, &m) in self.at.iter().zip(&self.mass) {
                self.w_im[at] = b * m;
            }
        }
        // The first time, make room for the complex factors.
        let pair = self.pair.get_or_insert_with(|| lu::Complex::new(&self.plan));
        pair.factor(&self.plan, &self.w, &self.w_im)
    }

    /// With the factors of `factor_pair`.
    pub fn solve_pair(&mut self, re: &mut [f64], im: &mut [f64]) {
        self.pair.as_mut().expect("`factor_pair` comes first").solve(&self.plan, re, im);
    }

    /// With the transpose of that matrix.
    pub(crate) fn solve_pair_transposed(&mut self, re: &mut [f64], im: &mut [f64]) {
        self.pair.as_mut().expect("`factor_pair` comes first").solve_transposed(&self.plan, re, im);
    }

    /// `out = M x`.
    pub fn mass_times(&self, x: &[f64], out: &mut [f64]) {
        // Without a mass matrix, M is the identity.
        if self.mass.is_empty() {
            out[..self.n].copy_from_slice(&x[..self.n]);
            return;
        }
        out.fill(0.0);
        add_jac_times(&self.model, &self.mass, &x[..self.n], out);
    }

    /// Puts `b - W x` in `out`. The factors have limited pivoting, so this has to be looked at.
    pub fn residual(&self, x: &[f64], b: &[f64], out: &mut [f64]) {
        let out = &mut out[..self.n];
        out.copy_from_slice(&b[..self.n]);
        for (ends, &xj) in self.all.starts.windows(2).zip(x) {
            let column = ends[0]..ends[1];
            for (&r, &w) in self.all.rows[column.clone()].iter().zip(&self.w[column]) {
                out[r] -= w * xj;
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/plan_tests.rs"]
mod tests;
