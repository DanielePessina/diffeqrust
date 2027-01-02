//! Forward sensitivities: how the solution depends on the parameters, solved next to it.
//!
//! The column `s = dy/dp` of a parameter `p` follows `s' = J s + df/dp`, which has the Jacobian of the model. So for
//! an implicit method all columns share one factorisation with each other and with the state. After each good step
//! of the state, the same formula is solved for the columns, with the Jacobian at the new state: W. F. Feehery, J. E. Tolsma
//! and P. I. Barton, Applied Numerical Mathematics 25 (1997), 41. Their error counts for the step size too: otherwise
//! it can grow without limit where the state is quiet.
//!
//! The columns come behind the state, in the same array. How they jump at events is explained in docs/sensitivities.md.

use crate::derivatives::along::{ParamDirection, SHARE};
use crate::derivatives::tape::Tape;
use crate::linear::gmres::CsrMatrix;
use crate::linear::systems::LinearSystem;
use crate::methods::bdf::{NEWTON, SLOW, rms};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolverOptions, Status};
use crate::problem::{OdeProblem, SparsityPattern};
use crate::stepping::track::{EventTracker, SavedStates};
use crate::vector::{all_finite, larger};
use lu::F64x4;
use std::array::from_fn;

/// How many columns are side by side in `slopes` and `solve`.
const SIDES: usize = 8;

#[derive(Clone, Default)]
pub(crate) struct ForwardSensitivities {
    pub(crate) n: usize,
    /// How many parameters.
    pub(crate) n_params: usize,
    /// df/dp, sparse by columns.
    pub(crate) param_jac_pattern: SparsityPattern,
    pub(crate) param_jac: Vec<f64>,
    /// The diagonal of the mass matrix.
    pub(crate) mass_diagonal: Vec<f64>,
    /// A change in a parameter is measured in parts of this, its size.
    pub(crate) param_scales: Vec<f64>,
    /// Room for eight columns side by side, or sixteen if there are more than eight.
    pub(crate) wide: Vec<f64>,
    /// What `correct` multiplies by `J`, also side by side, and `J` by rows.
    pub(crate) turned: Vec<F64x4>,
    pub(crate) jac_by_rows: CsrMatrix,
    /// The correction of one column.
    pub(crate) step: Vec<f64>,
    /// How much of the error a round of `correct` leaves. 1: not known yet for these factors.
    pub(crate) rate: f64,
    /// `correct` may leave this part of the allowed error.
    pub(crate) enough: f64,
    /// Of a recorded solve: one column for all parameters.
    pub(crate) direction: ParamDirection,
}

impl ForwardSensitivities {
    /// For an array of `all` numbers: `n` states, and as many for each parameter. None: these do not fit the model.
    pub(crate) fn new<P: OdeProblem>(
        p: &P,
        along: ParamDirection,
        mass: Vec<f64>,
        n: usize,
        all: usize,
        enough: f64,
    ) -> Option<ForwardSensitivities> {
        // No columns: no sensitivities were asked for.
        if all == n {
            return Some(ForwardSensitivities::none(n, enough));
        }
        let m = along.columns(p);
        // There must be one column for each parameter.
        if all != n * (m + 1) {
            return None;
        }
        // Room for df/dp, and the size of each parameter.
        let pattern = along.pattern(n, p.param_jac_pattern());
        let by_p = vec![0.0; pattern.rows.len()];
        let size = (0..m)
            .map(|j| {
                let v = if along.on() { 1.0 } else { p.param_scale(j).abs() };
                if v > 0.0 && v.is_finite() { v } else { 1.0 }
            })
            .collect();
        let lanes = if m > SIDES { 4 } else { 2 };
        Some(ForwardSensitivities {
            n,
            n_params: m,
            param_jac_pattern: pattern,
            param_jac: by_p,
            mass_diagonal: mass,
            param_scales: size,
            wide: vec![0.0; 4 * lanes * n],
            turned: vec![F64x4::splat(0.0); lanes * n],
            jac_by_rows: CsrMatrix::default(),
            step: vec![0.0; n],
            rate: 1.0,
            enough,
            direction: along,
        })
    }

    pub(crate) fn none(n: usize, enough: f64) -> ForwardSensitivities {
        ForwardSensitivities { n, rate: 1.0, enough, ..ForwardSensitivities::default() }
    }

    /// The start of every solve: `y` has `all` numbers, so are there columns, and can the model have derivatives? If not,
    /// this says why. They need a mass matrix that is diagonal, forward in columns or back over a tape. With a tape there
    /// can be one column, see `Tape::along`.
    pub(crate) fn ready<P: OdeProblem>(p: &P, l: &LinearSystem, tape: &Tape, all: usize, enough: f64) -> Result<ForwardSensitivities, Status> {
        let mass = if tape.on || all > l.n { l.diagonal_mass().ok_or(Status::NoSensitivities)? } else { vec![] };
        let along = if tape.on && all > l.n { ParamDirection::new(p, tape.param_direction.clone()) } else { ParamDirection::default() };
        if along.on() && tape.param_direction.len() != p.n_params() {
            return Err(Status::BadInput);
        }
        ForwardSensitivities::new(p, along, mass, l.n, all, enough).ok_or(Status::BadInput)
    }

    /// The solve starts from `y`, at first or after an event or a stop. Finds the columns of the states without a rate, and notes the start
    /// on the tape, with the slopes there if `slopes`. Leaves `J` and df/dp for the columns. Returns what is wrong, if anything.
    pub(crate) fn begin<P: OdeProblem>(
        &mut self,
        p: &mut P,
        l: &mut LinearSystem,
        tape: &mut Tape,
        slopes: bool,
        t: f64,
        y: &mut [f64],
    ) -> Option<Status> {
        if !tape.start(p, l, t, y, slopes) {
            return Some(Status::NoSensitivities);
        }
        if self.n_params == 0 {
            return None;
        }
        let (state, columns) = y.split_at_mut(self.n);
        if !self.differentiate(p, l, t, state) {
            return Some(Status::NoSensitivities);
        }
        if !self.settle(l, columns) || !all_finite(columns) {
            return Some(Status::NoDerivative);
        }
        None
    }

    /// The end of every solve, at `t` with `status`. If the state was `changed` there by an event or a stop, a DAE is moved onto its constraints, its
    /// derivatives follow, and what was saved at this instant becomes the new state. Returns the status of the whole.
    pub(crate) fn end<P: OdeProblem>(
        &mut self,
        p: &mut P,
        cache: &mut SolverCache,
        save: &mut SavedStates,
        status: Status,
        changed: bool,
        track: &mut EventTracker,
        t: f64,
        span: f64,
        y: &mut [f64],
        o: SolverOptions<'_>,
    ) -> Status {
        let fits = !changed || track.settle_end(cache, p, status, t, span, &mut y[..self.n], o);
        let status = if fits { status } else { Status::Inconsistent };
        let status = self.finish(p, &mut cache.linear, &mut save.tape, status, changed, track, t, y);
        if changed {
            track.save_after(save, t, y, o);
        }
        status
    }

    /// The solve ended at `t` with `status`. If it `moved` the state of a DAE onto the constraints there, the derivatives follow. `track`
    /// knows whether they were lost on the way. Returns the status of the whole.
    pub(crate) fn finish<P: OdeProblem>(
        &mut self,
        p: &mut P,
        l: &mut LinearSystem,
        tape: &mut Tape,
        status: Status,
        moved: bool,
        track: &mut EventTracker,
        t: f64,
        y: &mut [f64],
    ) -> Status {
        tape.end = t;
        if tape.full {
            return Status::TapeFull;
        }
        if !matches!(status, Status::Success | Status::Stopped) || (!tape.on && self.n_params == 0) {
            return status;
        }
        if track.lost || track.spoiled(tape, t) || !all_finite(&y[self.n..]) {
            return Status::NoDerivative;
        }
        if !moved || !l.is_dae {
            return status;
        }
        let good = if tape.on {
            tape.settled(p, l, t, y)
        } else {
            let (state, columns) = y.split_at_mut(self.n);
            self.differentiate(p, l, t, state) && self.settle(l, columns)
        };
        if good { status } else { Status::NoDerivative }
    }

    /// Brings `J` and df/dp to `(t, y)`. False if the model does not give both: with a Jacobian made by differences, the
    /// columns of Robertson's problem had an error of 1e-4 at a tolerance of 1e-9.
    pub(crate) fn differentiate<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, y: &[f64]) -> bool {
        l.jacobians += 1;
        l.differenced = false;
        p.jac(t, y, &mut l.jac) && self.direction.param_jac(p, t, y, &mut self.param_jac)
    }

    /// The slopes of all columns `at`: `J s + df/dp`. For a state without a rate it is what the constraint misses.
    /// Eight columns at a time, side by side in `wide`.
    pub(crate) fn slopes(&mut self, l: &LinearSystem, at: &[f64], out: &mut [f64]) {
        let n = self.n;
        for first in (0..self.n_params).step_by(SIDES) {
            let count = SIDES.min(self.n_params - first);
            self.wide.fill(0.0);
            for k in 0..n {
                let mut v = [0.0; SIDES];
                for x in 0..count {
                    v[x] = at[(first + x) * n + k];
                }
                add_eight(l, k, &v, &mut self.wide);
            }
            self.add_parameters(first, count, SIDES);
            for (i, (row, &mass)) in self.wide.as_chunks::<SIDES>().0.iter().zip(&self.mass_diagonal).enumerate() {
                let by = if mass != 0.0 { 1.0 / mass } else { 1.0 };
                for x in 0..count {
                    out[(first + x) * n + i] = by * row[x];
                }
            }
        }
    }

    /// Adds df/dp to the `count` columns in `wide`, the parameters from `first` on. A row of `wide` has `sides` numbers.
    fn add_parameters(&mut self, first: usize, count: usize, sides: usize) {
        for x in 0..count {
            for e in self.param_jac_pattern.column(first + x) {
                self.wide[sides * self.param_jac_pattern.rows[e] + x] += self.param_jac[e];
            }
        }
    }

    /// In a DAE: finds the states without a rate in all columns `at`, from the constraints. False if they do not give them.
    pub(crate) fn settle(&mut self, l: &mut LinearSystem, at: &mut [f64]) -> bool {
        if !l.is_dae || self.n_params == 0 {
            return true;
        }
        if !l.factor_constraints() {
            return false;
        }
        for (j, s) in at.chunks_exact_mut(self.n).enumerate() {
            // `-J s = df/dp` in the constraints.
            for (s, &mass) in s.iter_mut().zip(&self.mass_diagonal) {
                if mass == 0.0 {
                    *s = 0.0;
                }
            }
            for e in self.param_jac_pattern.column(j) {
                let row = self.param_jac_pattern.rows[e];
                if self.mass_diagonal[row] == 0.0 {
                    s[row] += self.param_jac[e];
                }
            }
            l.solve(s);
        }
        true
    }

    /// The slopes of the columns at the start `t` of a step of about `h`. A constraint does not tell how fast its states go; for them
    /// the slope is a difference with a point close by. It only has to be good enough for the first prediction.
    pub(crate) fn start<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, h: f64, y: &[f64], rate: &[f64], out: &mut [f64]) -> bool {
        let n = self.n;
        self.slopes(l, &y[n..], out);
        if l.is_dae {
            let d = 1e-3 * h;
            let mut near = y.to_vec();
            let (state, columns) = near.split_at_mut(n);
            for i in 0..n {
                state[i] += d * rate[i];
            }
            for i in 0..out.len() {
                if self.mass_diagonal[i % n] != 0.0 {
                    columns[i] += d * out[i];
                }
            }
            if !self.differentiate(p, l, t + d, state) || !self.settle(l, columns) {
                return false;
            }
            for i in 0..out.len() {
                if self.mass_diagonal[i % n] == 0.0 {
                    out[i] = (columns[i] - y[n + i]) / d;
                }
            }
        }
        true
    }
}

/// Adds `J x` to `out`.
pub(crate) fn add_jac_times(model: &SparsityPattern, jac: &[f64], x: &[f64], out: &mut [f64]) {
    for (k, &v) in x.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        let entries = model.column(k);
        for (&row, &d) in model.rows[entries.clone()].iter().zip(&jac[entries]) {
            out[row] += d * v;
        }
    }
}

/// Adds column `j` of df/dp to `out`.
pub(crate) fn add_column(pattern: &SparsityPattern, by_p: &[f64], j: usize, out: &mut [f64]) {
    let entries = pattern.column(j);
    for (&row, &d) in pattern.rows[entries.clone()].iter().zip(&by_p[entries]) {
        out[row] += d;
    }
}

impl ForwardSensitivities {
    /// Solves `(psi + corr) / c = J (guess + corr) + df/dp` for `corr`, in all columns. The factors in `l` may be those of
    /// an older `J` and another `c`: each round corrects the last one, as in Newton's method, and `relax` and `part` are
    /// as there. False if the factors are too old.
    pub(crate) fn correct(
        &mut self,
        l: &mut LinearSystem,
        c: f64,
        relax: f64,
        part: f64,
        guess: &[f64],
        psi: &[f64],
        corr: &mut [f64],
        error_weights: &[f64],
    ) -> bool {
        corr.fill(0.0);
        if !self.direction.on() {
            self.jac_by_rows.renew(l);
        }
        let mut previous = 0.0;
        // An error in a constraint does not fade when steps get shorter: see how fast it goes in each step.
        if l.is_dae {
            self.rate = 1.0;
        }
        // Each round corrects all columns: sixteen at a time, and the last ones eight or four at once if they fit.
        for round in 0..4 {
            let mut size = 0.0f64;
            for j in (0..self.n_params).step_by(16) {
                let some = match self.n_params - j {
                    1..=4 => self.correct_some::<1>(l, j, c, relax, guess, psi, corr, error_weights),
                    5..=8 => self.correct_some::<2>(l, j, c, relax, guess, psi, corr, error_weights),
                    _ => self.correct_some::<4>(l, j, c, relax, guess, psi, corr, error_weights),
                };
                size = larger(size, some);
            }
            // How fast do the corrections shrink? Stop if too slowly.
            if round > 0 {
                self.rate = (0.3 * self.rate).max(size / previous);
                if size > SLOW * previous {
                    return size * part <= 1e-3 * self.enough;
                }
            }
            // Small enough: done.
            if size * self.rate.min(1.0) * part <= self.enough {
                return true;
            }
            previous = size;
        }
        false
    }

    /// One round for the `4 Q` columns from `first` on, or as many as there are. In `wide` they are side by side. Returns the
    /// size of the largest correction.
    fn correct_some<const Q: usize>(
        &mut self,
        l: &mut LinearSystem,
        first: usize,
        c: f64,
        relax: f64,
        guess: &[f64],
        psi: &[f64],
        corr: &mut [f64],
        error_weights: &[f64],
    ) -> f64 {
        if self.direction.on() {
            return self.correct_one(l, c, relax, guess, psi, corr, error_weights);
        }
        let n = self.n;
        let count = (4 * Q).min(self.n_params - first);
        let [a, b, done] = [guess, psi, &*corr].map(|x| side_by_side::<Q>(x, n, first, count));
        let turned = self.turned.as_chunks_mut::<Q>().0;
        let wide = self.wide.as_chunks_mut::<4>().0.as_chunks_mut::<Q>().0;
        // J times the columns.
        for (i, row) in turned[..n].iter_mut().enumerate() {
            *row = from_fn(|q| F64x4::from_array(&from_fn(|s| a[q][s][i] + done[q][s][i])));
        }
        self.jac_by_rows.times_many(turned, wide);
        // Plus df/dp.
        self.add_parameters(first, count, 4 * Q);
        // Minus the other side of the equation.
        let per_c = 1.0 / c;
        let wide = self.wide.as_chunks_mut::<4>().0.as_chunks_mut::<Q>().0;
        for (i, (row, mass)) in wide.iter_mut().zip(&self.mass_diagonal).enumerate() {
            let by = per_c * mass;
            for q in 0..Q {
                let known: [f64; 4] = from_fn(|s| b[q][s][i] + done[q][s][i]);
                for s in 0..4 {
                    row[q][s] -= by * known[s];
                }
            }
        }
        // Solve for the corrections of these columns.
        l.solve_many::<Q>(&mut self.wide[..4 * Q * n]);
        // Apply them, and find the largest.
        let mut most = 0.0;
        let (wide, step) = (self.wide.as_chunks::<4>().0.as_chunks::<Q>().0, &mut self.step);
        for x in 0..count {
            let column = (first + x) * n..(first + x + 1) * n;
            for (v, row) in step.iter_mut().zip(wide) {
                *v = relax * row[x / 4][x % 4];
            }
            for (to, v) in corr[column.clone()].iter_mut().zip(&*step) {
                *to += v;
            }
            most = larger(most, rms(step, &error_weights[column]));
        }
        most
    }

    /// The same for the column of a recorded solve: eight at a time would only cost time.
    fn correct_one(&mut self, l: &mut LinearSystem, c: f64, relax: f64, guess: &[f64], psi: &[f64], corr: &mut [f64], error_weights: &[f64]) -> f64 {
        let (at, side) = self.wide[..2 * self.n].split_at_mut(self.n);
        for i in 0..self.n {
            at[i] = guess[i] + corr[i];
            side[i] = self.param_jac[i] - self.mass_diagonal[i] * (psi[i] + corr[i]) / c;
        }
        add_jac_times(&l.jac_pattern, &l.jac, at, side);
        l.solve(side);
        for (corr, v) in corr.iter_mut().zip(&mut *side) {
            *v *= relax;
            *corr += *v;
        }
        rms(side, error_weights)
    }

    /// Solves with the factors in `l`, for all columns at once.
    pub(crate) fn solve(&mut self, l: &mut LinearSystem, columns: &mut [f64]) {
        if self.direction.on() {
            return l.solve(columns);
        }
        let n = self.n;
        for some in columns.chunks_mut(SIDES * n) {
            self.wide.fill(0.0);
            for (x, column) in some.chunks_exact(n).enumerate() {
                for (row, &v) in self.wide.as_chunks_mut::<SIDES>().0.iter_mut().zip(column) {
                    row[x] = v;
                }
            }
            l.solve_many::<2>(&mut self.wide[..SIDES * n]);
            for (x, column) in some.chunks_exact_mut(n).enumerate() {
                for (v, row) in column.iter_mut().zip(self.wide.as_chunks::<SIDES>().0) {
                    *v = row[x];
                }
            }
        }
    }

    /// One over the error allowed in each number of the columns `at`. The change that a parameter makes when it grows by
    /// its own size gets the tolerance of the state.
    pub(crate) fn allowed(&self, at: &[f64], o: SolverOptions<'_>, per: &mut [f64]) {
        let share = if self.direction.on() { SHARE } else { 1.0 };
        for j in 0..self.n_params {
            for i in 0..self.n {
                let at_i = at[j * self.n + i];
                per[j * self.n + i] = share / (o.floor(i) / self.param_scales[j] + o.rtol * at_i.abs());
            }
        }
    }
}

/// Adds column `k` of `J`, times each of the eight numbers in `v`, to eight columns that are side by side.
#[inline]
fn add_eight(l: &LinearSystem, k: usize, v: &[f64; SIDES], wide: &mut [f64]) {
    let v0 = F64x4::load(v, 0);
    let v1 = F64x4::load(v, 4);
    let entries = l.jac_pattern.column(k);
    for (&i, &d) in l.jac_pattern.rows[entries.clone()].iter().zip(&l.jac[entries]) {
        let by = F64x4::splat(d);
        let row = &mut wide[SIDES * i..SIDES * i + SIDES];
        F64x4::fma(by, v0, F64x4::load(row, 0)).store(row, 0);
        F64x4::fma(by, v1, F64x4::load(row, 4)).store(row, 4);
    }
}

/// The `count` columns of `x` from `first` on, and the first one again in the places that are left.
#[inline(always)]
fn side_by_side<const Q: usize>(x: &[f64], n: usize, first: usize, count: usize) -> [[&[f64]; 4]; Q] {
    let mut columns = x[first * n..][..count * n].chunks_exact(n);
    let one = &x[first * n..][..n];
    from_fn(|_| from_fn(|_| columns.next().unwrap_or(one)))
}

/// The largest error of the state or a column, each measured by itself.
pub(crate) fn worst(x: &[f64], error_weights: &[f64], n: usize) -> f64 {
    let mut most = rms(&x[..n], &error_weights[..n]);
    for (x, per) in x[n..].chunks_exact(n).zip(error_weights[n..].chunks_exact(n)) {
        most = larger(most, rms(x, per));
    }
    most
}

/// How fast the state changes at an instant. Without a mass matrix that is f. Otherwise it takes a solve of its own, as in
/// `SolverCache::settle`: a constraint does not say how fast its states go, and the state may not fulfil it.
#[derive(Clone)]
pub(crate) struct StateDerivative {
    pub(crate) has_mass_matrix: bool,
    pub(crate) cache: Vec<SolverCache>,
    pub(crate) span: f64,
    pub(crate) rtol: f64,
    /// The absolute tolerance of each state; only with a mass matrix.
    pub(crate) atol: Vec<f64>,
    /// As in `ForwardSensitivities`.
    pub(crate) direction: ParamDirection,
}

impl StateDerivative {
    pub(crate) fn new(has_mass_matrix: bool, n: usize, span: f64, o: SolverOptions<'_>) -> StateDerivative {
        let atol = (0..if has_mass_matrix { n } else { 0 }).map(|i| o.floor(i)).collect();
        StateDerivative { has_mass_matrix, cache: vec![], span, rtol: o.rtol, atol, direction: ParamDirection::default() }
    }

    pub(crate) fn at<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64]) -> Vec<f64> {
        if !self.has_mass_matrix {
            let mut f = vec![0.0; y.len()];
            p.rhs(t, y, &mut f);
            return f;
        }
        let mut near = y.to_vec();
        if self.settle(p, t, &mut near) { self.cache[0].time_derivative.clone() } else { vec![f64::NAN; y.len()] }
    }

    /// Moves `y` onto the constraints of a DAE.
    pub(crate) fn settle<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &mut [f64]) -> bool {
        if self.cache.is_empty() {
            self.cache.push(SolverCache::new(p));
        }
        let o = SolverOptions { rtol: self.rtol, atol: (&self.atol).into(), ..SolverOptions::default() };
        self.cache[0].settle(p, t, self.span, y, o)
    }

    /// The same for a state inside a step, with its columns if there are any.
    pub(crate) fn settle_inside<P: OdeProblem>(&mut self, p: &mut P, t: f64, n: usize, y: &mut [f64]) -> bool {
        self.settle(p, t, &mut y[..n]) && self.settle_columns(p, t, n, y)
    }

    /// Only the columns: the `n` states are on the constraints already.
    pub(crate) fn settle_columns<P: OdeProblem>(&mut self, p: &mut P, t: f64, n: usize, y: &mut [f64]) -> bool {
        if y.len() == n {
            return true;
        }
        let l = &mut self.cache[0].linear;
        let mass = l.diagonal_mass().unwrap_or_default();
        let Some(mut s) = ForwardSensitivities::new(p, self.direction.clone(), mass, n, y.len(), NEWTON) else { return false };
        let (state, columns) = y.split_at_mut(n);
        s.differentiate(p, l, t, state) && s.settle(l, columns)
    }
}

/// What happens to the columns at an event or a stop at the time `t`, which itself moves with the parameters.
///
/// Around it, `answer` changes the state. If `shift` is the derivative of the time, a column is first moved along
/// with the instant, `s + f shift`, then through the change of the state, and then back, `s - f shift`, now with the
/// equations after it. So `f` is needed at `t` on both sides.
#[derive(Clone)]
pub(crate) struct EventSensitivityUpdate {
    pub(crate) n: usize,
    pub(crate) shift: Vec<f64>,
    pub(crate) f: Vec<f64>,
}

impl EventSensitivityUpdate {
    /// Moves the columns along with event `i`. If the event function crosses zero with less than the slope `least`, the
    /// time of the event has no derivative that can be trusted, and the columns become NaN.
    pub(crate) fn of_event<P: OdeProblem>(
        r: &mut StateDerivative,
        p: &mut P,
        i: usize,
        t: f64,
        n: usize,
        least: f64,
        y: &mut [f64],
    ) -> EventSensitivityUpdate {
        let m = r.direction.columns(p);
        // f just before the event, and the derivatives of the event function.
        let (state, columns) = y.split_at_mut(n);
        let f = r.at(p, t, state);
        let mut g = vec![0.0; 1 + n + m];
        r.direction.slopes(1 + n, &mut g, |g| p.event_gradient(i, t, state, g));
        let (by_y, by_p) = g[1..].split_at(n);
        // How fast the event function changes along the solution.
        let mut along = g[0];
        for k in 0..n {
            along += by_y[k] * f[k];
        }
        // How the time of the event moves with each parameter.
        // The column of a recorded solve then stays with the instant: on the way back, all derivatives become NaN.
        let mut shift = vec![if r.direction.on() { 0.0 } else { f64::NAN }; m];
        if along.abs() > least {
            for j in 0..m {
                let mut sum = by_p[j];
                for k in 0..n {
                    sum += by_y[k] * columns[j * n + k];
                }
                shift[j] = -sum / along;
            }
        }
        // Move the columns along, then through the change of the state.
        let k = EventSensitivityUpdate { n, shift, f };
        k.move_by(1.0, columns);
        r.direction.through(&k.shift, &mut columns[..n * m], |shift, columns| p.event_sensitivities(i, t, state, shift, columns));
        k
    }

    /// The same for the next answer to a stop.
    pub(crate) fn of_stop<P: OdeProblem>(r: &mut StateDerivative, p: &mut P, t: f64, n: usize, y: &mut [f64]) -> EventSensitivityUpdate {
        let m = r.direction.columns(p);
        let mut k = EventSensitivityUpdate { n, shift: vec![0.0; m], f: vec![] };
        // How the time of the stop moves with each parameter.
        r.direction.slopes(0, &mut k.shift, |shift| p.stop_time_gradient(t, shift));
        let (state, columns) = y.split_at_mut(n);
        if k.moves() {
            k.f = r.at(p, t, state);
        }
        // Move the columns along, then through the change of the state.
        k.move_by(1.0, columns);
        r.direction.through_stop(p, t, state, &k.shift, &mut columns[..n * m]);
        k
    }

    /// After the answer: moves the columns back.
    pub(crate) fn done<P: OdeProblem>(&mut self, r: &mut StateDerivative, p: &mut P, t: f64, y: &mut [f64]) {
        if !self.moves() {
            return;
        }
        let (state, columns) = y.split_at_mut(self.n);
        self.f = r.at(p, t, state);
        self.move_by(-1.0, columns);
    }

    pub(crate) fn moves(&self) -> bool {
        self.shift.iter().any(|&v| v != 0.0)
    }

    /// Adds the slopes `f`, `way * shift` times, to each column.
    pub(crate) fn move_by(&self, way: f64, columns: &mut [f64]) {
        for (j, &shift) in self.shift.iter().enumerate() {
            if shift == 0.0 {
                continue;
            }
            for i in 0..self.n {
                columns[j * self.n + i] += way * shift * self.f[i];
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/sens_tests.rs"]
mod tests;
