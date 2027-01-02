//! Going back through a solve: how a single number, such as a misfit, depends on the first state and on the parameters.
//!
//! The number depends on the saved states, and the user says how: a weight for each of them. While the solver steps
//! forward, a `Tape` notes what each step did. `Tape::back` then goes through the notes from the last to the first,
//! and asks at each: what does a change before this step do to the number? That costs about the same for one parameter
//! and for a thousand. The result is the exact derivative of the numbers that the solver returned; the step sizes
//! count as given. D. Beigel, M. S. Mommer, L. Wirsching and H. G. Bock, Numerische Mathematik 126 (2014), 383;
//! A. Sandu, Advances in Automatic Differentiation (2008), 1.

use crate::derivatives::radau_sens::spread_radau;
use crate::derivatives::rosenbrock_sens::HessianProducts;
use crate::derivatives::sens::StateDerivative;
use crate::linear::selector::rounds_for_factors;
use crate::linear::systems::LinearSystem;
use crate::methods::bdf::{DRIFT, HARMONIC, MOST, ROW, SLOW, alpha, relaxation, rescaling};
use crate::methods::rosenbrock::SolverCache;
use crate::problem::{OdeProblem, SparsityPattern};
use crate::stepping::track::point_in_step;
use crate::vector::{all_finite, column_times, copy};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum TapeEntryKind {
    /// The solve starts from a state, at first or after an event or a stop.
    Start,
    /// In a DAE, before a start or at the end: the states without a rate were found from the constraints.
    Settle,
    Step,
    /// An event, by its number, or the answer to a stop, counted from 0.
    Event(usize),
    Stop(usize),
}

/// `t` is the end of a step, `h` its size with its sign, and `k` its order, or for Rosenbrock methods the number of its first `HessianProducts`. `at` counts what the tape stores for notes
/// of this kind.
#[derive(Clone, Copy)]
pub(crate) struct TapeEntry {
    pub(crate) kind: TapeEntryKind,
    pub(crate) t: f64,
    pub(crate) h: f64,
    pub(crate) k: usize,
    pub(crate) at: usize,
    /// Where in the step the solve went on: 1 at its end, less at an event.
    pub(crate) end: f64,
}

/// Which kind of method made the steps.
#[derive(Clone, Copy, Default)]
pub(crate) enum MethodFamily {
    #[default]
    Bdf,
    Dirk,
    Radau,
    Rosenbrock,
}

/// The coefficients of the method that made the steps. Those that its kind does not have are empty; the names are those of
/// `Dirk` and `Rosenbrock`. For states inside a step, `first` and `last` are the slopes that belong to its two ends.
#[derive(Clone, Default)]
pub(crate) struct MethodCoefficients {
    pub(crate) family: MethodFamily,
    pub(crate) stages: usize,
    pub(crate) gamma: f64,
    pub(crate) a: Vec<f64>,
    pub(crate) middle: Vec<f64>,
    pub(crate) at: Vec<f64>,
    pub(crate) first: usize,
    pub(crate) last: usize,
    pub(crate) b: Vec<f64>,
    pub(crate) c: Vec<f64>,
    pub(crate) d: Vec<f64>,
    pub(crate) dense: Vec<f64>,
}

/// Not the number of any note or Jacobian.
pub(crate) const NOTHING: usize = usize::MAX;

#[derive(Clone, Default)]
pub struct Tape {
    /// A recorded solve can take one column along behind its state, so that its steps suit the derivatives too: that in the direction with these numbers, one for
    /// each parameter. The column starts as dy0/dp in this direction; see `along.rs`. Without a column the steps suit only the state.
    pub param_direction: Vec<f64>,
    /// Nothing is noted if this is false.
    pub(crate) on: bool,
    /// The most numbers it may hold. A solve that needs more ends with `TapeFull`.
    pub limit: Option<usize>,
    pub(crate) full: bool,
    pub(crate) n: usize,
    pub(crate) m: usize,
    pub(crate) coefficients: MethodCoefficients,
    /// The diagonal of the mass matrix.
    pub(crate) mass_diagonal: Vec<f64>,
    pub(crate) entries: Vec<TapeEntry>,
    /// The way back needs J and df/dp at each start, and for each step at its end or at each of its stages. So many points there are.
    pub(crate) slopes: usize,
    /// Either the way back computes them again, from the time and the state of each point, and what the model remembered there: `which` counts
    /// blocks of `memory`, with `size` numbers each.
    pub(crate) again: bool,
    pub(crate) times: Vec<f64>,
    pub(crate) states: Vec<f64>,
    pub(crate) which: Vec<usize>,
    pub(crate) memory: Vec<f64>,
    pub(crate) size: usize,
    /// Or they are stored. That takes far more room, but works for a model that does not say what it remembers.
    pub(crate) jac: Vec<f64>,
    pub(crate) param_jac: Vec<f64>,
    /// For Rosenbrock methods: second derivatives at each stage, or what is needed to compute them.
    pub(crate) hessian_products: HessianProducts,
    /// For each event or stop: the state before it, its rate before it, and that after it. And the derivatives of the event function by
    /// the time and the states, which are zeros for a stop.
    pub(crate) around: Vec<f64>,
    pub(crate) moves: Vec<f64>,
    /// The derivatives of the event function, or of the time of the stop, by the parameters: only those that are not zero, as each dose has a
    /// parameter for its time. Those of instant `i` end at `late_ends[i]`.
    pub(crate) late: Vec<(usize, f64)>,
    pub(crate) late_ends: Vec<usize>,
    pub(crate) instants: usize,
    pub(crate) stops: usize,
    /// For each saved state, the note that it belongs to. One more than there are: after all of them.
    pub(crate) place: Vec<usize>,
    /// If that state was moved onto the constraints by itself: which J belongs to it.
    pub(crate) bound: Vec<usize>,
    pub(crate) end: f64,
    /// The tolerance of the solve.
    pub(crate) rtol: f64,
}

impl Tape {
    pub fn new(on: bool) -> Tape {
        Tape { on, again: true, coefficients: MethodCoefficients { stages: 1, ..MethodCoefficients::default() }, ..Tape::default() }
    }

    /// How many numbers it holds.
    pub fn numbers(&self) -> usize {
        self.times.len()
            + self.states.len()
            + self.which.len()
            + self.memory.len()
            + self.jac.len()
            + self.param_jac.len()
            + self.hessian_products.values.len()
            + self.hessian_products.param_values.len()
            + self.hessian_products.k.len()
            + self.around.len()
            + self.moves.len()
            + 2 * self.late.len()
            + self.late_ends.len()
    }

    /// Forgets the solve before. The new one starts at `t`.
    pub(crate) fn clear<P: OdeProblem>(&mut self, p: &P, l: &LinearSystem, t: f64, rtol: f64) {
        if !self.on {
            return;
        }
        // A model of ours without events and stops has no occasion to change.
        let still = !P::outside() && p.n_events() == 0 && !p.next_stop(t).is_finite();
        *self = Tape {
            param_direction: std::mem::take(&mut self.param_direction),
            limit: self.limit,
            again: self.again && (still || p.n_switches().is_some()),
            size: p.n_switches().unwrap_or(0),
            n: p.n_states(),
            m: p.n_params(),
            mass_diagonal: l.diagonal_mass().unwrap_or_default(),
            rtol,
            ..Tape::new(true)
        };
    }

    /// The solve starts from here. `slopes` says whether steps follow.
    pub(crate) fn start<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, y: &[f64], slopes: bool) -> bool {
        if !self.on {
            return true;
        }
        if slopes && l.is_dae {
            self.note(TapeEntryKind::Settle, t, self.slopes);
        }
        self.note(TapeEntryKind::Start, t, self.slopes);
        !slopes || self.keep_slopes(p, l, t, y)
    }

    /// `y` was moved onto the constraints, at the end of a DAE or before an event.
    pub(crate) fn settled<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, y: &[f64]) -> bool {
        if !self.on {
            return true;
        }
        self.note(TapeEntryKind::Settle, t, self.slopes);
        self.keep_slopes(p, l, t, y)
    }

    /// Notes anything but a step.
    fn note(&mut self, what: TapeEntryKind, t: f64, at: usize) {
        self.entries.push(TapeEntry { kind: what, t, h: 0.0, k: 0, at, end: 1.0 });
    }

    /// A step ended at `t`. What it leaves, such as `J`, comes next.
    pub(crate) fn note_step(&mut self, t: f64, h: f64, order: usize) {
        self.entries.push(TapeEntry { kind: TapeEntryKind::Step, t, h, k: order, at: self.slopes, end: 1.0 });
    }

    /// A step of BDF ended at `t` in the state `y`.
    pub(crate) fn step<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, h: f64, order: usize, y: &[f64]) -> bool {
        self.note_step(t, h, order);
        self.keep_slopes(p, l, t, y)
    }

    /// The step from `t` was thrown away, because the model switched its equations at its start.
    pub(crate) fn drop_step(&mut self) {
        self.entries.pop_if(|last| last.kind == TapeEntryKind::Step);
    }

    /// The solve goes on from the point `end` inside the last step, where an event is.
    pub(crate) fn cut_step(&mut self, end: f64) {
        if let Some(step) = self.entries.last_mut().filter(|last| last.kind == TapeEntryKind::Step) {
            step.end = end;
        }
    }

    /// The way back needs J and df/dp here. False if the model does not give both, or if there is no room for them.
    pub(crate) fn keep_slopes<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, y: &[f64]) -> bool {
        let y = &y[..self.n];
        self.full = self.limit.is_some_and(|limit| self.numbers() > limit);
        if self.full {
            return false;
        }
        if self.again {
            self.note_point(p, t, y);
        }
        self.slopes += 1;
        // If they are computed later, the first point tells whether that will work.
        if self.again && self.slopes > 1 {
            return true;
        }
        l.jacobians += 1;
        let (nz, nzp) = (l.jac.len(), p.param_jac_pattern().rows.len());
        if self.again {
            return p.jac(t, y, &mut vec![0.0; nz]) && p.param_jac(t, y, &mut vec![0.0; nzp]);
        }
        // The model writes them into the tape.
        let (j, jp) = (self.jac.len(), self.param_jac.len());
        self.jac.resize(j + nz, 0.0);
        self.param_jac.resize(jp + nzp, 0.0);
        p.jac(t, y, &mut self.jac[j..]) && p.param_jac(t, y, &mut self.param_jac[jp..])
    }

    /// Stores the state itself and not how to find it again, so that J will be the same to the last bit.
    pub(crate) fn note_point<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64]) {
        self.times.push(t);
        self.states.extend_from_slice(&y[..self.n]);
        if self.size == 0 {
            return;
        }
        let old = self.memory.len();
        self.memory.resize(old + self.size, 0.0);
        let (before, now) = self.memory.split_at_mut(old);
        p.save_switches(now);
        // Mostly the model has not changed since the last point.
        if before.ends_with(now) {
            self.memory.truncate(old);
        }
        self.which.push(self.memory.len() / self.size - 1);
    }

    /// Before the answer to event `i`. If its function crosses zero with less than the slope `least`, its time has no derivative
    /// that can be trusted, and the gradient becomes NaN.
    pub(crate) fn before_event<P: OdeProblem>(&mut self, r: &mut StateDerivative, p: &mut P, i: usize, t: f64, least: f64, y: &[f64]) {
        if !self.on {
            return;
        }
        self.note(TapeEntryKind::Event(i), t, self.instants);
        let f = r.at(p, t, y);
        let mut g = vec![0.0; 1 + self.n + self.m];
        p.event_gradient(i, t, y, &mut g);
        // How fast the event function changes along the solution takes the place of its derivative by the time.
        for j in 0..self.n {
            g[0] += g[1 + j] * f[j];
        }
        let crosses = g[0].abs() > least;
        if !crosses {
            g[0] = f64::NAN;
        }
        self.around.extend_from_slice(y);
        self.around.extend_from_slice(&f);
        self.moves.extend_from_slice(&g[..1 + self.n]);
        self.keep_late(&g[1 + self.n..]);
    }

    fn keep_late(&mut self, slope: &[f64]) {
        self.late.extend(slope.iter().copied().enumerate().filter(|&(_, v)| v != 0.0));
        self.late_ends.push(self.late.len());
    }

    /// The place in `late` of what belongs to instant `at`.
    fn late_at(&self, at: usize) -> std::ops::Range<usize> {
        at.checked_sub(1).map_or(0, |before| self.late_ends[before])..self.late_ends[at]
    }

    /// Before the next answer to a stop. Returns whether its time moves with a parameter.
    pub(crate) fn before_stop<P: OdeProblem>(&mut self, r: &mut StateDerivative, p: &mut P, t: f64, y: &[f64]) -> bool {
        if !self.on {
            return false;
        }
        self.note(TapeEntryKind::Stop(self.stops), t, self.instants);
        self.stops += 1;
        let f = r.at(p, t, y);
        let mut slope = vec![0.0; self.m];
        p.stop_time_gradient(t, &mut slope);
        self.keep_late(&slope);
        // As long as for an event, so that every instant has its place.
        self.moves.resize(self.moves.len() + 1 + self.n, 0.0);
        self.around.extend_from_slice(y);
        self.around.extend_from_slice(&f);
        !self.late_at(self.instants).is_empty()
    }

    /// After the answer: the rate with the equations that hold now.
    pub(crate) fn after<P: OdeProblem>(&mut self, r: &mut StateDerivative, p: &mut P, t: f64, y: &[f64]) {
        if !self.on {
            return;
        }
        self.around.extend_from_slice(&r.at(p, t, y));
        self.instants += 1;
    }

    /// The derivatives by the times of the stops at `t` are not known: NaN. False if an event was there too, whose time depends on the
    /// states, so that all derivatives are lost.
    pub(crate) fn lose_time(&mut self, t: f64) -> bool {
        if !self.on {
            return false;
        }
        for s in self.entries.iter().rev().take_while(|s| s.t == t) {
            match s.kind {
                TapeEntryKind::Step => return true,
                TapeEntryKind::Event(_) => return false,
                TapeEntryKind::Stop(_) => {
                    let own = self.late_at(s.at);
                    for (_, v) in &mut self.late[own] {
                        *v = f64::NAN;
                    }
                }
                TapeEntryKind::Start | TapeEntryKind::Settle => {}
            }
        }
        true
    }

    /// The next saved state belongs to the last note.
    pub(crate) fn saved(&mut self) {
        if !self.on {
            return;
        }
        self.place.push(self.entries.len() - 1);
        self.bound.push(NOTHING);
    }

    /// The next saved state lies inside the last step. After that step can come a note about an event in it.
    pub(crate) fn saved_inside(&mut self) {
        self.saved();
        if self.on && self.entries.last().is_some_and(|last| last.kind == TapeEntryKind::Settle) {
            *self.place.last_mut().unwrap() -= 1;
        }
    }

    /// That state was moved onto the constraints, to `y`.
    pub(crate) fn bind<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, y: &[f64]) -> bool {
        if !self.on {
            return true;
        }
        *self.bound.last_mut().unwrap() = self.slopes;
        self.keep_slopes(p, l, t, y)
    }

    /// Saved state `i` is now the one after all events at its time: that from which the solve starts again, or its end.
    pub(crate) fn moved(&mut self, i: usize) {
        if !self.on {
            return;
        }
        let last = self.entries.len() - 1;
        self.place[i] = if self.entries[last].kind == TapeEntryKind::Start { last } else { last + 1 };
        self.bound[i] = NOTHING;
    }
}

/// Even with new factors, a linear system of the way back takes about so many rounds of correction.
const ROUNDS: usize = 3;

/// What the way back works with. All are derivatives of the number. `state` is by the state just after the note at hand, and `x` the solution
/// of a linear system. For BDF, `after` and `before` are by the differences after a step and before it. For the other methods, `after`
/// has the parts of a step, each as long as a state: first by what each stage found, then by the state at the end, then by that at the start.
#[derive(Clone)]
pub(crate) struct AdjointState {
    pub(crate) state: Vec<f64>,
    pub(crate) after: Vec<f64>,
    pub(crate) before: Vec<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) linear_rhs: Vec<f64>,
    pub(crate) residual: Vec<f64>,
    pub(crate) have: bool,
    /// The rounds of correction beyond `ROUNDS` in each solution since the last factors, and how many of them take as long as new factors.
    pub(crate) more: f64,
    pub(crate) worth: f64,
    pub(crate) c: f64,
    pub(crate) mass_diagonal: Vec<f64>,
    /// See `Tape::exact`.
    pub(crate) exact: f64,
}

/// J and df/dp at the few points that one step of the way back needs: `at` says which.
#[derive(Clone)]
pub(crate) struct StepJacobians {
    at: Vec<usize>,
    pub(crate) count: usize,
    nz: usize,
    nzp: usize,
    /// Where df/dp has entries.
    param_jac_pattern: SparsityPattern,
    pub(crate) jac: Vec<f64>,
    pub(crate) param_jac: Vec<f64>,
    pub(crate) remembers: usize,
}

impl StepJacobians {
    fn new(most: usize, nz: usize, param_jac_pattern: SparsityPattern) -> StepJacobians {
        let nzp = param_jac_pattern.rows.len();
        StepJacobians {
            at: vec![0; most],
            count: 0,
            nz,
            nzp,
            param_jac_pattern,
            jac: vec![0.0; most * nz],
            param_jac: vec![0.0; most * nzp],
            remembers: NOTHING,
        }
    }

    fn place(&self, at: usize) -> usize {
        self.at.iter().position(|&a| a == at).expect("this point was fetched")
    }

    pub(crate) fn jac_at(&self, at: usize) -> &[f64] {
        &self.jac[self.place(at) * self.nz..][..self.nz]
    }

    /// `gradient += (df/dp)' x` at this point.
    pub(crate) fn through_parameters(&self, at: usize, x: &[f64], gradient: &mut [f64]) {
        add_transposed(&self.param_jac_pattern, &self.param_jac[self.place(at) * self.nzp..][..self.nzp], x, gradient);
    }
}

impl Tape {
    /// Gets J and df/dp at one more point: from the tape, or from the model as it was then.
    pub(crate) fn fetch<P: OdeProblem>(&self, q: &mut StepJacobians, p: &mut P, at: usize) -> bool {
        let i = q.count;
        q.at[i] = at;
        q.count += 1;
        let jac = &mut q.jac[i * q.nz..(i + 1) * q.nz];
        let by_p = &mut q.param_jac[i * q.nzp..(i + 1) * q.nzp];
        if !self.again {
            copy(jac, &self.jac[at * q.nz..(at + 1) * q.nz]);
            copy(by_p, &self.param_jac[at * q.nzp..(at + 1) * q.nzp]);
            return true;
        }
        if self.size > 0 && self.which[at] != q.remembers {
            q.remembers = self.which[at];
            p.restore_switches(&self.memory[q.remembers * self.size..(q.remembers + 1) * self.size]);
        }
        let y = &self.states[at * self.n..(at + 1) * self.n];
        p.jac(self.times[at], y, jac) && p.param_jac(self.times[at], y, by_p)
    }

    /// How many points belong to a step, from `TapeEntry.at` on.
    pub(crate) fn points_of_step(&self) -> usize {
        match self.coefficients.family {
            MethodFamily::Dirk => self.coefficients.stages - 1,
            MethodFamily::Bdf | MethodFamily::Radau | MethodFamily::Rosenbrock => self.coefficients.stages,
        }
    }

    /// A good `exact` for `back`. What the corrections leave adds up over the steps, so it has to be far smaller than the error that the steps make
    /// anyway. Measured on seven models with BDF, Kvaerno5 and Radau5 at tolerances from 1e-4 to 1e-9: with a hundredth of the tolerance, the error of the
    /// gradient has the same two digits as with 1e-10. With 1e-7 at a tolerance of 1e-9, it grew up to 130 times.
    pub fn exact(&self) -> f64 {
        (0.01 * self.rtol).clamp(1e-10, 1e-6)
    }

    /// Puts in `first` the derivatives by the first state, and in `gradient` those by the parameters, where the first state
    /// counts as given. `weights` has the derivatives by the saved states, one state after another. The model has to be the one that was
    /// solved, and `cache` was made for it. False if there are no usable factors.
    pub fn back<P: OdeProblem>(
        &self,
        p: &mut P,
        cache: &mut SolverCache,
        times: &[f64],
        weights: &[f64],
        exact: f64,
        first: &mut [f64],
        gradient: &mut [f64],
    ) -> bool {
        assert!(weights.len() == self.place.len() * self.n && first.len() == self.n && gradient.len() == self.m);
        // Leave the model as it is now.
        let mut now = vec![0.0; if self.again { self.size } else { 0 }];
        if !now.is_empty() {
            p.save_switches(&mut now);
        }
        let good = self.go_back(p, cache, times, weights, exact, first, gradient);
        if !now.is_empty() {
            p.restore_switches(&now);
        }
        good
    }

    pub(crate) fn go_back<P: OdeProblem>(
        &self,
        p: &mut P,
        cache: &mut SolverCache,
        times: &[f64],
        weights: &[f64],
        exact: f64,
        first: &mut [f64],
        gradient: &mut [f64],
    ) -> bool {
        let n = self.n;
        let l = &mut cache.linear;
        let mut b = AdjointState {
            state: vec![0.0; n],
            after: vec![0.0; (MOST.max(self.coefficients.stages) + 2) * n],
            before: vec![0.0; (MOST + 2) * n],
            x: vec![0.0; n],
            linear_rhs: vec![0.0; n],
            residual: vec![0.0; n],
            have: false,
            more: 0.0,
            worth: rounds_for_factors(l),
            c: 0.0,
            mass_diagonal: self.mass_diagonal.clone(),
            exact,
        };
        let mut q = StepJacobians::new(self.coefficients.stages + 2, l.jac_pattern.rows.len(), p.param_jac_pattern());
        let mut curves = HessianProducts {
            pattern: self.hessian_products.pattern.clone(),
            param_pattern: self.hessian_products.param_pattern.clone(),
            ..HessianProducts::default()
        };
        gradient.fill(0.0);
        // Saved states after the last note.
        let mut saved = self.place.len();
        self.add_saved(self.entries.len(), weights, &mut saved, &mut b.state);
        // The time that `state` belongs to.
        let mut t = self.end;
        for (i, &note) in self.entries.iter().enumerate().rev() {
            match note.kind {
                TapeEntryKind::Start => {
                    self.add_saved(i, weights, &mut saved, &mut b.state);
                    t = note.t;
                }
                TapeEntryKind::Settle => {
                    // A saved state at an event inside a step.
                    self.add_saved(i, weights, &mut saved, &mut b.state);
                    q.count = 0;
                    if !self.fetch(&mut q, p, note.at) || !self.back_settle(&mut b, l, &q, note.at, gradient) {
                        return false;
                    }
                    t = note.t;
                }
                TapeEntryKind::Event(_) | TapeEntryKind::Stop(_) => {
                    self.back_through(p, note, &mut b.state, gradient);
                    t = note.t;
                }
                TapeEntryKind::Step => {
                    // The states inside the step that were used: where the solve went on, and saved ones.
                    self.spread(&mut b, note, note.end);
                    while saved > 0 && self.place[saved - 1] == i {
                        saved -= 1;
                        copy(&mut b.state, &weights[saved * n..(saved + 1) * n]);
                        let bound = self.bound[saved];
                        q.count = 0;
                        if bound != NOTHING && !(self.fetch(&mut q, p, bound) && self.back_settle(&mut b, l, &q, bound, gradient)) {
                            return false;
                        }
                        let x = if times[saved] == t { note.end } else { point_in_step(times[saved], note.t, note.h) };
                        self.spread(&mut b, note, x);
                    }
                    // Back through the step, to the note before it.
                    let old = self.entries[i - 1];
                    q.count = 0;
                    for j in 0..self.points_of_step() {
                        if !self.fetch(&mut q, p, note.at + j) {
                            return false;
                        }
                    }
                    if old.kind == TapeEntryKind::Start
                        && matches!(self.coefficients.family, MethodFamily::Bdf | MethodFamily::Dirk)
                        && !self.fetch(&mut q, p, old.at)
                    {
                        return false;
                    }
                    let good = match self.coefficients.family {
                        MethodFamily::Bdf => self.back_bdf(&mut b, l, &q, note, old, gradient),
                        MethodFamily::Dirk => self.back_dirk(&mut b, l, &q, note, old, gradient),
                        MethodFamily::Radau => self.back_radau(&mut b, l, &q, note, gradient),
                        MethodFamily::Rosenbrock => {
                            self.fetch_hessian_products(&mut curves, p, note) && self.back_rosenbrock(&mut b, l, &q, &curves, note, gradient)
                        }
                    };
                    if !good {
                        return false;
                    }
                    t = old.t;
                }
            }
        }
        copy(first, &b.state);
        true
    }

    /// Adds the weights of the states that were saved at note `q`. `saved` counts down the states that are left.
    pub(crate) fn add_saved(&self, q: usize, weights: &[f64], saved: &mut usize, state: &mut [f64]) {
        while *saved > 0 && self.place[*saved - 1] == q {
            *saved -= 1;
            for (v, by) in state.iter_mut().zip(&weights[*saved * self.n..]) {
                *v += by;
            }
        }
    }

    /// `state`, at the point `x` of this step, was made from what the step found: gives each part its share. Clears `state`.
    pub(crate) fn spread(&self, b: &mut AdjointState, s: TapeEntry, x: f64) {
        match self.coefficients.family {
            MethodFamily::Bdf => b.spread_bdf(s, x, self.n),
            MethodFamily::Dirk => self.spread_dirk(b, s, x),
            MethodFamily::Radau => spread_radau(b, x),
            MethodFamily::Rosenbrock => self.spread_rosenbrock(b, x),
        }
        b.state.fill(0.0);
    }
}

impl AdjointState {
    /// For BDF a state is a sum of the differences after the step.
    pub(crate) fn spread_bdf(&mut self, s: TapeEntry, x: f64, n: usize) {
        // As in `look_back`.
        let x = x - 1.0;
        let mut c = 1.0;
        for j in 0..=s.k {
            if j > 0 {
                c *= (x + (j - 1) as f64) / j as f64;
            }
            if c != 0.0 {
                for i in 0..n {
                    self.after[j * n + i] += c * self.state[i];
                }
            }
        }
    }
}

impl Tape {
    pub(crate) fn back_bdf(
        &self,
        b: &mut AdjointState,
        l: &mut LinearSystem,
        q: &StepJacobians,
        s: TapeEntry,
        old: TapeEntry,
        gradient: &mut [f64],
    ) -> bool {
        if !self.back_differences(b, l, q, s, gradient) {
            return false;
        }
        let n = self.n;
        // Hand over to the note before.
        if old.kind == TapeEntryKind::Start {
            // The differences before the first step are the state and `h y'`.
            copy(&mut b.state, &b.before[..n]);
            self.back_slope(&mut b.state, &l.jac_pattern, q, old, s.h, &b.before[n..2 * n], gradient);
            b.after.fill(0.0);
        } else {
            b.rescale_back(s.k, s.h / old.h, n);
        }
        true
    }

    /// From the differences after a step, in `after`, to those before it, in `before`.
    pub(crate) fn back_differences(&self, b: &mut AdjointState, l: &mut LinearSystem, q: &StepJacobians, s: TapeEntry, gradient: &mut [f64]) -> bool {
        let n = self.n;
        // Difference `j` after the step is the new state minus the first `j` differences before it.
        b.linear_rhs.fill(0.0);
        for j in (0..s.k + 2).rev() {
            if j <= s.k {
                for i in 0..n {
                    b.before[j * n + i] = -b.linear_rhs[i];
                }
            }
            for i in 0..n {
                b.linear_rhs[i] += b.after[j * n + i];
            }
        }
        // The new state solves `M (psi + y - guess) / c = f(y)`. So `x` solves the transposed system.
        let c = s.h / alpha(s.k);
        if !b.solve(l, q.jac_at(s.at), c) {
            return false;
        }
        // `guess` is the sum of the differences, and `psi` a sum with other weights.
        for j in 0..=s.k {
            let by = (1.0 - HARMONIC[j] / alpha(s.k)) / c;
            for i in 0..n {
                b.before[j * n + i] = (by * b.mass_diagonal[i]).mul_add(b.x[i], b.before[j * n + i]);
            }
        }
        q.through_parameters(s.at, &b.x, gradient);
        true
    }
}

/// `out += A' x`, where `A` has these values.
pub(crate) fn add_transposed(pattern: &SparsityPattern, values: &[f64], x: &[f64], out: &mut [f64]) {
    for (j, out) in out[..pattern.filled()].iter_mut().enumerate() {
        let entries = pattern.column(j);
        *out += column_times(&pattern.rows[entries.clone()], &values[entries], x);
    }
}

impl AdjointState {
    /// Solves `(M / c - J)' x = side`. The factors of a later step help: each round corrects what they leave, until the last correction is
    /// smaller than `self.exact` times the solution. New factors only if that is slow, or if more rounds than usual have cost as much by now.
    pub(crate) fn solve(&mut self, l: &mut LinearSystem, jac: &[f64], c: f64) -> bool {
        copy(&mut l.jac, jac);
        let n = l.n;
        for attempt in 0..2 {
            if !self.have || attempt == 1 || (c / self.c - 1.0).abs() > DRIFT {
                if !l.factor(1.0 / c) {
                    return false;
                }
                self.have = true;
                self.more = 0.0;
                self.c = c;
            }
            let relax = relaxation(c, self.c);
            self.x.fill(0.0);
            copy(&mut self.residual, &self.linear_rhs);
            let mut previous = f64::INFINITY;
            for round in 1..=12usize {
                l.solve_transposed(&mut self.residual);
                let (mut change, mut size) = (0.0f64, 0.0f64);
                for i in 0..n {
                    let v = relax * self.residual[i];
                    self.x[i] += v;
                    change = change.max(v.abs());
                    size = size.max(self.x[i].abs());
                }
                if change <= self.exact * size {
                    self.more += round.saturating_sub(ROUNDS) as f64;
                    self.have = self.more <= self.worth;
                    return true;
                }
                let shrinks = change <= SLOW * previous;
                if !shrinks {
                    break;
                }
                previous = change;
                // What is left of the side: `side - M x / c + J' x`.
                for j in 0..n {
                    self.residual[j] = self.linear_rhs[j] - self.mass_diagonal[j] * self.x[j] / c;
                }
                add_transposed(&l.jac_pattern, jac, &self.x, &mut self.residual);
            }
        }
        // With factors of this very step, rounding is all that is left.
        all_finite(&self.x)
    }
}

impl Tape {
    /// The states without a rate were found from the constraints. So their weights go to the others and to the parameters. The rows
    /// of the identity in the matrix leave the weights of the others, plus what comes to them.
    pub(crate) fn back_settle(&self, b: &mut AdjointState, l: &mut LinearSystem, q: &StepJacobians, at: usize, gradient: &mut [f64]) -> bool {
        copy(&mut l.jac, q.jac_at(at));
        b.have = false;
        if !l.factor_constraints() {
            return false;
        }
        l.solve_transposed(&mut b.state);
        // Only the constraints count here.
        for i in 0..self.n {
            b.residual[i] = if b.mass_diagonal[i] == 0.0 { b.state[i] } else { 0.0 };
        }
        q.through_parameters(at, &b.residual, gradient);
        for i in 0..self.n {
            if b.mass_diagonal[i] == 0.0 {
                b.state[i] = 0.0;
            }
        }
        true
    }

    /// `slope` is the derivative by `h y'` at the start `s`, where `M y' = f`. Adds what follows for the state there. The slope of a state without a
    /// rate only served as a guess, and has no influence on where the step ends.
    pub(crate) fn back_slope(
        &self,
        state: &mut [f64],
        model: &SparsityPattern,
        q: &StepJacobians,
        s: TapeEntry,
        h: f64,
        slope: &[f64],
        gradient: &mut [f64],
    ) {
        let v: Vec<f64> = slope.iter().zip(&self.mass_diagonal).map(|(v, m)| if *m == 0.0 { 0.0 } else { h * v / m }).collect();
        add_transposed(model, q.jac_at(s.at), &v, state);
        q.through_parameters(s.at, &v, gradient);
    }
}

impl AdjointState {
    /// The differences before this step are those after the last one, brought to a step size `by` times as large.
    pub(crate) fn rescale_back(&mut self, k: usize, by: f64, n: usize) {
        let r = rescaling(k, by);
        self.after.fill(0.0);
        copy(&mut self.after[..n], &self.before[..n]);
        for j in 1..=k {
            for m in 1..=k {
                for i in 0..n {
                    self.after[j * n + i] = r[j * ROW + m].mul_add(self.before[m * n + i], self.after[j * n + i]);
                }
            }
        }
    }
}

impl Tape {
    /// Back through an event or a stop, which changed the state from `y` to `h(t, y, p)` at a time that may move with the state and the
    /// parameters. The rule is the transpose of that in `EventSensitivityUpdate`.
    pub(crate) fn back_through<P: OdeProblem>(&self, p: &mut P, s: TapeEntry, state: &mut [f64], gradient: &mut [f64]) {
        let n = self.n;
        // Nothing that comes later counts.
        if state.iter().all(|&v| v == 0.0) {
            return;
        }
        let at = &self.around[3 * n * s.at..3 * n * (s.at + 1)];
        let moves = &self.moves[(1 + n) * s.at..(1 + n) * (s.at + 1)];
        let late = &self.late[self.late_at(s.at)];
        // What the number gains if the instant is later: it goes on with the rate before instead of that after.
        let mut later = 0.0;
        for i in 0..n {
            later -= state[i] * at[2 * n + i];
        }
        // Through the change of the state.
        later += match s.kind {
            TapeEntryKind::Event(i) => p.event_adjoint(i, s.t, &at[..n], state, gradient),
            TapeEntryKind::Stop(i) => p.stop_adjoint(i, s.t, &at[..n], state, gradient),
            _ => 0.0,
        };
        for i in 0..n {
            later += state[i] * at[n + i];
        }
        // The instant moves with the parameters, and that of an event with the state too.
        if matches!(s.kind, TapeEntryKind::Stop(_)) {
            for &(j, v) in late {
                gradient[j] += later * v;
            }
        } else if later != 0.0 {
            for i in 0..n {
                state[i] -= later / moves[0] * moves[1 + i];
            }
            for &(j, v) in late {
                gradient[j] -= later / moves[0] * v;
            }
            // The time of the event has no derivative.
            if moves[0].is_nan() {
                gradient.fill(f64::NAN);
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/tape_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "../tests/dae_sens_tests.rs"]
pub(crate) mod dae_tests;

#[cfg(test)]
#[path = "../tests/all_sens_tests.rs"]
mod all_tests;
