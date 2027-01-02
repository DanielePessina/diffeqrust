//! What a solve is asked to do, and what it reports.

use crate::choose::Method;
use crate::linear::selector::LinearSolver;
use crate::stepping::adaptive_atol::INITIAL_ATOL;
use crate::vector::all_finite;
use lu::F64x4;

/// How a solve ended. The numbers are the codes of the C interface, which Python knows too.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Status {
    Success = 0,
    /// `max_steps` attempts were used before reaching `t1`.
    MaxSteps = 2,
    /// Even the shortest step that still moves `t` had too large an error, though all its numbers were finite. The solution may go to
    /// infinity or jump here, or the tolerance is too tight. See `least_step`.
    StepTooSmall = 3,
    /// The state or derivative stopped being finite and a smaller step did not help.
    NonFinite = 4,
    /// Rejected before stepping: empty or non-finite input, or a bad option.
    BadInput = 5,
    /// The matrix of an implicit method could not be factored, even with a much smaller step.
    Singular = 7,
    /// No state that satisfies the equations without a derivative was found near the start, an event or a stop. If two events or stops at one
    /// time fit only together, put both changes in one.
    Inconsistent = 10,
    /// The mass matrix is singular, and this method is only for ODEs. An explicit method takes no mass matrix at all.
    NotForDaes = 9,
    /// An event ended the solve early.
    Stopped = 8,
    /// Sensitivities were asked for, but this method or model cannot give them.
    NoSensitivities = 11,
    /// An event function only touched zero, so the time of the event has no derivative by the parameters.
    NoDerivative = 12,
    /// The tape for the way back reached its limit; see `Tape::limit`.
    TapeFull = 13,
}

/// The absolute tolerance: a number, or one for each state, where infinity leaves a state out. `1e-9.into()` and `(&list).into()` make one.
/// `Auto`: each state gets a thousandth of `rtol` times its largest value so far; see `stepping/adaptive_atol.rs`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Atol<'a> {
    Same(f64),
    Each(&'a [f64]),
    Auto,
}

impl From<f64> for Atol<'_> {
    fn from(floor: f64) -> Self {
        Atol::Same(floor)
    }
}

impl<'a, T: AsRef<[f64]> + ?Sized> From<&'a T> for Atol<'a> {
    fn from(floors: &'a T) -> Self {
        Atol::Each(floors.as_ref())
    }
}

/// `error <= atol + rtol * max(|y_old|, |y_new|)` in the RMS sense over components, for the error of one step.
#[derive(Clone, Copy)]
pub struct SolverOptions<'a> {
    pub rtol: f64,
    pub atol: Atol<'a>,
    /// First step size; 0 picks one automatically.
    pub h0: f64,
    /// Largest step size; 0 means the whole interval.
    pub h_max: f64,
    pub max_steps: usize,
    /// The highest order that BDF may use, from 1 to 6.
    pub max_order: usize,
    /// For how many steps BDF and the ESDIRK methods may keep a Jacobian, if Newton's method goes well with it. 0: each
    /// factorisation gets a new one. None: 50 if it takes more than 10 evaluations, by differences, otherwise 0.
    /// See docs/jacobian-reuse.md.
    pub keep_jacobian: Option<usize>,
    /// An explicit method goes on with this implicit one where the model is stiff; see `methods/auto.rs`.
    pub stiff: Option<Method>,
    /// Who solves the linear systems, only for BDF.
    pub linear: LinearSolver,
    /// A state saved at the instant of an event or a stop is the one before it, not the one after.
    pub before: bool,
}

impl Default for SolverOptions<'_> {
    fn default() -> Self {
        SolverOptions {
            rtol: 1e-6,
            atol: Atol::Same(1e-9),
            h0: 0.0,
            h_max: 0.0,
            max_steps: 100_000,
            max_order: 5,
            keep_jacobian: None,
            stiff: None,
            linear: LinearSolver::Auto,
            before: false,
        }
    }
}

/// What happened. `t` is where the state in `y` belongs, also after a failure.
#[derive(Clone, Copy, Debug)]
pub struct SolveReport {
    pub status: Status,
    pub t: f64,
    pub evals: usize,
    pub accepted: usize,
    pub rejected: usize,
    /// Only for implicit methods.
    pub jacobians: usize,
    pub factorisations: usize,
    /// Products by the Jacobian, for GMRES.
    pub products: usize,
    pub events: usize,
    /// Since when `SolverOptions::stiff` has solved it. None: never.
    pub stiff_from: Option<f64>,
}

impl SolveReport {
    pub(crate) fn new(status: Status, t: f64) -> SolveReport {
        SolveReport { status, t, evals: 0, accepted: 0, rejected: 0, jacobians: 0, factorisations: 0, products: 0, events: 0, stiff_from: None }
    }
}

/// Why an attempt at a step failed: `finite` says whether all numbers were, and `singular` whether the matrix had no factors. This is
/// the status of the solve if no shorter step is left.
pub(crate) fn why_failed(singular: bool, finite: bool) -> Status {
    if !finite {
        Status::NonFinite
    } else if singular {
        Status::Singular
    } else {
        Status::StepTooSmall
    }
}

/// Whether a solve of `y` from `t0` to `t1` can start. Written so that a NaN option fails.
pub(crate) fn valid(o: SolverOptions<'_>, n: usize, y: &[f64], t0: f64, t1: f64) -> bool {
    let fits = |floor: f64| floor >= 0.0 && o.rtol + floor > 0.0;
    let floors = match o.atol {
        Atol::Same(floor) => fits(floor),
        Atol::Each(floors) => floors.len() == n && floors.iter().all(|&floor| fits(floor)),
        Atol::Auto => o.rtol > 0.0,
    };
    let options = floors && o.rtol >= 0.0 && o.h0 >= 0.0 && o.h_max >= 0.0;
    options && n > 0 && t0.is_finite() && t1.is_finite() && all_finite(y)
}

impl SolverOptions<'_> {
    /// The longest step in a solve of this length.
    pub(crate) fn longest(&self, span: f64) -> f64 {
        if self.h_max > 0.0 { self.h_max.min(span.abs()) } else { span.abs() }
    }

    /// The absolute tolerance of state `i`. Never quite zero: a state that is zero and stays zero has no error, and 0 / 0 would refuse its steps.
    #[inline(always)]
    pub(crate) fn floor(&self, i: usize) -> f64 {
        let floor = match self.atol {
            Atol::Same(floor) => floor,
            Atol::Each(floors) => floors[i],
            Atol::Auto => INITIAL_ATOL,
        };
        floor.max(f64::MIN_POSITIVE)
    }

    #[inline(always)]
    pub(crate) fn floors(&self, i: usize) -> F64x4 {
        let floors = match self.atol {
            Atol::Same(floor) => F64x4::splat(floor),
            Atol::Each(floors) => F64x4::load(floors, i),
            Atol::Auto => F64x4::splat(INITIAL_ATOL),
        };
        F64x4::max(floors, F64x4::splat(f64::MIN_POSITIVE))
    }
}
