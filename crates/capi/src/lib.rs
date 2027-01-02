//! The C interface: `bde_solve` integrates a model whose functions are C function pointers. For those whose functions have the form of SymEngine's, see `prepared.rs`.
//!
//! An array is a pointer and its length, and the pointer may be anything if the length is 0. Each function that is `unsafe` here trusts its
//! caller that the arrays are as long as given, that nobody else uses those for results during the call, and that every function is what it should be.

mod border;
mod dense;
mod handles;
mod matrices;
mod model;
mod places;
mod prepared;
#[cfg(test)]
mod tests;

use bde::{Atol, Crossing, LinearSolver, Method, OdeProblem, SavedStates, SolveReport, SolverCache, SolverOptions, SparsityPattern, integrate};
use border::{Answer, Fill, guard, slice, slice_mut};
use std::ffi::c_void;

/// 1 if this library was built for x86-64 processors with fused multiply-add and four numbers at once, and runs on no others. See `build.sh`.
#[unsafe(no_mangle)]
pub extern "C" fn bde_needs_v3() -> i32 {
    i32::from(cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))
}

/// A model made of C functions, for one solve.
struct CallbackProblem<'a> {
    n: usize,
    f: Option<Fill>,
    jac: Option<Fill>,
    event: Option<Fill>,
    on_event: Option<Answer>,
    ctx: *mut c_void,
    jac_pattern: SparsityPattern,
    /// In the order of the pattern. Empty: the identity.
    mass_matrix: &'a [f64],
    /// For each event function: positive if only going up counts, negative if only going down, 0 for both.
    ways: &'a [i32],
    /// The instants where the solver stops to change the state, in the direction of the solve, and how many it has passed.
    stops: &'a [f64],
    given: usize,
}

impl CallbackProblem<'_> {
    fn fill(&self, f: Option<Fill>, t: f64, y: &[f64], out: &mut [f64]) {
        let f = f.expect("the model does not have this function");
        // SAFETY: the caller of `bde_solve` promises that this is such a function. It gets the lengths of both arrays.
        unsafe { f(t, y.as_ptr(), y.len(), out.as_mut_ptr(), out.len(), self.ctx) }
    }

    fn answer(&self, i: usize, t: f64, y: &mut [f64]) -> bool {
        let f = self.on_event.expect("the model does not have this function");
        // SAFETY: as in `fill`.
        unsafe { f(i as u64, t, y.as_mut_ptr(), y.len(), self.ctx) != 0 }
    }
}

impl OdeProblem for CallbackProblem<'_> {
    fn outside() -> bool {
        true
    }
    fn n_states(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.fill(self.f, t, y, out);
    }
    fn jac_pattern(&self) -> SparsityPattern {
        self.jac_pattern.clone()
    }
    fn jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        if self.jac.is_some() {
            self.fill(self.jac, t, y, out);
        }
        self.jac.is_some()
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        put_mass(self.mass_matrix, out)
    }
    fn n_events(&self) -> usize {
        self.ways.len()
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.fill(self.event, t, y, out);
    }
    fn crossing(&self, i: usize) -> Crossing {
        crossing(self.ways[i])
    }
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        self.answer(i, t, y)
    }
    fn next_stop(&self, _: f64) -> f64 {
        next_stop(self.stops, self.given)
    }
    /// One stop at a time.
    fn on_stop(&mut self, t: f64, y: &mut [f64]) {
        self.given += 1;
        self.answer(self.ways.len() + self.given - 1, t, y);
    }
}

fn put_mass(mass: &[f64], out: &mut [f64]) -> bool {
    out[..mass.len()].copy_from_slice(mass);
    !mass.is_empty()
}

fn crossing(way: i32) -> Crossing {
    match way {
        1.. => Crossing::Up,
        0 => Crossing::Both,
        _ => Crossing::Down,
    }
}

fn next_stop(stops: &[f64], given: usize) -> f64 {
    stops.get(given).copied().unwrap_or(f64::INFINITY)
}

/// How many numbers `counters` has for each solve.
const COUNTERS: usize = 10;

/// `keep_jacobian` as Python gives it: below 0, the solver decides.
fn kept(steps: i64) -> Option<usize> {
    usize::try_from(steps).ok()
}

/// A number that Python may leave out: then it is 0.
fn given(number: f64) -> Option<f64> {
    (number != 0.0).then_some(number)
}

/// Who solves the linear systems, as Python gives it: 1 for LU, 2 for GMRES, 3 for the one that takes less work, otherwise what is usual for the method.
fn linear_of(which: i32) -> Option<LinearSolver> {
    match which {
        1 => Some(LinearSolver::Lu),
        2 => Some(LinearSolver::Gmres),
        3 => Some(LinearSolver::Auto),
        _ => None,
    }
}

/// Two with a `+` between them are an explicit one and the one for `SolverOptions::stiff`.
fn method_of(name: &[u8]) -> (Method, Option<Method>) {
    let name = std::str::from_utf8(name).expect("no such method");
    let named = |name| Method::named(name).expect("no such method");
    name.split_once('+').map_or_else(|| (named(name), None), |(first, stiff)| (named(first), Some(named(stiff))))
}

/// Integrates `y` in place from `t0` to `t1`. Returns 0 on success, or the code of the `Status`, see `tell`. After a 0,
/// `bde_last_trap_code()` must also be 0: a trap returns zero.
///
/// `method` is a name as in `Method::named`, or two as in `method_of`; the explicit ones do not use the Jacobian and its pattern. The functions are
/// described at `Fill` and `Answer`. `f` puts the derivative in `out`, `jac` the entries of the Jacobian in the order of the
/// pattern, and `event` the event functions; `on_event` may change `y`, and ends the solve if it returns 0. It is also
/// called at each of `stops`, with the number of event functions plus that of the stop, and cannot end the solve there.
/// `starts` and `rows` are the pattern by columns; empty: every entry. `mass`, `ways` and `stops` are as in `CallbackProblem`.
/// `atol` and `atols` are as in `atol_of`. `max_order` is for BDF, from 1 to 6. `keep_jacobian` is as in `kept`. The six
/// numbers behind it are the options of `SolverOptions` with these names, `first_step` is its `h0`, and 0 stands for one that is not given, but for the least iterations. `before` is not 0: a state saved at the instant of an event is the one before it.
///
/// `linear` is as in `linear_of`, and `library` as in `dense::library`.
///
/// `states` gets the state at each of `times`, `end` the time that `y` belongs to, and `counters` the number of
/// evaluations, accepted steps, rejected steps, Jacobians, factorisations and saved states, and behind two that stay as they are, of products by the
/// Jacobian.
///
/// # Safety
/// See the top of this file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_solve(
    method: *const u8,
    method_len: usize,
    f: Option<Fill>,
    jac: Option<Fill>,
    event: Option<Fill>,
    on_event: Option<Answer>,
    ctx: *mut c_void,
    starts: *const usize,
    starts_len: usize,
    rows: *const usize,
    rows_len: usize,
    mass: *const f64,
    mass_len: usize,
    ways: *const i32,
    ways_len: usize,
    stops: *const f64,
    stops_len: usize,
    y: *mut f64,
    y_len: usize,
    t0: f64,
    t1: f64,
    rtol: f64,
    atol: f64,
    atols: *const f64,
    atols_len: usize,
    h_max: f64,
    max_steps: usize,
    max_order: usize,
    keep_jacobian: i64,
    first_step: f64,
    min_newton_iterations: usize,
    max_newton_iterations: usize,
    newton_tol: f64,
    safety_factor: f64,
    stiff_safety_factor: f64,
    before: i32,
    linear: i32,
    library: *const usize,
    library_len: usize,
    times: *const f64,
    times_len: usize,
    states: *mut f64,
    states_len: usize,
    end: *mut f64,
    end_len: usize,
    counters: *mut usize,
    counters_len: usize,
) -> i32 {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given, and that those for results do not overlap others.
        let (method, starts, rows, mass, ways, stops, atols, times, y, states, end, counters) = unsafe {
            (
                slice(method, method_len),
                slice(starts, starts_len),
                slice(rows, rows_len),
                slice(mass, mass_len),
                slice(ways, ways_len),
                slice(stops, stops_len),
                slice(atols, atols_len),
                slice(times, times_len),
                slice_mut(y, y_len),
                slice_mut(states, states_len),
                slice_mut(end, end_len),
                slice_mut(counters, counters_len),
            )
        };
        let (method, stiff) = method_of(method);
        let n = y.len();
        // An explicit method needs no Jacobian here, so no pattern either.
        let pattern = if method.is_explicit() && stiff.is_none() && mass.is_empty() {
            SparsityPattern::empty(n)
        } else if starts.is_empty() {
            SparsityPattern::full(n)
        } else {
            SparsityPattern { starts: starts.to_vec(), rows: rows.to_vec() }
        };
        let mut model = CallbackProblem { n, f, jac, event, on_event, ctx, jac_pattern: pattern, mass_matrix: mass, ways, stops, given: 0 };
        let o = SolverOptions {
            rtol,
            atol: atol_of(atol, atols),
            h_max,
            max_steps,
            max_order,
            keep_jacobian: kept(keep_jacobian),
            h0: first_step,
            min_newton_iterations,
            max_newton_iterations: (max_newton_iterations > 0).then_some(max_newton_iterations),
            newton_tol: given(newton_tol),
            safety_factor: given(safety_factor),
            stiff,
            stiff_safety_factor: given(stiff_safety_factor),
            linear: linear_of(linear),
            before: before != 0,
        };
        let mut saves = SavedStates::at(times);
        let mut cache = SolverCache::new(&model);
        // SAFETY: the caller promises the numbers, and what is at the addresses.
        cache.set_library(unsafe { dense::library(slice(library, library_len)) });
        let r = integrate(method, &mut model, y, t0, t1, o, &mut cache, &mut saves);
        states[..saves.states.len()].copy_from_slice(&saves.states);
        counters[5] = saves.states.len() / n.max(1);
        tell(&r, &mut end[0], counters)
    })
}

/// `atols` if there are any, otherwise `atol`, where -1 stands for `Atol::Auto`.
fn atol_of(atol: f64, atols: &[f64]) -> Atol<'_> {
    if !atols.is_empty() {
        atols.into()
    } else if atol == -1.0 {
        Atol::Auto
    } else {
        atol.into()
    }
}

/// The numbers and the code that `bde_solve` describes.
fn tell(r: &SolveReport, end: &mut f64, counters: &mut [usize]) -> i32 {
    *end = r.t;
    counters[..5].copy_from_slice(&[r.evals, r.accepted, r.rejected, r.jacobians, r.factorisations]);
    counters[8] = r.products;
    counters[9] = r.stiff_from.unwrap_or(f64::NAN).to_bits() as usize;
    r.status as i32
}
