//! Models whose functions have the form of SymEngine's, see `border::Packed`: `bde_model_new` prepares one, `bde_model_solve` solves it many times.
//!
//! Every function reads one array: `t`, the states, the parameters, the flags of the switches, and the amount of a jump.
//! A **switch** is a comparison in the equations. Its flag, 0 or 1, stays fixed while the solver steps, and an event
//! function is zero where the comparison changes. A **jump** changes the state at once, at a given time or at an event.
//! See docs/models-from-python.md.

use super::border::{CompiledFunction, guard, slice, slice_mut};
use super::dense;
use super::handles::Handles;
use super::matrices::{CompiledMatrix, FunctionDerivatives, SensitivityDirections};
use super::model::{CompiledModel, CompiledModelState, CompiledProblem, EventSchedule, Jump, ModelDerivatives};
use super::places::BatchResultBuffers;
use super::{atol_of, given, kept, linear_of, method_of, tell};
use bde::{BatchInput, BatchResult, Method, SavedStates, SolverCache, SolverOptions, SparsityPattern, Status, integrate};
use std::mem;
use std::sync::Arc;

static MODELS: Handles<PreparedModel> = Handles::new();
/// Solves that were recorded, for the way back.
static RECORDED: Handles<Arc<RecordedSolve>> = Handles::new();

struct PreparedModel {
    cache: SolverCache,
    model: CompiledModel,
    /// The jumps of the last solve or batch, one solve after another.
    jumps: Vec<Jump>,
}

/// Studies a model with `n` states, once for many solves. `starts` and `rows` are the pattern of df/dy by columns, and
/// `mass` is as `mass_matrix` in `CompiledModel`. `work` is as in `OdeProblem::rhs_cost`, or 0 if it is not known.
/// Returns a handle for `bde_model_solve`, which any thread may use, but only one at a time. `bde_model_free` ends it.
///
/// `functions` has the addresses of a function and of its data, for f, df/dy, df/dt and the event functions, and then
/// for each jump. Those that are not there are zero; without a df/dt, `f` does not depend on `t`, unless the
/// address of its data is 1: then it may, and the solver takes differences. So it does without a df/dy. `at_equal`, `caused` and `ends` are as in `CompiledModel`, and so is `ways`, but only for each jump with a condition.
///
/// # Safety
/// See `lib.rs`. The functions must stay until `bde_model_free`, and until the last recorded solve is gone.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_new(
    n: usize,
    work: f64,
    starts: *const usize,
    starts_len: usize,
    rows: *const usize,
    rows_len: usize,
    mass: *const f64,
    mass_len: usize,
    functions: *const CompiledFunction,
    functions_len: usize,
    at_equal: *const i32,
    at_equal_len: usize,
    ways: *const i32,
    ways_len: usize,
    caused: *const usize,
    caused_len: usize,
    ends: *const i32,
    ends_len: usize,
) -> u64 {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given. `CompiledFunction` is two of the numbers in `functions`.
        let (starts, rows, mass, functions, at_equal, ways, caused, ends) = unsafe {
            (
                slice(starts, starts_len),
                slice(rows, rows_len),
                slice(mass, mass_len),
                slice(functions, functions_len / 2),
                slice(at_equal, at_equal_len),
                slice(ways, ways_len),
                slice(caused, caused_len),
                slice(ends, ends_len),
            )
        };
        let parts = CompiledModel {
            n,
            rhs_cost: (work > 0.0).then_some(work),
            jac_pattern: SparsityPattern { starts: starts.to_vec(), rows: rows.to_vec() },
            mass_matrix: mass.to_vec(),
            rhs: functions[0],
            jac: functions[1],
            time_derivative: functions[2],
            is_autonomous: !functions[2].exists() && functions[2].data == 0,
            conditions: functions[3],
            event_reads: SparsityPattern::default(),
            // A switch turns in both directions.
            ways: [&vec![0; at_equal.len()], ways].concat(),
            at_equal: at_equal.iter().map(|&v| v != 0).collect(),
            changes: functions[4..].to_vec(),
            caused: caused.to_vec(),
            ends: ends.iter().map(|&v| v != 0).collect(),
            derivatives: ModelDerivatives::default(),
        };
        let nothing = EventSchedule { stops: vec![], which: vec![], amounts: vec![], by_time: vec![], by_amount: vec![], given: 0 };
        let live = CompiledModelState::new(&parts, &[], SensitivityDirections::each(0), nothing);
        let cache = SolverCache::new(&CompiledProblem { model: &parts, state: live });
        MODELS.add(PreparedModel { cache, model: parts, jumps: vec![] })
    })
}

/// Tells which states each event function reads: function `i` those in `rows[starts[i]..starts[i + 1]]`, and `n` if it reads the time. See
/// `OdeProblem::event_reads`.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_event_reads(handle: u64, starts: *const usize, starts_len: usize, rows: *const usize, rows_len: usize) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given.
        let (starts, rows) = unsafe { (slice(starts, starts_len), slice(rows, rows_len)) };
        MODELS.with(handle, |ready| ready.model.event_reads = SparsityPattern { starts: starts.to_vec(), rows: rows.to_vec() });
    });
}

/// Takes matrices one after another from the arrays of `bde_model_slopes`, where the length of `functions` counts numbers, of which a `CompiledFunction` is two.
struct Reader<'a> {
    functions: &'a [CompiledFunction],
    starts: &'a [usize],
    rows: &'a [usize],
}

impl<'a> Reader<'a> {
    fn code(&mut self) -> CompiledFunction {
        take(&mut self.functions, 1)[0]
    }

    fn matrix(&mut self, columns: usize) -> CompiledMatrix {
        let starts = take(&mut self.starts, columns + 1).to_vec();
        let rows = take(&mut self.rows, starts[columns]).to_vec();
        CompiledMatrix { code: self.code(), pattern: SparsityPattern { starts, rows } }
    }

    fn slopes(&mut self, n: usize, m: usize) -> FunctionDerivatives {
        // Fields are filled in this order, which is that of the arrays.
        FunctionDerivatives { by_t: self.code(), by_y: self.matrix(n), by_p: self.matrix(m) }
    }
}

/// The next `count` values, which are then gone from `from`.
fn take<'a, T>(from: &mut &'a [T], count: usize) -> &'a [T] {
    from.split_off(..count).expect("too few functions, starts or rows")
}

/// Gives a model with `m` parameters the derivatives that sensitivities need. `functions` has the addresses of a function
/// and of its data for df/dp; then for the event functions `g`: dg/dt, dg/dy, dg/dp; then for each jump to a state `h`:
/// dh/dt, dh/dy, dh/dp, the derivatives of its delay by the parameters, zero if it has none, and dh/damount. `starts` and
/// `rows` have the patterns of all of these, but for those by `t` and by the amount, one behind the other.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_slopes(
    handle: u64,
    m: usize,
    functions: *const CompiledFunction,
    functions_len: usize,
    starts: *const usize,
    starts_len: usize,
    rows: *const usize,
    rows_len: usize,
) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given.
        let mut r =
            unsafe { Reader { functions: slice(functions, functions_len / 2), starts: slice(starts, starts_len), rows: slice(rows, rows_len) } };
        MODELS.with(handle, |ready| {
            let n = ready.model.n;
            let mut all = ModelDerivatives { param_jac: r.matrix(m), conditions: r.slopes(n, m), ..ModelDerivatives::default() };
            for _ in &ready.model.changes {
                all.changes.push(r.slopes(n, m));
                all.delays.push(r.matrix(m));
                all.by_amount.push(r.code());
            }
            ready.model.derivatives = all;
        });
    });
}

/// Gives a model the second derivatives that Rosenbrock methods need for theirs, after `bde_model_slopes`: `dD/dy` and `dD/dp`, see
/// `ModelDerivatives`. The arrays are as there.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_curves(
    handle: u64,
    m: usize,
    functions: *const CompiledFunction,
    functions_len: usize,
    starts: *const usize,
    starts_len: usize,
    rows: *const usize,
    rows_len: usize,
) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given.
        let mut r =
            unsafe { Reader { functions: slice(functions, functions_len / 2), starts: slice(starts, starts_len), rows: slice(rows, rows_len) } };
        MODELS.with(handle, |ready| {
            let (curve, curve_by_p) = (r.matrix(ready.model.n), r.matrix(m));
            ready.model.derivatives.hessian_product = curve;
            ready.model.derivatives.param_hessian_product = curve_by_p;
        });
    });
}

/// Gives a model the function for recorded solves with explicit methods, after `bde_model_slopes`: `df/dy k + df/dp v`. It reads what the other functions read, then `k`, then `v`.
/// `function` has its address and that of its data.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_moved(handle: u64, function: *const CompiledFunction, function_len: usize) {
    guard(|| {
        // SAFETY: the caller promises that the array is as long as given.
        let code = unsafe { slice(function, function_len / 2) }[0];
        MODELS.with(handle, |ready| ready.model.derivatives.directional_derivative = code);
    });
}

/// Returns 0 if there was no such handle, or it was in use.
#[unsafe(no_mangle)]
pub extern "C" fn bde_model_free(handle: u64) -> i32 {
    i32::from(MODELS.free(handle))
}

/// A solve that was recorded: what the way back needs of it.
struct RecordedSolve {
    state: CompiledModelState,
    /// Without the states, which the caller has.
    saves: SavedStates,
    /// How many numbers were saved.
    count: usize,
}

/// What is kept of a solve until the batch is done: its jumps, and the rest if it is recorded.
struct FinishedSolve {
    jumps: Vec<Jump>,
    recorded: Option<Arc<RecordedSolve>>,
}

impl BatchResultBuffers<'_> {
    /// Fills the place of solve `i`, with NaN for the states that it did not come to.
    fn fill(&self, i: usize, n: usize, mut live: CompiledModelState, solved: BatchResult, record: bool) -> FinishedSolve {
        let BatchResult { y, report, mut saves } = solved;
        let place = self.take(i);
        place.y.copy_from_slice(&y);
        let count = saves.states.len();
        let (saved, missed) = place.states.split_at_mut(count);
        saved.copy_from_slice(&saves.states);
        missed.fill(f64::NAN);
        let code = tell(&report, place.end, place.counters);
        // A recorded solve has a column behind its state, but not in what it saves.
        let shown = if record { n } else { y.len() };
        place.counters[5] = count / shown.max(1);
        place.counters[6] = live.switches;
        place.counters[7] = live.jumps.len();
        // At last: now it is a result.
        *place.code = code;
        let jumps = mem::take(&mut live.jumps);
        saves.states = vec![];
        let record = record && matches!(report.status, Status::Success | Status::Stopped);
        FinishedSolve { jumps, recorded: record.then(|| Arc::new(RecordedSolve { state: live, saves, count })) }
    }
}

/// Does `one(i, cache)` for each `i` below `count` on all cores, and returns the results in order. Each thread has a copy of `cache`, but a single
/// solve uses it in place.
fn on_all_cores<T: Send>(count: usize, cache: &mut SolverCache, one: impl Fn(usize, &mut SolverCache) -> T + Sync) -> Vec<T> {
    if count == 1 {
        return vec![one(0, cache)];
    }
    let work = &*cache;
    bde::on_all_cores(count, || work.clone(), one)
}

/// Part `i` of an array that has `size` values for each solve.
fn part<T>(all: &[T], i: usize, size: usize) -> &[T] {
    &all[i * size..(i + 1) * size]
}

/// What `bde_model_solve` starts from; see there.
struct BatchRequest<'a> {
    p: &'a [f64],
    column_starts: &'a [usize],
    column_which: &'a [usize],
    column_weights: &'a [f64],
    column_sizes: &'a [f64],
    plan_at: &'a [usize],
    stops: &'a [f64],
    which: &'a [usize],
    amounts: &'a [f64],
    by_time: &'a [usize],
    by_amount: &'a [usize],
    t0s: &'a [f64],
    t1s: &'a [f64],
    time_counts: &'a [usize],
    times: &'a [f64],
    /// Empty, or the most numbers that each solve may remember for the way back, 0 for no limit.
    limits: &'a [u64],
}

impl BatchRequest<'_> {
    /// Solves all on all cores, and fills their places. `y` has the first states.
    fn solve_all(
        &self,
        y: &[f64],
        places: &BatchResultBuffers<'_>,
        parts: &CompiledModel,
        method: Method,
        o: SolverOptions<'_>,
        cache: &mut SolverCache,
    ) -> Vec<FinishedSolve> {
        let count = self.t0s.len();
        let start = |i| self.start(i, part(y, i, y.len() / count).to_vec(), parts);
        let finish = |i, p: CompiledProblem<'_>, solved| places.fill(i, p.model.n, p.state, solved, !self.limits.is_empty());
        // Four at once can have no columns, and cannot be recorded.
        let plain = self.limits.is_empty() && self.column_which.is_empty();
        if plain && bde::use_lanes(method, count, cache) {
            return bde::solve_in_lanes(count, &start, &finish, o, cache);
        }
        on_all_cores(count, cache, |i, work| {
            let BatchInput { mut p, mut y, t0, t1, mut saves } = start(i);
            let report = integrate(method, &mut p, &mut y, t0, t1, o, work, &mut saves);
            finish(i, p, BatchResult { y, report, saves })
        })
    }

    /// What solve `i` changes on its way.
    fn live(&self, i: usize, parts: &CompiledModel) -> CompiledModelState {
        let count = self.t0s.len();
        let directions = SensitivityDirections {
            starts: self.column_starts.to_vec(),
            which: self.column_which.to_vec(),
            weights: part(self.column_weights, i, self.column_which.len()).to_vec(),
            sizes: part(self.column_sizes, i, self.column_starts.len() - 1).to_vec(),
        };
        let own = self.plan_at[i]..self.plan_at[i + 1];
        let schedule = EventSchedule {
            stops: self.stops[own.clone()].to_vec(),
            which: self.which[own.clone()].to_vec(),
            amounts: self.amounts[own.clone()].to_vec(),
            by_time: self.by_time[own.clone()].to_vec(),
            by_amount: self.by_amount[own].to_vec(),
            given: 0,
        };
        CompiledModelState::new(parts, part(self.p, i, self.p.len() / count), directions, schedule)
    }

    /// Solve `i` before its first step.
    fn start<'a>(&self, i: usize, y: Vec<f64>, parts: &'a CompiledModel) -> BatchInput<CompiledProblem<'a>> {
        let (t0, t1) = (self.t0s[i], self.t1s[i]);
        let times = &part(self.times, i, self.times.len() / self.t0s.len())[..self.time_counts[i]];
        let mut saves = if self.limits.is_empty() { SavedStates::at(times) } else { SavedStates::recorded(times) };
        if let Some(&limit) = self.limits.get(i) {
            saves.tape.limit = (limit > 0).then_some(limit as usize);
        }
        let mut p = CompiledProblem { model: parts, state: self.live(i, parts) };
        if !self.limits.is_empty() {
            saves.tape.param_direction = p.state.directions.sizes.clone();
        }
        p.read_flags(t0, &y[..parts.n]);
        BatchInput { p, y, t0, t1, saves }
    }
}

/// Solves a prepared model once for each number in `codes`; several at once on all cores. The numbers of each solve come
/// one block behind the other in `p`, `y` and `column_weights`, `column_sizes`; the rest is as in `bde_solve`.
///
/// The jumps of solve `i` are those from `plan_at[i]` to `plan_at[i + 1]`. `stops` are their times, which are known beforehand, in
/// the direction of the solve, from its `t0s[i]` on and before its `t1s[i]`, with the number of the jump, its amount, and the columns
/// of its time and of its amount, as in `EventSchedule`. `times` has a block for each solve too, of which the first `time_counts[i]` are saved.
///
/// With sensitivities, after `bde_model_slopes`, `y` and each saved state have columns behind the state: `column_starts`,
/// `column_which`, `column_weights` and `column_sizes` are those of `SensitivityDirections`. Without, `column_starts` is one 0. Rosenbrock methods
/// need `bde_model_curves` too.
///
/// `linear` is as in `linear_of`, and `library` as in `dense::library`.
///
/// `states` gets the state at each time, also in blocks, and NaN for those that a solve did not come to: it need not be filled before. `counters` has 10 numbers for each solve:
/// those of `bde_solve`, with between them how often a switch turned, and how many jumps there were, for `bde_model_jumps`. `codes` gets what `bde_solve`
/// would return. After a fault in the library (see `bde_last_trap_code`), solves that did not end have `UNSOLVED`, -1, and NaN.
///
/// `recorded` is empty, or has the most numbers that each solve may remember. Then it gets a number for each solve, for `bde_model_back`: 0 if the
/// solve failed. Then the columns say what the way back is for. `y` can have one column, that by all of them at once, each times its number in `column_sizes`,
/// which can be negative; see `bde::Tape::along`. The saved states have none. `bde_recorded_free` ends it.
///
/// # Safety
/// See `lib.rs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_solve(
    handle: u64,
    method: *const u8,
    method_len: usize,
    p: *const f64,
    p_len: usize,
    column_starts: *const usize,
    column_starts_len: usize,
    column_which: *const usize,
    column_which_len: usize,
    column_weights: *const f64,
    column_weights_len: usize,
    column_sizes: *const f64,
    column_sizes_len: usize,
    plan_at: *const usize,
    plan_at_len: usize,
    stops: *const f64,
    stops_len: usize,
    which: *const usize,
    which_len: usize,
    amounts: *const f64,
    amounts_len: usize,
    by_time: *const usize,
    by_time_len: usize,
    by_amount: *const usize,
    by_amount_len: usize,
    y: *mut f64,
    y_len: usize,
    t0s: *const f64,
    t0s_len: usize,
    t1s: *const f64,
    t1s_len: usize,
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
    time_counts: *const usize,
    time_counts_len: usize,
    times: *const f64,
    times_len: usize,
    states: *mut f64,
    states_len: usize,
    ends: *mut f64,
    ends_len: usize,
    counters: *mut usize,
    counters_len: usize,
    codes: *mut i32,
    codes_len: usize,
    recorded: *mut u64,
    recorded_len: usize,
) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given, and that those for results do not overlap others.
        let (method, atols, y, states, ends, counters, codes, recorded) = unsafe {
            (
                slice(method, method_len),
                slice(atols, atols_len),
                slice_mut(y, y_len),
                slice_mut(states, states_len),
                slice_mut(ends, ends_len),
                slice_mut(counters, counters_len),
                slice_mut(codes, codes_len),
                slice_mut(recorded, recorded_len),
            )
        };
        let limits = recorded.to_vec();
        recorded.fill(0);
        // SAFETY: the same.
        let batch = unsafe {
            BatchRequest {
                p: slice(p, p_len),
                column_starts: slice(column_starts, column_starts_len),
                column_which: slice(column_which, column_which_len),
                column_weights: slice(column_weights, column_weights_len),
                column_sizes: slice(column_sizes, column_sizes_len),
                plan_at: slice(plan_at, plan_at_len),
                stops: slice(stops, stops_len),
                which: slice(which, which_len),
                amounts: slice(amounts, amounts_len),
                by_time: slice(by_time, by_time_len),
                by_amount: slice(by_amount, by_amount_len),
                t0s: slice(t0s, t0s_len),
                t1s: slice(t1s, t1s_len),
                time_counts: slice(time_counts, time_counts_len),
                times: slice(times, times_len),
                limits: &limits,
            }
        };
        let (method, stiff) = method_of(method);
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
        // SAFETY: the caller promises the numbers, and what is at the addresses.
        let library = unsafe { dense::library(slice(library, library_len)) };
        // Its place gets the last states.
        let first = y.to_vec();
        let places = BatchResultBuffers::new(y, states, ends, counters, codes);
        MODELS.with(handle, |ready| {
            let PreparedModel { cache: work, model: parts, jumps } = ready;
            // The first time, for all threads and all later solves.
            work.ready(method);
            work.set_library(library);
            jumps.clear();
            for (i, solve) in batch.solve_all(&first, &places, parts, method, o, work).into_iter().enumerate() {
                jumps.extend(solve.jumps);
                if let Some(one) = solve.recorded {
                    recorded[i] = RECORDED.add(one);
                }
            }
        });
    });
}

/// Goes back through solves that were recorded, on all cores. `weights` has the derivatives of a number by each saved state, `first`
/// gets those by the first state, and `gradient` those by each column. One block for each number in `recorded`. `codes` gets 0 where there is a result.
///
/// `recorded` may have a solve several times, each with weights of its own, as for the rows of a Jacobian. Each time is one way back, the same as
/// alone, and they share the steps that were recorded.
///
/// # Safety
/// See `lib.rs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_back(
    handle: u64,
    library: *const usize,
    library_len: usize,
    recorded: *const u64,
    recorded_len: usize,
    weights: *const f64,
    weights_len: usize,
    first: *mut f64,
    first_len: usize,
    gradient: *mut f64,
    gradient_len: usize,
    codes: *mut i32,
    codes_len: usize,
) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given, and that those for results do not overlap others.
        let (recorded, weights, first, gradient, codes) = unsafe {
            (
                slice(recorded, recorded_len),
                slice(weights, weights_len),
                slice_mut(first, first_len),
                slice_mut(gradient, gradient_len),
                slice_mut(codes, codes_len),
            )
        };
        // SAFETY: the caller promises the numbers, and what is at the addresses.
        let library = unsafe { dense::library(slice(library, library_len)) };
        let count = codes.len();
        let (n, m, width) = (first.len() / count, gradient.len() / count, weights.len() / count);
        MODELS.with(handle, |ready| {
            ready.cache.set_library(library);
            let parts = &ready.model;
            let solves: Vec<Arc<RecordedSolve>> = recorded.iter().map(|&one| RECORDED.with(one, |one| one.clone())).collect();
            let all = on_all_cores(count, &mut ready.cache, |i, work| {
                let mut by = vec![0.0; n + m];
                let (first, gradient) = by.split_at_mut(n);
                let done = solves[i].back(parts, part(weights, i, width), first, gradient, work);
                (done, by)
            });
            for (i, (done, by)) in all.iter().enumerate() {
                first[i * n..(i + 1) * n].copy_from_slice(&by[..n]);
                gradient[i * m..(i + 1) * m].copy_from_slice(&by[n..]);
                codes[i] = i32::from(!done);
            }
        });
    });
}

impl RecordedSolve {
    /// Puts the derivatives by the first state in `first`, and those by each column in `gradient`, which starts as zeros. Several threads
    /// may do this at once, so each has its own copy of what changes on the way.
    fn back(&self, parts: &CompiledModel, weights: &[f64], first: &mut [f64], gradient: &mut [f64], cache: &mut SolverCache) -> bool {
        let SavedStates { times, tape, .. } = &self.saves;
        // An event may have ended the solve before the last times: those have no state, and no weight.
        let weights = &weights[..self.count];
        tape.back(&mut CompiledProblem { model: parts, state: self.state.clone() }, cache, times, weights, tape.exact(), first, gradient)
    }
}

/// Returns 0 if there was no such solve, or it was in use.
#[unsafe(no_mangle)]
pub extern "C" fn bde_recorded_free(recorded: u64) -> i32 {
    i32::from(RECORDED.free(recorded))
}

/// The jumps of the last solve or batch with this handle: the number of each, and its time. Those of a batch come one
/// solve after another.
///
/// # Safety
/// See `lib.rs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_jumps(handle: u64, which: *mut usize, which_len: usize, at: *mut f64, at_len: usize) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given, and that they do not overlap.
        let (which, at) = unsafe { (slice_mut(which, which_len), slice_mut(at, at_len)) };
        MODELS.with(handle, |ready| {
            let count = which.len();
            for ((which, at), jump) in which.iter_mut().zip(at).zip(&ready.jumps[..count]) {
                (*which, *at) = (jump.which, jump.t);
            }
        });
    });
}

#[cfg(test)]
#[path = "prepared_tests.rs"]
mod tests;
