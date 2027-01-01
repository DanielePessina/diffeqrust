//! Models whose functions have the form of SymEngine's, see `border::Packed`: `bde_model_new` prepares one, `bde_model_solve` solves it many times.
//!
//! Every function reads one array: `t`, the states, the parameters, the flags of the switches, and the amount of a jump.
//! A **switch** is a comparison in the equations. Its flag, 0 or 1, stays fixed while the solver steps, and an event
//! function is zero where the comparison changes. A **jump** changes the state at once, at a given time or at an event.
//! See docs/models-from-python.md.

use super::border::{Code, guard, slice, slice_mut};
use super::dense;
use super::handles::Handles;
use super::places::Places;
use super::{crossing, kept, linear_of, method_of, next_stop, put_mass, tell};
use solver::{Crossing, Method, Options, Pattern, Problem, Saves, Solved, Start, Status, Stiff, integrate};
use std::mem;
use std::sync::Arc;

static MODELS: Handles<Prepared> = Handles::new();
/// Solves that were recorded, for the way back.
static RECORDED: Handles<Arc<Recorded>> = Handles::new();

/// Code for the entries of a sparse matrix, by columns.
#[derive(Default)]
struct Matrix {
    code: Code,
    pattern: Pattern,
}

/// The derivatives of a function by `t`, by the states and by the parameters. `by_t` gives every value.
#[derive(Default)]
struct Slopes {
    by_t: Code,
    by_y: Matrix,
    by_p: Matrix,
}

/// What only sensitivities need. See docs/sensitivities.md.
#[derive(Default)]
struct Derivatives {
    /// df/dp.
    by_p: Matrix,
    conditions: Slopes,
    /// For each jump: the derivatives of the state after it, and of its delay by the parameters.
    changes: Vec<Slopes>,
    delays: Vec<Matrix>,
    /// For each jump: the derivatives of the state after it by its amount.
    by_amount: Vec<Code>,
    /// The second derivatives, for Rosenbrock methods: those of `D = df/dy k + tau df/dt` by the states and by the parameters. Their functions read
    /// `k` and `tau` behind the other numbers. Without columns until `bde_model_curves`.
    curve: Matrix,
    curve_by_p: Matrix,
    /// See `Problem::moved`. Empty until `bde_model_moved`.
    moved: Code,
}

/// The columns that a solve has behind the state. Column `j` says how the state changes when the parameters `which[e]`
/// move together, each at the speed `weights[e]`, for `e` in `starts[j]..starts[j + 1]`. One parameter with weight 1
/// gives dy/dp. A column without parameters is one by the first state, or by a jump: see `Plan`. `sizes` says how far one can go along each
/// column before something changes by about its own size, for the error test.
#[derive(Clone)]
struct Columns {
    starts: Vec<usize>,
    which: Vec<usize>,
    weights: Vec<f64>,
    sizes: Vec<f64>,
}

impl Columns {
    /// One column for each of `n` numbers.
    fn each(n: usize) -> Columns {
        Columns { starts: (0..=n).collect(), which: (0..n).collect(), weights: vec![1.0; n], sizes: vec![] }
    }

    fn count(&self) -> usize {
        self.starts.len() - 1
    }

    /// The columns from this one on are those of jumps, without parameters.
    fn filled(&self) -> usize {
        self.starts.partition_point(|&start| start < self.which.len())
    }

    /// The one column that goes along all of these at once, at the speeds `by`.
    fn together(&self, by: &[f64]) -> Columns {
        let speeds = self.starts.windows(2).zip(by).flat_map(|(own, by)| self.weights[own[0]..own[1]].iter().map(move |weight| by * weight));
        Columns { starts: vec![0, self.which.len()], which: self.which.clone(), weights: speeds.collect(), sizes: vec![] }
    }

    /// Adds how fast each parameter moves, if the columns go along `by` together.
    fn add_speeds(&self, by: &[f64], out: &mut [f64]) {
        for (own, by) in self.starts.windows(2).zip(by) {
            for e in own[0]..own[1] {
                out[self.which[e]] += by * self.weights[e];
            }
        }
    }

    /// Where the columns of `m` have entries, `m` being the derivatives by the parameters, with `n` rows. And for each entry
    /// that goes into a column, one parameter after another, its place among these. None: the columns are those of `m` as they are.
    fn pattern(&self, n: usize, m: &Pattern) -> (Pattern, Option<Vec<usize>>) {
        let mut found = Pattern::empty(0);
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

impl Matrix {
    /// The entries at the point in `x`.
    fn entries(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.pattern.rows.len()];
        self.code.call(x, &mut out);
        out
    }

    /// Calls `add(j, row, value)` for each entry that goes into wanted column `j`, one parameter after another.
    fn each_wanted(&self, x: &[f64], wanted: &Columns, mut add: impl FnMut(usize, usize, f64)) {
        let v = self.entries(x);
        let Pattern { starts, rows } = &self.pattern;
        for j in 0..wanted.filled() {
            for e in wanted.starts[j]..wanted.starts[j + 1] {
                let one = wanted.which[e];
                for k in starts[one]..starts[one + 1] {
                    add(j, rows[k], wanted.weights[e] * v[k]);
                }
            }
        }
    }

    /// Adds the wanted columns to those in `out`, which are `apart` numbers from each other. A matrix of one row has columns
    /// of one number.
    fn add_columns(&self, x: &[f64], wanted: &Columns, apart: usize, out: &mut [f64]) {
        self.each_wanted(x, wanted, |j, row, value| out[j * apart + row] += value);
    }

    /// Adds the product of `by` and each wanted column to `out`.
    fn add_products(&self, x: &[f64], wanted: &Columns, by: &[f64], out: &mut [f64]) {
        self.each_wanted(x, wanted, |j, row, value| out[j] += value * by[row]);
    }

    /// Adds row `i` of the wanted columns to `out`.
    fn add_row(&self, i: usize, x: &[f64], wanted: &Columns, out: &mut [f64]) {
        self.each_wanted(x, wanted, |j, row, value| {
            if row == i {
                out[j] += value;
            }
        });
    }

    /// The entries of the wanted columns, in the order that `Columns::pattern` gave with `place`.
    fn put_columns(&self, x: &[f64], wanted: &Columns, place: Option<&[usize]>, out: &mut [f64]) {
        let Some(place) = place else {
            // `call` leaves an empty `out` alone.
            self.code.call(x, out);
            return;
        };
        out.fill(0.0);
        let mut next = 0;
        self.each_wanted(x, wanted, |_, _, value| {
            out[place[next]] += value;
            next += 1;
        });
    }
}

impl Slopes {
    /// Takes the columns through a jump from `y` to `h(t, y, p)`, whose derivatives these are:
    /// `dh/dt shift + dh/dy s + dh/dp`.
    fn through(&self, n: usize, x: &[f64], wanted: &Columns, shift: &[f64], columns: &mut [f64]) {
        let mut by_t = vec![0.0; n];
        self.by_t.call(x, &mut by_t);
        let by_y = self.by_y.entries(x);
        let Pattern { starts, rows } = &self.by_y.pattern;
        let old = columns.to_vec();
        for j in 0..wanted.count() {
            for i in 0..n {
                columns[j * n + i] = by_t[i] * shift[j];
            }
            for k in 0..n {
                for e in starts[k]..starts[k + 1] {
                    columns[j * n + rows[e]] += by_y[e] * old[j * n + k];
                }
            }
        }
        self.by_p.add_columns(x, wanted, n, columns);
    }
}

struct Prepared {
    work: Stiff,
    parts: Parts,
    /// The jumps of the last solve or batch, one solve after another, and when they happened.
    jumped: Vec<usize>,
    jumped_at: Vec<f64>,
}

/// What a model is made of.
struct Parts {
    n: usize,
    /// As in `Problem::work`.
    work: Option<f64>,
    /// That of df/dy.
    pattern: Pattern,
    /// In the order of the pattern. Empty: the identity.
    mass: Vec<f64>,
    rhs: Code,
    jacobian: Code,
    /// df/dt. If there is none, `still` says whether `f` depends on `t`.
    time_slope: Code,
    /// `f` does not depend on `t`.
    still: bool,
    /// Fills in the event functions: one for each switch, then one for each jump that has a condition.
    conditions: Code,
    /// As in `Problem::event_reads`. Empty until `bde_model_event_reads`.
    event_reads: Pattern,
    /// For each event function: positive if only going up counts, negative if only going down, 0 for both.
    ways: Vec<i32>,
    /// For each switch: whether the comparison also holds at equality. It holds where its function is above zero.
    at_equal: Vec<bool>,
    /// The new state after each jump.
    changes: Vec<Code>,
    /// For each jump with a condition: its number in `changes`, and whether it ends the solve.
    caused: Vec<usize>,
    ends: Vec<bool>,
    /// Empty until `bde_model_slopes`.
    slopes: Derivatives,
}

impl Parts {
    /// The jump that event `i` makes. None: it is a switch, which leaves the state alone.
    fn jump_of(&self, i: usize) -> Option<usize> {
        i.checked_sub(self.at_equal.len()).map(|k| self.caused[k])
    }
}

/// The jumps with known times: when, which and how much, and how many were made. In the direction of the solve.
/// `by_time` and `by_amount` have for each the column that belongs to its time or amount. No such column: none is wanted.
#[derive(Clone)]
struct Plan {
    stops: Vec<f64>,
    which: Vec<usize>,
    amounts: Vec<f64>,
    by_time: Vec<usize>,
    by_amount: Vec<usize>,
    given: usize,
}

/// What changes during a solve.
#[derive(Clone)]
struct Live {
    /// For sensitivities. `pattern` and `place` are those of df/dp; see `Columns::pattern`.
    wanted: Columns,
    pattern: Pattern,
    place: Option<Vec<usize>>,
    /// The same for the second derivatives.
    curve_pattern: Pattern,
    curve_place: Option<Vec<usize>>,
    plan: Plan,
    /// All columns as one, for `after_stop_along`. None until the solver asks for it.
    together: Option<Columns>,
    /// The array that the functions read. `flags` is where the flags start.
    x: Vec<f64>,
    flags: usize,
    /// What `Problem::moved` reads: `x`, then the speeds of the states and of the parameters. Empty until the solver asks for it.
    moving: Vec<f64>,
    g: Vec<f64>,
    /// The flags before the events at the instant `last`, and which switches had their event there.
    was: Vec<f64>,
    answered: Vec<bool>,
    last: f64,
    switches: usize,
    jumped: Vec<usize>,
    jumped_at: Vec<f64>,
}

impl Live {
    fn new(parts: &Parts, p: &[f64], wanted: Columns, plan: Plan) -> Live {
        let n = parts.n;
        let (pattern, place) = wanted.pattern(n, &parts.slopes.by_p.pattern);
        let (curve_pattern, curve_place) = wanted.pattern(n, &parts.slopes.curve_by_p.pattern);
        let m = parts.at_equal.len();
        let flags = 1 + n + p.len();
        let mut x = vec![0.0; flags + m + 1];
        x[1 + n..flags].copy_from_slice(p);
        Live {
            wanted,
            pattern,
            place,
            curve_pattern,
            curve_place,
            plan,
            together: None,
            x,
            flags,
            moving: vec![],
            g: vec![0.0; parts.ways.len()],
            was: vec![0.0; m],
            answered: vec![false; m],
            last: f64::NAN,
            switches: 0,
            jumped: vec![],
            jumped_at: vec![],
        }
    }

    fn at(&mut self, t: f64, y: &[f64]) {
        self.x[0] = t;
        self.x[1..1 + y.len()].copy_from_slice(y);
    }

    fn at_jump(&mut self, t: f64, y: &[f64], amount: f64) {
        self.at(t, y);
        *self.x.last_mut().expect("the amount is the last number") = amount;
    }
}

/// The model of one solve, for the solver. It stops where `live` has jumps left.
struct Model<'a> {
    parts: &'a Parts,
    live: Live,
}

impl Model<'_> {
    /// Reads the flags from the comparisons at `(t, y)`, except those that an event at this instant has just set.
    /// A comparison can depend on another switch, so this repeats until nothing changes.
    fn read_flags(&mut self, t: f64, y: &[f64]) {
        let (p, l) = (self.parts, &mut self.live);
        let m = p.at_equal.len();
        if m == 0 {
            return;
        }
        l.at(t, y);
        for _ in 0..=m {
            p.conditions.call(&l.x, &mut l.g);
            let mut same = true;
            for i in 0..m {
                if l.answered[i] {
                    continue;
                }
                let holds = f64::from(l.g[i] > 0.0 || (p.at_equal[i] && l.g[i] == 0.0));
                same = same && holds == l.x[l.flags + i];
                l.x[l.flags + i] = holds;
            }
            if same {
                return;
            }
        }
    }

    fn jump(&mut self, which: usize, amount: f64, t: f64, y: &mut [f64]) {
        let l = &mut self.live;
        l.at_jump(t, y, amount);
        self.parts.changes[which].call(&l.x, y);
        l.jumped.push(which);
        l.jumped_at.push(t);
        l.answered.fill(false);
    }

    /// Takes the columns through a jump.
    fn through(&mut self, which: usize, amount: f64, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        let l = &mut self.live;
        l.at_jump(t, y, amount);
        self.parts.slopes.changes[which].through(self.parts.n, &l.x, &l.wanted, shift, columns);
    }

    /// The way back through a jump from `y` to `h(t, y, p)`; see `Problem::back_event`. `by_amount` is the column of its amount. The state of
    /// `live` itself does not count, as it is that at the end of the solve. A change reads no flags.
    fn back(&mut self, which: usize, amount: f64, by_amount: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let (p, l) = (self.parts, &mut self.live);
        l.at_jump(t, y, amount);
        let h = &p.slopes.changes[which];
        let old = by.to_vec();
        let mut one = vec![0.0; p.n];
        h.by_t.call(&l.x, &mut one);
        let by_time = dot(&old, &one);
        if by_amount < l.wanted.count() {
            p.slopes.by_amount[which].call(&l.x, &mut one);
            gradient[by_amount] += dot(&old, &one);
        }
        by.fill(0.0);
        h.by_y.add_products(&l.x, &Columns::each(p.n), &old, by);
        h.by_p.add_products(&l.x, &l.wanted, &old, gradient);
        by_time
    }

    /// The point that the functions of the second derivatives read.
    fn along(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64) -> Vec<f64> {
        self.live.at(t, y);
        [&self.live.x, k, &[tau]].concat()
    }

    fn has_curves(&self) -> bool {
        !self.parts.slopes.curve.pattern.starts.is_empty()
    }
}

/// From the first number to the last: another order would round differently.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y)
}

impl Problem for Model<'_> {
    fn outside() -> bool {
        true
    }
    fn size(&self) -> usize {
        self.parts.n
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.live.at(t, y);
        self.parts.rhs.call(&self.live.x, out);
    }
    fn work(&self) -> Option<f64> {
        self.parts.work
    }
    fn rhs_of(&mut self, t: f64, room: &mut [f64], write: impl FnOnce(&mut [f64]), out: &mut [f64]) {
        self.live.x[0] = t;
        write(&mut self.live.x[1..1 + room.len()]);
        self.parts.rhs.call(&self.live.x, out);
    }
    fn pattern(&self) -> Pattern {
        self.parts.pattern.clone()
    }
    fn jacobian(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        // Without a function, the solver takes differences.
        if !self.parts.jacobian.exists() {
            return false;
        }
        self.live.at(t, y);
        self.parts.jacobian.call(&self.live.x, out);
        true
    }
    fn time_slope(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        if !self.parts.time_slope.exists() {
            return false;
        }
        self.live.at(t, y);
        self.parts.time_slope.call(&self.live.x, out);
        true
    }
    fn mass(&self, out: &mut [f64]) -> bool {
        put_mass(&self.parts.mass, out)
    }
    fn autonomous(&self) -> bool {
        self.parts.still
    }

    fn events(&self) -> usize {
        self.parts.ways.len()
    }
    fn event(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.live.at(t, y);
        self.parts.conditions.call(&self.live.x, out);
    }
    fn event_reads(&self) -> Pattern {
        self.parts.event_reads.clone()
    }
    fn crossing(&self, i: usize) -> Crossing {
        crossing(self.parts.ways[i])
    }
    /// Switches come first, so a jump at the same instant reads all flags again.
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        if let Some(which) = self.parts.jump_of(i) {
            self.jump(which, 0.0, t, y);
            self.read_flags(t, y);
            return !self.parts.ends[i - self.parts.at_equal.len()];
        }
        let l = &mut self.live;
        if t != l.last {
            l.was.copy_from_slice(&l.x[l.flags..l.x.len() - 1]);
            l.answered.fill(false);
            l.last = t;
        }
        l.x[l.flags + i] = 1.0 - l.was[i];
        l.answered[i] = true;
        l.switches += 1;
        self.read_flags(t, y);
        true
    }
    /// True if that turns a switch.
    fn on_side(&mut self, i: usize, above: bool, _: f64, _: &[f64]) -> bool {
        if i >= self.parts.at_equal.len() {
            return false;
        }
        let l = &mut self.live;
        l.last = f64::NAN;
        let holds = f64::from(above);
        std::mem::replace(&mut l.x[l.flags + i], holds) != holds
    }
    fn next_stop(&self, _: f64) -> f64 {
        next_stop(&self.live.plan.stops, self.live.plan.given)
    }
    /// Makes one jump, the next, and reads all flags.
    fn on_stop(&mut self, t: f64, y: &mut [f64]) {
        let plan = &mut self.live.plan;
        let next = plan.given;
        plan.given += 1;
        let (which, amount) = (plan.which[next], plan.amounts[next]);
        self.jump(which, amount, t, y);
        self.live.last = f64::NAN;
        self.read_flags(t, y);
    }

    fn parameters(&self) -> usize {
        self.live.wanted.sizes.len()
    }
    fn parameter(&self, j: usize) -> f64 {
        self.live.wanted.sizes[j]
    }
    fn parameter_pattern(&self) -> Pattern {
        self.live.pattern.clone()
    }
    fn by_parameters(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.live.at(t, y);
        self.parts.slopes.by_p.put_columns(&self.live.x, &self.live.wanted, self.live.place.as_deref(), out);
        true
    }

    fn moved(&mut self, t: f64, y: &[f64], k: &[f64], by: &[f64], out: &mut [f64]) -> bool {
        let code = self.parts.slopes.moved;
        if !code.exists() {
            return false;
        }
        self.live.at(t, y);
        let l = &mut self.live;
        let (n, size) = (k.len(), l.x.len());
        // The speeds of the parameters stay, so they are written once.
        if l.moving.is_empty() {
            l.moving = vec![0.0; size + l.flags - 1];
            l.wanted.add_speeds(by, &mut l.moving[size + n..]);
        }
        l.moving[..size].copy_from_slice(&l.x);
        l.moving[size..size + n].copy_from_slice(k);
        code.call(&l.moving, out);
        true
    }

    fn curve_pattern(&self) -> Pattern {
        self.parts.slopes.curve.pattern.clone()
    }
    fn curve(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        if self.has_curves() {
            let x = self.along(t, y, k, tau);
            out.copy_from_slice(&self.parts.slopes.curve.entries(&x)[..out.len()]);
        }
        self.has_curves()
    }
    fn curve_parameter_pattern(&self) -> Pattern {
        self.live.curve_pattern.clone()
    }
    fn curve_by_parameters(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        if self.has_curves() {
            let x = self.along(t, y, k, tau);
            self.parts.slopes.curve_by_p.put_columns(&x, &self.live.wanted, self.live.curve_place.as_deref(), out);
        }
        self.has_curves()
    }

    fn event_slope(&mut self, i: usize, t: f64, y: &[f64], out: &mut [f64]) {
        let (n, l, conditions) = (self.parts.n, &mut self.live, &self.parts.slopes.conditions);
        out.fill(0.0);
        l.at(t, y);
        let mut by_t = vec![0.0; l.g.len()];
        conditions.by_t.call(&l.x, &mut by_t);
        out[0] = by_t[i];
        conditions.by_y.add_row(i, &l.x, &Columns::each(n), &mut out[1..1 + n]);
        conditions.by_p.add_row(i, &l.x, &l.wanted, &mut out[1 + n..]);
    }
    fn after_event(&mut self, i: usize, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        if let Some(which) = self.parts.jump_of(i) {
            self.through(which, 0.0, t, y, shift, columns);
        }
    }
    /// The derivatives of the delay of the next planned jump by the parameters, and 1 in the column of its time.
    fn stop_slope(&mut self, _: f64, out: &mut [f64]) {
        let (l, next) = (&self.live, self.live.plan.given);
        self.parts.slopes.delays[l.plan.which[next]].add_columns(&l.x, &l.wanted, 1, out);
        if let Some(own) = out.get_mut(l.plan.by_time[next]) {
            *own += 1.0;
        }
    }
    /// The column of the amount also gets `dh/damount`.
    fn after_stop(&mut self, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        let (plan, next, n) = (&self.live.plan, self.live.plan.given, self.parts.n);
        let (which, amount, own) = (plan.which[next], plan.amounts[next], plan.by_amount[next]);
        self.through(which, amount, t, y, shift, columns);
        if own < self.live.wanted.count() {
            let mut change = vec![0.0; n];
            self.parts.slopes.by_amount[which].call(&self.live.x, &mut change);
            for i in 0..n {
                columns[own * n + i] += change[i];
            }
        }
    }
    fn after_stop_along(&mut self, t: f64, y: &[f64], by: &[f64], shift: f64, column: &mut [f64]) -> bool {
        let (l, slopes, n) = (&mut self.live, &self.parts.slopes, self.parts.n);
        let next = l.plan.given;
        let (which, own) = (l.plan.which[next], l.plan.by_amount[next]);
        l.at_jump(t, y, l.plan.amounts[next]);
        let together = l.together.get_or_insert_with(|| l.wanted.together(by));
        slopes.changes[which].through(n, &l.x, together, &[shift], column);
        if let Some(speed) = by.get(own) {
            let mut change = vec![0.0; n];
            slopes.by_amount[which].call(&l.x, &mut change);
            for (v, change) in column.iter_mut().zip(&change) {
                *v += speed * change;
            }
        }
        true
    }

    fn back_event(&mut self, i: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let Some(which) = self.parts.jump_of(i) else { return 0.0 };
        self.back(which, 0.0, usize::MAX, t, y, by, gradient)
    }
    /// Reads the plan at `i`: going back, all of its jumps were made already.
    fn back_stop(&mut self, i: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let plan = &self.live.plan;
        self.back(plan.which[i], plan.amounts[i], plan.by_amount[i], t, y, by, gradient)
    }

    // Besides the time and the state, the functions read only the parameters, which stay, and the flags.

    fn memory_size(&self) -> Option<usize> {
        Some(self.parts.at_equal.len())
    }
    fn memory(&self, out: &mut [f64]) {
        out.copy_from_slice(&self.live.x[self.live.flags..][..out.len()]);
    }
    fn recall(&mut self, from: &[f64]) {
        let l = &mut self.live;
        l.x[l.flags..][..from.len()].copy_from_slice(from);
    }
}

/// Studies a model with `n` states, once for many solves. `starts` and `rows` are the pattern of df/dy by columns, and
/// `mass` is as in `Parts`. `work` is as in `Problem::work`, or 0 if it is not known.
/// Returns a handle for `bde_model_solve`, which any thread may use, but only one at a time. `bde_model_free` ends it.
///
/// `functions` has the addresses of a function and of its data, for f, df/dy, df/dt and the event functions, and then
/// for each jump. Those that are not there are zero; without a df/dt, `f` does not depend on `t`, unless the
/// address of its data is 1: then it may, and the solver takes differences. So it does without a df/dy. `at_equal`, `caused` and `ends` are as in `Parts`, and so is `ways`, but only for each jump with a condition.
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
    functions: *const Code,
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
        // SAFETY: the caller promises that the arrays are as long as given. `Code` is two of the numbers in `functions`.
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
        let parts = Parts {
            n,
            work: (work > 0.0).then_some(work),
            pattern: Pattern { starts: starts.to_vec(), rows: rows.to_vec() },
            mass: mass.to_vec(),
            rhs: functions[0],
            jacobian: functions[1],
            time_slope: functions[2],
            still: !functions[2].exists() && functions[2].data == 0,
            conditions: functions[3],
            event_reads: Pattern::default(),
            // A switch turns in both directions.
            ways: [&vec![0; at_equal.len()], ways].concat(),
            at_equal: at_equal.iter().map(|&v| v != 0).collect(),
            changes: functions[4..].to_vec(),
            caused: caused.to_vec(),
            ends: ends.iter().map(|&v| v != 0).collect(),
            slopes: Derivatives::default(),
        };
        let nothing = Plan { stops: vec![], which: vec![], amounts: vec![], by_time: vec![], by_amount: vec![], given: 0 };
        let live = Live::new(&parts, &[], Columns::each(0), nothing);
        let work = Stiff::new(&Model { parts: &parts, live });
        MODELS.add(Prepared { work, parts, jumped: vec![], jumped_at: vec![] })
    })
}

/// Tells which states each event function reads: function `i` those in `rows[starts[i]..starts[i + 1]]`, and `n` if it reads the time. See
/// `Problem::event_reads`.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_event_reads(handle: u64, starts: *const usize, starts_len: usize, rows: *const usize, rows_len: usize) {
    guard(|| {
        // SAFETY: the caller promises that the arrays are as long as given.
        let (starts, rows) = unsafe { (slice(starts, starts_len), slice(rows, rows_len)) };
        MODELS.with(handle, |ready| ready.parts.event_reads = Pattern { starts: starts.to_vec(), rows: rows.to_vec() });
    });
}

/// Takes matrices one after another from the arrays of `bde_model_slopes`, where the length of `functions` counts numbers, of which a `Code` is two.
struct Reader<'a> {
    functions: &'a [Code],
    starts: &'a [usize],
    rows: &'a [usize],
}

impl<'a> Reader<'a> {
    fn code(&mut self) -> Code {
        take(&mut self.functions, 1)[0]
    }

    fn matrix(&mut self, columns: usize) -> Matrix {
        let starts = take(&mut self.starts, columns + 1).to_vec();
        let rows = take(&mut self.rows, starts[columns]).to_vec();
        Matrix { code: self.code(), pattern: Pattern { starts, rows } }
    }

    fn slopes(&mut self, n: usize, m: usize) -> Slopes {
        // Fields are filled in this order, which is that of the arrays.
        Slopes { by_t: self.code(), by_y: self.matrix(n), by_p: self.matrix(m) }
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
    functions: *const Code,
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
            let n = ready.parts.n;
            let mut all = Derivatives { by_p: r.matrix(m), conditions: r.slopes(n, m), ..Derivatives::default() };
            for _ in &ready.parts.changes {
                all.changes.push(r.slopes(n, m));
                all.delays.push(r.matrix(m));
                all.by_amount.push(r.code());
            }
            ready.parts.slopes = all;
        });
    });
}

/// Gives a model the second derivatives that Rosenbrock methods need for theirs, after `bde_model_slopes`: `dD/dy` and `dD/dp`, see
/// `Derivatives`. The arrays are as there.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_curves(
    handle: u64,
    m: usize,
    functions: *const Code,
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
            let (curve, curve_by_p) = (r.matrix(ready.parts.n), r.matrix(m));
            ready.parts.slopes.curve = curve;
            ready.parts.slopes.curve_by_p = curve_by_p;
        });
    });
}

/// Gives a model the function for recorded solves with explicit methods, after `bde_model_slopes`: `df/dy k + df/dp v`. It reads what the other functions read, then `k`, then `v`.
/// `function` has its address and that of its data.
///
/// # Safety
/// As for `bde_model_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bde_model_moved(handle: u64, function: *const Code, function_len: usize) {
    guard(|| {
        // SAFETY: the caller promises that the array is as long as given.
        let code = unsafe { slice(function, function_len / 2) }[0];
        MODELS.with(handle, |ready| ready.parts.slopes.moved = code);
    });
}

/// Returns 0 if there was no such handle, or it was in use.
#[unsafe(no_mangle)]
pub extern "C" fn bde_model_free(handle: u64) -> i32 {
    i32::from(MODELS.free(handle))
}

/// A solve that was recorded: what the way back needs of it.
struct Recorded {
    live: Live,
    /// Without the states, which the caller has.
    saves: Saves,
    /// How many numbers were saved.
    count: usize,
}

/// What is kept of a solve until the batch is done: its jumps, when they happened, and the rest if it is recorded.
type Kept = (Vec<usize>, Vec<f64>, Option<Arc<Recorded>>);

impl Places<'_> {
    /// Fills the place of solve `i`, with NaN for the states that it did not come to.
    fn fill(&self, i: usize, n: usize, mut live: Live, solved: Solved, record: bool) -> Kept {
        let Solved { y, report, mut saves } = solved;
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
        place.counters[7] = live.jumped.len();
        // At last: now it is a result.
        *place.code = code;
        let (jumped, jumped_at) = (mem::take(&mut live.jumped), mem::take(&mut live.jumped_at));
        saves.states = vec![];
        let record = record && matches!(report.status, Status::Success | Status::Stopped);
        (jumped, jumped_at, record.then(|| Arc::new(Recorded { live, saves, count })))
    }
}

/// Does `one(i, work)` for each `i` below `count` on all cores, and returns the results in order. Each thread has a copy of `work`, but a single
/// solve uses it in place.
fn on_all_cores<T: Send>(count: usize, work: &mut Stiff, one: impl Fn(usize, &mut Stiff) -> T + Sync) -> Vec<T> {
    if count == 1 {
        return vec![one(0, work)];
    }
    let work = &*work;
    solver::on_all_cores(count, || work.clone(), one)
}

/// Part `i` of an array that has `size` values for each solve.
fn part<T>(all: &[T], i: usize, size: usize) -> &[T] {
    &all[i * size..(i + 1) * size]
}

/// What `bde_model_solve` starts from; see there.
struct Batch<'a> {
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

impl Batch<'_> {
    /// Solves all on all cores, and fills their places. `y` has the first states.
    fn solve_all(&self, y: &[f64], places: &Places<'_>, parts: &Parts, method: Method, o: Options<'_>, work: &mut Stiff) -> Vec<Kept> {
        let count = self.t0s.len();
        let start = |i| self.start(i, part(y, i, y.len() / count).to_vec(), parts);
        let finish = |i, p: Model<'_>, solved| places.fill(i, p.parts.n, p.live, solved, !self.limits.is_empty());
        // Four at once can have no columns, and cannot be recorded.
        let plain = self.limits.is_empty() && self.column_which.is_empty();
        if plain && solver::use_lanes(method, count, work) {
            return solver::solve_in_lanes(count, &start, &finish, o, work);
        }
        on_all_cores(count, work, |i, work| {
            let Start { mut p, mut y, t0, t1, mut saves } = start(i);
            let report = integrate(method, &mut p, &mut y, t0, t1, o, work, &mut saves);
            finish(i, p, Solved { y, report, saves })
        })
    }

    /// What solve `i` changes on its way.
    fn live(&self, i: usize, parts: &Parts) -> Live {
        let count = self.t0s.len();
        let wanted = Columns {
            starts: self.column_starts.to_vec(),
            which: self.column_which.to_vec(),
            weights: part(self.column_weights, i, self.column_which.len()).to_vec(),
            sizes: part(self.column_sizes, i, self.column_starts.len() - 1).to_vec(),
        };
        let own = self.plan_at[i]..self.plan_at[i + 1];
        let plan = Plan {
            stops: self.stops[own.clone()].to_vec(),
            which: self.which[own.clone()].to_vec(),
            amounts: self.amounts[own.clone()].to_vec(),
            by_time: self.by_time[own.clone()].to_vec(),
            by_amount: self.by_amount[own].to_vec(),
            given: 0,
        };
        Live::new(parts, part(self.p, i, self.p.len() / count), wanted, plan)
    }

    /// Solve `i` before its first step.
    fn start<'a>(&self, i: usize, y: Vec<f64>, parts: &'a Parts) -> Start<Model<'a>> {
        let (t0, t1) = (self.t0s[i], self.t1s[i]);
        let times = &part(self.times, i, self.times.len() / self.t0s.len())[..self.time_counts[i]];
        let mut saves = if self.limits.is_empty() { Saves::at(times) } else { Saves::recorded(times) };
        if let Some(&limit) = self.limits.get(i) {
            saves.tape.limit = (limit > 0).then_some(limit as usize);
        }
        let mut p = Model { parts, live: self.live(i, parts) };
        if !self.limits.is_empty() {
            saves.tape.along = p.live.wanted.sizes.clone();
        }
        p.read_flags(t0, &y[..parts.n]);
        Start { p, y, t0, t1, saves }
    }
}

/// Solves a prepared model once for each number in `codes`; several at once on all cores. The numbers of each solve come
/// one block behind the other in `p`, `y` and `column_weights`, `column_sizes`; the rest is as in `bde_solve`.
///
/// The jumps of solve `i` are those from `plan_at[i]` to `plan_at[i + 1]`. `stops` are their times, which are known beforehand, in
/// the direction of the solve, from its `t0s[i]` on and before its `t1s[i]`, with the number of the jump, its amount, and the columns
/// of its time and of its amount, as in `Plan`. `times` has a block for each solve too, of which the first `time_counts[i]` are saved.
///
/// With sensitivities, after `bde_model_slopes`, `y` and each saved state have columns behind the state: `column_starts`,
/// `column_which`, `column_weights` and `column_sizes` are those of `Columns`. Without, `column_starts` is one 0. Rosenbrock methods
/// need `bde_model_curves` too.
///
/// `linear` is as in `linear_of`, and `library` as in `dense::library`.
///
/// `states` gets the state at each time, also in blocks, and NaN for those that a solve did not come to: it need not be filled before. `counters` has 9 numbers for each solve:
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
            Batch {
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
        let method = method_of(method);
        let o = Options {
            rtol,
            atol,
            atols,
            h_max,
            max_steps,
            max_order,
            keep_jacobian: kept(keep_jacobian),
            linear: linear_of(linear),
            before: before != 0,
            ..Options::default()
        };
        // SAFETY: the caller promises the numbers, and what is at the addresses.
        let library = unsafe { dense::library(slice(library, library_len)) };
        // Its place gets the last states.
        let first = y.to_vec();
        let places = Places::new(y, states, ends, counters, codes);
        MODELS.with(handle, |ready| {
            let Prepared { work, parts, jumped, jumped_at } = ready;
            // The first time, for all threads and all later solves.
            work.ready(method);
            work.set_library(library);
            jumped.clear();
            jumped_at.clear();
            for (i, (which, at, kept)) in batch.solve_all(&first, &places, parts, method, o, work).into_iter().enumerate() {
                jumped.extend(which);
                jumped_at.extend(at);
                if let Some(one) = kept {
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
            ready.work.set_library(library);
            let parts = &ready.parts;
            let solves: Vec<Arc<Recorded>> = recorded.iter().map(|&one| RECORDED.with(one, |one| one.clone())).collect();
            let all = on_all_cores(count, &mut ready.work, |i, work| {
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

impl Recorded {
    /// Puts the derivatives by the first state in `first`, and those by each column in `gradient`, which starts as zeros. Several threads
    /// may do this at once, so each has its own copy of what changes on the way.
    fn back(&self, parts: &Parts, weights: &[f64], first: &mut [f64], gradient: &mut [f64], work: &mut Stiff) -> bool {
        let Saves { times, tape, .. } = &self.saves;
        // An event may have ended the solve before the last times: those have no state, and no weight.
        let weights = &weights[..self.count];
        tape.back(&mut Model { parts, live: self.live.clone() }, work, times, weights, tape.exact(), first, gradient)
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
            which.copy_from_slice(&ready.jumped[..which.len()]);
            at.copy_from_slice(&ready.jumped_at[..at.len()]);
        });
    });
}

#[cfg(test)]
#[path = "prepared_tests.rs"]
mod tests;
