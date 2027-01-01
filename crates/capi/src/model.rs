//! A model of compiled functions as the solver sees it: `Model` answers what `Problem` asks. See `prepared.rs` for how they come here.

use super::border::Code;
use super::matrices::{Columns, Matrix, Slopes, dot};
use super::{crossing, next_stop, put_mass};
use solver::{Crossing, Pattern, Problem};

/// What only sensitivities need. See docs/sensitivities.md.
#[derive(Default)]
pub struct Derivatives {
    /// df/dp.
    pub by_p: Matrix,
    pub conditions: Slopes,
    /// For each jump: the derivatives of the state after it, and of its delay by the parameters.
    pub changes: Vec<Slopes>,
    pub delays: Vec<Matrix>,
    /// For each jump: the derivatives of the state after it by its amount.
    pub by_amount: Vec<Code>,
    /// The second derivatives, for Rosenbrock methods: those of `D = df/dy k + tau df/dt` by the states and by the parameters. Their functions read
    /// `k` and `tau` behind the other numbers. Without columns until `bde_model_curves`.
    pub curve: Matrix,
    pub curve_by_p: Matrix,
    /// See `Problem::moved`. Empty until `bde_model_moved`.
    pub moved: Code,
}

/// What a model is made of.
pub struct Parts {
    pub n: usize,
    /// As in `Problem::work`.
    pub work: Option<f64>,
    /// That of df/dy.
    pub pattern: Pattern,
    /// In the order of the pattern. Empty: the identity.
    pub mass: Vec<f64>,
    pub rhs: Code,
    pub jacobian: Code,
    /// df/dt. If there is none, `still` says whether `f` depends on `t`.
    pub time_slope: Code,
    /// `f` does not depend on `t`.
    pub still: bool,
    /// Fills in the event functions: one for each switch, then one for each jump that has a condition.
    pub conditions: Code,
    /// As in `Problem::event_reads`. Empty until `bde_model_event_reads`.
    pub event_reads: Pattern,
    /// For each event function: positive if only going up counts, negative if only going down, 0 for both.
    pub ways: Vec<i32>,
    /// For each switch: whether the comparison also holds at equality. It holds where its function is above zero.
    pub at_equal: Vec<bool>,
    /// The new state after each jump.
    pub changes: Vec<Code>,
    /// For each jump with a condition: its number in `changes`, and whether it ends the solve.
    pub caused: Vec<usize>,
    pub ends: Vec<bool>,
    /// Empty until `bde_model_slopes`.
    pub slopes: Derivatives,
}

impl Parts {
    /// The jump that event `i` makes. None: it is a switch, which leaves the state alone.
    pub fn jump_of(&self, i: usize) -> Option<usize> {
        i.checked_sub(self.at_equal.len()).map(|k| self.caused[k])
    }
}

/// The jumps with known times: when, which and how much, and how many were made. In the direction of the solve.
/// `by_time` and `by_amount` have for each the column that belongs to its time or amount. No such column: none is wanted.
#[derive(Clone)]
pub struct Plan {
    pub stops: Vec<f64>,
    pub which: Vec<usize>,
    pub amounts: Vec<f64>,
    pub by_time: Vec<usize>,
    pub by_amount: Vec<usize>,
    pub given: usize,
}

/// What changes during a solve.
#[derive(Clone)]
pub struct Live {
    /// For sensitivities. `pattern` and `place` are those of df/dp; see `Columns::pattern`.
    pub wanted: Columns,
    pub pattern: Pattern,
    pub place: Option<Vec<usize>>,
    /// The same for the second derivatives.
    pub curve_pattern: Pattern,
    pub curve_place: Option<Vec<usize>>,
    pub plan: Plan,
    /// All columns as one, for `after_stop_along`. None until the solver asks for it.
    pub together: Option<Columns>,
    /// The array that the functions read. `flags` is where the flags start.
    pub x: Vec<f64>,
    pub flags: usize,
    /// What `Problem::moved` reads: `x`, then the speeds of the states and of the parameters. Empty until the solver asks for it.
    pub moving: Vec<f64>,
    pub g: Vec<f64>,
    /// The flags before the events at the instant `last`, and which switches had their event there.
    pub was: Vec<f64>,
    pub answered: Vec<bool>,
    pub last: f64,
    pub switches: usize,
    pub jumped: Vec<usize>,
    pub jumped_at: Vec<f64>,
}

impl Live {
    pub fn new(parts: &Parts, p: &[f64], wanted: Columns, plan: Plan) -> Live {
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

    pub fn at(&mut self, t: f64, y: &[f64]) {
        self.x[0] = t;
        self.x[1..1 + y.len()].copy_from_slice(y);
    }

    pub fn at_jump(&mut self, t: f64, y: &[f64], amount: f64) {
        self.at(t, y);
        *self.x.last_mut().expect("the amount is the last number") = amount;
    }
}

/// The model of one solve, for the solver. It stops where `live` has jumps left.
pub struct Model<'a> {
    pub parts: &'a Parts,
    pub live: Live,
}

impl Model<'_> {
    /// Reads the flags from the comparisons at `(t, y)`, except those that an event at this instant has just set.
    /// A comparison can depend on another switch, so this repeats until nothing changes.
    pub fn read_flags(&mut self, t: f64, y: &[f64]) {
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

    pub fn jump(&mut self, which: usize, amount: f64, t: f64, y: &mut [f64]) {
        let l = &mut self.live;
        l.at_jump(t, y, amount);
        self.parts.changes[which].call(&l.x, y);
        l.jumped.push(which);
        l.jumped_at.push(t);
        l.answered.fill(false);
    }

    /// Takes the columns through a jump.
    pub fn through(&mut self, which: usize, amount: f64, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        let l = &mut self.live;
        l.at_jump(t, y, amount);
        self.parts.slopes.changes[which].through(self.parts.n, &l.x, &l.wanted, shift, columns);
    }

    /// The way back through a jump from `y` to `h(t, y, p)`; see `Problem::back_event`. `by_amount` is the column of its amount. The state of
    /// `live` itself does not count, as it is that at the end of the solve. A change reads no flags.
    pub fn back(&mut self, which: usize, amount: f64, by_amount: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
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
    pub fn along(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64) -> Vec<f64> {
        self.live.at(t, y);
        [&self.live.x, k, &[tau]].concat()
    }

    pub fn has_curves(&self) -> bool {
        !self.parts.slopes.curve.pattern.starts.is_empty()
    }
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
