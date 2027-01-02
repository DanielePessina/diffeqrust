//! A model of compiled functions as the solver sees it: `CompiledProblem` answers what `OdeProblem` asks. See `prepared.rs` for how they come here.

use super::border::CompiledFunction;
use super::matrices::{CompiledMatrix, FunctionDerivatives, SensitivityDirections, dot};
use super::{crossing, next_stop, put_mass};
use bde::{Crossing, OdeProblem, SparsityPattern};

/// What only sensitivities need. See docs/sensitivities.md.
#[derive(Default)]
pub struct ModelDerivatives {
    /// df/dp.
    pub param_jac: CompiledMatrix,
    pub conditions: FunctionDerivatives,
    /// For each jump: the derivatives of the state after it, and of its delay by the parameters.
    pub changes: Vec<FunctionDerivatives>,
    pub delays: Vec<CompiledMatrix>,
    /// For each jump: the derivatives of the state after it by its amount.
    pub by_amount: Vec<CompiledFunction>,
    /// The second derivatives, for Rosenbrock methods: those of `D = df/dy k + tau df/dt` by the states and by the parameters. Their functions read
    /// `k` and `tau` behind the other numbers. Without columns until `bde_model_curves`.
    pub hessian_product: CompiledMatrix,
    pub param_hessian_product: CompiledMatrix,
    /// See `OdeProblem::directional_derivative`. Empty until `bde_model_moved`.
    pub directional_derivative: CompiledFunction,
}

/// What a model is made of.
pub struct CompiledModel {
    pub n: usize,
    /// As in `OdeProblem::rhs_cost`.
    pub rhs_cost: Option<f64>,
    /// That of df/dy.
    pub jac_pattern: SparsityPattern,
    /// In the order of the pattern. Empty: the identity.
    pub mass_matrix: Vec<f64>,
    pub rhs: CompiledFunction,
    pub jac: CompiledFunction,
    /// df/dt. If there is none, `is_autonomous` says whether `f` depends on `t`.
    pub time_derivative: CompiledFunction,
    /// `f` does not depend on `t`.
    pub is_autonomous: bool,
    /// Fills in the event functions: one for each switch, then one for each jump that has a condition.
    pub conditions: CompiledFunction,
    /// As in `OdeProblem::event_reads`. Empty until `bde_model_event_reads`.
    pub event_reads: SparsityPattern,
    /// For each event function: positive if only going up counts, negative if only going down, 0 for both.
    pub ways: Vec<i32>,
    /// For each switch: whether the comparison also holds at equality. It holds where its function is above zero.
    pub at_equal: Vec<bool>,
    /// The new state after each jump.
    pub changes: Vec<CompiledFunction>,
    /// For each jump with a condition: its number in `changes`, and whether it ends the solve.
    pub caused: Vec<usize>,
    pub ends: Vec<bool>,
    /// Empty until `bde_model_slopes`.
    pub derivatives: ModelDerivatives,
}

impl CompiledModel {
    /// The jump that event `i` makes. None: it is a switch, which leaves the state alone.
    pub fn jump_of(&self, i: usize) -> Option<usize> {
        i.checked_sub(self.at_equal.len()).map(|k| self.caused[k])
    }
}

/// The jumps with known times: when, which and how much, and how many were made. In the direction of the solve.
/// `by_time` and `by_amount` have for each the column that belongs to its time or amount. No such column: none is wanted.
#[derive(Clone)]
pub struct EventSchedule {
    pub stops: Vec<f64>,
    pub which: Vec<usize>,
    pub amounts: Vec<f64>,
    pub by_time: Vec<usize>,
    pub by_amount: Vec<usize>,
    pub given: usize,
}

/// A change of the state that happened: its number in `CompiledModel::changes`, and when.
#[derive(Clone)]
pub struct Jump {
    pub which: usize,
    pub t: f64,
}

/// What changes during a solve.
#[derive(Clone)]
pub struct CompiledModelState {
    /// For sensitivities. `param_jac_pattern` and `param_jac_order` are those of df/dp; see `SensitivityDirections::pattern`.
    pub directions: SensitivityDirections,
    pub param_jac_pattern: SparsityPattern,
    pub param_jac_order: Option<Vec<usize>>,
    /// The same for the second derivatives.
    pub param_hessian_product_pattern: SparsityPattern,
    pub param_hessian_product_order: Option<Vec<usize>>,
    pub schedule: EventSchedule,
    /// All columns as one, for `stop_sensitivity_along`. None until the solver asks for it.
    pub together: Option<SensitivityDirections>,
    /// The array that the functions read. `flags` is where the flags start.
    pub x: Vec<f64>,
    pub flags: usize,
    /// What `OdeProblem::directional_derivative` reads: `x`, then the speeds of the states and of the parameters. Empty until the solver asks for it.
    pub moving: Vec<f64>,
    pub g: Vec<f64>,
    /// The flags before the events at the instant `last`, and which switches had their event there.
    pub was: Vec<f64>,
    pub answered: Vec<bool>,
    pub last: f64,
    pub switches: usize,
    /// Those that happened so far.
    pub jumps: Vec<Jump>,
}

impl CompiledModelState {
    pub fn new(parts: &CompiledModel, p: &[f64], directions: SensitivityDirections, schedule: EventSchedule) -> CompiledModelState {
        let n = parts.n;
        let (param_jac_pattern, param_jac_order) = directions.pattern(n, &parts.derivatives.param_jac.pattern);
        let (param_hessian_product_pattern, param_hessian_product_order) = directions.pattern(n, &parts.derivatives.param_hessian_product.pattern);
        let m = parts.at_equal.len();
        let flags = 1 + n + p.len();
        let mut x = vec![0.0; flags + m + 1];
        x[1 + n..flags].copy_from_slice(p);
        CompiledModelState {
            directions,
            param_jac_pattern,
            param_jac_order,
            param_hessian_product_pattern,
            param_hessian_product_order,
            schedule,
            together: None,
            x,
            flags,
            moving: vec![],
            g: vec![0.0; parts.ways.len()],
            was: vec![0.0; m],
            answered: vec![false; m],
            last: f64::NAN,
            switches: 0,
            jumps: vec![],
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

/// The model of one solve, for the solver. It stops where `state` has jumps left.
pub struct CompiledProblem<'a> {
    pub model: &'a CompiledModel,
    pub state: CompiledModelState,
}

impl CompiledProblem<'_> {
    /// Reads the flags from the comparisons at `(t, y)`, except those that an event at this instant has just set.
    /// A comparison can depend on another switch, so this repeats until nothing changes.
    pub fn read_flags(&mut self, t: f64, y: &[f64]) {
        let (p, l) = (self.model, &mut self.state);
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
        let l = &mut self.state;
        l.at_jump(t, y, amount);
        self.model.changes[which].call(&l.x, y);
        l.jumps.push(Jump { which, t });
        l.answered.fill(false);
    }

    /// Takes the columns through a jump.
    pub fn through(&mut self, which: usize, amount: f64, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        let l = &mut self.state;
        l.at_jump(t, y, amount);
        self.model.derivatives.changes[which].through(self.model.n, &l.x, &l.directions, shift, columns);
    }

    /// The way back through a jump from `y` to `h(t, y, p)`; see `OdeProblem::event_adjoint`. `by_amount` is the column of its amount. The state of
    /// `state` itself does not count, as it is that at the end of the solve. A change reads no flags.
    pub fn back(&mut self, which: usize, amount: f64, by_amount: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let (p, l) = (self.model, &mut self.state);
        l.at_jump(t, y, amount);
        let h = &p.derivatives.changes[which];
        let old = by.to_vec();
        let mut one = vec![0.0; p.n];
        h.by_t.call(&l.x, &mut one);
        let by_time = dot(&old, &one);
        if by_amount < l.directions.count() {
            p.derivatives.by_amount[which].call(&l.x, &mut one);
            gradient[by_amount] += dot(&old, &one);
        }
        by.fill(0.0);
        h.by_y.add_products(&l.x, &SensitivityDirections::each(p.n), &old, by);
        h.by_p.add_products(&l.x, &l.directions, &old, gradient);
        by_time
    }

    /// The point that the functions of the second derivatives read.
    pub fn along(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64) -> Vec<f64> {
        self.state.at(t, y);
        [&self.state.x, k, &[tau]].concat()
    }

    pub fn has_curves(&self) -> bool {
        !self.model.derivatives.hessian_product.pattern.starts.is_empty()
    }
}

impl OdeProblem for CompiledProblem<'_> {
    fn outside() -> bool {
        true
    }
    fn n_states(&self) -> usize {
        self.model.n
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.state.at(t, y);
        self.model.rhs.call(&self.state.x, out);
    }
    fn rhs_cost(&self) -> Option<f64> {
        self.model.rhs_cost
    }
    fn rhs_of(&mut self, t: f64, room: &mut [f64], write: impl FnOnce(&mut [f64]), out: &mut [f64]) {
        self.state.x[0] = t;
        write(&mut self.state.x[1..1 + room.len()]);
        self.model.rhs.call(&self.state.x, out);
    }
    fn jac_pattern(&self) -> SparsityPattern {
        self.model.jac_pattern.clone()
    }
    fn jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        // Without a function, the solver takes differences.
        if !self.model.jac.exists() {
            return false;
        }
        self.state.at(t, y);
        self.model.jac.call(&self.state.x, out);
        true
    }
    fn time_derivative(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        if !self.model.time_derivative.exists() {
            return false;
        }
        self.state.at(t, y);
        self.model.time_derivative.call(&self.state.x, out);
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        put_mass(&self.model.mass_matrix, out)
    }
    fn autonomous(&self) -> bool {
        self.model.is_autonomous
    }

    fn n_events(&self) -> usize {
        self.model.ways.len()
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.state.at(t, y);
        self.model.conditions.call(&self.state.x, out);
    }
    fn event_reads(&self) -> SparsityPattern {
        self.model.event_reads.clone()
    }
    fn crossing(&self, i: usize) -> Crossing {
        crossing(self.model.ways[i])
    }
    /// Switches come first, so a jump at the same instant reads all flags again.
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        if let Some(which) = self.model.jump_of(i) {
            self.jump(which, 0.0, t, y);
            self.read_flags(t, y);
            return !self.model.ends[i - self.model.at_equal.len()];
        }
        let l = &mut self.state;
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
        if i >= self.model.at_equal.len() {
            return false;
        }
        let l = &mut self.state;
        l.last = f64::NAN;
        let holds = f64::from(above);
        std::mem::replace(&mut l.x[l.flags + i], holds) != holds
    }
    fn next_stop(&self, _: f64) -> f64 {
        next_stop(&self.state.schedule.stops, self.state.schedule.given)
    }
    /// Makes one jump, the next, and reads all flags.
    fn on_stop(&mut self, t: f64, y: &mut [f64]) {
        let schedule = &mut self.state.schedule;
        let next = schedule.given;
        schedule.given += 1;
        let (which, amount) = (schedule.which[next], schedule.amounts[next]);
        self.jump(which, amount, t, y);
        self.state.last = f64::NAN;
        self.read_flags(t, y);
    }

    fn n_params(&self) -> usize {
        self.state.directions.sizes.len()
    }
    fn param_scale(&self, j: usize) -> f64 {
        self.state.directions.sizes[j]
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        self.state.param_jac_pattern.clone()
    }
    fn param_jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.state.at(t, y);
        self.model.derivatives.param_jac.put_columns(&self.state.x, &self.state.directions, self.state.param_jac_order.as_deref(), out);
        true
    }

    fn directional_derivative(&mut self, t: f64, y: &[f64], k: &[f64], by: &[f64], out: &mut [f64]) -> bool {
        let code = self.model.derivatives.directional_derivative;
        if !code.exists() {
            return false;
        }
        self.state.at(t, y);
        let l = &mut self.state;
        let (n, size) = (k.len(), l.x.len());
        // The speeds of the parameters stay, so they are written once.
        if l.moving.is_empty() {
            l.moving = vec![0.0; size + l.flags - 1];
            l.directions.add_speeds(by, &mut l.moving[size + n..]);
        }
        l.moving[..size].copy_from_slice(&l.x);
        l.moving[size..size + n].copy_from_slice(k);
        code.call(&l.moving, out);
        true
    }

    fn hessian_product_pattern(&self) -> SparsityPattern {
        self.model.derivatives.hessian_product.pattern.clone()
    }
    fn hessian_product(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        if self.has_curves() {
            let x = self.along(t, y, k, tau);
            out.copy_from_slice(&self.model.derivatives.hessian_product.entries(&x)[..out.len()]);
        }
        self.has_curves()
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.state.param_hessian_product_pattern.clone()
    }
    fn param_hessian_product(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        if self.has_curves() {
            let x = self.along(t, y, k, tau);
            self.model.derivatives.param_hessian_product.put_columns(
                &x,
                &self.state.directions,
                self.state.param_hessian_product_order.as_deref(),
                out,
            );
        }
        self.has_curves()
    }

    fn event_gradient(&mut self, i: usize, t: f64, y: &[f64], out: &mut [f64]) {
        let (n, l, conditions) = (self.model.n, &mut self.state, &self.model.derivatives.conditions);
        out.fill(0.0);
        l.at(t, y);
        let mut by_t = vec![0.0; l.g.len()];
        conditions.by_t.call(&l.x, &mut by_t);
        out[0] = by_t[i];
        conditions.by_y.add_row(i, &l.x, &SensitivityDirections::each(n), &mut out[1..1 + n]);
        conditions.by_p.add_row(i, &l.x, &l.directions, &mut out[1 + n..]);
    }
    fn event_sensitivities(&mut self, i: usize, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        if let Some(which) = self.model.jump_of(i) {
            self.through(which, 0.0, t, y, shift, columns);
        }
    }
    /// The derivatives of the delay of the next planned jump by the parameters, and 1 in the column of its time.
    fn stop_time_gradient(&mut self, _: f64, out: &mut [f64]) {
        let (l, next) = (&self.state, self.state.schedule.given);
        self.model.derivatives.delays[l.schedule.which[next]].add_columns(&l.x, &l.directions, 1, out);
        if let Some(own) = out.get_mut(l.schedule.by_time[next]) {
            *own += 1.0;
        }
    }
    /// The column of the amount also gets `dh/damount`.
    fn stop_sensitivities(&mut self, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        let (plan, next, n) = (&self.state.schedule, self.state.schedule.given, self.model.n);
        let (which, amount, own) = (plan.which[next], plan.amounts[next], plan.by_amount[next]);
        self.through(which, amount, t, y, shift, columns);
        if own < self.state.directions.count() {
            let mut change = vec![0.0; n];
            self.model.derivatives.by_amount[which].call(&self.state.x, &mut change);
            for i in 0..n {
                columns[own * n + i] += change[i];
            }
        }
    }
    fn stop_sensitivity_along(&mut self, t: f64, y: &[f64], by: &[f64], shift: f64, column: &mut [f64]) -> bool {
        let (l, slopes, n) = (&mut self.state, &self.model.derivatives, self.model.n);
        let next = l.schedule.given;
        let (which, own) = (l.schedule.which[next], l.schedule.by_amount[next]);
        l.at_jump(t, y, l.schedule.amounts[next]);
        let together = l.together.get_or_insert_with(|| l.directions.together(by));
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

    fn event_adjoint(&mut self, i: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let Some(which) = self.model.jump_of(i) else { return 0.0 };
        self.back(which, 0.0, usize::MAX, t, y, by, gradient)
    }
    /// Reads the plan at `i`: going back, all of its jumps were made already.
    fn stop_adjoint(&mut self, i: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let schedule = &self.state.schedule;
        self.back(schedule.which[i], schedule.amounts[i], schedule.by_amount[i], t, y, by, gradient)
    }

    // Besides the time and the state, the functions read only the parameters, which stay, and the flags.

    fn n_switches(&self) -> Option<usize> {
        Some(self.model.at_equal.len())
    }
    fn save_switches(&self, out: &mut [f64]) {
        out.copy_from_slice(&self.state.x[self.state.flags..][..out.len()]);
    }
    fn restore_switches(&mut self, from: &[f64]) {
        let l = &mut self.state;
        l.x[l.flags..][..from.len()].copy_from_slice(from);
    }
}
