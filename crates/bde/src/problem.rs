//! What a stiff solver asks of a model: `M y' = f(t, y)`.
//! `y` is the state, `f` its equations, and `M` the mass matrix, which is the identity for a plain ODE.
//!
//! A model may also call C code in these methods.

/// Where a square matrix can have entries: column `j` has the rows `rows[starts[j]..starts[j + 1]]`.
#[derive(Clone, Debug, Default)]
pub struct SparsityPattern {
    pub starts: Vec<usize>,
    pub rows: Vec<usize>,
}

impl SparsityPattern {
    /// Every entry may be there.
    pub fn full(n: usize) -> SparsityPattern {
        SparsityPattern { starts: (0..=n).map(|j| j * n).collect(), rows: (0..n * n).map(|e| e % n).collect() }
    }
    /// Whether every entry may be there, each column from top to bottom.
    pub(crate) fn is_full(&self) -> bool {
        let n = self.starts.len() - 1;
        self.rows.len() == n * n && self.rows.iter().enumerate().all(|(e, &row)| row == e % n)
    }
    /// No entries, in a matrix with `columns` columns.
    pub fn empty(columns: usize) -> SparsityPattern {
        SparsityPattern { starts: vec![0; columns + 1], rows: vec![] }
    }
    /// The columns from this one on have no entries, such as those of the times and amounts of doses in df/dp.
    pub(crate) fn filled(&self) -> usize {
        self.starts.partition_point(|&start| start < self.rows.len())
    }
    /// Which entries belong to column `j`.
    #[inline(always)]
    pub(crate) fn column(&self, j: usize) -> std::ops::Range<usize> {
        self.starts[j]..self.starts[j + 1]
    }
}

/// Which way an event function has to cross zero. `Up` is from negative to positive as the solve goes along, also
/// when it goes back in time.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Crossing {
    Up,
    Down,
    #[default]
    Both,
}

/// Only `n_states` and `rhs` are required. The more a model tells, the less the solver has to find out.
#[allow(unused_variables, reason = "the names of the arguments explain the defaults")]
pub trait OdeProblem {
    /// The functions of this model belong to someone else, so the model can change in ways that this trait does not tell.
    fn outside() -> bool {
        false
    }
    fn n_states(&self) -> usize;
    /// Puts `f(t, y)` in `out`.
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]);
    /// About how many additions and multiplications one `rhs` takes, where an `exp` counts as 15 and a division as 5. BDF then knows whether an
    /// `rhs` is cheaper than a product by the Jacobian: see selector.rs. None: the model does not say.
    fn rhs_cost(&self) -> Option<f64> {
        None
    }
    /// The same for the state that `write` puts in an array. A model that keeps the state in an array of its own can let it write there, which
    /// saves a copy; the others get it in `room`.
    fn rhs_of(&mut self, t: f64, room: &mut [f64], write: impl FnOnce(&mut [f64]), out: &mut [f64]) {
        write(room);
        self.rhs(t, room, out);
    }
    /// Which states each equation reads. It must hold for every `t` and `y`, and cover the mass matrix.
    fn jac_pattern(&self) -> SparsityPattern {
        SparsityPattern::full(self.n_states())
    }
    /// Puts df/dy in `out`, in the order of the pattern. False: the solver takes differences.
    fn jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        false
    }
    /// Puts df/dt in `out`, for the Rosenbrock methods. False: the solver takes a difference.
    fn time_derivative(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        false
    }
    /// Puts `M` in `out`, in the order of the pattern. False: `M` is the identity.
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        false
    }
    /// `f` does not depend on `t`.
    fn autonomous(&self) -> bool {
        false
    }

    /// How many event functions there are. An event happens where one of them crosses zero, or comes to zero.
    /// A jump over zero, by the answer to an event or a stop, does not count. See docs/events.md.
    fn n_events(&self) -> usize {
        0
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {}
    /// Which states each event function reads, one function after another, and at last `n_states()` if it reads the time. Then many functions that read
    /// different states are searched at once. It must hold for every `t` and `y`. Without columns: the model does not say. What
    /// does not fit the size of the model is not used.
    fn event_reads(&self) -> SparsityPattern {
        SparsityPattern::default()
    }
    /// The direction in which event `i` counts.
    fn crossing(&self, i: usize) -> Crossing {
        Crossing::Both
    }
    /// Event `i` happened. May change the state and the model. False ends the solve here. Events at the same
    /// instant are all answered, in the order of `i`, and each answer starts from the state the last one left.
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        true
    }
    /// Event function `i` was zero at `t`, and in the step from there it went `above` zero, or below. For models whose
    /// equations switch where it is zero: true says that the model switched because of this. The step is then thrown
    /// away, and the solve goes on from `t` again. Also called when moving `y` onto the constraints of a DAE carried the
    /// function to that side; true then moves `y` again, with the new equations. See docs/events.md.
    fn on_side(&mut self, i: usize, above: bool, t: f64, y: &[f64]) -> bool {
        false
    }
    /// The first time after `t`, in the direction of the solve, at which the solver must stop, such as that of the
    /// next dose. At the start of a solve, `t` itself counts too, until `on_stop` was called. A stop at the end of the solve is left to
    /// the next solve.
    fn next_stop(&self, t: f64) -> f64 {
        f64::INFINITY
    }
    /// The solver stands exactly at such a time, and has answered the events there. May change the state and the model.
    /// If `next_stop` still says `t` after that, the solver asks again: doses whose times depend on other parameters
    /// must be given one by one, for the sensitivities.
    fn on_stop(&mut self, t: f64, y: &mut [f64]) {}

    // For sensitivities, see docs/sensitivities.md. The solver asks for them if there is room for them behind the
    // state: one column for each parameter that they are wanted for. They need `jac` too.

    fn n_params(&self) -> usize {
        0
    }
    /// The value of parameter `j`, or its usual size if it is 0. Only used to say what a small error is.
    fn param_scale(&self, j: usize) -> f64 {
        1.0
    }
    /// Which equations each parameter is in, by columns.
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern::empty(self.n_params())
    }
    /// Puts df/dp in `out`, in the order of that pattern. False: the model cannot.
    fn param_jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        false
    }

    /// Puts `df/dy k + df/dp by` in `out`: how fast `f` changes if the state moves along `k` and the parameters along `by`, which has a number for
    /// each and is the same in the whole solve. Only recorded solves with an explicit method ask for it: the others need the matrices in any case. False: the
    /// solver works the sum out from the matrices.
    fn directional_derivative(&mut self, t: f64, y: &[f64], k: &[f64], by: &[f64], out: &mut [f64]) -> bool {
        false
    }

    // Only for the Rosenbrock methods, whose steps have the Jacobian in them, so that their derivatives need second ones. For given numbers
    // `k`, one for each state, and `tau`, let `D = df/dy k + tau df/dt`: how fast `f` changes if `y` moves along `k` and `t` along `tau`.
    // A model that depends on the time needs `time_derivative` too. See docs/sensitivities.md.

    /// Which rows of `D` each state changes, by columns.
    fn hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern::empty(self.n_states())
    }
    /// Puts dD/dy in `out`, in the order of that pattern. False: the model cannot. If `f` is linear in `y`, only a part with `tau` is left.
    fn hessian_product(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        false
    }
    /// The same for dD/dp.
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern::empty(self.n_params())
    }
    fn param_hessian_product(&mut self, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        false
    }

    /// Puts the derivatives of event function `i` in `out`: by `t`, by each state, and by each parameter.
    fn event_gradient(&mut self, i: usize, t: f64, y: &[f64], out: &mut [f64]) {
        out.fill(f64::NAN)
    }
    /// The solver is about to call `on_event(i, t, y)`, which will change `y` to some `h(t, y, p)`. Changes each
    /// column `s` of `columns` to `dh/dt shift[j] + dh/dy s + dh/dp`. An event that leaves the state alone has nothing
    /// to do here.
    fn event_sensitivities(&mut self, i: usize, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {}
    /// Puts the derivatives of the time of the next stop, which is `t`, by each parameter in `out`. Starts as zeros.
    fn stop_time_gradient(&mut self, t: f64, out: &mut [f64]) {}
    /// As `event_sensitivities`, before `on_stop(t, y)`.
    fn stop_sensitivities(&mut self, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {}
    /// The same for the one column of a recorded solve, along which the parameters move at the speeds `by`. False: the solver asks `stop_sensitivities`, which takes
    /// far longer if there are many parameters.
    fn stop_sensitivity_along(&mut self, t: f64, y: &[f64], by: &[f64], shift: f64, column: &mut [f64]) -> bool {
        false
    }

    // For the way back, see tape.rs.

    /// Event `i` changed the state from `y` to some `h(t, y, p)`. `by` is a row of numbers, one for each state. Adds `by dh/dp` to `gradient`,
    /// returns `by dh/dt`, and changes `by` to `by dh/dy`. An event that leaves the state alone has nothing to do here.
    fn event_adjoint(&mut self, i: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        0.0
    }
    /// The same for the answer to a stop. They are counted from 0 through the whole solve.
    fn stop_adjoint(&mut self, i: usize, t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        0.0
    }

    // The way back asks for `jac` and `param_jac` at times that are long past, when events may have changed the model since. With the next
    // three it can put the model back. Without them, a model with events or stops costs much more memory: the solver then stores these
    // matrices for every step. See docs/sensitivities.md.

    /// How many numbers tell all that can change in the equations during a solve, such as switches. 0: nothing does. None: the model does not say.
    fn n_switches(&self) -> Option<usize> {
        None
    }
    /// Puts these numbers in `out`.
    fn save_switches(&self, out: &mut [f64]) {}
    /// Makes the equations those of the time when `save_switches` gave `from`.
    fn restore_switches(&mut self, from: &[f64]) {}
}
