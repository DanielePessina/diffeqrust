//! What happens between and after steps: states at the times asked for, answers to events, and stops. `events` finds the events.

use crate::derivatives::sens::{EventSensitivityUpdate, StateDerivative};
use crate::derivatives::tape::Tape;
use crate::linear::systems::LinearSystem;
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolveReport, SolverOptions, Status};
use crate::problem::{Crossing, OdeProblem, SparsityPattern};
use crate::stepping::adaptive_atol::AdaptiveAtol;
use crate::stepping::events::{EventBracket, NONE, PARTS, counts, fits, groups, watched};
use crate::vector::{all_finite, scaled_norm};
use std::mem::take;

/// The states at the times `times`, which run in the direction of the solve. State `i` is
/// `states[i * n..(i + 1) * n]`, and if it is not recorded, the columns are behind each; after an early end there are fewer. `tape` has what is needed to go back.
#[derive(Clone)]
pub struct SavedStates {
    pub times: Vec<f64>,
    pub states: Vec<f64>,
    pub tape: Tape,
    /// What a solve with `Atol::Auto` learned, for the one that goes on from there.
    pub(crate) adaptive_atol: AdaptiveAtol,
}

impl SavedStates {
    pub fn none() -> SavedStates {
        SavedStates::at(&[])
    }

    pub fn at(times: &[f64]) -> SavedStates {
        SavedStates { times: times.to_vec(), states: vec![], tape: Tape::new(false), adaptive_atol: AdaptiveAtol::default() }
    }

    /// Also notes every step, for `Tape::back`.
    pub fn recorded(times: &[f64]) -> SavedStates {
        SavedStates { times: times.to_vec(), states: vec![], tape: Tape::new(true), adaptive_atol: AdaptiveAtol::default() }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum StepOutcome {
    Go,
    Changed,
    Stop,
}

/// An event function that crosses zero with less than this part of its usual slope in the step only touches it.
pub(crate) const TOUCH: f64 = 1e-6;

/// Where in a step `defect` looks.
pub(crate) const LOOK: f64 = 0.3;

/// An error like `x^2 (1 - x)^2` has its largest value here times its slope at `LOOK`.
pub(crate) const BETWEEN: f64 = 0.37;

/// How often a model may switch its equations in one place before we say that it allows no state there.
pub(crate) const SWITCHES: usize = 8;

/// The state inside a step: puts that at `t0 + x (t1 - t0)` in an array.
pub(crate) trait Inside: Fn(f64, &mut [f64]) {}
impl<F: Fn(f64, &mut [f64])> Inside for F {}

/// A step from `t0` to `t1`, where the state is `y_new`. Its length `h`, with a sign, can be shorter than the rounding of both times; see `StepClock`.
pub(crate) struct Step<'a, F> {
    pub(crate) t0: f64,
    pub(crate) t1: f64,
    pub(crate) h: f64,
    pub(crate) y_new: &'a [f64],
    pub(crate) inside: F,
}

impl<F> Step<'_, F> {
    /// The time at the point `x`, which goes from 0 to 1.
    pub(crate) fn time(&self, x: f64) -> f64 {
        self.t0 + x * self.h
    }

    /// The point at the time `t`; the same as in `Tape::back`.
    fn point(&self, t: f64) -> f64 {
        point_in_step(t, self.t1, self.h)
    }

    pub(crate) fn length(&self) -> f64 {
        self.h.abs()
    }
}

/// Where the time `t` is in a step of `h` that ends at `t1`: 0 is its start, and 1 its end.
pub(crate) fn point_in_step(t: f64, t1: f64, h: f64) -> f64 {
    (1.0 + (t - t1) / h).clamp(0.0, 1.0)
}

#[derive(Clone)]
pub(crate) struct EventTracker {
    /// 1, or -1 if the solve goes back in time.
    pub(crate) dir: f64,
    pub(crate) next: usize,
    /// How many states there are. If sensitivities are solved too, their columns come behind the states.
    pub(crate) n: usize,
    /// The event functions at the start of a step. 0: not known yet on which side of zero it is, as after its own event.
    pub(crate) g0: Vec<f64>,
    /// A function that starts at zero has to get further away than this before its side is known.
    pub(crate) doubt: Vec<f64>,
    /// The model switched because of this function since the solve last started from here.
    pub(crate) switched: Vec<bool>,
    /// The event functions at the points of the step, one point after another.
    pub(crate) seen: Vec<f64>,
    pub(crate) gm: Vec<f64>,
    /// Which event functions need no search in this step.
    pub(crate) plain: Vec<bool>,
    pub(crate) found: Vec<EventBracket>,
    /// The point of the step where its first events are, or infinity.
    pub(crate) first: f64,
    /// How many events happened at the end of the last step.
    pub(crate) count: usize,
    pub(crate) z: Vec<f64>,
    /// The state after a step, and after the model's answer to an event.
    pub(crate) y: Vec<f64>,
    /// What `defect` leaves.
    pub(crate) d: Vec<f64>,
    /// For derivatives: the slopes around events and stops, and the time of the last one that can move with the state or a
    /// parameter.
    pub(crate) state_derivative: StateDerivative,
    /// Infinite: the model switched its equations right there; see `spoiled`.
    pub(crate) moves: f64,
    /// States inside a step are moved onto the constraints, because the method is not exact enough there. And whether that failed.
    pub(crate) settles: bool,
    pub(crate) lost: bool,
    /// The time of the last answer. In a DAE its state may break a constraint; before the next answer at this time, `balance` mends that.
    /// And whether that failed.
    pub(crate) answered: f64,
    pub(crate) broken: bool,
    /// What each event function reads, see `OdeProblem::event_reads`, without columns if the model does not say; and the functions in the order of their groups, see `groups`.
    pub(crate) reads: SparsityPattern,
    pub(crate) watched: Option<Vec<usize>>,
    pub(crate) group: Vec<usize>,
    pub(crate) order: Vec<usize>,
}

impl EventTracker {
    pub(crate) fn new<P: OdeProblem>(p: &mut P, t0: f64, y: &[f64], state_derivative: StateDerivative) -> EventTracker {
        let m = p.n_events();
        let n = p.n_states();
        // The event functions at the start.
        let mut g0 = vec![0.0; m];
        if m > 0 {
            p.event_values(t0, &y[..n], &mut g0);
        }
        let reads = Some(p.event_reads()).filter(|reads| fits(reads, n, m)).unwrap_or_default();
        let group = groups(&reads, n, m);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&i| group[i]);
        EventTracker {
            dir: if state_derivative.span >= 0.0 { 1.0 } else { -1.0 },
            next: 0,
            n,
            g0,
            doubt: vec![0.0; m],
            switched: vec![false; m],
            seen: vec![0.0; (PARTS + 1) * m],
            gm: vec![0.0; m],
            plain: vec![false; m],
            found: vec![NONE; m],
            first: f64::INFINITY,
            count: 0,
            z: vec![0.0; y.len()],
            y: y.to_vec(),
            d: vec![0.0; n],
            state_derivative,
            moves: f64::NAN,
            settles: false,
            lost: false,
            answered: f64::NAN,
            broken: false,
            watched: watched(&reads, n),
            reads,
            group,
            order,
        }
    }

    /// Moves `y` onto the constraints of a DAE, as `SolverCache::settle`. That can carry an event function over zero: a dose
    /// changes `x`, and `z = x^2` follows. The model is then told by `on_side`, and if it switches its equations, `y` is
    /// moved again. A function that is just at zero is left alone here: its side is not known yet, see `sides`.
    ///
    /// False if there is no such state, or if each side leads back to the other.
    pub(crate) fn settle<P: OdeProblem>(
        &mut self,
        cache: &mut SolverCache,
        p: &mut P,
        t: f64,
        span: f64,
        y: &mut [f64],
        o: SolverOptions<'_>,
    ) -> bool {
        if self.broken {
            return false;
        }
        let mut switched = false;
        // Move the state; again if the model switched its equations.
        for _ in 0..SWITCHES {
            if !cache.settle(p, t, span, y, o) {
                return false;
            }
            if !cache.linear.is_dae || self.g0.is_empty() {
                return true;
            }
            switched = self.moved_over(p, switched, t, y, o);
            if !switched {
                return true;
            }
            // The slope that was used for the last instant was that of other equations.
            if self.moves == t {
                self.moves = f64::INFINITY;
            }
        }
        false
    }

    /// The model switched its equations right after the last event or stop, at `t`, so the slope that was used there is wrong. True: the
    /// derivatives are lost with it. A recorded solve can go on if it was a stop: only the derivative by its time is lost, and the tape says so.
    #[inline(never)]
    pub(crate) fn spoiled(&mut self, tape: &mut Tape, t: f64) -> bool {
        if self.moves != f64::INFINITY {
            return false;
        }
        if !tape.lose_time(t) {
            return true;
        }
        self.moves = f64::NAN;
        false
    }

    /// As `settle`, at the end of a solve, where the model may have answered an event with a state that breaks a constraint.
    pub(crate) fn settle_end<P: OdeProblem>(
        &mut self,
        cache: &mut SolverCache,
        p: &mut P,
        status: Status,
        t: f64,
        span: f64,
        y: &mut [f64],
        o: SolverOptions<'_>,
    ) -> bool {
        if !cache.linear.is_dae || !matches!(status, Status::Success | Status::Stopped) {
            return true;
        }
        self.settle(cache, p, t, span, y, o)
    }

    /// The state went from `self.y` to `y`, which is on the constraints. Tells the model which event functions that moved over
    /// zero, and returns whether it switched. After a move by less than the tolerance they keep the side they had, so that
    /// no crossing is lost or made up; but not if the model has just switched, which can change the functions too.
    pub(crate) fn moved_over<P: OdeProblem>(&mut self, p: &mut P, switched: bool, t: f64, y: &[f64], o: SolverOptions<'_>) -> bool {
        let n = self.n;
        // How far did the state move?
        for i in 0..n {
            self.z[i] = y[i] - self.y[i];
        }
        if !switched && scaled_norm(&self.z[..n], &y[..n], &y[..n], o) <= 1.0 {
            return false;
        }
        self.y[..n].copy_from_slice(&y[..n]);
        // Which event functions changed sides? Tell the model.
        p.event_values(t, &y[..n], &mut self.gm);
        let mut again = false;
        for i in 0..self.g0.len() {
            let (old, new) = (self.g0[i], self.gm[i]);
            if old == 0.0 {
                continue;
            }
            self.g0[i] = new;
            if counts(Crossing::Both, old, new) && new != 0.0 && p.on_side(i, new > 0.0, t, &y[..n]) {
                again = true;
            }
        }
        again
    }

    /// Before an answer. If there was another one at this instant, the state of a DAE is first moved onto the constraints, so that each answer
    /// reads a state that the model allows. The solve ends as `Inconsistent` if there is none: then two answers fit only together, and
    /// the model has to give them as one.
    pub(crate) fn balance<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, t: f64) {
        if !self.state_derivative.has_mass_matrix || self.answered != t {
            return;
        }
        self.jumped(p, t);
        let n = self.n;
        let mut y = self.y[..n].to_vec();
        // The solver of `state_derivative`, as that of the solve still has the last step.
        let mut own = take(&mut self.state_derivative.cache);
        if own.is_empty() {
            own.push(SolverCache::new(p));
        }
        let atol = take(&mut self.state_derivative.atol);
        let o = SolverOptions { rtol: self.state_derivative.rtol, atol: (&atol).into(), ..SolverOptions::default() };
        self.broken = !self.settle(&mut own[0], p, t, self.state_derivative.span, &mut y, o);
        let dae = own[0].linear.is_dae;
        self.state_derivative.cache = own;
        self.state_derivative.atol = atol;
        if self.broken || !dae {
            return;
        }
        self.doubt_more(p, t, &y);
        self.y[..n].copy_from_slice(&y);
        // The derivatives follow.
        if !(self.state_derivative.settle_columns(p, t, n, &mut self.y)
            && s.tape.settled(p, &mut self.state_derivative.cache[0].linear, t, &self.y[..n]))
        {
            self.lost = true;
        }
    }

    /// The state moves from `self.y` to `y`. For functions that are just at zero, what this changes adds to the doubt.
    pub(crate) fn doubt_more<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64]) {
        let n = self.n;
        if !self.g0.contains(&0.0) || self.y[..n] == y[..n] {
            return;
        }
        let mut old = vec![0.0; self.g0.len()];
        p.event_values(t, &self.y[..n], &mut old);
        p.event_values(t, &y[..n], &mut self.gm);
        for i in 0..self.g0.len() {
            if self.g0[i] == 0.0 {
                self.doubt[i] += (self.gm[i] - old[i]).abs();
            }
        }
    }

    /// The solve starts from `y`, or goes on from there after an event or a stop. In a DAE, `settle` came before this. What
    /// it moved by less than the tolerance is added to the doubt about the functions that are just at zero.
    pub(crate) fn restart<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, t: f64, y: &[f64], o: SolverOptions<'_>) {
        // Save this state, if its time was asked for.
        if self.next == 0 {
            s.states = Vec::with_capacity(s.times.len() * y.len());
        }
        self.save(p, s, &Step { t0: t, t1: t, h: 0.0, y_new: y, inside: |_: f64, out: &mut [f64]| out.copy_from_slice(y) });
        self.save_after(s, t, y, o);
        self.doubt_more(p, t, y);
        self.y.copy_from_slice(y);
    }

    /// As `restart`, where a loop starts afresh. A stop at the very start, such as a first dose, is then answered: true, as the loop has to start once more.
    pub(crate) fn begin<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, t0: f64, t: f64, y: &mut [f64], o: SolverOptions<'_>) -> bool {
        self.restart(p, s, t, y, o);
        let stops = t == t0 && p.next_stop(t) == t;
        if stops {
            self.stop(p, s, t, y);
        }
        stops
    }

    /// Lets the model answer a stop, such as a dose. An event function that this moves over zero makes no event.
    pub(crate) fn stop<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, t: f64, y: &mut [f64]) {
        let n = self.n;
        self.y.copy_from_slice(y);
        // Ask until the model has nothing more to do at this time.
        loop {
            self.balance(p, s, t);
            if self.broken {
                break;
            }
            // Sensitivities, if there are any, move along with the instant first.
            let instant = (y.len() > n).then(|| EventSensitivityUpdate::of_stop(&mut self.state_derivative, p, t, n, &mut self.y));
            if instant.as_ref().is_some_and(EventSensitivityUpdate::moves) {
                self.moved(t);
            }
            if s.tape.before_stop(&mut self.state_derivative, p, t, &self.y[..n]) {
                self.moved(t);
            }
            // The model's answer, such as a dose; then the sensitivities move back.
            p.on_stop(t, &mut self.y[..n]);
            if let Some(mut i) = instant {
                i.done(&mut self.state_derivative, p, t, &mut self.y);
            }
            s.tape.after(&mut self.state_derivative, p, t, &self.y[..n]);
            self.answered = t;
            if p.next_stop(t) != t {
                break;
            }
        }
        // Go on from the changed state.
        y.copy_from_slice(&self.y);
        self.jumped(p, t);
    }

    /// The time of this event or stop can move. Keeps what `settle` found out about one before it at the same time; see `spoiled`.
    pub(crate) fn moved(&mut self, t: f64) {
        if self.moves != f64::INFINITY {
            self.moves = t;
        }
    }

    /// The model changed the state to `self.y`: event functions are now on the side where that puts them.
    pub(crate) fn jumped<P: OdeProblem>(&mut self, p: &mut P, t: f64) {
        if self.g0.is_empty() {
            return;
        }
        self.switched.fill(false);
        // The new sides, except for functions that are just at zero.
        p.event_values(t, &self.y[..self.n], &mut self.gm);
        for (g, &new) in self.g0.iter_mut().zip(&self.gm) {
            if *g != 0.0 {
                *g = new;
            }
        }
    }

    /// The solve came to a point where the event functions are those in `gm`.
    pub(crate) fn reached(&mut self) {
        for (i, &new) in self.gm.iter().enumerate() {
            if self.g0[i] != 0.0 || new.abs() > self.doubt[i] {
                self.g0[i] = new;
            }
        }
    }

    /// Saves the states up to `t1`, the end of a step from `t0` where the state is `y_new`.
    pub(crate) fn save<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, step: &Step<'_, impl Inside>) {
        // Each saved time up to `t1`: the end state, or a state from inside the step.
        let Step { t1, y_new: y1, .. } = *step;
        let width = if s.tape.on { self.n } else { y1.len() };
        while self.next < s.times.len() && self.dir * (s.times[self.next] - t1) <= 0.0 {
            let t = s.times[self.next];
            if t == t1 {
                s.states.extend_from_slice(&y1[..width]);
                s.tape.saved();
            } else {
                (step.inside)(step.point(t), &mut self.z);
                s.tape.saved_inside();
                if self.settles
                    && !(self.state_derivative.settle_inside(p, t, self.n, &mut self.z)
                        && s.tape.bind(p, &mut self.state_derivative.cache[0].linear, t, &self.z))
                {
                    self.lost = true;
                }
                s.states.extend_from_slice(&self.z[..width]);
            }
            self.next += 1;
        }
    }

    /// What was saved at the instant `t` becomes `y`, the state after all events and stops there; see `SolverOptions::before`.
    pub(crate) fn save_after(&self, s: &mut SavedStates, t: f64, y: &[f64], o: SolverOptions<'_>) {
        if o.before {
            return;
        }
        let n = if s.tape.on { self.n } else { y.len() };
        let mut i = self.next;
        // Overwrite the states saved at this instant.
        while i > 0 && (s.times[i - 1] - t).abs() <= 1e-14 * t.abs() {
            i -= 1;
            s.states[i * n..(i + 1) * n].copy_from_slice(&y[..n]);
            s.tape.moved(i);
        }
    }

    /// Whether a state inside this step will be needed, for a saved time or an event. `some(x, which, out)` puts only the states `which` in their places, the same
    /// to the last bit as `Step::inside`.
    pub(crate) fn inside<P: OdeProblem>(
        &mut self,
        p: &mut P,
        s: &SavedStates,
        step: &Step<'_, impl Inside>,
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) -> bool {
        // Is there a saved time inside the step?
        let saves = self.next < s.times.len() && self.dir * (s.times[self.next] - step.t1) < 0.0;
        if self.g0.is_empty() {
            return saves;
        }
        // Is there an event?
        self.look(p, step, some);
        self.first = self.first_events(p, step, some);
        saves || self.first <= 1.0
    }

    /// The states inside a step are a polynomial `u`, and nothing in the step control says how good it is. Puts in
    /// `d` by how much it misses the equation, `M u' - f(t, u)`, at `LOOK`, where `u'` is `slope`. Takes one evaluation.
    ///
    /// If the error of `u` is `e`, this is about `M e' - J e`. Solving with the matrix `c M - J` of the method then
    /// gives `e` where `J` is large, and `e' / c` where it is small; see `BETWEEN`.
    pub(crate) fn defect<P: OdeProblem>(&mut self, p: &mut P, l: &LinearSystem, step: &Step<'_, impl Inside>, h: f64, slope: &[f64]) {
        // f at that point, and how much the equation is missed by.
        let n = self.n;
        (step.inside)(LOOK, &mut self.z[..n]);
        p.rhs(step.t0 + LOOK * h, &self.z[..n], &mut self.d);
        l.mass_times(slope, &mut self.z[..n]);
        for i in 0..n {
            self.d[i] = self.z[i] - self.d[i];
        }
    }

    /// The state after `go_on`, whose step ended with `y_new`.
    pub(crate) fn state<'a>(&'a self, y1: &'a [f64]) -> &'a [f64] {
        if self.g0.is_empty() { y1 } else { &self.y }
    }

    pub(crate) fn has_events(&self) -> bool {
        !self.g0.is_empty()
    }

    /// The end of a good step: goes to the first events that `inside` found in it, and lets the
    /// model answer them. Returns the time to go on from; `state` has the state there. Without events that is `y_new`, and nobody needs a copy.
    pub(crate) fn go_on<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, step: &Step<'_, impl Inside>) -> (StepOutcome, f64) {
        let m = self.g0.len();
        if m > 0 {
            // Did a function that started at zero take a side, and did the model switch?
            let turn = if self.g0.contains(&0.0) { self.sides(p, step.t0) } else { f64::INFINITY };
            // It switched: make the step again from its start.
            if turn == 0.0 {
                self.count = 0;
                if self.moves == step.t0 {
                    self.moves = f64::INFINITY;
                }
                s.tape.drop_step();
                return (StepOutcome::Changed, step.t0);
            }
            // Go to the first event, if there is one.
            let end = self.first.min(turn);
            if end <= 1.0 {
                return self.answer(p, s, end, step);
            }
            self.gm.copy_from_slice(&self.seen[PARTS * m..]);
            self.reached();
            self.y.copy_from_slice(step.y_new);
        }
        // No event: go to the end of the step.
        self.save(p, s, step);
        (StepOutcome::Go, step.t1)
    }

    /// What every loop does after a good step to `t`, where `go_on` said `after`: starts afresh from an event or a stop, such as a dose, and ends the
    /// solve at the end or if an event asks for it. Returns whether it is over.
    pub(crate) fn arrive<P: OdeProblem>(
        &mut self,
        p: &mut P,
        s: &mut SavedStates,
        after: StepOutcome,
        t: f64,
        goal: f64,
        t1: f64,
        y: &mut [f64],
        r: &mut SolveReport,
        restart: &mut bool,
    ) -> bool {
        r.t = t;
        if after != StepOutcome::Go {
            r.events += self.count;
            *restart = true;
        }
        if after == StepOutcome::Stop {
            r.status = Status::Stopped;
            return true;
        }
        // At a stop the model may change the state.
        if t == goal && goal != t1 {
            self.stop(p, s, t, y);
            *restart = true;
        }
        if t == t1 {
            r.status = Status::Success;
        }
        t == t1
    }

    /// Tells the model on which side of zero the functions went that were zero at `t0`. Returns the point of the step to
    /// go on from if the model switched because of that, otherwise infinity.
    ///
    /// That is the start of the step, as it was made with the wrong equations. But not if the new equations have no
    /// finite slope there, such as `log(x)` at 0, or if they send the function back to the other side: then the solve
    /// goes on from where the side was seen, or it would never get away from `t0`.
    pub(crate) fn sides<P: OdeProblem>(&mut self, p: &mut P, t0: f64) -> f64 {
        let mut unknown: Vec<usize> = (0..self.g0.len()).filter(|&i| self.g0[i] == 0.0).collect();
        // Look along the step, point by point.
        for j in 0..=PARTS {
            let mut seen_at = f64::INFINITY;
            let mut again = false;
            // Which functions have now left zero? Tell the model.
            unknown.retain(|&i| {
                let (x, g) = self.point(i, j);
                let known = g.abs() > self.doubt[i];
                if known && p.on_side(i, g > 0.0, t0, &self.y[..self.n]) {
                    seen_at = x;
                    again = again || self.switched[i];
                    self.switched[i] = true;
                }
                !known
            });
            // The model did not switch here: look further.
            if seen_at > 1.0 {
                continue;
            }
            // Go back to the start if the new equations work there, otherwise go on from here.
            p.rhs(t0, &self.y[..self.n], &mut self.d);
            return if again || !all_finite(&self.d) { seen_at } else { 0.0 };
        }
        f64::INFINITY
    }

    /// Goes to the point `end` of the step, and lets the model answer the events there.
    pub(crate) fn answer<P: OdeProblem>(&mut self, p: &mut P, s: &mut SavedStates, end: f64, step: &Step<'_, impl Inside>) -> (StepOutcome, f64) {
        // The time and the state of the event. Save the states up to there.
        let n = self.n;
        let te = if end == 1.0 { step.t1 } else { step.time(end) };
        if end == 1.0 {
            self.y.copy_from_slice(step.y_new);
        } else {
            s.tape.cut_step(end);
            (step.inside)(end, &mut self.y);
            if self.settles
                && !(self.state_derivative.settle_inside(p, te, n, &mut self.y)
                    && s.tape.settled(p, &mut self.state_derivative.cache[0].linear, te, &self.y))
            {
                self.lost = true;
            }
        }
        let y = take(&mut self.y);
        self.save(p, s, &Step { t0: step.t0, t1: te, h: end * step.h, y_new: &y, inside: |x: f64, out: &mut [f64]| (step.inside)(x * end, out) });
        self.y = y;
        // The event functions there.
        p.event_values(te, &self.y[..n], &mut self.gm);
        self.reached();
        self.count = 0;
        // These functions are at zero now; their next side is not known yet.
        for i in 0..self.g0.len() {
            if self.found[i].a > end {
                continue;
            }
            self.count += 1;
            self.g0[i] = 0.0;
            self.doubt[i] = self.gm[i].abs();
        }
        // Answer all events at this instant, one after the other.
        let mut after = StepOutcome::Changed;
        for i in 0..self.g0.len() {
            if self.found[i].a > end {
                continue;
            }
            self.balance(p, s, te);
            if self.broken {
                break;
            }
            // Sensitivities, if there are any, move along with the instant first.
            let least = TOUCH * self.largest(i) / step.length();
            let instant = (self.y.len() > n).then(|| EventSensitivityUpdate::of_event(&mut self.state_derivative, p, i, te, n, least, &mut self.y));
            self.moved(te);
            s.tape.before_event(&mut self.state_derivative, p, i, te, least, &self.y[..n]);
            // The model may change the state, or end the solve.
            if !p.on_event(i, te, &mut self.y[..n]) {
                after = StepOutcome::Stop;
            }
            // The sensitivities move back.
            if let Some(mut at) = instant {
                at.done(&mut self.state_derivative, p, te, &mut self.y);
            }
            s.tape.after(&mut self.state_derivative, p, te, &self.y[..n]);
            self.answered = te;
        }
        // See on which side the answers put the event functions.
        self.jumped(p, te);
        (after, te)
    }
}

#[cfg(test)]
#[path = "../tests/track_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/instant_tests.rs"]
mod instant_tests;
