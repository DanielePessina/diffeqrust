//! What happens between and after steps: states at the times asked for, events, and stops.

use super::*;
use std::mem::take;

/// The states at the times `times`, which run in the direction of the solve. State `i` is
/// `states[i * n..(i + 1) * n]`, and if it is not recorded, the columns are behind each; after an early end there are fewer. `tape` has what is needed to go back.
#[derive(Clone)]
pub struct Saves {
    pub times: Vec<f64>,
    pub states: Vec<f64>,
    pub tape: Tape,
}

impl Saves {
    pub fn none() -> Saves {
        Saves::at(&[])
    }

    pub fn at(times: &[f64]) -> Saves {
        Saves { times: times.to_vec(), states: vec![], tape: Tape::new(false) }
    }

    /// Also notes every step, for `Tape::back`.
    pub fn recorded(times: &[f64]) -> Saves {
        Saves { times: times.to_vec(), states: vec![], tape: Tape::new(true) }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum After {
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

/// An event lies between the points `a` and `b` of a step, where its function is `ga` and `gb`. No event: `a` is infinite.
#[derive(Clone, Copy)]
pub(crate) struct Bracket {
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) ga: f64,
    pub(crate) gb: f64,
}

impl Bracket {
    /// Where a straight line through both ends is zero.
    fn guess(&self) -> f64 {
        self.a + (self.b - self.a) * (self.ga / (self.ga - self.gb))
    }
}

/// No event.
pub(crate) const NONE: Bracket = Bracket { a: f64::INFINITY, b: f64::INFINITY, ga: 0.0, gb: 0.0 };

/// Event functions are looked at where this many equal parts of a step begin and end.
pub(crate) const PARTS: usize = 4;

/// Where to look first for the side of zero that an event function goes to, if it starts at zero.
pub(crate) const JUST: f64 = 0.01;

/// How often a model may switch its equations in one place before we say that it allows no state there.
pub(crate) const SWITCHES: usize = 8;

#[derive(Clone)]
pub(crate) struct Track {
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
    pub(crate) found: Vec<Bracket>,
    /// How many events happened at the end of the last step.
    pub(crate) count: usize,
    pub(crate) z: Vec<f64>,
    /// The state after a step, and after the model's answer to an event.
    pub(crate) y: Vec<f64>,
    /// What `defect` leaves.
    pub(crate) d: Vec<f64>,
    /// For derivatives: the slopes around events and stops, and the time of the last one that can move with the state or a
    /// parameter.
    pub(crate) speeds: Speeds,
    /// Infinite: the model switched its equations right there; see `spoiled`.
    pub(crate) moves: f64,
    /// States inside a step are moved onto the constraints, because the method is not exact enough there. And whether that failed.
    pub(crate) settles: bool,
    pub(crate) lost: bool,
    /// The time of the last answer. In a DAE its state may break a constraint; before the next answer at this time, `balance` mends that.
    /// And whether that failed.
    pub(crate) answered: f64,
    pub(crate) broken: bool,
    /// What each event function reads, see `Problem::event_reads`, and the functions in the order of their groups, see `groups`.
    pub(crate) reads: Pattern,
    pub(crate) group: Vec<usize>,
    pub(crate) order: Vec<usize>,
}

impl Track {
    pub(crate) fn new<P: Problem>(p: &mut P, t0: f64, y: &[f64], speeds: Speeds) -> Track {
        let m = p.events();
        let n = p.size();
        // The event functions at the start.
        let mut g0 = vec![0.0; m];
        if m > 0 {
            p.event(t0, &y[..n], &mut g0);
        }
        let reads = p.event_reads();
        let group = groups(&reads, n, m);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&i| group[i]);
        Track {
            next: 0,
            n,
            g0,
            doubt: vec![0.0; m],
            switched: vec![false; m],
            seen: vec![0.0; (PARTS + 1) * m],
            gm: vec![0.0; m],
            found: vec![NONE; m],
            count: 0,
            z: vec![0.0; y.len()],
            y: y.to_vec(),
            d: vec![0.0; n],
            speeds,
            moves: f64::NAN,
            settles: false,
            lost: false,
            answered: f64::NAN,
            broken: false,
            reads,
            group,
            order,
        }
    }

    /// Moves `y` onto the constraints of a DAE, as `Stiff::settle`. That can carry an event function over zero: a dose
    /// changes `x`, and `z = x^2` follows. The model is then told by `on_side`, and if it switches its equations, `y` is
    /// moved again. A function that is just at zero is left alone here: its side is not known yet, see `sides`.
    ///
    /// False if there is no such state, or if each side leads back to the other.
    pub(crate) fn settle<P: Problem>(&mut self, w: &mut Stiff, p: &mut P, t: f64, span: f64, y: &mut [f64], o: Options<'_>) -> bool {
        if self.broken {
            return false;
        }
        let mut switched = false;
        // Move the state; again if the model switched its equations.
        for _ in 0..SWITCHES {
            if !w.settle(p, t, span, y, o) {
                return false;
            }
            if !w.linear.singular || self.g0.is_empty() {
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
    pub(crate) fn settle_end<P: Problem>(
        &mut self,
        w: &mut Stiff,
        p: &mut P,
        status: Status,
        t: f64,
        span: f64,
        y: &mut [f64],
        o: Options<'_>,
    ) -> bool {
        if !w.linear.singular || !matches!(status, Status::Success | Status::Stopped) {
            return true;
        }
        self.settle(w, p, t, span, y, o)
    }

    /// The state went from `self.y` to `y`, which is on the constraints. Tells the model which event functions that moved over
    /// zero, and returns whether it switched. After a move by less than the tolerance they keep the side they had, so that
    /// no crossing is lost or made up; but not if the model has just switched, which can change the functions too.
    pub(crate) fn moved_over<P: Problem>(&mut self, p: &mut P, switched: bool, t: f64, y: &[f64], o: Options<'_>) -> bool {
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
        p.event(t, &y[..n], &mut self.gm);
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
    pub(crate) fn balance<P: Problem>(&mut self, p: &mut P, s: &mut Saves, t: f64) {
        if !self.speeds.massed || self.answered != t {
            return;
        }
        self.jumped(p, t);
        let n = self.n;
        let mut y = self.y[..n].to_vec();
        // The solver of `speeds`, as that of the solve still has the last step.
        let mut own = take(&mut self.speeds.own);
        if own.is_empty() {
            own.push(Stiff::new(p));
        }
        let atols = take(&mut self.speeds.atols);
        let o = Options { rtol: self.speeds.rtol, atol: self.speeds.atol, atols: &atols, ..Options::default() };
        self.broken = !self.settle(&mut own[0], p, t, self.speeds.span, &mut y, o);
        let dae = own[0].linear.singular;
        self.speeds.own = own;
        self.speeds.atols = atols;
        if self.broken || !dae {
            return;
        }
        self.doubt_more(p, t, &y);
        self.y[..n].copy_from_slice(&y);
        // The derivatives follow.
        if !(self.speeds.settle_columns(p, t, n, &mut self.y) && s.tape.settled(p, &mut self.speeds.own[0].linear, t, &self.y[..n])) {
            self.lost = true;
        }
    }

    /// The state moves from `self.y` to `y`. For functions that are just at zero, what this changes adds to the doubt.
    pub(crate) fn doubt_more<P: Problem>(&mut self, p: &mut P, t: f64, y: &[f64]) {
        let n = self.n;
        if !self.g0.contains(&0.0) || self.y[..n] == y[..n] {
            return;
        }
        let mut old = vec![0.0; self.g0.len()];
        p.event(t, &self.y[..n], &mut old);
        p.event(t, &y[..n], &mut self.gm);
        for i in 0..self.g0.len() {
            if self.g0[i] == 0.0 {
                self.doubt[i] += (self.gm[i] - old[i]).abs();
            }
        }
    }

    /// The solve starts from `y`, or goes on from there after an event or a stop. In a DAE, `settle` came before this. What
    /// it moved by less than the tolerance is added to the doubt about the functions that are just at zero.
    pub(crate) fn restart<P: Problem>(&mut self, p: &mut P, s: &mut Saves, dir: f64, t: f64, y: &[f64], o: Options<'_>) {
        // Save this state, if its time was asked for.
        if self.next == 0 {
            s.states = Vec::with_capacity(s.times.len() * y.len());
        }
        self.save(p, s, dir, t, t, y, &|_, out: &mut [f64]| out.copy_from_slice(y));
        self.save_after(s, t, y, o);
        self.doubt_more(p, t, y);
        self.y.copy_from_slice(y);
    }

    /// Lets the model answer a stop, such as a dose. An event function that this moves over zero makes no event.
    pub(crate) fn stop<P: Problem>(&mut self, p: &mut P, s: &mut Saves, t: f64, y: &mut [f64]) {
        let n = self.n;
        self.y.copy_from_slice(y);
        // Ask until the model has nothing more to do at this time.
        loop {
            self.balance(p, s, t);
            if self.broken {
                break;
            }
            // Sensitivities, if there are any, move along with the instant first.
            let instant = (y.len() > n).then(|| Instant::of_stop(&mut self.speeds, p, t, n, &mut self.y));
            if instant.as_ref().is_some_and(Instant::moves) {
                self.moved(t);
            }
            if s.tape.before_stop(&mut self.speeds, p, t, &self.y[..n]) {
                self.moved(t);
            }
            // The model's answer, such as a dose; then the sensitivities move back.
            p.on_stop(t, &mut self.y[..n]);
            if let Some(mut i) = instant {
                i.done(&mut self.speeds, p, t, &mut self.y);
            }
            s.tape.after(&mut self.speeds, p, t, &self.y[..n]);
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
    pub(crate) fn jumped<P: Problem>(&mut self, p: &mut P, t: f64) {
        if self.g0.is_empty() {
            return;
        }
        self.switched.fill(false);
        // The new sides, except for functions that are just at zero.
        p.event(t, &self.y[..self.n], &mut self.gm);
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

    /// Saves the states up to `t1`, the end of a step from `t0` where the state is `y1`.
    pub(crate) fn save<P: Problem>(&mut self, p: &mut P, s: &mut Saves, dir: f64, t0: f64, t1: f64, y1: &[f64], inside: &impl Fn(f64, &mut [f64])) {
        // Each saved time up to `t1`: the end state, or a state from inside the step.
        let width = if s.tape.on { self.n } else { y1.len() };
        while self.next < s.times.len() && dir * (s.times[self.next] - t1) <= 0.0 {
            let t = s.times[self.next];
            if t == t1 {
                s.states.extend_from_slice(&y1[..width]);
                s.tape.saved();
            } else {
                inside((t - t0) / (t1 - t0), &mut self.z);
                s.tape.saved_inside();
                if self.settles
                    && !(self.speeds.settle_inside(p, t, self.n, &mut self.z) && s.tape.bind(p, &mut self.speeds.own[0].linear, t, &self.z))
                {
                    self.lost = true;
                }
                s.states.extend_from_slice(&self.z[..width]);
            }
            self.next += 1;
        }
    }

    /// What was saved at the instant `t` becomes `y`, the state after all events and stops there; see `Options::before`.
    pub(crate) fn save_after(&self, s: &mut Saves, t: f64, y: &[f64], o: Options<'_>) {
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

    /// Whether a state inside this step will be needed, for a saved time or an event. `inside(x)` is the state at
    /// `t0 + x (t1 - t0)`, and `some(x, which, out)` puts only the states `which` in their places, the same to the last bit.
    pub(crate) fn inside<P: Problem>(
        &mut self,
        p: &mut P,
        s: &Saves,
        dir: f64,
        t0: f64,
        t1: f64,
        y1: &[f64],
        inside: &impl Fn(f64, &mut [f64]),
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) -> bool {
        // Is there a saved time inside the step?
        let saves = self.next < s.times.len() && dir * (s.times[self.next] - t1) < 0.0;
        if self.g0.is_empty() {
            return saves;
        }
        // Is there an event?
        self.look(p, t0, t1, y1, inside, some);
        saves || self.found.iter().any(|f| f.a <= 1.0)
    }

    /// Looks at the event functions along the step, and notes for each where its first event is, if there is one.
    pub(crate) fn look<P: Problem>(
        &mut self,
        p: &mut P,
        t0: f64,
        t1: f64,
        y1: &[f64],
        inside: &impl Fn(f64, &mut [f64]),
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) {
        let m = self.g0.len();
        // The start; a function that is zero there is looked at just after it.
        self.seen[..m].copy_from_slice(&self.g0);
        if self.g0.contains(&0.0) {
            self.at(p, JUST, t0, t1, inside);
            for i in 0..m {
                if self.g0[i] == 0.0 {
                    self.seen[i] = self.gm[i];
                }
            }
        }
        // The points inside the step.
        for j in 1..PARTS {
            self.at(p, j as f64 / PARTS as f64, t0, t1, inside);
            self.seen[j * m..(j + 1) * m].copy_from_slice(&self.gm);
        }
        // The end of the step.
        p.event(t1, &y1[..self.n], &mut self.seen[PARTS * m..(PARTS + 1) * m]);
        // Search for the first event of each function.
        self.search(p, t0, t1, inside, some);
    }

    /// Puts the event functions at the point `x` of the step in `gm`.
    #[inline]
    pub(crate) fn at<P: Problem>(&mut self, p: &mut P, x: f64, t0: f64, t1: f64, inside: &impl Fn(f64, &mut [f64])) {
        inside(x, &mut self.z[..self.n]);
        p.event(t0 + x * (t1 - t0), &self.z[..self.n], &mut self.gm);
    }

    /// Point `j` at which event function `i` was looked at, and its value there.
    pub(crate) fn point(&self, i: usize, j: usize) -> (f64, f64) {
        let x = if j == 0 && self.g0[i] == 0.0 { JUST } else { j as f64 / PARTS as f64 };
        (x, self.seen[j * self.g0.len() + i])
    }

    /// Whether `next` would find no event of function `i`, nor a point to look at: it stays on one side of zero, and no parabola through three
    /// neighbouring points turns between them. If that is in doubt, by much more than rounding, the answer is no.
    fn is_plain(&self, i: usize) -> bool {
        let m = self.g0.len();
        let g: [f64; PARTS + 1] = std::array::from_fn(|j| self.seen[j * m + i]);
        self.g0[i] != 0.0
            && g.windows(2).all(|g| g[0] * g[1] > 0.0)
            && g.windows(3).all(|g| {
                // The slopes of the parabola at its ends have the same sign.
                let (begin, end) = (4.0 * g[1] - 3.0 * g[0] - g[2], 3.0 * g[2] + g[0] - 4.0 * g[1]);
                begin * end > 0.0 && begin.abs().min(end.abs()) > 1e-9 * (g[0].abs() + g[1].abs() + g[2].abs())
            })
    }

    /// Puts the first event of each function in `found`: between two points on different sides of zero, or where it dips over zero and comes
    /// back before the next point.
    ///
    /// Functions of one group read different states, so one call answers for all of them, though each looks at its own point of the step. The
    /// idea is that of A. R. Curtis, M. J. D. Powell and J. K. Reid, IMA Journal of Applied Mathematics 13 (1974), 117, for Jacobians by
    /// differences.
    pub(crate) fn search<P: Problem>(
        &mut self,
        p: &mut P,
        t0: f64,
        t1: f64,
        inside: &impl Fn(f64, &mut [f64]),
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) {
        self.found.fill(NONE);
        let (group, order) = (take(&mut self.group), take(&mut self.order));
        // The searches of a group that have to look at a point.
        let mut open: Vec<Search> = vec![];
        for together in order.chunk_by(|&i, &j| group[i] == group[j]) {
            for &i in together {
                if !self.is_plain(i) {
                    let s = Search { i, way: p.crossing(i), known: self.g0[i] != 0.0, ..Search::default() };
                    open.extend(self.next(s));
                }
            }
            while !open.is_empty() {
                self.at_each(p, &open, t0, t1, inside, some);
                let still = open.drain(..).filter_map(|s| self.go_on_searching(s)).collect();
                open = still;
            }
        }
        (self.group, self.order) = (group, order);
    }

    /// Puts the event functions in `gm`, those of `open` each at its own point.
    fn at_each<P: Problem>(
        &mut self,
        p: &mut P,
        open: &[Search],
        t0: f64,
        t1: f64,
        inside: &impl Fn(f64, &mut [f64]),
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) {
        if let [s] = open {
            return self.at(p, s.x, t0, t1, inside);
        }
        let mut t = t0;
        for s in open {
            let reads = &self.reads.rows[self.reads.column(s.i)];
            let states = reads.strip_suffix(&[self.n]).unwrap_or(reads);
            if states.len() < reads.len() {
                t = t0 + s.x * (t1 - t0);
            }
            some(s.x, states, &mut self.z);
        }
        p.event(t, &self.z[..self.n], &mut self.gm);
    }

    /// The function of `s` is in `gm`. Returns the search if it has to look at another point.
    fn go_on_searching(&mut self, mut s: Search) -> Option<Search> {
        self.found[s.i] = s.see(self.gm[s.i]);
        if self.found[s.i].a <= 1.0 {
            return None;
        }
        if s.turn() { Some(s) } else { self.next(s) }
    }

    /// Goes on with a search up to the next point where it has to look. None: it is over, and an event is in `found`.
    fn next(&mut self, mut s: Search) -> Option<Search> {
        while s.next < 2 * PARTS {
            // Two neighbouring points, and the first or the second of them as the middle of a dip.
            let (j, second) = (s.next / 2, s.next % 2);
            let (a, b) = (self.point(s.i, j), self.point(s.i, j + 1));
            s.next += 1;
            if second == 0 {
                // Go on while it is not known on which side the function started.
                if !s.known && a.1.abs() <= self.doubt[s.i] {
                    s.next += 1;
                    continue;
                }
                s.known = true;
                // It crossed zero between them.
                if counts(s.way, a.1, b.1) {
                    self.found[s.i] = Bracket { a: a.0, b: b.0, ga: a.1, gb: b.1 };
                    return None;
                }
            }
            // Otherwise, did it dip over zero and come back?
            let middle = j + second;
            if middle == 0 || middle == PARTS {
                continue;
            }
            s.points = [self.point(s.i, middle - 1), self.point(s.i, middle), self.point(s.i, middle + 1)];
            (s.low, s.high, s.rounds) = (a.0, b.0, 0);
            if s.turn() {
                return Some(s);
            }
        }
        None
    }

    /// The states inside a step are a polynomial `u`, and nothing in the step control says how good it is. Puts in
    /// `d` by how much it misses the equation, `M u' - f(t, u)`, at `LOOK`, where `u'` is `slope`. Takes one evaluation.
    ///
    /// If the error of `u` is `e`, this is about `M e' - J e`. Solving with the matrix `c M - J` of the method then
    /// gives `e` where `J` is large, and `e' / c` where it is small; see `BETWEEN`.
    pub(crate) fn defect<P: Problem>(&mut self, p: &mut P, l: &Linear, t0: f64, h: f64, inside: &impl Fn(f64, &mut [f64]), slope: &[f64]) {
        // f at that point, and how much the equation is missed by.
        let n = self.n;
        inside(LOOK, &mut self.z[..n]);
        p.rhs(t0 + LOOK * h, &self.z[..n], &mut self.d);
        l.mass_times(slope, &mut self.z[..n]);
        for i in 0..n {
            self.d[i] = self.z[i] - self.d[i];
        }
    }

    /// The state after `go_on`, whose step ended with `y1`.
    pub(crate) fn state<'a>(&'a self, y1: &'a [f64]) -> &'a [f64] {
        if self.g0.is_empty() { y1 } else { &self.y }
    }

    /// The end of a step from `t0` to `t1` that was good: goes to the first events that `inside` found in it, and lets the
    /// model answer them. Returns the time to go on from; `state` has the state there. Without events that is `y1`, and nobody needs a copy.
    pub(crate) fn go_on<P: Problem>(
        &mut self,
        p: &mut P,
        s: &mut Saves,
        dir: f64,
        t0: f64,
        t1: f64,
        y1: &[f64],
        inside: &impl Fn(f64, &mut [f64]),
    ) -> (After, f64) {
        let m = self.g0.len();
        if m > 0 {
            // Did a function that started at zero take a side, and did the model switch?
            let turn = if self.g0.contains(&0.0) { self.sides(p, t0) } else { f64::INFINITY };
            // It switched: make the step again from its start.
            if turn == 0.0 {
                self.count = 0;
                if self.moves == t0 {
                    self.moves = f64::INFINITY;
                }
                return (After::Changed, t0);
            }
            // Go to the first event, if there is one.
            let end = self.first_events(p, t0, t1, inside).min(turn);
            if end <= 1.0 {
                return self.answer(p, s, dir, end, t0, t1, y1, inside);
            }
            self.gm.copy_from_slice(&self.seen[PARTS * m..]);
            self.reached();
            self.y.copy_from_slice(y1);
        }
        // No event: go to the end of the step.
        self.save(p, s, dir, t0, t1, y1, inside);
        (After::Go, t1)
    }

    /// What every loop does after a good step to `t`, where `go_on` said `after`: starts afresh from an event or a stop, such as a dose, and ends the
    /// solve at the end or if an event asks for it. Returns whether it is over.
    pub(crate) fn arrive<P: Problem>(
        &mut self,
        p: &mut P,
        s: &mut Saves,
        after: After,
        t: f64,
        goal: f64,
        t1: f64,
        y: &mut [f64],
        r: &mut Report,
        restart: &mut bool,
    ) -> bool {
        r.t = t;
        if after != After::Go {
            r.events += self.count;
            *restart = true;
        }
        if after == After::Stop {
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
    pub(crate) fn sides<P: Problem>(&mut self, p: &mut P, t0: f64) -> f64 {
        let mut known: Vec<bool> = self.g0.iter().map(|&g| g != 0.0).collect();
        // Look along the step, point by point.
        for j in 0..=PARTS {
            let mut seen_at = f64::INFINITY;
            let mut again = false;
            // Which functions have now left zero? Tell the model.
            for i in 0..known.len() {
                let (x, g) = self.point(i, j);
                if !known[i] && g.abs() > self.doubt[i] {
                    known[i] = true;
                    if p.on_side(i, g > 0.0, t0, &self.y[..self.n]) {
                        seen_at = x;
                        again = again || self.switched[i];
                        self.switched[i] = true;
                    }
                }
            }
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

    /// The point of the step where the first events are, or infinity. These are all events with `a` up to there: what
    /// lies within rounding of the first event counts as the same instant.
    pub(crate) fn first_events<P: Problem>(&mut self, p: &mut P, t0: f64, t1: f64, inside: &impl Fn(f64, &mut [f64])) -> f64 {
        // The precision that rounding allows, and what counts as the same instant.
        let small = 4.0 * f64::EPSILON * (t0.abs().max(t1.abs()) / (t1 - t0).abs()).max(1.0);
        let same = 8.0 * small;
        // Pin down the first event.
        let mut events = (0..self.found.len()).filter(|&i| self.found[i].a <= 1.0);
        let first = match (events.next(), events.next()) {
            (None, _) => return f64::INFINITY,
            (Some(i), None) => {
                self.found[i] = self.pin(p, i, self.found[i], small, t0, t1, inside);
                self.found[i].b
            }
            _ => self.first_of_many(p, small, same, t0, t1, inside),
        };
        // Take along the others at the same instant.
        let mut end = first;
        for f in &self.found {
            if f.b <= first + same {
                end = end.max(f.b);
            }
        }
        // Almost at the end of the step is at the end.
        if (1.0 - same..=1.0).contains(&end) { 1.0 } else { end }
    }

    /// The point of the first event, if the step has several. Pins down the one that looks like the first, then drops those that come later, and
    /// so on. So of many events, few have to be pinned.
    #[inline(never)]
    fn first_of_many<P: Problem>(&mut self, p: &mut P, small: f64, same: f64, t0: f64, t1: f64, inside: &impl Fn(f64, &mut [f64])) -> f64 {
        let mut first = f64::INFINITY;
        let mut open: Vec<usize> = (0..self.found.len()).filter(|&i| self.found[i].a <= 1.0).collect();
        while let Some(i) = self.take_first(&mut open) {
            self.found[i] = self.pin(p, i, self.found[i], small, t0, t1, inside);
            first = first.min(self.found[i].b);
            self.start_later(p, &open, first + 1.5 * same, t0, t1, inside);
            open.retain(|&i| self.found[i].a <= first + same);
        }
        first
    }

    /// Takes the number of the event out of `open` that looks like the first.
    fn take_first(&self, open: &mut Vec<usize>) -> Option<usize> {
        let guess = |&k: &usize| self.found[open[k]].guess();
        let k = (0..open.len()).min_by(|j, k| guess(j).total_cmp(&guess(k)))?;
        Some(open.swap_remove(k))
    }

    /// Looks at the point `x`, just behind an event. Brackets of `open` whose function has not crossed zero there begin at `x` from now on.
    fn start_later<P: Problem>(&mut self, p: &mut P, open: &[usize], x: f64, t0: f64, t1: f64, inside: &impl Fn(f64, &mut [f64])) {
        let around = |f: &Bracket| f.a < x && x < f.b;
        if !open.iter().any(|&i| around(&self.found[i])) {
            return;
        }
        self.at(p, x, t0, t1, inside);
        for &i in open {
            let (f, g) = (&mut self.found[i], self.gm[i]);
            if around(f) && f.ga * g > 0.0 {
                (f.a, f.ga) = (x, g);
            }
        }
    }

    /// Closes a bracket to the width `small`: regula falsi with the change of Illinois.
    pub(crate) fn pin<P: Problem>(
        &mut self,
        p: &mut P,
        i: usize,
        f: Bracket,
        small: f64,
        t0: f64,
        t1: f64,
        inside: &impl Fn(f64, &mut [f64]),
    ) -> Bracket {
        let Bracket { mut a, mut b, mut ga, mut gb } = f;
        for round in 0..100 {
            // Exactly zero, or close enough: done.
            if gb == 0.0 {
                return Bracket { a: b, b, ga, gb };
            }
            if b - a <= small {
                break;
            }
            // Next, look where a straight line through both ends is zero.
            let mut x = b - gb * (b - a) / (gb - ga);
            // Near an end, step a little over the zero, so that both ends close in.
            x = x.clamp(a + 0.5 * small, b - 0.5 * small);
            // Now and then take the middle, in case that is slow.
            if round % 8 == 7 {
                x = 0.5 * (a + b);
            }
            self.at(p, x, t0, t1, inside);
            let g = self.gm[i];
            // Keep the part with the crossing in it.
            if counts(Crossing::Both, f.ga, g) {
                b = x;
                gb = g;
                ga *= 0.5;
            } else {
                a = x;
                ga = g;
                gb *= 0.5;
            }
        }
        Bracket { a, b, ga, gb }
    }

    /// Goes to the point `end` of the step, and lets the model answer the events there.
    pub(crate) fn answer<P: Problem>(
        &mut self,
        p: &mut P,
        s: &mut Saves,
        dir: f64,
        end: f64,
        t0: f64,
        t1: f64,
        y1: &[f64],
        inside: &impl Fn(f64, &mut [f64]),
    ) -> (After, f64) {
        // The time and the state of the event. Save the states up to there.
        let n = self.n;
        let te = if end == 1.0 { t1 } else { t0 + end * (t1 - t0) };
        if end == 1.0 {
            self.y.copy_from_slice(y1);
        } else {
            inside(end, &mut self.y);
            if self.settles && !(self.speeds.settle_inside(p, te, n, &mut self.y) && s.tape.settled(p, &mut self.speeds.own[0].linear, te, &self.y)) {
                self.lost = true;
            }
        }
        let y = take(&mut self.y);
        self.save(p, s, dir, t0, te, &y, &|x, out: &mut [f64]| inside(x * end, out));
        self.y = y;
        // The event functions there.
        p.event(te, &self.y[..n], &mut self.gm);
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
        let mut after = After::Changed;
        for i in 0..self.g0.len() {
            if self.found[i].a > end {
                continue;
            }
            self.balance(p, s, te);
            if self.broken {
                break;
            }
            // Sensitivities, if there are any, move along with the instant first.
            let least = TOUCH * self.largest(i) / (t1 - t0).abs();
            let instant = (self.y.len() > n).then(|| Instant::of_event(&mut self.speeds, p, i, te, n, least, &mut self.y));
            self.moved(te);
            s.tape.before_event(&mut self.speeds, p, i, te, least, &self.y[..n]);
            // The model may change the state, or end the solve.
            if !p.on_event(i, te, &mut self.y[..n]) {
                after = After::Stop;
            }
            // The sensitivities move back.
            if let Some(mut at) = instant {
                at.done(&mut self.speeds, p, te, &mut self.y);
            }
            s.tape.after(&mut self.speeds, p, te, &self.y[..n]);
            self.answered = te;
        }
        // See on which side the answers put the event functions.
        self.jumped(p, te);
        (after, te)
    }

    /// The largest size of event function `i` in the step.
    pub(crate) fn largest(&self, i: usize) -> f64 {
        (0..=PARTS).fold(0.0, |most, j| self.point(i, j).1.abs().max(most))
    }
}

/// The search for the first event of function `i` in a step. It follows parabolas, first through a point of the step and its neighbours, to where
/// the function comes closest to zero between `low` and `high`.
#[derive(Default)]
struct Search {
    i: usize,
    way: Crossing,
    /// Whether it is known on which side of zero the function started.
    known: bool,
    /// Where `Track::next` goes on.
    next: usize,
    /// Three neighbouring points with the values there.
    points: [(f64, f64); 3],
    low: f64,
    high: f64,
    rounds: usize,
    /// Where to look now.
    x: f64,
}

impl Search {
    /// Puts in `x` where the parabola turns. False: there is no dip, as that needs all points on the same side, or it was followed far enough.
    fn turn(&mut self) -> bool {
        let [(a, ga), (b, gb), (c, gc)] = self.points;
        if self.rounds == 3 || !(ga * gb > 0.0 && gb * gc > 0.0) {
            return false;
        }
        let slope = (gb - ga) / (b - a);
        let bend = ((gc - gb) / (c - b) - slope) / (c - a);
        self.x = 0.5 * (a + b) - 0.5 * slope / bend;
        let x = self.x;
        bend * gb > 0.0 && x > self.low && x < self.high && x != a && x != b && x != c
    }

    /// The function is `g` at `x`. If it crossed zero, the event is on the way into the dip, or on the way out.
    fn see(&mut self, g: f64) -> Bracket {
        let (x, [a, b, c]) = (self.x, self.points);
        // The two points around `x`.
        let (a, c) = if x < b.0 { (a, b) } else { (b, c) };
        self.points = [a, (x, g), c];
        self.rounds += 1;
        if !counts(Crossing::Both, a.1, g) {
            NONE
        } else if counts(self.way, a.1, g) {
            Bracket { a: a.0, b: x, ga: a.1, gb: g }
        } else {
            Bracket { a: x, b: c.0, ga: g, gb: c.1 }
        }
    }
}

/// Whether `reads` says for each of `m` event functions what it reads, in order, among `n` states and the time.
fn fits(reads: &Pattern, n: usize, m: usize) -> bool {
    let rows = |w: &[usize]| reads.rows.get(w[0]..w[1]).is_some_and(|own| own.is_sorted_by(|a, b| a < b) && own.last().is_none_or(|&last| last <= n));
    reads.starts.len() == m + 1 && reads.starts.windows(2).all(rows)
}

/// A group for each of `m` event functions, so that those of one group read different things: `reads` is that of the model with `n` states. If it
/// does not say, or nothing that fits, each has its own. Then `reads` is never used.
fn groups(reads: &Pattern, n: usize, m: usize) -> Vec<usize> {
    if !fits(reads, n, m) {
        return (0..m).collect();
    }
    // For each state and the time, the first group in which nobody reads it.
    let mut free = vec![0; n + 1];
    (0..m)
        .map(|i| {
            let own = &reads.rows[reads.column(i)];
            let group = own.iter().map(|&state| free[state]).max().unwrap_or(0);
            own.iter().for_each(|&state| free[state] = group + 1);
            group
        })
        .collect()
}

/// Whether going from `a` to `b` is an event.
#[inline]
pub(crate) fn counts(way: Crossing, a: f64, b: f64) -> bool {
    (way != Crossing::Down && a < 0.0 && b >= 0.0) || (way != Crossing::Up && a > 0.0 && b <= 0.0)
}

#[cfg(test)]
#[path = "track_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "search_tests.rs"]
mod search_tests;

#[cfg(test)]
#[path = "instant_tests.rs"]
mod instant_tests;

#[cfg(test)]
#[path = "first_tests.rs"]
mod first_tests;
