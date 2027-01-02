//! Where in a step the events are: the points where an event function crosses zero.

use crate::problem::{Crossing, OdeProblem, SparsityPattern};
use crate::stepping::track::{EventTracker, Inside, Step};
use std::mem::take;

/// An event lies between the points `a` and `b` of a step, where its function is `ga` and `gb`. No event: `a` is infinite.
#[derive(Clone, Copy)]
pub(crate) struct EventBracket {
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) ga: f64,
    pub(crate) gb: f64,
}

impl EventBracket {
    /// Where a straight line through both ends is zero.
    fn guess(&self) -> f64 {
        self.a + (self.b - self.a) * (self.ga / (self.ga - self.gb))
    }
}

/// No event.
pub(crate) const NONE: EventBracket = EventBracket { a: f64::INFINITY, b: f64::INFINITY, ga: 0.0, gb: 0.0 };

/// Event functions are looked at where this many equal parts of a step begin and end.
pub(crate) const PARTS: usize = 4;

/// Events are found at least this well, as a part of the step: in a step that is shorter than the rounding of the time, the state still changes.
const SMALL: f64 = 1e-6;

/// Whether `count` of `n` states are worked out faster one by one than all at once. One alone takes about as long as ten in a loop, which takes as long as
/// twenty to start.
fn few(count: usize, n: usize) -> bool {
    10 * count <= n + 20
}

/// Where to look first for the side of zero that an event function goes to, if it starts at zero.
pub(crate) const JUST: f64 = 0.01;

impl EventTracker {
    /// Looks at the event functions along the step, and notes for each where its first event is, if there is one.
    pub(crate) fn look<P: OdeProblem>(&mut self, p: &mut P, step: &Step<'_, impl Inside>, some: &impl Fn(f64, &[usize], &mut [f64])) {
        let m = self.g0.len();
        // The start; a function that is zero there is looked at just after it.
        self.seen[..m].copy_from_slice(&self.g0);
        if self.g0.contains(&0.0) {
            self.at(p, JUST, step);
            for i in 0..m {
                if self.g0[i] == 0.0 {
                    self.seen[i] = self.gm[i];
                }
            }
        }
        // The points inside the step.
        for j in 1..PARTS {
            let x = j as f64 / PARTS as f64;
            match &self.watched {
                Some(states) => some(x, states, &mut self.z),
                None => (step.inside)(x, &mut self.z[..self.n]),
            }
            p.event_values(step.time(x), &self.z[..self.n], &mut self.seen[j * m..(j + 1) * m]);
        }
        // The end of the step.
        p.event_values(step.t1, &step.y_new[..self.n], &mut self.seen[PARTS * m..(PARTS + 1) * m]);
        // Search for the first event of each function.
        self.search(p, step, some);
    }

    /// Puts the event functions at the point `x` of the step in `gm`.
    #[inline]
    pub(crate) fn at<P: OdeProblem>(&mut self, p: &mut P, x: f64, step: &Step<'_, impl Inside>) {
        (step.inside)(x, &mut self.z[..self.n]);
        p.event_values(step.time(x), &self.z[..self.n], &mut self.gm);
    }

    /// Event function `i` at the point `x`.
    #[inline]
    fn one_at<P: OdeProblem>(&mut self, p: &mut P, i: usize, x: f64, step: &Step<'_, impl Inside>, some: &impl Fn(f64, &[usize], &mut [f64])) -> f64 {
        if !self.reads.starts.is_empty() && few(self.reads.column(i).len(), self.n) {
            some(x, states_of(&self.reads, i, self.n), &mut self.z);
            p.event_values(step.time(x), &self.z[..self.n], &mut self.gm);
        } else {
            self.at(p, x, step);
        }
        self.gm[i]
    }

    /// Point `j` at which event function `i` was looked at, and its value there.
    pub(crate) fn point(&self, i: usize, j: usize) -> (f64, f64) {
        let x = if j == 0 && self.g0[i] == 0.0 { JUST } else { j as f64 / PARTS as f64 };
        (x, self.seen[j * self.g0.len() + i])
    }

    /// Puts the first event of each function in `found`: between two points on different sides of zero, or where it dips over zero and comes
    /// back before the next point.
    ///
    /// Functions of one group read different states, so one call answers for all of them, though each looks at its own point of the step. The
    /// idea is that of A. R. Curtis, M. J. D. Powell and J. K. Reid, IMA Journal of Applied Mathematics 13 (1974), 117, for Jacobians by
    /// differences.
    pub(crate) fn search<P: OdeProblem>(&mut self, p: &mut P, step: &Step<'_, impl Inside>, some: &impl Fn(f64, &[usize], &mut [f64])) {
        self.found.fill(NONE);
        note_plain(&mut self.plain, &self.g0, &self.seen);
        let (group, order) = (take(&mut self.group), take(&mut self.order));
        // The searches of a group that have to look at a point.
        let mut open: Vec<EventSearch> = vec![];
        for together in order.chunk_by(|&i, &j| group[i] == group[j]) {
            for &i in together {
                if !self.plain[i] {
                    let s = EventSearch { i, way: p.crossing(i), known: self.g0[i] != 0.0, ..EventSearch::default() };
                    open.extend(self.next(s));
                }
            }
            while !open.is_empty() {
                self.at_each(p, &open, step, some);
                let still = open.drain(..).filter_map(|s| self.go_on_searching(s)).collect();
                open = still;
            }
        }
        (self.group, self.order) = (group, order);
    }

    /// Puts the event functions in `gm`, those of `open` each at its own point.
    fn at_each<P: OdeProblem>(&mut self, p: &mut P, open: &[EventSearch], step: &Step<'_, impl Inside>, some: &impl Fn(f64, &[usize], &mut [f64])) {
        if let [s] = open {
            self.one_at(p, s.i, s.x, step, some);
            return;
        }
        let mut t = step.t0;
        for s in open {
            let states = states_of(&self.reads, s.i, self.n);
            if states.len() < self.reads.column(s.i).len() {
                t = step.time(s.x);
            }
            some(s.x, states, &mut self.z);
        }
        p.event_values(t, &self.z[..self.n], &mut self.gm);
    }

    /// The function of `s` is in `gm`. Returns the search if it has to look at another point.
    fn go_on_searching(&mut self, mut s: EventSearch) -> Option<EventSearch> {
        self.found[s.i] = s.see(self.gm[s.i]);
        if self.found[s.i].a <= 1.0 {
            return None;
        }
        if s.turn() { Some(s) } else { self.next(s) }
    }

    /// Goes on with a search up to the next point where it has to look. None: it is over, and an event is in `found`.
    fn next(&mut self, mut s: EventSearch) -> Option<EventSearch> {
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
                    self.found[s.i] = EventBracket { a: a.0, b: b.0, ga: a.1, gb: b.1 };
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

    /// The point of the step where the first events are, or infinity. These are all events with `a` up to there: what
    /// lies within rounding of the first event counts as the same instant.
    pub(crate) fn first_events<P: OdeProblem>(&mut self, p: &mut P, step: &Step<'_, impl Inside>, some: &impl Fn(f64, &[usize], &mut [f64])) -> f64 {
        // The precision that rounding allows, and what counts as the same instant.
        let small = (4.0 * f64::EPSILON * (step.t0.abs().max(step.t1.abs()) / step.length()).max(1.0)).min(SMALL);
        let same = 8.0 * small;
        // Pin down the first event.
        let mut events = (0..self.found.len()).filter(|&i| self.found[i].a <= 1.0);
        let first = match (events.next(), events.next()) {
            (None, _) => return f64::INFINITY,
            (Some(i), None) => {
                self.found[i] = self.pin(p, i, self.found[i], small, step, some);
                self.found[i].b
            }
            _ => self.first_of_many(p, small, same, step, some),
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
    fn first_of_many<P: OdeProblem>(
        &mut self,
        p: &mut P,
        small: f64,
        same: f64,
        step: &Step<'_, impl Inside>,
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) -> f64 {
        let mut first = f64::INFINITY;
        let mut open: Vec<usize> = (0..self.found.len()).filter(|&i| self.found[i].a <= 1.0).collect();
        while let Some(i) = self.take_first(&mut open) {
            self.found[i] = self.pin(p, i, self.found[i], small, step, some);
            first = first.min(self.found[i].b);
            self.start_later(p, &open, first + 1.5 * same, step);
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
    fn start_later<P: OdeProblem>(&mut self, p: &mut P, open: &[usize], x: f64, step: &Step<'_, impl Inside>) {
        let around = |f: &EventBracket| f.a < x && x < f.b;
        if !open.iter().any(|&i| around(&self.found[i])) {
            return;
        }
        self.at(p, x, step);
        for &i in open {
            let (f, g) = (&mut self.found[i], self.gm[i]);
            if around(f) && f.ga * g > 0.0 {
                (f.a, f.ga) = (x, g);
            }
        }
    }

    /// Closes a bracket to the width `small`: regula falsi with the change of Illinois. If the same end moves twice in a row, the value at the other one
    /// counts only half, so that this one moves too. M. Dowell and P. Jarratt, BIT 11 (1971), 168.
    pub(crate) fn pin<P: OdeProblem>(
        &mut self,
        p: &mut P,
        i: usize,
        f: EventBracket,
        small: f64,
        step: &Step<'_, impl Inside>,
        some: &impl Fn(f64, &[usize], &mut [f64]),
    ) -> EventBracket {
        let EventBracket { mut a, mut b, mut ga, mut gb } = f;
        // The end that moved last.
        let (mut a_moved, mut b_moved) = (false, false);
        for round in 0..100 {
            // Exactly zero, or close enough: done.
            if gb == 0.0 {
                return EventBracket { a: b, b, ga, gb };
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
            let g = self.one_at(p, i, x, step, some);
            // Keep the part with the crossing in it.
            if counts(Crossing::Both, f.ga, g) {
                (b, gb) = (x, g);
                if b_moved {
                    ga *= 0.5;
                }
                (a_moved, b_moved) = (false, true);
            } else {
                (a, ga) = (x, g);
                if a_moved {
                    gb *= 0.5;
                }
                (a_moved, b_moved) = (true, false);
            }
        }
        EventBracket { a, b, ga, gb }
    }

    /// The largest size of event function `i` in the step.
    pub(crate) fn largest(&self, i: usize) -> f64 {
        (0..=PARTS).fold(0.0, |most, j| self.point(i, j).1.abs().max(most))
    }
}

/// Whether a function with these values at the points of a step stays on one side of zero, and no parabola through three neighbouring points turns
/// between them. If that is in doubt, by much more than rounding, the answer is no. With `&` in place of `&&`, a loop can do this for several functions at once.
#[inline(always)]
fn is_plain(g: [f64; PARTS + 1]) -> bool {
    let one_side = g.windows(2).fold(true, |yes, g| yes & (g[0] * g[1] > 0.0));
    g.windows(3).fold(one_side, |yes, g| {
        // The slopes of the parabola at its ends have the same sign.
        let (begin, end) = (4.0 * g[1] - 3.0 * g[0] - g[2], 3.0 * g[2] + g[0] - 4.0 * g[1]);
        yes & (begin * end > 0.0) & (begin.abs().min(end.abs()) > 1e-9 * (g[0].abs() + g[1].abs() + g[2].abs()))
    })
}

/// Notes for each function whether `next` would find no event of it, nor a point to look at: `g0` and `seen` are those of the tracker. A function of
/// its own, as the compiler then knows that the arrays are apart, and looks at several functions at once.
#[inline(never)]
fn note_plain(plain: &mut [bool], g0: &[f64], seen: &[f64]) {
    let m = g0.len();
    let g: [&[f64]; PARTS + 1] = std::array::from_fn(|j| &seen[j * m..][..m]);
    let plain = &mut plain[..m];
    for i in 0..m {
        plain[i] = (g0[i] != 0.0) & is_plain(g.map(|g| g[i]));
    }
}

/// The search for the first event of function `i` in a step. It follows parabolas, first through a point of the step and its neighbours, to where
/// the function comes closest to zero between `low` and `high`.
#[derive(Default)]
struct EventSearch {
    i: usize,
    way: Crossing,
    /// Whether it is known on which side of zero the function started.
    known: bool,
    /// Where `EventTracker::next` goes on.
    next: usize,
    /// Three neighbouring points with the values there.
    points: [(f64, f64); 3],
    low: f64,
    high: f64,
    rounds: usize,
    /// Where to look now.
    x: f64,
}

impl EventSearch {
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
    fn see(&mut self, g: f64) -> EventBracket {
        let (x, [a, b, c]) = (self.x, self.points);
        // The two points around `x`.
        let (a, c) = if x < b.0 { (a, b) } else { (b, c) };
        self.points = [a, (x, g), c];
        self.rounds += 1;
        if !counts(Crossing::Both, a.1, g) {
            NONE
        } else if counts(self.way, a.1, g) {
            EventBracket { a: a.0, b: x, ga: a.1, gb: g }
        } else {
            EventBracket { a: x, b: c.0, ga: g, gb: c.1 }
        }
    }
}

/// The states that any event function reads, as `reads` says for a model with `n` states. None: each look makes the whole state, as the model does not say,
/// or they are not few.
pub(crate) fn watched(reads: &SparsityPattern, n: usize) -> Option<Vec<usize>> {
    let mut states = reads.rows.clone();
    states.sort_unstable();
    states.dedup();
    states.retain(|&i| i < n);
    (!reads.starts.is_empty() && few(states.len(), n)).then_some(states)
}

/// The states that event function `i` reads, without the time, which has the number `n`.
fn states_of(reads: &SparsityPattern, i: usize, n: usize) -> &[usize] {
    let own = &reads.rows[reads.column(i)];
    own.strip_suffix(&[n]).unwrap_or(own)
}

/// Whether `reads` says for each of `m` event functions what it reads, in order, among `n` states and the time.
pub(crate) fn fits(reads: &SparsityPattern, n: usize, m: usize) -> bool {
    let rows = |w: &[usize]| reads.rows.get(w[0]..w[1]).is_some_and(|own| own.is_sorted_by(|a, b| a < b) && own.last().is_none_or(|&last| last <= n));
    reads.starts.len() == m + 1 && reads.starts.windows(2).all(rows)
}

/// A group for each of `m` event functions, so that those of one group read different things: `reads` is that of the model with `n` states. If it
/// does not say, or nothing that fits, each has its own. Then `reads` is never used.
pub(crate) fn groups(reads: &SparsityPattern, n: usize, m: usize) -> Vec<usize> {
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
#[path = "../tests/search_tests.rs"]
mod search_tests;

#[cfg(test)]
#[path = "../tests/first_tests.rs"]
mod first_tests;
