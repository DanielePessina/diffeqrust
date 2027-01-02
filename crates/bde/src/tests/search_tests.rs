//! The search for events in a step against a plain one, which looks at one function after another. Both must agree to the last bit.

use super::*;
use crate::derivatives::sens::StateDerivative;
use crate::options::SolverOptions;

/// Numbers from 0 to 1 that look random: SplitMix64, G. L. Steele, D. Lea and C. H. Flood, OOPSLA 2014.
struct Dice(u64);
impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (z ^ (z >> 31)) as f64 / u64::MAX as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.roll() * n as f64) as usize % n
    }
}

/// Each event function is a sum of the states that it reads, maybe with a wave in the time, and less a threshold.
struct Watched {
    n: usize,
    reads: Vec<Vec<usize>>,
    thresholds: Vec<f64>,
    /// Whether it tells what they read.
    tells: bool,
}
impl OdeProblem for Watched {
    fn n_states(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, _: f64, _: &[f64], out: &mut [f64]) {
        out.fill(0.0);
    }
    fn n_events(&self) -> usize {
        self.reads.len()
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        for ((out, own), threshold) in out.iter_mut().zip(&self.reads).zip(&self.thresholds) {
            *out = own.iter().fold(-threshold, |sum, &i| sum + if i == self.n { (7.0 * t).sin() } else { y[i] });
        }
    }
    fn crossing(&self, i: usize) -> Crossing {
        [Crossing::Both, Crossing::Up, Crossing::Down][i % 3]
    }
    fn event_reads(&self) -> SparsityPattern {
        if !self.tells {
            return SparsityPattern::default();
        }
        let mut found = SparsityPattern::empty(0);
        for own in &self.reads {
            found.rows.extend(own);
            found.starts.push(found.rows.len());
        }
        found
    }
}

/// What `search` says for function `i`, written without groups and without knowing beforehand where there is nothing to find.
fn plain(s: &mut EventTracker, p: &mut Watched, i: usize, step: &Step<'_, impl Inside>) -> EventBracket {
    let way = p.crossing(i);
    let mut known = s.g0[i] != 0.0;
    for j in 0..PARTS {
        let ((a, ga), (b, gb)) = (s.point(i, j), s.point(i, j + 1));
        if !known && ga.abs() <= s.doubt[i] {
            continue;
        }
        known = true;
        if counts(way, ga, gb) {
            return EventBracket { a, b, ga, gb };
        }
        for middle in (j..=j + 1).filter(|&k| k != 0 && k != PARTS) {
            let dip = plain_dip(s, p, i, middle, (a, b), step);
            if dip.a <= 1.0 {
                return dip;
            }
        }
    }
    NONE
}

fn plain_dip(s: &mut EventTracker, p: &mut Watched, i: usize, middle: usize, (low, high): (f64, f64), step: &Step<'_, impl Inside>) -> EventBracket {
    let [(mut a, mut ga), (mut b, mut gb), (mut c, mut gc)] = [s.point(i, middle - 1), s.point(i, middle), s.point(i, middle + 1)];
    if !(ga * gb > 0.0 && gb * gc > 0.0) {
        return NONE;
    }
    for _ in 0..3 {
        let slope = (gb - ga) / (b - a);
        let bend = ((gc - gb) / (c - b) - slope) / (c - a);
        let x = 0.5 * (a + b) - 0.5 * slope / bend;
        if !(bend * gb > 0.0 && x > low && x < high && x != a && x != b && x != c) {
            return NONE;
        }
        s.at(p, x, step);
        let g = s.gm[i];
        if x < b {
            (c, gc) = (b, gb);
        } else {
            (a, ga) = (b, gb);
        }
        if counts(Crossing::Both, ga, g) {
            return if counts(p.crossing(i), ga, g) { EventBracket { a, b: x, ga, gb: g } } else { EventBracket { a: x, b: c, ga: g, gb: gc } };
        }
        (b, gb) = (x, g);
    }
    NONE
}

#[test]
fn what_does_not_fit_the_model_is_not_used() {
    let pattern = |starts: &[usize], rows: &[usize]| SparsityPattern { starts: starts.to_vec(), rows: rows.to_vec() };
    // Two functions of three states and the time, which is number 3.
    assert_eq!(groups(&pattern(&[0, 1, 3], &[0, 2, 3]), 3, 2), [0, 0]);
    let wrong = [(&[][..], &[][..]), (&[0, 1], &[0]), (&[0, 1, 2], &[0, 4]), (&[0, 1, 3], &[0, 3, 2]), (&[0, 1, 9], &[0, 1]), (&[1, 0, 1], &[0, 1])];
    for (starts, rows) in wrong {
        assert_eq!(groups(&pattern(starts, rows), 3, 2), [0, 1], "{starts:?} {rows:?}");
    }
}

#[test]
fn many_functions_searched_at_once_give_the_events_of_a_plain_search() {
    let mut dice = Dice(1);
    let bits = |b: &EventBracket| [b.a, b.b, b.ga, b.gb].map(f64::to_bits);
    let (mut crossed, mut dipped, mut nothing, mut shared) = (0, 0, 0, 0);
    for round in 0..400 {
        // Waves of different length, and functions that read one state, two, the time, both, or nothing.
        let n = 1 + dice.below(80);
        let waves: Vec<[f64; 3]> = (0..n).map(|_| [dice.roll(), 8.0 * dice.roll(), 6.0 * dice.roll()]).collect();
        let state = |i: usize, x: f64| waves[i][0] * (waves[i][1] * x + waves[i][2]).sin();
        let inside = |x: f64, out: &mut [f64]| (0..n).for_each(|i| out[i] = state(i, x));
        let some = |x: f64, which: &[usize], out: &mut [f64]| which.iter().for_each(|&i| out[i] = state(i, x));
        let m = 1 + dice.below(40);
        let mut p = Watched { n, reads: vec![], thresholds: vec![], tells: round % 4 != 0 };
        for _ in 0..m {
            let mut own: Vec<usize> = (0..dice.below(4)).map(|_| dice.below(n + 1)).collect();
            own.sort_unstable();
            own.dedup();
            // Half of the thresholds are close to the highest or lowest value, so that a peak just reaches them, or just does not.
            p.reads.push(own);
            p.thresholds.push(0.0);
            let (i, turn) = (p.reads.len() - 1, if dice.roll() < 0.5 { 1.0 } else { -1.0 });
            let mut g = vec![0.0; i + 1];
            let mut y = vec![0.0; n];
            let most = (0..=200).fold(f64::NEG_INFINITY, |most, k| {
                inside(k as f64 / 200.0, &mut y);
                p.event_values(2.0 + k as f64 / 200.0, &y, &mut g);
                most.max(turn * g[i])
            });
            p.thresholds[i] = if dice.roll() < 0.5 { turn * (most + 1e-3 * (dice.roll() - 0.7)) } else { 2.0 * dice.roll() - 1.0 };
        }
        let mut y = vec![0.0; n];
        inside(0.0, &mut y);
        let mut s = EventTracker::new(&mut p, 2.0, &y, StateDerivative::new(false, 2, 1.0, SolverOptions::default()));
        // For some it is not known on which side they started.
        for i in (0..m).filter(|i| i % 5 == 0) {
            (s.g0[i], s.doubt[i]) = (0.0, 0.05 * dice.roll());
        }
        shared += m - s.order.chunk_by(|&i, &j| s.group[i] == s.group[j]).count();
        inside(1.0, &mut y);
        let step = Step { t0: 2.0, t1: 3.0, h: 1.0, y_new: &y, inside };
        // The same for a model that does not say what its functions read: then every look makes the whole state.
        let mut whole = s.clone();
        (whole.reads, whole.watched) = (SparsityPattern::default(), None);
        (whole.group, whole.order) = ((0..m).collect(), (0..m).collect());
        whole.look(&mut p, &step, &some);
        s.look(&mut p, &step, &some);
        let found = s.found.clone();
        assert_eq!(s.first_events(&mut p, &step, &some).to_bits(), whole.first_events(&mut p, &step, &some).to_bits(), "round {round}");
        assert!(s.found.iter().zip(&whole.found).all(|(a, b)| bits(a) == bits(b)), "round {round}");
        for (i, found) in found.iter().enumerate() {
            let want = plain(&mut s, &mut p, i, &step);
            assert_eq!(bits(found), bits(&want), "round {round}, function {i}");
            let between_points = (4.0 * want.a).fract() != 0.0 || (4.0 * want.b).fract() != 0.0;
            *if want.a > 1.0 {
                &mut nothing
            } else if between_points && want.a != JUST {
                &mut dipped
            } else {
                &mut crossed
            } += 1;
        }
    }
    // The trial has all cases in it.
    assert!(crossed > 500 && dipped > 200 && nothing > 500 && shared > 1000, "{crossed} {dipped} {nothing} {shared}");
}
