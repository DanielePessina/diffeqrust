//! Models for batches: many systems that differ in their parameters.

use bde::OdeProblem;

/// Between 1 / 2 and 2, different for each `i` and `j`.
pub fn vary(i: usize, j: usize) -> f64 {
    2.0f64.powf((i as f64 * 0.7 + j as f64 * 1.3).sin())
}

/// A drug taken once a day for two weeks, that binds its target: D. E. Mager and W. J. Jusko, Journal of
/// Pharmacokinetics and Pharmacodynamics 28 (2001), 507. In hours and nanomoles per litre. The states are the drug
/// in the gut, the blood and the tissue, the free target, and the two bound together.
#[derive(Clone)]
pub struct Dosing {
    absorb: f64,
    leave: f64,
    out: f64,
    back: f64,
    bind: f64,
    free: f64,
    make: f64,
    lose: f64,
    take_in: f64,
}

impl OdeProblem for Dosing {
    fn n_states(&self) -> usize {
        5
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        // Binding to the target, and exchange with the tissue.
        let bound = self.bind * y[1] * y[3] - self.free * y[4];
        let moved = self.out * y[1] - self.back * y[2];
        out[0] = -self.absorb * y[0];
        out[1] = self.absorb * y[0] - self.leave * y[1] - moved - bound;
        out[2] = moved;
        out[3] = self.make - self.lose * y[3] - bound;
        out[4] = bound - self.take_in * y[4];
    }
    // A dose every 24 hours, the last one at 312.
    fn next_stop(&self, t: f64) -> f64 {
        if t < 312.0 { 24.0 * ((t / 24.0).floor() + 1.0) } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        y[0] += 100.0;
    }
}

/// Person `i`: the model and its starting state. Two weeks are 336 hours.
pub fn dosing(i: usize) -> (Dosing, Vec<f64>) {
    let p = Dosing {
        absorb: 0.5 * vary(i, 0),
        leave: 0.05 * vary(i, 1),
        out: 0.1 * vary(i, 2),
        back: 0.05 * vary(i, 3),
        bind: 10.0 * vary(i, 4),
        free: 0.1 * vary(i, 5),
        make: 1.0 * vary(i, 6),
        lose: 0.1 * vary(i, 7),
        take_in: 0.05 * vary(i, 8),
    };
    let start = vec![100.0, 0.0, 0.0, p.make / p.lose, 0.0];
    (p, start)
}
