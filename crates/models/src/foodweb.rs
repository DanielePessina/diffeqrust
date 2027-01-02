//! Prey and predators that spread over the unit square: the food web problem of SUNDIALS (idaFoodWeb).
//! P. N. Brown, A. C. Hindmarsh and L. R. Petzold, SIAM Journal on Scientific Computing 19 (1998), 1495.

use bde::{OdeProblem, SparsityPattern};
use std::f64::consts::PI;

/// How fast prey and predators spread.
const SPREAD: [f64; 2] = [1.0, 0.05];

/// Two states for each point of a grid of `side` by `side`: prey, which have a derivative, and predators, which are
/// so fast that they are always in balance. That balance is half of the equations, so this is a DAE.
#[derive(Clone)]
pub struct FoodWeb {
    side: usize,
    /// How well prey grow, and how fast predators starve, at each point.
    food: Vec<f64>,
}

impl FoodWeb {
    pub fn new(side: usize) -> FoodWeb {
        let mut food = Vec::with_capacity(side * side);
        let waves = 4.0 * PI / (side - 1) as f64;
        // The food grows towards one corner, with waves on top.
        for i in 0..side {
            for j in 0..side {
                let xy = (i * j) as f64 / ((side - 1) * (side - 1)) as f64;
                food.push(1.0 + 50.0 * xy + 1000.0 * (waves * i as f64).sin() * (waves * j as f64).sin());
            }
        }
        FoodWeb { side, food }
    }

    /// The predators do not fit the prey yet: the solver has to find how many there are.
    pub fn start(&self) -> Vec<f64> {
        let mut y = Vec::with_capacity(self.n_states());
        for i in 0..self.side {
            for j in 0..self.side {
                let (a, b) = (i as f64 / (self.side - 1) as f64, j as f64 / (self.side - 1) as f64);
                let hill = 16.0 * a * (1.0 - a) * b * (1.0 - b);
                y.push(10.0 + hill * hill);
                y.push(1e5);
            }
        }
        y
    }
}

/// The points before and after `i` on a line. Nothing leaves the square, so behind a wall is a mirror.
#[inline(always)]
fn beside(i: usize, side: usize) -> (usize, usize) {
    (if i == 0 { 1 } else { i - 1 }, if i + 1 == side { i - 1 } else { i + 1 })
}

impl OdeProblem for FoodWeb {
    fn n_states(&self) -> usize {
        2 * self.side * self.side
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let m = self.side;
        let per_area = ((m - 1) * (m - 1)) as f64;
        for i in 0..m {
            let (up, down) = beside(i, m);
            for j in 0..m {
                let (left, right) = beside(j, m);
                let k = 2 * (i * m + j);
                // Growth and hunting at this point.
                let (prey, predators) = (y[k], y[k + 1]);
                let food = self.food[k / 2];
                out[k] = prey * (food - prey - 0.5e-6 * predators);
                out[k + 1] = predators * (1e4 * prey - food - predators);
                // Plus diffusion from the four points around it.
                for s in 0..2 {
                    let around = y[2 * (up * m + j) + s] + y[2 * (down * m + j) + s] + y[2 * (i * m + left) + s] + y[2 * (i * m + right) + s];
                    out[k + s] += SPREAD[s] * per_area * (around - 4.0 * y[k + s]);
                }
            }
        }
    }
    /// By columns: the state itself, the other state of the point, and that state at the points around it.
    fn jac_pattern(&self) -> SparsityPattern {
        let m = self.side;
        let mut starts = vec![0];
        let mut rows = Vec::with_capacity(6 * self.n_states());
        for i in 0..m {
            for j in 0..m {
                let k = 2 * (i * m + j);
                for s in 0..2 {
                    rows.push(k + s);
                    rows.push(k + 1 - s);
                    if i > 0 {
                        rows.push(k - 2 * m + s);
                    }
                    if i + 1 < m {
                        rows.push(k + 2 * m + s);
                    }
                    if j > 0 {
                        rows.push(k - 2 + s);
                    }
                    if j + 1 < m {
                        rows.push(k + 2 + s);
                    }
                    starts.push(rows.len());
                }
            }
        }
        SparsityPattern { starts, rows }
    }
    fn jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        let m = self.side;
        let per_area = ((m - 1) * (m - 1)) as f64;
        let mut e = 0;
        for i in 0..m {
            for j in 0..m {
                let k = 2 * (i * m + j);
                let (prey, predators) = (y[k], y[k + 1]);
                let food = self.food[k / 2];
                // The derivatives of growth and hunting, by the state itself and in the other equation.
                let own = [food - 2.0 * prey - 0.5e-6 * predators, 1e4 * prey - food - 2.0 * predators];
                let other = [1e4 * predators, -0.5e-6 * prey];
                for s in 0..2 {
                    let flow = SPREAD[s] * per_area;
                    out[e] = own[s] - 4.0 * flow;
                    out[e + 1] = other[s];
                    e += 2;
                    // A point at a wall sees this one twice, the second time in the mirror.
                    for (there, twice) in [(i > 0, i == 1), (i + 1 < m, i + 2 == m), (j > 0, j == 1), (j + 1 < m, j + 2 == m)] {
                        if there {
                            out[e] = if twice { 2.0 * flow } else { flow };
                            e += 1;
                        }
                    }
                }
            }
        }
        true
    }
    /// Only the prey have a derivative.
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        for &e in self.jac_pattern().starts[..self.n_states()].iter().step_by(2) {
            out[e] = 1.0;
        }
        true
    }
}
