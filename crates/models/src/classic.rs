//! Well-known stiff test problems.

use bde::{OdeProblem, SparsityPattern};

/// The chemistry of H. H. Robertson (1966): three species, rates from 0.04 to 3e7.
#[derive(Clone, Copy)]
pub struct Robertson;

impl Robertson {
    pub fn start(&self) -> Vec<f64> {
        vec![1.0, 0.0, 0.0]
    }
}

impl OdeProblem for Robertson {
    fn n_states(&self) -> usize {
        3
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let a = 0.04 * y[0] - 1e4 * y[1] * y[2];
        let b = 3e7 * y[1] * y[1];
        out[0] = -a;
        out[1] = a - b;
        out[2] = b;
    }
    fn jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        let (c, d) = (1e4 * y[2], 1e4 * y[1]);
        let e = 6e7 * y[1];
        // Column by column: the derivatives by y[0], then y[1], then y[2].
        out[0] = -0.04;
        out[1] = 0.04;
        out[2] = 0.0;
        out[3] = c;
        out[4] = -c - e;
        out[5] = e;
        out[6] = d;
        out[7] = -d;
        out[8] = 0.0;
        true
    }
}

/// The Brusselator with diffusion on a periodic grid of `side` by `side` points: two states per point.
#[derive(Clone, Copy)]
pub struct Brusselator {
    side: usize,
    spread: f64,
}

impl Brusselator {
    /// Diffusion `0.01 (side - 1)^2`: the finer the grid, the stiffer.
    pub fn new(side: usize) -> Brusselator {
        let m = (side - 1) as f64;
        Brusselator { side, spread: 0.01 * m * m }
    }

    pub fn start(&self) -> Vec<f64> {
        let mut y = Vec::with_capacity(self.n_states());
        for i in 0..self.side {
            for j in 0..self.side {
                // The position of the point, from 0 to 1.
                let a = i as f64 / (self.side - 1) as f64;
                let b = j as f64 / (self.side - 1) as f64;
                y.push(22.0 * (b * (1.0 - b)).powf(1.5));
                y.push(27.0 * (a * (1.0 - a)).powf(1.5));
            }
        }
        y
    }

    /// The first states of the four neighbours of point `(i, j)`.
    #[inline(always)]
    fn around(&self, i: usize, j: usize) -> [usize; 4] {
        let m = self.side;
        let up = if i == 0 { m - 1 } else { i - 1 };
        let down = if i + 1 == m { 0 } else { i + 1 };
        let left = if j == 0 { m - 1 } else { j - 1 };
        let right = if j + 1 == m { 0 } else { j + 1 };
        [2 * (up * m + j), 2 * (down * m + j), 2 * (i * m + left), 2 * (i * m + right)]
    }
}

impl OdeProblem for Brusselator {
    fn n_states(&self) -> usize {
        2 * self.side * self.side
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        for i in 0..self.side {
            for j in 0..self.side {
                let k = 2 * (i * self.side + j);
                // The neighbours, the two states here, and how fast they react.
                let [a, b, c, d] = self.around(i, j);
                let (u, v) = (y[k], y[k + 1]);
                let r = u * u * v;
                // Reaction plus diffusion.
                out[k] = 1.0 + r - 4.4 * u + self.spread * (y[a] + y[b] + y[c] + y[d] - 4.0 * u);
                out[k + 1] = 3.4 * u - r + self.spread * (y[a + 1] + y[b + 1] + y[c + 1] + y[d + 1] - 4.0 * v);
            }
        }
    }
    /// By columns: the state itself, the other state of the point, and the four neighbours.
    fn jac_pattern(&self) -> SparsityPattern {
        let mut starts = vec![0];
        let mut rows = Vec::with_capacity(6 * self.n_states());
        for i in 0..self.side {
            for j in 0..self.side {
                let k = 2 * (i * self.side + j);
                for s in 0..2 {
                    rows.push(k + s);
                    rows.push(k + 1 - s);
                    rows.extend(self.around(i, j).map(|x| x + s));
                    starts.push(rows.len());
                }
            }
        }
        SparsityPattern { starts, rows }
    }
    fn jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        // Twelve entries for each point, six for each of its states.
        for k in 0..self.side * self.side {
            let (u, v) = (y[2 * k], y[2 * k + 1]);
            let e = 12 * k;
            out[e] = 2.0 * u * v - 4.4 - 4.0 * self.spread;
            out[e + 1] = 3.4 - 2.0 * u * v;
            out[e + 6] = -u * u - 4.0 * self.spread;
            out[e + 7] = u * u;
            for x in 2..6 {
                out[e + x] = self.spread;
                out[e + 6 + x] = self.spread;
            }
        }
        true
    }
}
