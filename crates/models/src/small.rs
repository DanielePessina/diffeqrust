//! Small stiff problems from the literature: E. Hairer and G. Wanner, Solving Ordinary Differential
//! Equations II, section IV.10, and the Test Set for IVP Solvers.

use bde::OdeProblem;
use std::f64::consts::PI;

/// The oscillator of van der Pol, with very fast jumps.
#[derive(Clone, Copy)]
pub struct VanDerPol;

impl VanDerPol {
    pub fn start(&self) -> Vec<f64> {
        vec![2.0, -0.66]
    }
}

impl OdeProblem for VanDerPol {
    fn n_states(&self) -> usize {
        2
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = 1e6 * ((1.0 - y[0] * y[0]) * y[1] - y[0]);
    }
}

/// The Oregonator: a chemical reaction that oscillates.
#[derive(Clone, Copy)]
pub struct Oregonator;

impl Oregonator {
    pub fn start(&self) -> Vec<f64> {
        vec![1.0, 2.0, 3.0]
    }
}

impl OdeProblem for Oregonator {
    fn n_states(&self) -> usize {
        3
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 77.27 * (y[1] + y[0] * (1.0 - 8.375e-6 * y[0] - y[1]));
        out[1] = (y[2] - (1.0 + y[0]) * y[1]) / 77.27;
        out[2] = 0.161 * (y[0] - y[2]);
    }
}

/// HIRES: how a plant responds to light, eight species.
#[derive(Clone, Copy)]
pub struct Hires;

impl Hires {
    pub fn start(&self) -> Vec<f64> {
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0057]
    }
}

impl OdeProblem for Hires {
    fn n_states(&self) -> usize {
        8
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let bind = 280.0 * y[5] * y[7];
        out[0] = -1.71 * y[0] + 0.43 * y[1] + 8.32 * y[2] + 0.0007;
        out[1] = 1.71 * y[0] - 8.75 * y[1];
        out[2] = -10.03 * y[2] + 0.43 * y[3] + 0.035 * y[4];
        out[3] = 8.32 * y[1] + 1.71 * y[2] - 1.12 * y[3];
        out[4] = -1.745 * y[4] + 0.43 * y[5] + 0.43 * y[6];
        out[5] = -bind + 0.69 * y[3] + 1.71 * y[4] - 0.43 * y[5] + 0.69 * y[6];
        out[6] = bind - 1.81 * y[6];
        out[7] = -out[6];
    }
}

/// An amplifier with two transistors: a DAE with a mass matrix that is singular and not diagonal.
#[derive(Clone, Copy)]
pub struct Amplifier;

impl Amplifier {
    pub fn start(&self) -> Vec<f64> {
        vec![0.0, 3.0, 3.0, 6.0, 3.0, 3.0, 6.0, 0.0]
    }
}

impl OdeProblem for Amplifier {
    fn n_states(&self) -> usize {
        8
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        // The currents through the two transistors.
        let first = 1e-6 * (((y[1] - y[2]) / 0.026).exp() - 1.0);
        let second = 1e-6 * (((y[4] - y[5]) / 0.026).exp() - 1.0);
        out[0] = (y[0] - 0.4 * (200.0 * PI * t).sin()) / 1000.0;
        out[1] = (2.0 * y[1] - 6.0) / 9000.0 + 0.01 * first;
        out[2] = y[2] / 9000.0 - first;
        out[3] = (y[3] - 6.0) / 9000.0 + 0.99 * first;
        out[4] = (2.0 * y[4] - 6.0) / 9000.0 + 0.01 * second;
        out[5] = y[5] / 9000.0 - second;
        out[6] = (y[6] - 6.0) / 9000.0 + 0.99 * second;
        out[7] = y[7] / 9000.0;
    }
    /// Five capacitors, of 1 to 5 microfarads.
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        for (i, j, c) in [(0, 1, 1e-6), (3, 4, 3e-6), (6, 7, 5e-6)] {
            out[8 * i + i] = -c;
            out[8 * j + j] = -c;
            out[8 * i + j] = c;
            out[8 * j + i] = c;
        }
        out[8 * 2 + 2] = -2e-6;
        out[8 * 5 + 5] = -4e-6;
        true
    }
}
