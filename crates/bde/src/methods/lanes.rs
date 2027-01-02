//! Rosenbrock methods for four systems at once: each SIMD lane holds one system.
//!
//! Every system keeps its own time and step size. That costs nothing here: an attempt at a step is always one
//! factorisation and the same number of stages, whatever the size of the step. A common step size would have to
//! be the smallest of the four, and the result of a system would depend on its neighbours. When a system is
//! done, the next one takes its lane.
//!
//! BDF does not fit: its systems need new factors at different steps, and different numbers of Newton iterations.

use crate::batch::{BatchInput, BatchResult};
use crate::derivatives::rosenbrock_sens::RosenbrockSensitivities;
use crate::derivatives::sens::{ForwardSensitivities, StateDerivative};
use crate::linear::systems::{LinearSystem, NEGLIGIBLE, part_left};
use crate::methods::dirk::MOST_STAGES;
use crate::methods::rosenbrock::{RosenbrockState, SolverCache, refusal, rosenbrock, try_step, weights};
use crate::methods::rosenbrock_tableaus::Rosenbrock;
use crate::options::{Atol, SolveReport, SolverOptions};
use crate::problem::OdeProblem;
use crate::stepping::adaptive_atol::FixedAtol;
use crate::stepping::track::{EventTracker, SavedStates};
use crate::vector::{copy, larger, sum_up};
use lu::F64x4;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A system in a lane, between two attempts.
#[derive(Clone)]
pub(crate) struct BatchLane<P> {
    pub(crate) i: usize,
    pub(crate) problem: P,
    pub(crate) y: Vec<f64>,
    pub(crate) state: RosenbrockState,
    pub(crate) cache: SolverCache,
    pub(crate) saves: SavedStates,
    /// The last attempt: its error, whether the system had to make it alone, and the answer of `look_between`.
    pub(crate) error: Option<f64>,
    pub(crate) alone: bool,
    pub(crate) look: bool,
}

/// The numbers of one attempt. Number `i` of lane `m` is at `4 i + m`; stage `j` of `k` starts at `4 n j`.
#[derive(Clone)]
pub(crate) struct LaneArrays {
    pub(crate) n: usize,
    pub(crate) matrix: Vec<f64>,
    pub(crate) factors: lu::BatchedLuFactors,
    pub(crate) k: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) y_new: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) time_derivative: Vec<f64>,
    pub(crate) linear_rhs: Vec<f64>,
    pub(crate) residual: Vec<f64>,
    pub(crate) zero: Vec<f64>,
}

impl LaneArrays {
    pub(crate) fn new<M: Rosenbrock>(l: &LinearSystem) -> LaneArrays {
        let z = vec![0.0; 4 * l.n];
        LaneArrays {
            n: l.n,
            matrix: vec![0.0; 4 * l.matrix.len()],
            factors: lu::BatchedLuFactors::new(&l.symbolic),
            k: vec![0.0; 4 * l.n * M::stages()],
            y: z.clone(),
            y_new: z.clone(),
            f: z.clone(),
            time_derivative: z.clone(),
            linear_rhs: z.clone(),
            residual: z.clone(),
            zero: z,
        }
    }
}

/// Puts `x` in lane `m` of `four`.
#[inline]
pub(crate) fn give(four: &mut [f64], m: usize, x: &[f64]) {
    for (four, x) in four.as_chunks_mut::<4>().0.iter_mut().zip(x) {
        four[m] = *x;
    }
}

/// Copies lane `m` of `four` to `x`.
#[inline]
pub(crate) fn fetch(x: &mut [f64], four: &[f64], m: usize) {
    for (x, four) in x.iter_mut().zip(four.as_chunks::<4>().0) {
        *x = four[m];
    }
}

#[inline(always)]
pub(crate) fn quad(a: &[f64], i: usize) -> F64x4 {
    F64x4::load(a, 4 * i)
}

/// Solves the systems that `next` hands out until there are none left. Returns what `finish` makes of each, see `solve_in_lanes`.
pub(crate) fn work_in_lanes<M: Rosenbrock, P: OdeProblem + Send, T>(
    count: usize,
    start: &(impl Fn(usize) -> BatchInput<P> + Sync),
    finish: &(impl Fn(usize, P, BatchResult) -> T + Sync),
    o: SolverOptions<'_>,
    planned: &SolverCache,
    next: &AtomicUsize,
) -> Vec<(usize, T)> {
    // Memory for the four lanes, and for what can be used again.
    let mut four = LaneArrays::new::<M>(&planned.linear);
    // No columns.
    let mut none = RosenbrockSensitivities::none(ForwardSensitivities::none(planned.linear.n, 1.0));
    let mut lanes: Vec<BatchLane<P>> = vec![];
    let mut spare: Vec<SolverCache> = vec![];
    let mut done = vec![];
    // Each round is one attempt at a step in every lane.
    loop {
        let mut m = 0;
        while m < 4 {
            // An empty lane gets the next system.
            if m == lanes.len() {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let BatchInput { mut p, mut y, t0, t1, mut saves } = start(i);
                let mut cache = spare.pop().unwrap_or_else(|| planned.clone());
                cache.linear.renew(&p);
                // A system with columns for sensitivities is solved alone, and one with tolerances of its own.
                if y.len() != cache.linear.n || o.atol == Atol::Auto {
                    let report = rosenbrock::<M, P>(&mut p, &mut y, t0, t1, o, &mut cache, &mut saves);
                    done.push((i, finish(i, p, BatchResult { y, report, saves })));
                    continue;
                }
                // This one cannot start: report that, and take another.
                if let Some(status) = refusal::<M>(&cache.linear, &y, t0, t1, o) {
                    done.push((i, finish(i, p, BatchResult { y, report: SolveReport::new(status, t0), saves })));
                    continue;
                }
                let track = EventTracker::new(&mut p, t0, &y, StateDerivative::new(!cache.linear.mass_matrix.is_empty(), cache.linear.n, t1 - t0, o));
                let state = RosenbrockState::new::<M, P>(&mut p, track, &y, t0, t1, o, &mut cache, &mut saves);
                lanes.push(BatchLane { i, problem: p, y, state, cache, saves, error: None, alone: false, look: false });
            }
            // Get the next step ready. If the system is done, hand in its result.
            let lane = &mut lanes[m];
            if lane.state.prepare::<M, P, FixedAtol>(&mut none, &mut lane.problem, &mut lane.y, &mut FixedAtol, o, &mut lane.cache, &mut lane.saves) {
                m += 1;
            } else {
                // The last lane, which is not prepared yet, moves here.
                let BatchLane { i, problem: mut p, mut y, mut state, mut cache, mut saves, .. } = lanes.swap_remove(m);
                let report = state.finish(&mut none, &mut p, &mut y, o, &mut cache, &mut saves);
                done.push((i, finish(i, p, BatchResult { y, report, saves })));
                spare.push(cache);
            }
        }
        // No systems left: done. Otherwise one step in all lanes.
        if lanes.is_empty() {
            return done;
        }
        four.step::<M, P>(&mut lanes, &planned.linear, o);
    }
}

impl LaneArrays {
    /// One attempt in every lane, and what each system makes of it.
    pub(crate) fn step<M: Rosenbrock, P: OdeProblem + Send>(&mut self, lanes: &mut [BatchLane<P>], l: &LinearSystem, o: SolverOptions<'_>) {
        // The stages, the new states and their errors, for all lanes at once.
        let exact = self.stages::<M, P>(lanes, l, o);
        let errors = self.estimate::<M>(o);
        // Each system takes its own results.
        for (m, lane) in lanes.iter_mut().enumerate() {
            lane.receive::<M>(self, m, exact[m], errors[m], o);
        }
        // Solve for the error inside the step, where that is needed.
        if lanes.iter().any(|lane| lane.look) {
            self.factors.solve(&l.symbolic, &mut self.linear_rhs);
        }
        // Each system accepts or rejects its own step.
        for (m, lane) in lanes.iter_mut().enumerate() {
            lane.finish::<M>(self, m, o);
        }
    }
}

impl<P: OdeProblem + Send> BatchLane<P> {
    /// Takes the results of lane `m` out of `x`. The lanes cannot swap rows, so their factors can be bad; and they
    /// know no mass matrix. In those cases the system makes this attempt again, alone.
    pub(crate) fn receive<M: Rosenbrock>(&mut self, x: &mut LaneArrays, m: usize, exact: bool, error: f64, o: SolverOptions<'_>) {
        // Count the work.
        self.cache.linear.factorisations += 1;
        self.state.report.evals += M::stages() - 1;
        self.alone = !exact || !self.cache.linear.mass_matrix.is_empty();
        // Make the attempt again alone, or copy the results of the lane.
        if self.alone {
            self.error = try_step::<M, P>(&mut self.state, &mut self.problem, &self.y, o, &mut self.cache);
        } else {
            self.error = Some(error);
            fetch(&mut self.cache.y_new, &x.y_new, m);
            // No `f`: the last stage of Rodas5P, the only method here, does not give it.
            fetch(&mut self.cache.k, &x.k, m);
        }
        // Is a state inside the step needed?
        let error = self.error.unwrap_or(f64::INFINITY);
        self.look = self.state.look_between::<M, P>(&mut self.problem, &self.y, error, &mut self.cache, &self.saves);
        if self.look {
            give(&mut x.linear_rhs, m, &self.state.track.d);
        }
    }

    /// After the lanes have solved what `look_between` asked for.
    pub(crate) fn finish<M: Rosenbrock>(&mut self, x: &LaneArrays, m: usize, o: SolverOptions<'_>) {
        if self.look {
            if self.alone {
                self.cache.linear.solve(&mut self.state.track.d);
            } else {
                fetch(&mut self.state.track.d, &x.linear_rhs, m);
            }
            self.error = self.error.map(|error| larger(error, self.state.error_between::<M>(&self.y, &self.cache, o)));
        }
        self.state.judge::<M, P>(&mut self.problem, &mut self.y, self.error, &mut self.cache, &mut self.saves);
    }
}

impl LaneArrays {
    /// Loads the lanes, and factors their matrices `1 / (h gamma) - J`.
    pub(crate) fn factor<M: Rosenbrock, P: OdeProblem + Send>(&mut self, lanes: &[BatchLane<P>], l: &LinearSystem) -> [bool; 4] {
        self.matrix.fill(0.0);
        // Copy each system into its lane, and fill in its matrix.
        for (m, lane) in lanes.iter().enumerate() {
            give(&mut self.y, m, &lane.y);
            give(&mut self.f, m, &lane.state.f0);
            give(&mut self.time_derivative, m, &lane.cache.time_derivative);
            for (at, jac) in l.jac_in_matrix.iter().zip(&lane.cache.linear.jac) {
                self.matrix[4 * at + m] = -jac;
            }
            let c = 1.0 / (lane.state.step * M::gamma());
            for d in &l.diagonal_in_matrix {
                self.matrix[4 * d + m] += c;
            }
        }
        // Factor all four at once.
        self.factors.factor(&l.symbolic, &self.matrix)
    }

    /// The stages, as `stages` does them for one system. Returns for each system whether the first stage is solved exactly.
    pub(crate) fn stages<M: Rosenbrock, P: OdeProblem + Send>(
        &mut self,
        lanes: &mut [BatchLane<P>],
        l: &LinearSystem,
        o: SolverOptions<'_>,
    ) -> [bool; 4] {
        // The factors, and the step size of each lane.
        let mut exact = self.factor::<M, P>(lanes, l);
        let s = M::stages();
        let mut h = [1.0; 4];
        for (h, lane) in h.iter_mut().zip(&*lanes) {
            *h = lane.state.step;
        }
        let steps = F64x4::from_array(&h);
        let per_step = F64x4::splat(1.0) / steps;
        let mut c = [0.0; MOST_STAGES];
        for i in 0..s {
            // f at the state of this stage, system by system.
            if i > 0 {
                for j in 0..i {
                    c[j] = M::a(i * s + j);
                }
                sum_up(&mut self.y_new, &self.y, &self.k, &c[..i]);
                for (m, lane) in lanes.iter_mut().enumerate() {
                    lane.derivative(self, m, M::at(i));
                }
            }
            // The right side: f, the earlier stages, and df/dt.
            for j in 0..i {
                c[j] = M::c(i * s + j);
            }
            sum_up(&mut self.linear_rhs, &self.zero, &self.k, &c[..i]);
            let d = F64x4::splat(M::d(i)) * steps;
            for e in 0..self.n {
                let sum = F64x4::fma(quad(&self.linear_rhs, e), per_step, quad(&self.f, e));
                F64x4::fma(d, quad(&self.time_derivative, e), sum).store(&mut self.linear_rhs, 4 * e);
            }
            // Solve all four systems for the stage.
            let k = &mut self.k[4 * self.n * i..4 * self.n * (i + 1)];
            copy(k, &self.linear_rhs);
            self.factors.solve(&l.symbolic, k);
            if i == 0 {
                let solved = self.solved(l, o, h.map(|h| NEGLIGIBLE / (h * M::gamma()).abs()));
                exact = std::array::from_fn(|m| exact[m] && solved[m]);
            }
        }
        exact
    }
}

impl<P: OdeProblem + Send> BatchLane<P> {
    /// Puts `f` at the state in lane `m` of `y_new` there in `f`.
    pub(crate) fn derivative(&mut self, x: &mut LaneArrays, m: usize, at: f64) {
        fetch(&mut self.cache.y_new, &x.y_new, m);
        self.problem.rhs(self.state.t + at * self.state.step, &self.cache.y_new, &mut self.cache.f);
        give(&mut x.f, m, &self.cache.f);
    }
}

impl LaneArrays {
    /// Whether the first stage is solved, for each system: see `LinearSystem::solved`. Uses `residual`, and `y_new` for the sizes.
    /// A row may leave `per_c` of the error allowed in its state.
    pub(crate) fn solved(&mut self, l: &LinearSystem, o: SolverOptions<'_>, per_c: [f64; 4]) -> [bool; 4] {
        let (rest, sizes) = (&mut self.residual, &mut self.y_new);
        copy(rest, &self.linear_rhs);
        for i in 0..self.n {
            quad(rest, i).abs().store(sizes, 4 * i);
        }
        // Subtract the matrix times the stage, column by column.
        for j in 0..self.n {
            let kj = quad(&self.k, j);
            for e in l.matrix_pattern.column(j) {
                let i = l.matrix_pattern.rows[e];
                let term = quad(&self.matrix, e) * kj;
                (quad(rest, i) - term).store(rest, 4 * i);
                (quad(sizes, i) + term.abs()).store(sizes, 4 * i);
            }
        }
        let enough = part_left(o.rtol);
        std::array::from_fn(|m| {
            (0..self.n).all(|i| {
                let (left, y) = (rest[4 * i + m].abs(), self.y[4 * i + m].abs());
                left <= enough * sizes[4 * i + m] || left <= per_c[m] * (o.floor(i) + o.rtol * y)
            })
        })
    }

    /// Puts the new states in `y_new`, and returns their estimated errors.
    pub(crate) fn estimate<M: Rosenbrock>(&mut self, o: SolverOptions<'_>) -> [f64; 4] {
        let s = M::stages();
        let (b, e) = weights::<M>();
        // The new states, and their estimated errors.
        sum_up(&mut self.y_new, &self.y, &self.k, &b[..s]);
        sum_up(&mut self.residual, &self.zero, &self.k, &e[..s]);
        lane_norms(&self.residual, &self.y, &self.y_new, o)
    }
}

/// `scaled_norm` of each lane.
pub(crate) fn lane_norms(x: &[f64], a: &[f64], b: &[f64], o: SolverOptions<'_>) -> [f64; 4] {
    let n = x.len() / 4;
    let mut sum = F64x4::splat(0.0);
    // Sum of squares, each part divided by the error allowed there.
    for i in 0..n {
        let (u, v) = (quad(a, i), quad(b, i));
        let big = F64x4::max(u.abs(), v.abs());
        let r = quad(x, i) / F64x4::fma(F64x4::splat(o.rtol), big, F64x4::splat(o.floor(i)));
        sum = F64x4::fma(r, r, sum);
    }
    // Root of the mean, for each lane.
    let mut norms = [0.0; 4];
    sum.write(&mut norms);
    norms.map(|sum| (sum / n as f64).sqrt())
}
