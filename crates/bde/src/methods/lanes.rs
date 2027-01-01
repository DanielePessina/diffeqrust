//! Rosenbrock methods for four systems at once: each SIMD lane holds one system.
//!
//! Every system keeps its own time and step size. That costs nothing here: an attempt at a step is always one
//! factorisation and the same number of stages, whatever the size of the step. A common step size would have to
//! be the smallest of the four, and the result of a system would depend on its neighbours. When a system is
//! done, the next one takes its lane.
//!
//! BDF does not fit: its systems need new factors at different steps, and different numbers of Newton rounds.

use crate::batch::{Solved, Start};
use crate::derivatives::rosenbrock_sens::Bends;
use crate::derivatives::sens::{Sens, Speeds};
use crate::linear::systems::Linear;
use crate::methods::dirk::MOST_STAGES;
use crate::methods::rosenbrock::{Progress, Stiff, refusal, rosenbrock, try_step, weights};
use crate::methods::rosenbrock_tableaus::Rosenbrock;
use crate::options::{Atol, Options, Report};
use crate::problem::Problem;
use crate::stepping::adaptive_atol::AdaptiveAtol;
use crate::stepping::track::{Saves, Track};
use crate::vector::{copy, larger, sum_up};
use lu::F64x4;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A system in a lane, between two attempts.
#[derive(Clone)]
pub(crate) struct Lane<P> {
    pub(crate) i: usize,
    pub(crate) p: P,
    pub(crate) y: Vec<f64>,
    pub(crate) g: Progress,
    pub(crate) w: Stiff,
    pub(crate) saves: Saves,
    /// The last attempt: its error, whether the system had to make it alone, and the answer of `look_between`.
    pub(crate) error: Option<f64>,
    pub(crate) alone: bool,
    pub(crate) look: bool,
}

/// The numbers of one attempt. Number `i` of lane `m` is at `4 i + m`; stage `j` of `k` starts at `4 n j`.
#[derive(Clone)]
pub(crate) struct Four {
    pub(crate) n: usize,
    pub(crate) matrix: Vec<f64>,
    pub(crate) factors: lu::Batch,
    pub(crate) k: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) y1: Vec<f64>,
    pub(crate) f: Vec<f64>,
    pub(crate) ft: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) zero: Vec<f64>,
}

impl Four {
    pub(crate) fn new<M: Rosenbrock>(l: &Linear) -> Four {
        let z = vec![0.0; 4 * l.n];
        Four {
            n: l.n,
            matrix: vec![0.0; 4 * l.w.len()],
            factors: lu::Batch::new(&l.plan),
            k: vec![0.0; 4 * l.n * M::stages()],
            y: z.clone(),
            y1: z.clone(),
            f: z.clone(),
            ft: z.clone(),
            b: z.clone(),
            r: z.clone(),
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
pub(crate) fn work_in_lanes<M: Rosenbrock, P: Problem + Send, T>(
    count: usize,
    start: &(impl Fn(usize) -> Start<P> + Sync),
    finish: &(impl Fn(usize, P, Solved) -> T + Sync),
    o: Options<'_>,
    planned: &Stiff,
    next: &AtomicUsize,
) -> Vec<(usize, T)> {
    // Memory for the four lanes, and for what can be used again.
    let mut four = Four::new::<M>(&planned.linear);
    // No columns.
    let mut none = Bends::none(Sens::none(planned.linear.n, 1.0));
    let mut lanes: Vec<Lane<P>> = vec![];
    let mut spare: Vec<Stiff> = vec![];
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
                let Start { mut p, mut y, t0, t1, mut saves } = start(i);
                let mut w = spare.pop().unwrap_or_else(|| planned.clone());
                w.linear.renew(&p);
                // A system with columns for sensitivities is solved alone, and one with tolerances of its own.
                if y.len() != w.linear.n || o.atol == Atol::Auto {
                    let report = rosenbrock::<M, P>(&mut p, &mut y, t0, t1, o, &mut w, &mut saves);
                    done.push((i, finish(i, p, Solved { y, report, saves })));
                    continue;
                }
                // This one cannot start: report that, and take another.
                if let Some(status) = refusal::<M>(&w.linear, &y, t0, t1, o) {
                    done.push((i, finish(i, p, Solved { y, report: Report::new(status, t0), saves })));
                    continue;
                }
                let track = Track::new(&mut p, t0, &y, Speeds::new(!w.linear.mass.is_empty(), w.linear.n, t1 - t0, o));
                let g = Progress::new::<M, P>(&mut p, track, &y, t0, t1, o, &mut w, &mut saves);
                lanes.push(Lane { i, p, y, g, w, saves, error: None, alone: false, look: false });
            }
            // Get the next step ready. If the system is done, hand in its result.
            let lane = &mut lanes[m];
            if lane.g.prepare::<M, P>(&mut none, &mut lane.p, &mut lane.y, &mut AdaptiveAtol::default(), o, &mut lane.w, &mut lane.saves) {
                m += 1;
            } else {
                // The last lane, which is not prepared yet, moves here.
                let Lane { i, mut p, mut y, mut g, mut w, mut saves, .. } = lanes.swap_remove(m);
                let report = g.finish(&mut none, &mut p, &mut y, o, &mut w, &mut saves);
                done.push((i, finish(i, p, Solved { y, report, saves })));
                spare.push(w);
            }
        }
        // No systems left: done. Otherwise one step in all lanes.
        if lanes.is_empty() {
            return done;
        }
        four.step::<M, P>(&mut lanes, &planned.linear, o);
    }
}

impl Four {
    /// One attempt in every lane, and what each system makes of it.
    pub(crate) fn step<M: Rosenbrock, P: Problem + Send>(&mut self, lanes: &mut [Lane<P>], l: &Linear, o: Options<'_>) {
        // The stages, the new states and their errors, for all lanes at once.
        let off = self.stages::<M, P>(lanes, l, o);
        let errors = self.estimate::<M>(o);
        // Each system takes its own results.
        for (m, lane) in lanes.iter_mut().enumerate() {
            lane.receive::<M>(self, m, off[m], errors[m], o);
        }
        // Solve for the error inside the step, where that is needed.
        if lanes.iter().any(|lane| lane.look) {
            self.factors.solve(&l.plan, &mut self.b);
        }
        // Each system accepts or rejects its own step.
        for (m, lane) in lanes.iter_mut().enumerate() {
            lane.finish::<M>(self, m, o);
        }
    }
}

impl<P: Problem + Send> Lane<P> {
    /// Takes the results of lane `m` out of `x`. The lanes cannot swap rows, so their factors can be bad; and they
    /// know no mass matrix. In those cases the system makes this attempt again, alone.
    pub(crate) fn receive<M: Rosenbrock>(&mut self, x: &mut Four, m: usize, off: f64, error: f64, o: Options<'_>) {
        // Count the work.
        self.w.linear.factorisations += 1;
        self.g.r.evals += M::stages() - 1;
        self.alone = !(off <= 1e-3) || !self.w.linear.mass.is_empty();
        // Make the attempt again alone, or copy the results of the lane.
        if self.alone {
            self.error = try_step::<M, P>(&mut self.g, &mut self.p, &self.y, o, &mut self.w);
        } else {
            self.error = Some(error);
            fetch(&mut self.w.y1, &x.y1, m);
            // No `f`: the last stage of Rodas5P, the only method here, does not give it.
            fetch(&mut self.w.k, &x.k, m);
        }
        // Is a state inside the step needed?
        let error = self.error.unwrap_or(f64::INFINITY);
        self.look = self.g.look_between::<M, P>(&mut self.p, &self.y, error, &mut self.w, &self.saves);
        if self.look {
            give(&mut x.b, m, &self.g.track.d);
        }
    }

    /// After the lanes have solved what `look_between` asked for.
    pub(crate) fn finish<M: Rosenbrock>(&mut self, x: &Four, m: usize, o: Options<'_>) {
        if self.look {
            if self.alone {
                self.w.linear.solve(&mut self.g.track.d);
            } else {
                fetch(&mut self.g.track.d, &x.b, m);
            }
            self.error = self.error.map(|error| larger(error, self.g.error_between::<M>(&self.y, &self.w, o)));
        }
        self.g.judge::<M, P>(&mut self.p, &mut self.y, self.error, &mut self.w, &mut self.saves);
    }
}

impl Four {
    /// Loads the lanes, and factors their matrices `1 / (h gamma) - J`.
    pub(crate) fn factor<M: Rosenbrock, P: Problem + Send>(&mut self, lanes: &[Lane<P>], l: &Linear) -> [bool; 4] {
        self.matrix.fill(0.0);
        // Copy each system into its lane, and fill in its matrix.
        for (m, lane) in lanes.iter().enumerate() {
            give(&mut self.y, m, &lane.y);
            give(&mut self.f, m, &lane.g.f0);
            give(&mut self.ft, m, &lane.w.ft);
            for (at, jac) in l.at.iter().zip(&lane.w.linear.jac) {
                self.matrix[4 * at + m] = -jac;
            }
            let c = 1.0 / (lane.g.step * M::gamma());
            for d in &l.diagonal {
                self.matrix[4 * d + m] += c;
            }
        }
        // Factor all four at once.
        self.factors.factor(&l.plan, &self.matrix)
    }

    /// The stages, as `stages` does them for one system. Returns how far off the first linear solve is.
    pub(crate) fn stages<M: Rosenbrock, P: Problem + Send>(&mut self, lanes: &mut [Lane<P>], l: &Linear, o: Options<'_>) -> [f64; 4] {
        // The factors, and the step size of each lane.
        let good = self.factor::<M, P>(lanes, l);
        let s = M::stages();
        let mut h = [1.0; 4];
        for (h, lane) in h.iter_mut().zip(&*lanes) {
            *h = lane.g.step;
        }
        let steps = F64x4::from_array(&h);
        let per_step = F64x4::splat(1.0) / steps;
        let mut off = [0.0; 4];
        let mut c = [0.0; MOST_STAGES];
        for i in 0..s {
            // f at the state of this stage, system by system.
            if i > 0 {
                for j in 0..i {
                    c[j] = M::a(i * s + j);
                }
                sum_up(&mut self.y1, &self.y, &self.k, &c[..i]);
                for (m, lane) in lanes.iter_mut().enumerate() {
                    lane.derivative(self, m, M::at(i));
                }
            }
            // The right side: f, the earlier stages, and df/dt.
            for j in 0..i {
                c[j] = M::c(i * s + j);
            }
            sum_up(&mut self.b, &self.zero, &self.k, &c[..i]);
            let d = F64x4::splat(M::d(i)) * steps;
            for e in 0..self.n {
                let sum = F64x4::fma(quad(&self.b, e), per_step, quad(&self.f, e));
                F64x4::fma(d, quad(&self.ft, e), sum).store(&mut self.b, 4 * e);
            }
            // Solve all four systems for the stage.
            let k = &mut self.k[4 * self.n * i..4 * self.n * (i + 1)];
            copy(k, &self.b);
            self.factors.solve(&l.plan, k);
            if i == 0 {
                off = self.residual(l, o);
            }
        }
        // Turn the residuals into errors. Without usable factors, the error is infinite.
        std::array::from_fn(|m| if good[m] { off[m] * (h[m] * M::gamma()).abs() } else { f64::INFINITY })
    }
}

impl<P: Problem + Send> Lane<P> {
    /// Puts `f` at the state in lane `m` of `y1` there in `f`.
    pub(crate) fn derivative(&mut self, x: &mut Four, m: usize, at: f64) {
        fetch(&mut self.w.y1, &x.y1, m);
        self.p.rhs(self.g.t + at * self.g.step, &self.w.y1, &mut self.w.f);
        give(&mut x.f, m, &self.w.f);
    }
}

impl Four {
    /// The size of `b - W k` for the first stage.
    pub(crate) fn residual(&mut self, l: &Linear, o: Options<'_>) -> [f64; 4] {
        copy(&mut self.r, &self.b);
        // Subtract the matrix times the stage, column by column.
        for j in 0..self.n {
            let kj = quad(&self.k, j);
            for e in l.all.column(j) {
                let i = l.all.rows[e];
                let rest = F64x4::fma(-quad(&self.matrix, e), kj, quad(&self.r, i));
                rest.store(&mut self.r, 4 * i);
            }
        }
        lane_norms(&self.r, &self.y, &self.y, o)
    }

    /// Puts the new states in `y1`, and returns their estimated errors.
    pub(crate) fn estimate<M: Rosenbrock>(&mut self, o: Options<'_>) -> [f64; 4] {
        let s = M::stages();
        let (b, e) = weights::<M>();
        // The new states, and their estimated errors.
        sum_up(&mut self.y1, &self.y, &self.k, &b[..s]);
        sum_up(&mut self.r, &self.zero, &self.k, &e[..s]);
        lane_norms(&self.r, &self.y, &self.y1, o)
    }
}

/// `scaled_norm` of each lane.
pub(crate) fn lane_norms(x: &[f64], a: &[f64], b: &[f64], o: Options<'_>) -> [f64; 4] {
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
