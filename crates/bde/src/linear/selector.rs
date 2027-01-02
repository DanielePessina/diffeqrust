//! Who solves the linear systems of BDF and the ESDIRK methods: GMRES, or the sparse LU.
//!
//! LU pays for its factors, which then serve many steps. GMRES pays for each system, and more if it is stiffer. How stiff is only
//! known on the way, so GMRES begins, and we keep two accounts: what it has cost, and what LU would have cost in the same steps. As soon as GMRES
//! is the dearer one, LU takes over. When the steps have become much shorter, GMRES gets another turn.
//!
//! The accounts count operations and not seconds, so the same solve always goes the same way.
//!
//! GMRES gets its products in one of two ways: by a Jacobian, or by differences, one `f` for each. The second needs no Jacobian at all. A model
//! that says how much work its `f` is gets the cheaper one. If all states act on all, a product by the Jacobian reads the whole matrix, and an
//! `f` with shared sums can be far cheaper than that.

use crate::linear::gmres::{GmresCache, JacobianFreeProduct};
use crate::linear::systems::LinearSystem;
use crate::methods::bdf::{AGE, DRIFT};
use crate::methods::rosenbrock::SolverCache;
use crate::options::SolverOptions;
use crate::problem::OdeProblem;

/// What GMRES does with fewer states than this hardly matters, as their LU is very cheap.
const FEW: usize = 100;

/// The same if all states act on all, where the LU costs far more.
const FEW_FULL: usize = 40;

/// GMRES gets another turn when `c` is this part of what it was when LU took over.
const SHORTER: f64 = 0.25;

/// With GMRES, a sparse Jacobian of the model is used for this many steps, and not for `AGE`: without factors, a new one costs little.
pub(crate) const RENEW: usize = 10;

/// Products are by differences if an `f` takes less than this part of a product by the Jacobian. Below 1, as the costs are only roughly known.
const CHEAPER: f64 = 0.8;

/// GMRES may leave this part of what Newton's method may leave, and of the allowed error in an error estimate. As in CVODE.
pub(crate) const LINEAR: f64 = 0.05;

/// Who solves the linear systems of BDF and the ESDIRK methods. The other methods always use the LU, and so do these where they cannot do without: with
/// a mass matrix, so for DAEs too, for derivatives, and if a state is left out of the error control.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LinearSolver {
    /// The one that takes less work. It can change during a solve.
    Auto,
    Lu,
    Gmres,
}

/// The work of each part, in nanoseconds on an M1 Pro. Measured on grids, networks and full matrices from 128 to 32,768 states, where these are
/// within a factor of 2 of the truth. On another computer all of them change, but their ratios less.
#[derive(Default)]
struct Costs {
    /// New factors, and the Jacobian for them if GMRES does not need one.
    factor: f64,
    solve: f64,
    product: f64,
    pair: f64,
}

/// A product by the Jacobian. A full one is read without indices.
fn by_jacobian(l: &LinearSystem) -> f64 {
    let entry = if l.jac_pattern.is_full() { 0.15 } else { 0.4 };
    entry * l.jac.len() as f64 + 2.0 * l.n as f64 + 200.0
}

/// The share of each product in making the Jacobian. A full one is made less often.
fn share(l: &LinearSystem) -> f64 {
    let entry = if l.jac_pattern.is_full() { 0.05 } else { 0.1 };
    entry * l.jac.len() as f64
}

/// A product by differences, if an `f` takes `work` operations: see `OdeProblem::rhs_cost`. Calling the model takes some time too.
fn by_differences(work: f64) -> f64 {
    0.15 * work + 500.0
}

impl Costs {
    fn new(l: &LinearSystem, product: f64, free: bool) -> Costs {
        let (n, stored, blocks) = (l.n as f64, l.symbolic.stored() as f64, l.symbolic.blocks() as f64);
        let jacobian = if free { 0.8 * l.jac.len() as f64 } else { 0.0 };
        Costs {
            factor: l.symbolic.flops() / 30.0 + 1.5 * stored + 60.0 * blocks + jacobian,
            solve: 0.3 * stored + 8.0 * blocks + 2.0 * n,
            product,
            pair: 0.3 * n,
        }
    }
}

/// How many rounds of correction with old factors take as long as making new ones.
pub(crate) fn rounds_for_factors(l: &LinearSystem) -> f64 {
    let costs = Costs::new(l, by_jacobian(l), false);
    costs.factor / (costs.solve + costs.product)
}

pub(crate) struct LinearSolverSelector {
    /// Whether it is the turn of GMRES.
    pub(crate) gmres: bool,
    /// Whether the turns can change.
    auto: bool,
    /// Whether GMRES gets its products by differences.
    pub(crate) differences: bool,
    /// For how many steps GMRES uses a Jacobian of the model.
    pub(crate) oldest: usize,
    costs: Costs,
    /// The two accounts, since LU would have made its last factors.
    spent: f64,
    lu: f64,
    /// The `c` of these factors, and how many attempts at a step ago that was.
    c_of: f64,
    age: usize,
    /// The `c` when LU took over.
    lost_at: f64,
}

impl LinearSolverSelector {
    /// `usual`: the choice of the method if `o` has none. `wanted`: the solve is for derivatives too.
    pub(crate) fn new<P: OdeProblem>(
        p: &P,
        cache: &mut SolverCache,
        o: SolverOptions<'_>,
        usual: LinearSolver,
        wanted: bool,
    ) -> LinearSolverSelector {
        let choice = o.linear.unwrap_or(usual);
        let l = &mut cache.linear;
        // GMRES measures in units of the allowed error, so every state needs one.
        let can = choice != LinearSolver::Lu && l.mass_matrix.is_empty() && !wanted && (0..l.n).all(|i| o.floor(i).is_finite());
        let (slope, difference) = (by_jacobian(l), p.rhs_cost().map_or(f64::INFINITY, by_differences));
        let differences = can && difference < CHEAPER * (slope + share(l));
        let auto = can && choice == LinearSolver::Auto && l.n >= if l.jac_pattern.is_full() { FEW_FULL } else { FEW };
        // A full one costs as much to make as many products, so it is kept as long as LU would keep it.
        let oldest = if l.jac_pattern.is_full() { AGE } else { RENEW };
        let costs = if auto {
            l.ready();
            Costs::new(l, if differences { difference } else { slope }, differences)
        } else {
            Costs::default()
        };
        let gmres = auto || (can && choice == LinearSolver::Gmres);
        if gmres {
            cache.gmres.fit(l.n);
        }
        LinearSolverSelector { gmres, auto, differences, oldest, costs, spent: 0.0, lu: 0.0, c_of: 0.0, age: 0, lost_at: 0.0 }
    }

    /// Whether the linear systems need no Jacobian now.
    pub(crate) fn free(&self) -> bool {
        self.gmres && self.differences
    }

    /// Before each attempt at a step.
    pub(crate) fn attempt(&mut self, c: f64) {
        if !self.auto {
            return;
        }
        if !self.gmres && c.abs() < SHORTER * self.lost_at {
            self.gmres = true;
            self.c_of = 0.0;
        }
        // LU would make new factors here, so the accounts begin again.
        if (c / self.c_of - 1.0).abs() > DRIFT || self.age >= AGE {
            (self.c_of, self.age) = (c, 0);
            (self.spent, self.lu) = (0.0, self.costs.factor);
        }
        self.age += 1;
    }

    /// `GmresCache::solve`, and what it cost. Afterwards it may be the turn of the LU. False: `b` is of no use.
    // Once for each model, and not at every place that calls it: the loops around it stay small.
    #[inline(never)]
    pub(crate) fn solve<P: OdeProblem>(
        &mut self,
        g: &mut GmresCache,
        near: JacobianFreeProduct<'_, P>,
        c: f64,
        b: &mut [f64],
        error_weights: &[f64],
        enough: f64,
    ) -> bool {
        let before = (g.products, g.pairs);
        let good = g.solve(self.differences.then_some(near), c, b, error_weights, enough);
        self.spent += (g.products - before.0) as f64 * self.costs.product + (g.pairs - before.1) as f64 * self.costs.pair;
        self.lu += self.costs.solve;
        if self.auto && (!good || self.spent > self.lu) {
            self.gmres = false;
            self.lost_at = c.abs();
        }
        good
    }
}
