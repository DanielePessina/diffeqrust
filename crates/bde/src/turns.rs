//! Who solves the linear systems of BDF: GMRES, or the sparse LU.
//!
//! LU pays for its factors, which then serve many steps. GMRES pays for each system, and more if it is stiffer. How stiff is only
//! known on the way, so GMRES begins, and we keep two accounts: what it has cost, and what LU would have cost in the same steps. As soon as GMRES
//! is the dearer one, LU takes over. When the steps have become much shorter, GMRES gets another turn.
//!
//! The accounts count operations and not seconds, so the same solve always goes the same way.

use super::*;

/// What GMRES does with fewer states than this hardly matters, as their LU is very cheap.
const FEW: usize = 100;

/// GMRES gets another turn when `c` is this part of what it was when LU took over.
const SHORTER: f64 = 0.25;

/// With GMRES, a Jacobian of the model is used for this many steps, and not for `AGE`: without factors, a new one costs little.
pub(crate) const RENEW: usize = 10;

/// Who solves the linear systems of BDF. The other methods always use the LU, and so does BDF where it cannot do without: with a mass matrix, so for
/// DAEs too, for derivatives, and if a state is left out of the error control.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum LinearSolver {
    /// The one that takes less work. It can change during a solve.
    #[default]
    Auto,
    Lu,
    Gmres,
}

/// The work of each part, in nanoseconds on an M1 Pro. Measured on the models of `bench/models` from 128 to 32,768 states, where these are
/// within a factor of 2 of the truth. On another computer all of them change, but their ratios less.
#[derive(Default)]
struct Costs {
    factor: f64,
    solve: f64,
    product: f64,
    pair: f64,
}

impl Costs {
    fn new(l: &Linear) -> Costs {
        let (n, entries, stored, blocks) = (l.n as f64, l.jac.len() as f64, l.plan.stored() as f64, l.plan.blocks() as f64);
        Costs {
            factor: l.plan.flops() / 30.0 + 1.5 * stored + 60.0 * blocks,
            solve: 0.3 * stored + 8.0 * blocks + 2.0 * n,
            product: 0.4 * entries + 2.0 * n + 200.0,
            pair: 0.3 * n,
        }
    }
}

pub(crate) struct Turns {
    /// Whether it is the turn of GMRES.
    pub(crate) gmres: bool,
    /// Whether the turns can change.
    auto: bool,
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

impl Turns {
    /// `wanted`: the solve is for derivatives too.
    pub(crate) fn new(l: &mut Linear, o: Options<'_>, wanted: bool) -> Turns {
        let which = o.linear;
        // GMRES measures in units of the allowed error, so every state needs one.
        let measured = (0..l.n).all(|i| o.floor(i).is_finite());
        let can = l.mass.is_empty() && !wanted && measured;
        let sparse = 2 * l.jac.len() < l.n * l.n;
        let auto = can && which == LinearSolver::Auto && l.n >= FEW && sparse;
        let costs = if auto {
            l.ready();
            Costs::new(l)
        } else {
            Costs::default()
        };
        let gmres = auto || (can && which == LinearSolver::Gmres);
        Turns { gmres, auto, costs, spent: 0.0, lu: 0.0, c_of: 0.0, age: 0, lost_at: 0.0 }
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

    /// `Gmres::solve`, and what it cost. Afterwards it may be the turn of the LU. False: `b` is of no use.
    pub(crate) fn solve(&mut self, g: &mut Gmres, c: f64, b: &mut [f64], per: &[f64], enough: f64) -> bool {
        let before = (g.products, g.pairs);
        let good = g.solve(c, b, per, enough);
        self.spent += (g.products - before.0) as f64 * self.costs.product + (g.pairs - before.1) as f64 * self.costs.pair;
        self.lu += self.costs.solve;
        if self.auto && (!good || self.spent > self.lu) {
            self.gmres = false;
            self.lost_at = c.abs();
        }
        good
    }
}
