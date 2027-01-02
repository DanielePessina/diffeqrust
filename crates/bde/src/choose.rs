//! One call for all methods with events, saved states and derivatives, chosen while the program runs.

use crate::methods::auto::auto;
use crate::methods::bdf::bdf;
use crate::methods::dirk::dirk;
use crate::methods::dirk_tableaus::{KenCarp4, KenCarp5, Kvaerno3, Kvaerno4, Kvaerno5, TrBdf2};
use crate::methods::explicit::explicit;
use crate::methods::radau::radau;
use crate::methods::rosenbrock::{SolverCache, rosenbrock};
use crate::methods::rosenbrock_tableaus::{Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P, Rosenbrock23};
use crate::methods::tableaus::{Bs3, Dopri5, Tsit5};
use crate::options::{SolveReport, SolverOptions};
use crate::problem::OdeProblem;
use crate::stepping::track::SavedStates;

/// The last three are explicit: only for problems that are not stiff, and without a mass matrix.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Method {
    Rosenbrock23,
    Rodas3P,
    Rodas4,
    Rodas4P,
    Rodas4P2,
    Rodas5,
    Rodas5P,
    Rodas6P,
    TrBdf2,
    Kvaerno3,
    Kvaerno4,
    Kvaerno5,
    KenCarp4,
    KenCarp5,
    Bdf,
    Radau5,
    Bs3,
    Dopri5,
    Tsit5,
}

impl Method {
    /// An explicit method solves no equations, so it needs no Jacobian, except for derivatives.
    pub fn is_explicit(&self) -> bool {
        matches!(self, Method::Bs3 | Method::Dopri5 | Method::Tsit5)
    }

    /// The method with this name, in lower case, such as `rodas5p`.
    pub fn named(name: &str) -> Option<Method> {
        use Method::*;
        Some(match name {
            "rosenbrock23" => Rosenbrock23,
            "rodas3p" => Rodas3P,
            "rodas4" => Rodas4,
            "rodas4p" => Rodas4P,
            "rodas4p2" => Rodas4P2,
            "rodas5" => Rodas5,
            "rodas5p" => Rodas5P,
            "rodas6p" => Rodas6P,
            "trbdf2" => TrBdf2,
            "kvaerno3" => Kvaerno3,
            "kvaerno4" => Kvaerno4,
            "kvaerno5" => Kvaerno5,
            "kencarp4" => KenCarp4,
            "kencarp5" => KenCarp5,
            "bdf" => Bdf,
            "radau5" => Radau5,
            "bs3" => Bs3,
            "dopri5" => Dopri5,
            "tsit5" => Tsit5,
            _ => return None,
        })
    }
}

/// Integrates `y` in place from `t0` to `t1`, in either direction.
pub fn integrate<P: OdeProblem>(
    method: Method,
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if let Some(stiff) = o.stiff
        && method.is_explicit()
    {
        return auto((method, stiff), p, y, t0, t1, o, cache, save);
    }
    match method {
        Method::Rosenbrock23 => rosenbrock::<Rosenbrock23, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas3P => rosenbrock::<Rodas3P, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas4 => rosenbrock::<Rodas4, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas4P => rosenbrock::<Rodas4P, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas4P2 => rosenbrock::<Rodas4P2, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas5 => rosenbrock::<Rodas5, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas5P => rosenbrock::<Rodas5P, P>(p, y, t0, t1, o, cache, save),
        Method::Rodas6P => rosenbrock::<Rodas6P, P>(p, y, t0, t1, o, cache, save),
        Method::Bdf => bdf(p, y, t0, t1, o, cache, save),
        Method::Bs3 => explicit::<Bs3, P>(p, y, t0, t1, o, cache, save),
        Method::Dopri5 => explicit::<Dopri5, P>(p, y, t0, t1, o, cache, save),
        Method::Tsit5 => explicit::<Tsit5, P>(p, y, t0, t1, o, cache, save),
        Method::TrBdf2 => dirk::<TrBdf2, P>(p, y, t0, t1, o, cache, save),
        Method::Kvaerno3 => dirk::<Kvaerno3, P>(p, y, t0, t1, o, cache, save),
        Method::Kvaerno4 => dirk::<Kvaerno4, P>(p, y, t0, t1, o, cache, save),
        Method::Kvaerno5 => dirk::<Kvaerno5, P>(p, y, t0, t1, o, cache, save),
        Method::KenCarp4 => dirk::<KenCarp4, P>(p, y, t0, t1, o, cache, save),
        Method::KenCarp5 => dirk::<KenCarp5, P>(p, y, t0, t1, o, cache, save),
        Method::Radau5 => radau(p, y, t0, t1, o, cache, save),
    }
}

#[cfg(test)]
#[path = "tests/stiff_tests.rs"]
mod tests;
