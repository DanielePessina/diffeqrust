//! A fast solver for ODEs and DAEs.
//!
//! For a first read: `problem` says what a solver asks of a model, `solve` is the simplest solver, and `choose` picks the loop for a method. The
//! loops are in `methods`. They share `linear` and `stepping`, and `derivatives` has what they need for sensitivities.

mod batch;
mod choose;
mod derivatives;
mod linear;
mod methods;
mod options;
mod problem;
mod solve;
mod stepping;
#[cfg(test)]
#[path = "tests/models.rs"]
mod test_models;
mod vector;

// What a program needs: a model, a method, and somewhere to put the answers.
pub use batch::{Solved, Start, on_all_cores, solve_batch, solve_batch_with, solve_in_lanes, threads, use_lanes};
pub use choose::{Method, integrate};
pub use derivatives::tape::Tape;
pub use linear::turns::LinearSolver;
pub use methods::rosenbrock::Stiff;
pub use options::{Options, Report, Status};
pub use problem::{Crossing, Pattern, Problem};
pub use stepping::track::Saves;

// One method, chosen when the program is compiled.
pub use methods::bdf::bdf;
pub use methods::dirk::dirk;
pub use methods::dirk_tableaus::{Dirk, KenCarp4, KenCarp5, Kvaerno3, Kvaerno4, Kvaerno5, TrBdf2};
pub use methods::explicit::explicit;
pub use methods::radau::radau;
pub use methods::rosenbrock::rosenbrock;
pub use methods::rosenbrock_tableaus::{Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P, Rosenbrock, Rosenbrock23};
pub use methods::tableaus::{Bs3, Dopri5, Tableau, Tsit5};
pub use solve::{Work, solve};

// The files of the solver see all of each other.
pub(crate) use derivatives::{along::*, dirk_sens::*, radau_sens::*, rosenbrock_sens::*, sens::*, tape::*};
pub(crate) use linear::{gmres::*, systems::*, turns::*};
pub(crate) use lu::F64x4;
pub(crate) use methods::{bdf::*, dirk::*, lanes::*, rosenbrock::*};
pub(crate) use options::*;
pub(crate) use solve::*;
pub(crate) use stepping::{events::*, size::*, start::*, track::*};
pub(crate) use vector::*;
