//! A fast solver for ODEs and DAEs.

mod along;
mod batch;
mod bdf;
mod choose;
mod dirk;
mod dirk_sens;
#[rustfmt::skip] // One line for each table.
mod dirk_tableaus;
mod events;
mod explicit;
mod gmres;
mod lanes;
mod linear;
mod problem;
mod radau;
mod radau_sens;
mod rosenbrock;
mod rosenbrock_sens;
#[rustfmt::skip] // One line for each table.
mod rosenbrock_tableaus;
mod sens;
mod solve;
mod start;
#[rustfmt::skip] // One line for each table.
mod tableaus;
mod tape;
#[cfg(test)]
mod test_models;
mod track;
mod turns;
mod vector;

// What a program needs: a model, a method, and somewhere to put the answers.
pub use batch::{Solved, Start, on_all_cores, solve_batch, solve_batch_with, solve_in_lanes, threads, use_lanes};
pub use choose::{Method, integrate};
pub use problem::{Crossing, Pattern, Problem};
pub use rosenbrock::Stiff;
pub use solve::{Options, Report, Status};
pub use tape::Tape;
pub use track::Saves;
pub use turns::LinearSolver;

// One method, chosen when the program is compiled.
pub use bdf::bdf;
pub use dirk::dirk;
pub use dirk_tableaus::{Dirk, KenCarp4, KenCarp5, Kvaerno3, Kvaerno4, Kvaerno5, TrBdf2};
pub use explicit::explicit;
pub use radau::radau;
pub use rosenbrock::rosenbrock;
pub use rosenbrock_tableaus::{Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P, Rosenbrock, Rosenbrock23};
pub use solve::{Work, solve};
pub use tableaus::{Bs3, Dopri5, Tableau, Tsit5};

// The files of the solver see all of each other.
pub(crate) use along::*;
pub(crate) use bdf::*;
pub(crate) use dirk::*;
pub(crate) use dirk_sens::*;
pub(crate) use events::*;
pub(crate) use gmres::*;
pub(crate) use lanes::*;
pub(crate) use linear::*;
pub(crate) use lu::F64x4;
pub(crate) use radau_sens::*;
pub(crate) use rosenbrock::*;
pub(crate) use rosenbrock_sens::*;
pub(crate) use sens::*;
pub(crate) use solve::*;
pub(crate) use start::*;
pub(crate) use tape::*;
pub(crate) use track::*;
pub(crate) use turns::*;
pub(crate) use vector::*;
