//! Sparse LU: ordering, plan, factorisation, and batches of four matrices.

mod batch;
mod complex;
mod dissect;
mod factor;
mod kernels;
mod library;
mod many;
mod order;
mod plan;
mod rng;
mod simd;
mod tiny;
mod transpose;

pub use batch::{BatchedLuFactors, LANES};
pub use complex::ComplexLuFactors;
pub use dissect::{best_order, nested_dissection};
pub use factor::LuFactors;
pub use library::{FullBlocks, Library};
pub use many::Row;
pub use order::minimum_degree;
pub use plan::{SymbolicLu, plan};
pub use simd::F64x4;
