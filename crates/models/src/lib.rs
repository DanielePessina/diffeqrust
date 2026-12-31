//! Models to solve: reaction networks from files, and well-known test problems.

mod classic;
mod expression;
mod foodweb;
mod many;
mod network;
mod small;

pub use classic::*;
pub use expression::*;
pub use foodweb::*;
pub use many::*;
pub use network::*;
pub use small::*;

/// The programs of `docs/rust.md`, which `cargo test` compiles and runs.
#[cfg(doctest)]
#[doc = include_str!("../../../docs/rust.md")]
struct RustPage;
