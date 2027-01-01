//! The methods: one loop for each family, and their coefficients, which are data.

pub(crate) mod auto;
pub(crate) mod bdf;
pub(crate) mod dirk;
#[rustfmt::skip] // One line for each table.
pub(crate) mod dirk_tableaus;
pub(crate) mod explicit;
pub(crate) mod lanes;
pub(crate) mod radau;
pub(crate) mod rosenbrock;
#[rustfmt::skip] // One line for each table.
pub(crate) mod rosenbrock_tableaus;
#[rustfmt::skip] // One line for each table.
pub(crate) mod tableaus;
