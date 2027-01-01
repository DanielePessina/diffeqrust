//! How a solution depends on the parameters and on its start: forwards in columns next to the state, and backwards over a tape.

pub(crate) mod along;
pub(crate) mod dirk_sens;
pub(crate) mod radau_sens;
pub(crate) mod rosenbrock_sens;
pub(crate) mod sens;
pub(crate) mod tape;
