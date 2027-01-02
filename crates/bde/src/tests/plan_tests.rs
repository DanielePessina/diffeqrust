use super::*;
use crate::batch::solve_batch;
use crate::choose::{Method, integrate};
use crate::methods::rosenbrock::SolverCache;
use crate::options::Status;
use crate::stepping::track::SavedStates;
use crate::test_models::Quiet;

#[test]
fn the_lu_is_planned_when_a_method_first_needs_it_and_once_for_a_batch() {
    let mut p = Quiet { p: -1.0 };
    let mut cache = SolverCache::new(&p);
    let o = SolverOptions::default();
    for method in [Method::Bs3, Method::Dopri5, Method::Tsit5] {
        assert_eq!(integrate(method, &mut p, &mut [1.0], 0.0, 1.0, o, &mut cache, &mut SavedStates::none()).status, Status::Success);
    }
    let system = |_| (Quiet { p: -1.0 }, vec![1.0]);
    let some = solve_batch(Method::Tsit5, 3, &system, 0.0, 1.0, o, &mut cache, &[]);
    assert!(some.len() == 3 && cache.linear.matrix.is_empty());
    // Threads copy the plan, so it has to be there before.
    let some = solve_batch(Method::Bdf, 3, &system, 0.0, 1.0, o, &mut cache, &[]);
    assert!(some[2].report.status == Status::Success && cache.linear.matrix.len() == 1);
}
