use super::*;
use crate::batch::solve_batch;
use crate::choose::{Method, integrate};
use crate::methods::rosenbrock::Stiff;
use crate::options::Status;
use crate::stepping::track::Saves;
use crate::test_models::Quiet;

#[test]
fn the_lu_is_planned_when_a_method_first_needs_it_and_once_for_a_batch() {
    let mut p = Quiet { p: -1.0 };
    let mut w = Stiff::new(&p);
    let o = Options::default();
    for method in [Method::Bs3, Method::Dopri5, Method::Tsit5] {
        assert_eq!(integrate(method, &mut p, &mut [1.0], 0.0, 1.0, o, &mut w, &mut Saves::none()).status, Status::Success);
    }
    let system = |_| (Quiet { p: -1.0 }, vec![1.0]);
    let some = solve_batch(Method::Tsit5, 3, &system, 0.0, 1.0, o, &mut w, &[]);
    assert!(some.len() == 3 && w.linear.w.is_empty());
    // Threads copy the plan, so it has to be there before.
    let some = solve_batch(Method::Bdf, 3, &system, 0.0, 1.0, o, &mut w, &[]);
    assert!(some[2].report.status == Status::Success && w.linear.w.len() == 1);
}
