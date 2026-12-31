use super::*;

/// `y' = -y`, for many states, with a pattern that has every entry.
struct Wide {
    n: usize,
}

impl Problem for Wide {
    fn size(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        for i in 0..self.n {
            out[i] = -y[i];
        }
    }
}

#[test]
fn the_lu_is_planned_when_a_method_first_needs_it_and_once_for_a_batch() {
    let mut p = Wide { n: 20 };
    let mut w = Stiff::new(&p);
    let mut y = vec![1.0; 20];
    let o = Options::default();
    for method in [Method::Bs3, Method::Dopri5, Method::Tsit5] {
        assert_eq!(integrate(method, &mut p, &mut y, 0.0, 1.0, o, &mut w, &mut Saves::none()).status, Status::Success);
    }
    w.ready(Method::Tsit5);
    assert_eq!(w.linear.w.len(), 0);
    let system = |_| (Wide { n: 20 }, vec![1.0; 20]);
    let some = solve_batch(Method::Tsit5, 3, &system, 0.0, 1.0, o, &mut w, &[]);
    assert!(some.len() == 3 && w.linear.w.is_empty());
    // Threads copy the plan, so it has to be there before.
    let some = solve_batch(Method::Bdf, 3, &system, 0.0, 1.0, o, &mut w, &[]);
    assert!(some[2].report.status == Status::Success && w.linear.w.len() == 400);
    let mut fresh = Stiff::new(&p);
    assert_eq!(integrate(Method::Bdf, &mut p, &mut y, 0.0, 1.0, o, &mut fresh, &mut Saves::none()).status, Status::Success);
}
