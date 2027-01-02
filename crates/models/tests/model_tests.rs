use bde::{Method, OdeProblem, SavedStates, SolverCache, SolverOptions, Status, integrate};
use models::{Brusselator, FoodWeb, Network, Robertson};

/// The model's own Jacobian against differences of its derivative.
fn check_jacobian(p: &mut impl OdeProblem, y: &[f64]) {
    let n = y.len();
    let g = p.jac_pattern();
    let mut jac = vec![0.0; g.rows.len()];
    assert!(p.jac(0.0, y, &mut jac));
    let mut x = y.to_vec();
    let mut up = vec![0.0; n];
    let mut down = vec![0.0; n];
    for j in 0..n {
        let d = 1e-5 * (1.0 + y[j].abs());
        x[j] = y[j] + d;
        p.rhs(0.0, &x, &mut up);
        x[j] = y[j] - d;
        p.rhs(0.0, &x, &mut down);
        x[j] = y[j];
        for e in g.starts[j]..g.starts[j + 1] {
            let i = g.rows[e];
            let slope = (up[i] - down[i]) / (2.0 * d);
            assert!((slope - jac[e]).abs() < 1e-6 * (1.0 + slope.abs()));
            up[i] = down[i];
        }
        // Nothing depends on `y[j]` outside of the pattern.
        assert_eq!(up, down);
    }
}

/// `(a - b) / (2 d)` is `c`.
fn check_difference(a: &[f64], b: &[f64], d: f64, c: &[f64]) {
    for e in 0..c.len() {
        assert!(((a[e] - b[e]) / (2.0 * d) - c[e]).abs() < 1e-8);
    }
}

/// The second derivatives against differences: a step along `k` changes `jac` by `hessian_product` and `param_jac` by `param_hessian_product`.
/// Only for models whose two patterns are the same as those of the first derivatives.
fn check_curves(p: &mut impl OdeProblem, y: &[f64], k: &[f64]) {
    let d = 1e-4;
    let up: Vec<f64> = y.iter().zip(k).map(|(y, k)| y + d * k).collect();
    let down: Vec<f64> = y.iter().zip(k).map(|(y, k)| y - d * k).collect();
    let room = |entries: usize| (vec![0.0; entries], vec![0.0; entries], vec![0.0; entries]);

    let (mut a, mut b, mut c) = room(p.jac_pattern().rows.len());
    assert!(p.jac(0.0, &up, &mut a) && p.jac(0.0, &down, &mut b) && p.hessian_product(0.0, y, k, 0.0, &mut c));
    check_difference(&a, &b, d, &c);

    let (mut a, mut b, mut c) = room(p.param_jac_pattern().rows.len());
    assert!(p.param_jac(0.0, &up, &mut a) && p.param_jac(0.0, &down, &mut b) && p.param_hessian_product(0.0, y, k, 0.0, &mut c));
    check_difference(&a, &b, d, &c);
}

const SMALL: &str = "\
begin parameters
 1 k 0.5 # Constant
 2 k2 k*4 # ConstantExpression
end parameters
begin species
 1 A() 3
 2 B() k2+1
 3 C() 0
 4 $D() 7
end species
begin reactions
 1 1,2 3 k # bind
 2 3 1,2 2*k2 #x
 3 1,1 2 k
 4 0 1 0.25
 5 3,4 4 k2
end reactions
";

#[test]
fn a_small_network_by_hand() {
    let mut w = Network::read(SMALL).unwrap();
    assert_eq!(w.start(), [3.0, 3.0, 0.0, 7.0]);
    let y = [3.0, 5.0, 2.0, 7.0];
    let mut out = [0.0; 4];
    w.rhs(0.0, &y, &mut out);
    // Rates: 7.5, 8, 4.5, 0.25, 28. D is held fixed.
    assert_eq!(out, [-7.5 + 8.0 - 9.0 + 0.25, -7.5 + 8.0 + 4.5, 7.5 - 8.0 - 28.0, 0.0]);
    check_jacobian(&mut w, &y);
    check_curves(&mut w, &y, &[0.3, -1.1, 0.7, 0.4]);
}

#[test]
fn jacobians_of_the_classic_problems() {
    check_jacobian(&mut Robertson, &[0.8, 1e-3, 0.2]);
    let mut b = Brusselator::new(4);
    let mut y = b.start();
    for (i, v) in y.iter_mut().enumerate() {
        *v += 0.1 * (i % 5) as f64;
    }
    check_jacobian(&mut b, &y);
}

#[test]
fn the_jacobian_of_the_food_web() {
    let mut p = FoodWeb::new(5);
    // Its numbers are of very different size, so near one that is easy to difference.
    let y: Vec<f64> = (0..p.n_states()).map(|i| 1.0 + 0.1 * (i % 7) as f64).collect();
    check_jacobian(&mut p, &y);
}

#[test]
fn the_food_web_against_scipy() {
    // By tools/foodweb_reference.py, where Radau and BDF agree to 4e-9; the published output of idaFoodWeb gives
    // the corners to four or five digits, and those agree. Prey and predators in the corner (0, 0), at a point near a
    // wall, and in the corner (1, 1).
    let times = [0.0, 1e-3, 1e-2, 1.0];
    #[rustfmt::skip]
    let exact = [
        10.0, 9.99989999059e4, 1.03182764886e1, 1.03186972836e5, 1.61887610442e2, 1.61889108396e6, 2.40190403276e2, 2.40191505234e6,
        10.0344599577, 1.00954746778e5, 5.90642815588, 5.96825128011e4, 1.03513446852e1, 1.04166575074e5, 2.63961173133e1, 2.64603038123e5,
        10.0, 9.99490018061e4, 1.08267818326e1, 1.08221872729e5, 1.97349297615e2, 1.97345633120e6, 2.70720884998e2, 2.70716890400e6,
    ];
    for (method, within) in [(Method::Bdf, 1e-4), (Method::Rodas5P, 1e-5), (Method::Rodas4P, 1e-5), (Method::Kvaerno5, 1e-5), (Method::Radau5, 1e-5)]
    {
        let mut p = FoodWeb::new(20);
        let mut cache = SolverCache::new(&p);
        let mut y = p.start();
        let mut saves = SavedStates::at(&times);
        let o = SolverOptions { rtol: 1e-7, atol: 1e-7.into(), ..Default::default() };
        let r = integrate(method, &mut p, &mut y, 0.0, 1.0, o, &mut cache, &mut saves);
        assert_eq!(r.status, Status::Success);
        for (at, point) in [(0, 0), (1, 27), (2, 399)] {
            for i in 0..8 {
                let found = saves.states[(i / 2) * 800 + 2 * point + i % 2];
                assert!((found / exact[8 * at + i] - 1.0).abs() < within, "{method:?}, point {point}, number {i}: {found}");
            }
        }
    }
}

/// The largest error of the food web at the saved `times`, as a multiple of the tolerance.
fn foodweb_error(method: Method, exact: &[f64], times: &[f64], rtol: f64) -> f64 {
    let found = foodweb_states(method, times, rtol);
    found.iter().zip(exact).fold(0.0, |most, (a, b)| most.max((a - b).abs() / (rtol * (1.0 + b.abs()))))
}

fn foodweb_states(method: Method, times: &[f64], rtol: f64) -> Vec<f64> {
    let mut p = FoodWeb::new(8);
    let mut y = p.start();
    let mut cache = SolverCache::new(&p);
    let mut saves = SavedStates::at(times);
    let o = SolverOptions { rtol, atol: rtol.into(), ..Default::default() };
    let r = integrate(method, &mut p, &mut y, 0.0, 0.01, o, &mut cache, &mut saves);
    assert_eq!(r.status, Status::Success);
    saves.states
}

#[test]
fn esdirk_in_a_dae_solves_the_constraints_of_every_stage_well_enough() {
    let times: Vec<f64> = (1..=20).map(|i| 0.0005 * i as f64).collect();
    let exact = foodweb_states(Method::Radau5, &times, 1e-10);
    // The geometric mean, as single errors go from 0.4 to 5.3. It is 1.0, and 2.9 if the speed of Newton's method is kept from stage to stage.
    let methods = [Method::Kvaerno3, Method::Kvaerno4, Method::Kvaerno5, Method::KenCarp4, Method::KenCarp5];
    let mut sum = 0.0;
    for method in methods {
        for rtol in [1e-3, 3e-4, 1e-4] {
            sum += foodweb_error(method, &exact, &times, rtol).ln();
        }
    }
    let mean = (sum / (3 * methods.len()) as f64).exp();
    assert!(mean < 1.7, "{mean}");
}
