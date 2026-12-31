//! Explicit Runge-Kutta methods as data. Generated: do not edit. The README says from what.
//!
//! Adaptive coefficients come from Diffrax (Apache-2.0, Patrick Kidger and contributors), whose
//! source cites the original paper for each method.

/// A method is a type, so the solver is compiled once per method with its coefficients known.
pub trait Tableau {
    fn stages() -> usize;
    fn order() -> usize;
    /// Order of the embedded solution; 0 means the method has no error estimate.
    fn embedded_order() -> usize;
    /// The last stage is `f(t + h, y_new)` and starts the next step.
    fn fsal() -> bool;
    /// Strictly lower triangle, packed by row: stage `i` starts at `i * (i - 1) / 2`.
    fn a(i: usize) -> f64;
    fn b(i: usize) -> f64;
    /// `b - b_embedded`, so `h * sum(e_i * k_i)` is the error estimate.
    fn e(i: usize) -> f64;
    fn c(i: usize) -> f64;
    /// Between steps, `x^2 (1 - x)^2 h sum middle_i k_i` is added to the cubic through both states and slopes. Only for FSAL methods.
    fn middle(i: usize) -> f64;
}

static EULER_A: [f64; 1] = [0.0];
static EULER_B: [f64; 1] = [1.0];
static EULER_E: [f64; 1] = [0.0];
static EULER_C: [f64; 1] = [0.0];
static EULER_MIDDLE: [f64; 1] = [0.0];

/// Forward Euler, 1 stage.
#[derive(Clone, Copy)]
pub struct Euler;

impl Tableau for Euler {
    #[inline(always)] fn stages() -> usize { 1 }
    #[inline(always)] fn order() -> usize { 1 }
    #[inline(always)] fn embedded_order() -> usize { 0 }
    #[inline(always)] fn fsal() -> bool { false }
    #[inline(always)] fn a(i: usize) -> f64 { EULER_A[i] }
    #[inline(always)] fn b(i: usize) -> f64 { EULER_B[i] }
    #[inline(always)] fn e(i: usize) -> f64 { EULER_E[i] }
    #[inline(always)] fn c(i: usize) -> f64 { EULER_C[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { EULER_MIDDLE[i] }
}

static HEUN_A: [f64; 1] = [1.0];
static HEUN_B: [f64; 2] = [0.5, 0.5];
static HEUN_E: [f64; 2] = [0.0, 0.0];
static HEUN_C: [f64; 2] = [0.0, 1.0];
static HEUN_MIDDLE: [f64; 2] = [0.0, 0.0];

/// Heun (explicit trapezoid), 2 stages.
#[derive(Clone, Copy)]
pub struct Heun;

impl Tableau for Heun {
    #[inline(always)] fn stages() -> usize { 2 }
    #[inline(always)] fn order() -> usize { 2 }
    #[inline(always)] fn embedded_order() -> usize { 0 }
    #[inline(always)] fn fsal() -> bool { false }
    #[inline(always)] fn a(i: usize) -> f64 { HEUN_A[i] }
    #[inline(always)] fn b(i: usize) -> f64 { HEUN_B[i] }
    #[inline(always)] fn e(i: usize) -> f64 { HEUN_E[i] }
    #[inline(always)] fn c(i: usize) -> f64 { HEUN_C[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { HEUN_MIDDLE[i] }
}

static RK4_A: [f64; 6] = [0.5, 0.0, 0.5, 0.0, 0.0, 1.0];
static RK4_B: [f64; 4] = [0.16666666666666666, 0.3333333333333333, 0.3333333333333333, 0.16666666666666666];
static RK4_E: [f64; 4] = [0.0, 0.0, 0.0, 0.0];
static RK4_C: [f64; 4] = [0.0, 0.5, 0.5, 1.0];
static RK4_MIDDLE: [f64; 4] = [0.0, 0.0, 0.0, 0.0];

/// Classic fourth-order Runge-Kutta, 4 stages.
#[derive(Clone, Copy)]
pub struct Rk4;

impl Tableau for Rk4 {
    #[inline(always)] fn stages() -> usize { 4 }
    #[inline(always)] fn order() -> usize { 4 }
    #[inline(always)] fn embedded_order() -> usize { 0 }
    #[inline(always)] fn fsal() -> bool { false }
    #[inline(always)] fn a(i: usize) -> f64 { RK4_A[i] }
    #[inline(always)] fn b(i: usize) -> f64 { RK4_B[i] }
    #[inline(always)] fn e(i: usize) -> f64 { RK4_E[i] }
    #[inline(always)] fn c(i: usize) -> f64 { RK4_C[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { RK4_MIDDLE[i] }
}

static BS3_A: [f64; 6] = [0.5, 0.0, 0.75, 0.2222222222222222, 0.3333333333333333, 0.4444444444444444];
static BS3_B: [f64; 4] = [0.2222222222222222, 0.3333333333333333, 0.4444444444444444, 0.0];
static BS3_E: [f64; 4] = [-0.06944444444444448, 0.08333333333333331, 0.1111111111111111, -0.125];
static BS3_C: [f64; 4] = [0.0, 0.5, 0.75, 1.0];
static BS3_MIDDLE: [f64; 4] = [0.0, 0.0, 0.0, 0.0];

/// Bogacki-Shampine 3(2), 4 stages, FSAL.
#[derive(Clone, Copy)]
pub struct Bs3;

impl Tableau for Bs3 {
    #[inline(always)] fn stages() -> usize { 4 }
    #[inline(always)] fn order() -> usize { 3 }
    #[inline(always)] fn embedded_order() -> usize { 2 }
    #[inline(always)] fn fsal() -> bool { true }
    #[inline(always)] fn a(i: usize) -> f64 { BS3_A[i] }
    #[inline(always)] fn b(i: usize) -> f64 { BS3_B[i] }
    #[inline(always)] fn e(i: usize) -> f64 { BS3_E[i] }
    #[inline(always)] fn c(i: usize) -> f64 { BS3_C[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { BS3_MIDDLE[i] }
}

static DOPRI5_A: [f64; 21] = [0.2, 0.075, 0.225, 0.9777777777777777, -3.7333333333333334, 3.5555555555555554, 2.9525986892242035, -11.595793324188385, 9.822892851699436, -0.2908093278463649, 2.8462752525252526, -10.757575757575758, 8.906422717743473, 0.2784090909090909, -0.2735313036020583, 0.09114583333333333, 0.0, 0.44923629829290207, 0.6510416666666666, -0.322376179245283, 0.13095238095238096];
static DOPRI5_B: [f64; 7] = [0.09114583333333333, 0.0, 0.44923629829290207, 0.6510416666666666, -0.322376179245283, 0.13095238095238096, 0.0];
static DOPRI5_E: [f64; 7] = [0.0008217592592592582, 0.0, -0.002835180193670739, 0.024652777777777746, -0.03390919811320753, 0.02793650793650794, -0.016666666666666666];
static DOPRI5_C: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 0.8888888888888888, 1.0, 1.0];
static DOPRI5_MIDDLE: [f64; 7] = [-1.1270175653862835, 0.0, 2.675424484351598, -5.685526961588503, 3.5219323679207912, -1.7672812570757455, 2.382468931778144];

/// Dormand-Prince 5(4), 7 stages, FSAL.
#[derive(Clone, Copy)]
pub struct Dopri5;

impl Tableau for Dopri5 {
    #[inline(always)] fn stages() -> usize { 7 }
    #[inline(always)] fn order() -> usize { 5 }
    #[inline(always)] fn embedded_order() -> usize { 4 }
    #[inline(always)] fn fsal() -> bool { true }
    #[inline(always)] fn a(i: usize) -> f64 { DOPRI5_A[i] }
    #[inline(always)] fn b(i: usize) -> f64 { DOPRI5_B[i] }
    #[inline(always)] fn e(i: usize) -> f64 { DOPRI5_E[i] }
    #[inline(always)] fn c(i: usize) -> f64 { DOPRI5_C[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { DOPRI5_MIDDLE[i] }
}

static TSIT5_A: [f64; 21] = [0.161, -0.008480655492356989, 0.335480655492357, 2.8971530571054935, -6.359448489975075, 4.3622954328695815, 5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525, 5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.028269050394068383, 0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774];
static TSIT5_B: [f64; 7] = [0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774, 0.0];
static TSIT5_E: [f64; 7] = [0.0017800110522257773, 0.0008164344596567463, -0.007880878010261994, 0.1447110071732629, -0.5823571654525552, 0.45808210592918686, -0.015151515151515152];
static TSIT5_C: [f64; 7] = [0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0];
static TSIT5_MIDDLE: [f64; 7] = [-1.0530884977290216, 0.1017, 2.490627285651253, -16.548102889244902, 47.37952196281928, -34.87065786149661, 2.5];

/// Tsitouras 5(4), 7 stages, FSAL.
#[derive(Clone, Copy)]
pub struct Tsit5;

impl Tableau for Tsit5 {
    #[inline(always)] fn stages() -> usize { 7 }
    #[inline(always)] fn order() -> usize { 5 }
    #[inline(always)] fn embedded_order() -> usize { 4 }
    #[inline(always)] fn fsal() -> bool { true }
    #[inline(always)] fn a(i: usize) -> f64 { TSIT5_A[i] }
    #[inline(always)] fn b(i: usize) -> f64 { TSIT5_B[i] }
    #[inline(always)] fn e(i: usize) -> f64 { TSIT5_E[i] }
    #[inline(always)] fn c(i: usize) -> f64 { TSIT5_C[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { TSIT5_MIDDLE[i] }
}
