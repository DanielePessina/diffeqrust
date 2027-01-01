//! Diagonally implicit Runge-Kutta methods as data. Generated: do not edit. The README says from what.
//!
//! The coefficients come from OrdinaryDiffEq.jl (MIT licence, SciML), and those of Kvaerno4 from Diffrax
//! (Apache-2.0 licence, P. Kidger). The generator checks the order conditions of both solutions of each
//! method, and that a step removes a component that is infinitely stiff.

/// An ESDIRK method: `M k_i = f(t + c_i h, y + h sum a_ij k_j)`, where `k_0` is the slope at the start of
/// the step, all other stages have `a_ii = gamma`, and the last stage is the new state.
pub trait Dirk {
    fn stages() -> usize;
    fn order() -> usize;
    /// Order of the solution that the error estimate compares with.
    fn embedded_order() -> usize;
    fn gamma() -> f64;
    /// `a_ij` with all its zeros, by rows.
    fn a(i: usize) -> f64;
    /// The error estimate is `h sum e_i k_i`.
    fn e(i: usize) -> f64;
    /// Where in the step each stage is evaluated. It can lie a little outside the step.
    fn at(i: usize) -> f64;
    /// Newton's method for `k_i` starts from `sum guess_ij k_j`.
    fn guess(i: usize) -> f64;
    /// Between steps, `x^2 (1 - x)^2 h sum middle_i k_i` is added to the cubic.
    fn middle(i: usize) -> f64;
    /// At which power of `h` the error between steps falls.
    fn dense_order() -> usize;
}

static TRBDF2_A: [f64; 9] = [0.0, 0.0, 0.0, 0.2928932188134524, 0.2928932188134524, 0.0, 0.3535533905932738, 0.3535533905932738, 0.2928932188134524];
static TRBDF2_E: [f64; 3] = [0.1380711874576984, -0.3333333333333333, 0.19526214587563495];
static TRBDF2_AT: [f64; 3] = [0.0, 0.5857864376269049, 1.0];
static TRBDF2_GUESS: [f64; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.7071067811865479, 1.707106781186548, 0.0];
static TRBDF2_MIDDLE: [f64; 3] = [0.0, 0.0, 0.0];

/// Bank and others 1985; Hosea and Shampine, Applied Numerical Mathematics 20 (1996), 21; 3 stages.
#[derive(Clone, Copy)]
pub struct TrBdf2;

impl Dirk for TrBdf2 {
    #[inline(always)] fn stages() -> usize { 3 }
    #[inline(always)] fn order() -> usize { 2 }
    #[inline(always)] fn embedded_order() -> usize { 3 }
    #[inline(always)] fn gamma() -> f64 { 0.2928932188134524 }
    #[inline(always)] fn a(i: usize) -> f64 { TRBDF2_A[i] }
    #[inline(always)] fn e(i: usize) -> f64 { TRBDF2_E[i] }
    #[inline(always)] fn at(i: usize) -> f64 { TRBDF2_AT[i] }
    #[inline(always)] fn guess(i: usize) -> f64 { TRBDF2_GUESS[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { TRBDF2_MIDDLE[i] }
    #[inline(always)] fn dense_order() -> usize { 2 }
}

static KVAERNO3_A: [f64; 16] = [0.0, 0.0, 0.0, 0.0, 0.4358665215, 0.4358665215, 0.0, 0.0, 0.490563388419108, 0.073570090080892, 0.4358665215, 0.0, 0.308809969973036, 1.490563388254106, -1.235239879727145, 0.4358665215];
static KVAERNO3_E: [f64; 4] = [0.181753418446072, -1.416993298173214, 1.671106401227145, -0.4358665215];
static KVAERNO3_AT: [f64; 4] = [0.0, 0.871733043, 1.0, 1.0];
static KVAERNO3_GUESS: [f64; 16] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.1471401801617841, 1.1471401801617835, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
static KVAERNO3_MIDDLE: [f64; 4] = [0.0, 0.0, 0.0, 0.0];

/// Kvaerno, BIT 44 (2004), 489; 4 stages.
#[derive(Clone, Copy)]
pub struct Kvaerno3;

impl Dirk for Kvaerno3 {
    #[inline(always)] fn stages() -> usize { 4 }
    #[inline(always)] fn order() -> usize { 3 }
    #[inline(always)] fn embedded_order() -> usize { 2 }
    #[inline(always)] fn gamma() -> f64 { 0.4358665215 }
    #[inline(always)] fn a(i: usize) -> f64 { KVAERNO3_A[i] }
    #[inline(always)] fn e(i: usize) -> f64 { KVAERNO3_E[i] }
    #[inline(always)] fn at(i: usize) -> f64 { KVAERNO3_AT[i] }
    #[inline(always)] fn guess(i: usize) -> f64 { KVAERNO3_GUESS[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { KVAERNO3_MIDDLE[i] }
    #[inline(always)] fn dense_order() -> usize { 3 }
}

static KVAERNO4_A: [f64; 25] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.5728160625, 0.5728160625, 0.0, 0.0, 0.0, 0.1672354620418996, -0.14294653686128725, 0.5728160625, 0.0, 0.0, 0.2626032902739782, -0.31190432741478535, 0.47648497464080786, 0.5728160625, 0.0, 0.19721654832102856, 0.1768437839066134, 0.8154421814035514, -0.7623185761311931, 0.5728160625];
static KVAERNO4_E: [f64; 5] = [-0.06538674195294966, 0.4887481113213987, 0.33895720676274355, -1.335134638631193, 0.5728160625];
static KVAERNO4_AT: [f64; 5] = [0.0, 1.145632125, 0.5971049876806123, 1.0, 1.0];
static KVAERNO4_GUESS: [f64; 25] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.4787986696160321, 0.5212013303839678, 0.0, 0.0, 0.0, -0.08577351254483512, 0.6411336764241284, 0.444639836120706, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
static KVAERNO4_MIDDLE: [f64; 5] = [0.0, 0.0, 0.0, 0.0, 0.0];

/// Kvaerno 2004, 5 stages.
#[derive(Clone, Copy)]
pub struct Kvaerno4;

impl Dirk for Kvaerno4 {
    #[inline(always)] fn stages() -> usize { 5 }
    #[inline(always)] fn order() -> usize { 4 }
    #[inline(always)] fn embedded_order() -> usize { 3 }
    #[inline(always)] fn gamma() -> f64 { 0.5728160625 }
    #[inline(always)] fn a(i: usize) -> f64 { KVAERNO4_A[i] }
    #[inline(always)] fn e(i: usize) -> f64 { KVAERNO4_E[i] }
    #[inline(always)] fn at(i: usize) -> f64 { KVAERNO4_AT[i] }
    #[inline(always)] fn guess(i: usize) -> f64 { KVAERNO4_GUESS[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { KVAERNO4_MIDDLE[i] }
    #[inline(always)] fn dense_order() -> usize { 4 }
}

static KVAERNO5_A: [f64; 49] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.26, 0.26, 0.0, 0.0, 0.0, 0.0, 0.0, 0.13, 0.8403332099679081, 0.26, 0.0, 0.0, 0.0, 0.0, 0.22371961478320504, 0.476755323197997, -0.06470895363112615, 0.26, 0.0, 0.0, 0.0, 0.16648564323248322, 0.1045001884159172, 0.03631482272098715, -0.13090704451073998, 0.26, 0.0, 0.0, 0.13855640231268224, 0.0, -0.04245337201752043, 0.02446657898003141, 0.6194303907248068, 0.26, 0.0, 0.13659751177640292, 0.0, -0.05496908796538376, -0.04118626728321046, 0.629933048990164, 0.06962479448202728, 0.26];
static KVAERNO5_E: [f64; 7] = [0.00195889053627933, 0.0, 0.01251571594786333, 0.06565284626324187, -0.01050265826535727, 0.1903752055179727, -0.26];
static KVAERNO5_AT: [f64; 7] = [0.0, 0.52, 1.230333209967908, 0.895765984350076, 0.436393609858648, 1.0, 1.0];
static KVAERNO5_GUESS: [f64; 49] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.3660254037844386, 2.366025403784439, 0.0, 0.0, 0.0, 0.0, 0.0, -0.19650552613122144, 0.8113579546496612, 0.3851475714815596, 0.0, 0.0, 0.0, 0.0, 0.18091552548372208, 0.6193960579739365, -0.19298492605163425, 0.3926733425939756, 0.0, 0.0, 0.0, -0.1208048944258846, 0.19725208014829843, 0.4222751843645979, 0.34641913539285274, 0.154858494520135, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
static KVAERNO5_MIDDLE: [f64; 7] = [-0.4573528146320194, 0.0, 1.1640216655617244, 0.2773379872719997, 1.23589373969432, -1.3484494668761262, -0.8714511110199078];

/// Kvaerno 2004, 7 stages.
#[derive(Clone, Copy)]
pub struct Kvaerno5;

impl Dirk for Kvaerno5 {
    #[inline(always)] fn stages() -> usize { 7 }
    #[inline(always)] fn order() -> usize { 5 }
    #[inline(always)] fn embedded_order() -> usize { 4 }
    #[inline(always)] fn gamma() -> f64 { 0.26 }
    #[inline(always)] fn a(i: usize) -> f64 { KVAERNO5_A[i] }
    #[inline(always)] fn e(i: usize) -> f64 { KVAERNO5_E[i] }
    #[inline(always)] fn at(i: usize) -> f64 { KVAERNO5_AT[i] }
    #[inline(always)] fn guess(i: usize) -> f64 { KVAERNO5_GUESS[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { KVAERNO5_MIDDLE[i] }
    #[inline(always)] fn dense_order() -> usize { 5 }
}

static KENCARP4_A: [f64; 36] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.137776, -0.055776, 0.25, 0.0, 0.0, 0.0, 0.14463686602698217, -0.22393190761334475, 0.4492950415863626, 0.25, 0.0, 0.0, 0.09825878328356477, -0.5915442428196704, 0.8101210538282996, 0.283164405707806, 0.25, 0.0, 0.15791629516167136, 0.0, 0.18675894052400077, 0.6805652953093346, -0.27524053099500667, 0.25];
static KENCARP4_E: [f64; 6] = [-0.0032044943984591762, 0.0, 0.0024462511366794577, 0.02148007591958727, -0.043946868068572426, 0.02322503541076487];
static KENCARP4_AT: [f64; 6] = [0.0, 0.5, 0.332, 0.62, 0.85, 1.0];
static KENCARP4_GUESS: [f64; 36] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.33599999999999997, 0.6639999999999999, 0.0, 0.0, 0.0, 0.0, 0.20819277108432896, 2.1257142857142934, -1.3339070567986238, 0.0, 0.0, 0.0, 0.5679653512962621, -0.11061567902666357, -1.9752244316683412, 2.517874759398744, 0.0, 0.0, 0.2999908854095925, -0.3543960462936968, -0.5778807557547734, 0.07995041341570608, 1.5523355032231716, 0.0];
static KENCARP4_MIDDLE: [f64; 6] = [-1.1562163071238518, 1.8551573905654837, 3.2147706743486557, -5.197442678655641, 0.37466012843569874, 0.9090707924296584];

/// Kennedy and Carpenter, Applied Numerical Mathematics 44 (2003), 139; the implicit part, 6 stages.
#[derive(Clone, Copy)]
pub struct KenCarp4;

impl Dirk for KenCarp4 {
    #[inline(always)] fn stages() -> usize { 6 }
    #[inline(always)] fn order() -> usize { 4 }
    #[inline(always)] fn embedded_order() -> usize { 3 }
    #[inline(always)] fn gamma() -> f64 { 0.25 }
    #[inline(always)] fn a(i: usize) -> f64 { KENCARP4_A[i] }
    #[inline(always)] fn e(i: usize) -> f64 { KENCARP4_E[i] }
    #[inline(always)] fn at(i: usize) -> f64 { KENCARP4_AT[i] }
    #[inline(always)] fn guess(i: usize) -> f64 { KENCARP4_GUESS[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { KENCARP4_MIDDLE[i] }
    #[inline(always)] fn dense_order() -> usize { 4 }
}

static KENCARP5_A: [f64; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.205, 0.205, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1025, -0.047570415551619845, 0.205, 0.0, 0.0, 0.0, 0.0, 0.0, 0.07389944079200692, 0.0, -0.08074895409950329, 0.205, 0.0, 0.0, 0.0, 0.0, 0.299218118308015, 0.0, 2.4638206661140414, -2.0480387844220567, 0.205, 0.0, 0.0, 0.0, 0.14689238442881303, 0.0, 0.11740332879881549, -0.221701968002454, -0.007593745225174481, 0.205, 0.0, 0.0, 0.17845729560319554, 0.0, 1.0197467452199207, -0.22154535039396367, -0.03612491620526532, -0.5455337742238872, 0.205, 0.0, -0.09554858675139874, 0.0, 0.0, 2.3386928037652464, -0.14043175608247527, -2.070587707956559, 0.7628752470251866, 0.205];
static KENCARP5_E: [f64; 8] = [-0.004028378053609986, 0.0, 0.0, 0.06847007623452847, -0.019716427003038314, -0.07364888848796769, 0.01669037539981169, 0.012233241910275841];
static KENCARP5_AT: [f64; 8] = [0.0, 0.41, 0.25992958444838016, 0.19815048669250362, 0.92, 0.24, 0.6, 1.0];
static KENCARP5_GUESS: [f64; 64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.36602540378443854, 0.633974596215561, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12280879294753613, -0.19895633079090436, 1.0761475378433678, 0.0, 0.0, 0.0, 0.0, 0.0, 3.964655420659125, 8.564050451989367, -4.966760876439466, -6.561944996209025, 0.0, 0.0, 0.0, 0.0, 0.11233632680646624, 0.33646046597330187, 0.3085966213144445, 0.27895044314733775, -0.03634385724154973, 0.0, 0.0, 0.0, -0.34973862856576077, 0.44810620183944583, 0.2513037375301694, 0.13833535385001583, 0.29509641618243204, 0.21689691916369802, 0.0, 0.0, 0.2707765880587778, -0.1590757633508597, -0.15897367720743616, -0.1061762551766886, 1.1975099913198248, -0.1453034434416457, 0.10124255979802754, 0.0];
static KENCARP5_MIDDLE: [f64; 8] = [-0.23393905289703554, 0.0, 1.9927821430038608, -16.778583226024935, 1.145428171638757, 18.54749097060342, -4.936721633479896, 0.26354262715583];

/// Kennedy and Carpenter 2003, the implicit part, 8 stages.
#[derive(Clone, Copy)]
pub struct KenCarp5;

impl Dirk for KenCarp5 {
    #[inline(always)] fn stages() -> usize { 8 }
    #[inline(always)] fn order() -> usize { 5 }
    #[inline(always)] fn embedded_order() -> usize { 4 }
    #[inline(always)] fn gamma() -> f64 { 0.205 }
    #[inline(always)] fn a(i: usize) -> f64 { KENCARP5_A[i] }
    #[inline(always)] fn e(i: usize) -> f64 { KENCARP5_E[i] }
    #[inline(always)] fn at(i: usize) -> f64 { KENCARP5_AT[i] }
    #[inline(always)] fn guess(i: usize) -> f64 { KENCARP5_GUESS[i] }
    #[inline(always)] fn middle(i: usize) -> f64 { KENCARP5_MIDDLE[i] }
    #[inline(always)] fn dense_order() -> usize { 5 }
}
