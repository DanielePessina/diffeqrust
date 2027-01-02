//! The interface as C sees it, for `y' = -p y`, whose solution is an exponential.

use super::*;
use crate::border::{Packed, bde_last_trap_code, bde_last_trap_msg};
use crate::places::UNSOLVED;
use crate::prepared::*;
use std::ffi::CStr;
use std::ptr::{null, null_mut};

unsafe extern "C" fn decay(_: f64, y: *const f64, n: usize, out: *mut f64, _: usize, _: *mut c_void) {
    for i in 0..n {
        // SAFETY: both arrays have `n` numbers.
        unsafe { *out.add(i) = -*y.add(i) };
    }
}

/// Counts its calls in `ctx`, and adds 1 to the state. Never ends the solve.
unsafe extern "C" fn dose(_: u64, _: f64, y: *mut f64, _: usize, ctx: *mut c_void) -> i32 {
    // SAFETY: the tests give a state and a `u64`.
    unsafe {
        *y += 1.0;
        *ctx.cast::<u64>() += 1;
    }
    1
}

struct Out {
    code: i32,
    y: f64,
    saved: [f64; 2],
    end: f64,
    counters: [usize; COUNTERS],
    doses: u64,
}

/// From 1 at 0 to 2, with saves at 1 and 2, and a dose at each of `stops`.
fn solve(method: &str, f: Option<Fill>, stops: &[f64]) -> Out {
    let mut o = Out { code: -1, y: 1.0, saved: [f64::NAN; 2], end: f64::NAN, counters: [0; COUNTERS], doses: 0 };
    let (nothing, times) = (null::<usize>(), [1.0, 2.0]);
    // SAFETY: every length is that of its array.
    o.code = unsafe {
        #[rustfmt::skip]
        let code = bde_solve(
            method.as_ptr(), method.len(), f, None, None, Some(dose), (&raw mut o.doses).cast(),
            nothing, 0, nothing, 0, null(), 0, null(), 0, stops.as_ptr(), stops.len(),
            &mut o.y, 1, 0.0, 2.0, 1e-8, 1e-10, null(), 0, 0.0, 10_000, 5, -1, 0.0, 1, 0, 0.0, 0.0, 0.0, 0, 0, null(), 0,
            times.as_ptr(), 2, o.saved.as_mut_ptr(), 2, &mut o.end, 1, o.counters.as_mut_ptr(), COUNTERS,
        );
        code
    };
    o
}

fn trap() -> (i32, String) {
    // SAFETY: the message is a text that ends with a zero, and stays until the next call.
    (bde_last_trap_code(), unsafe { CStr::from_ptr(bde_last_trap_msg()) }.to_string_lossy().into_owned())
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "{a} is not {b}");
}

#[test]
fn exponential_decay() {
    for method in ["tsit5", "rodas5p", "bdf"] {
        let o = solve(method, Some(decay), &[]);
        assert_eq!((o.code, trap()), (0, (0, String::new())), "{method}");
        assert_eq!((o.end, o.saved[1], o.counters[5]), (2.0, o.y, 2));
        close(o.saved[0], (-1.0_f64).exp());
        close(o.y, (-2.0_f64).exp());
    }
}

#[test]
fn each_stop_is_answered_once() {
    let o = solve("rodas5p", Some(decay), &[0.5, 0.5, 1.5]);
    assert_eq!((o.code, o.doses), (0, 3));
    close(o.y, (-2.0_f64).exp() + 2.0 * (-1.5_f64).exp() + (-0.5_f64).exp());
}

#[test]
fn an_unknown_method_is_a_trap() {
    solve("euler", Some(decay), &[]);
    assert_eq!(trap(), (1, "no such method".into()));
}

#[test]
fn a_panic_becomes_a_trap() {
    // Without an equation, the first evaluation panics.
    assert_eq!(solve("tsit5", None, &[]).code, 0);
    assert_eq!(trap(), (1, "the model does not have this function".into()));
    // A trap belongs to its thread, and the next good call forgets it.
    assert_eq!(std::thread::spawn(trap).join().unwrap().0, 0);
    solve("tsit5", Some(decay), &[]);
    assert_eq!(trap(), (0, String::new()));
}

#[test]
fn a_panic_message_reaches_c() {
    assert_eq!(guard(|| -> i32 { panic!("place {} is\0wrong", 3) }), 0);
    assert_eq!(trap(), (1, "place 3 is wrong".into()));
    assert_eq!(guard(|| 7), 7);
    assert_eq!(trap().0, 0);
}

#[test]
fn an_array_at_a_wrong_address_is_a_trap() {
    // SAFETY: null is allowed.
    assert_eq!(guard(|| unsafe { slice::<f64>(null(), 0) }.len() + 1), 1);
    // SAFETY: the same.
    guard(|| unsafe { slice::<f64>(null(), 3) }.len());
    assert_eq!(trap(), (1, "an array of 3 values is at address 0".into()));
    // SAFETY: the address is refused before anything reads there.
    guard(|| unsafe { slice::<f64>(std::ptr::without_provenance(4), 3) }.len());
    assert_eq!(trap(), (1, "an array of 3 values is not aligned".into()));
}

// A prepared model with one state and one parameter: x is t, y, p, and the amount of a jump.

pub(crate) unsafe extern "C" fn rate(out: *mut f64, x: *const f64, _: *mut c_void) {
    // SAFETY: `x` has four numbers, and `out` one.
    unsafe { *out = -*x.add(2) * *x.add(1) };
}
pub(crate) unsafe extern "C" fn minus_p(out: *mut f64, x: *const f64, _: *mut c_void) {
    // SAFETY: the same.
    unsafe { *out = -*x.add(2) };
}
pub(crate) unsafe extern "C" fn minus_y(out: *mut f64, x: *const f64, _: *mut c_void) {
    // SAFETY: the same.
    unsafe { *out = -*x.add(1) };
}
/// The state after a jump.
pub(crate) unsafe extern "C" fn more(out: *mut f64, x: *const f64, _: *mut c_void) {
    // SAFETY: the same.
    unsafe { *out = *x.add(1) + *x.add(3) };
}
pub(crate) unsafe extern "C" fn one(out: *mut f64, _: *const f64, _: *mut c_void) {
    // SAFETY: the same.
    unsafe { *out = 1.0 };
}
unsafe extern "C" fn zero(out: *mut f64, _: *const f64, _: *mut c_void) {
    // SAFETY: the same.
    unsafe { *out = 0.0 };
}

/// The address of each function, and 0 for its data. As Python gives them.
pub(crate) fn addresses(functions: &[Option<Packed>]) -> Vec<usize> {
    functions.iter().flat_map(|f| [f.map_or(0, |f| f as usize), 0]).collect()
}

/// `y' = -p y` with one jump, which adds its amount.
pub(crate) fn decaying() -> u64 {
    let functions = addresses(&[Some(rate), Some(minus_p), None, None, Some(more)]);
    let (starts, rows) = ([0, 1], [0]);
    // SAFETY: every length is that of its array.
    unsafe {
        #[rustfmt::skip]
        let handle = bde_model_new(
            1, 0.0, starts.as_ptr(), 2, rows.as_ptr(), 1, null(), 0, functions.as_ptr().cast(), functions.len(),
            null(), 0, null(), 0, null(), 0, null(), 0,
        );
        handle
    }
}

struct Many {
    y: Vec<f64>,
    states: Vec<f64>,
    codes: Vec<i32>,
    counters: Vec<usize>,
    recorded: Vec<u64>,
}

/// One solve from 1 at 0 to 1 for each of `p`, with a jump by 1 at 0.5. Recorded: for the derivatives by `p` and by the amount.
fn solve_all(handle: u64, p: &[f64], record: bool) -> Many {
    solve_with(handle, p, record, &vec![0; p.len()])
}

/// The same with other jumps than number 0.
fn solve_with(handle: u64, p: &[f64], record: bool, jumps: &[usize]) -> Many {
    let count = p.len();
    let mut m = Many {
        y: vec![1.0; count],
        states: vec![7.0; count],
        codes: vec![-1; count],
        counters: vec![0; COUNTERS * count],
        recorded: vec![0; if record { count } else { 0 }],
    };
    let columns = if record { 2 } else { 0 };
    let (starts, which, ones) = ([0, 1, 1], [0], vec![1.0; 2 * count]);
    let plan_at: Vec<usize> = (0..=count).collect();
    let (stops, none, by_amount) = (vec![0.5; count], vec![usize::MAX; count], vec![if record { 1 } else { usize::MAX }; count]);
    let (zeros, saves) = (vec![0.0; count], vec![1_usize; count]);
    let mut ends = vec![0.0; count];
    let method = "bdf";
    // SAFETY: every length is that of its array.
    unsafe {
        #[rustfmt::skip]
        bde_model_solve(
            handle, method.as_ptr(), method.len(), p.as_ptr(), count,
            starts.as_ptr(), columns + 1, which.as_ptr(), columns / 2, ones.as_ptr(), count * columns / 2, ones.as_ptr(), count * columns,
            plan_at.as_ptr(), count + 1, stops.as_ptr(), count, jumps.as_ptr(), count, ones.as_ptr(), count, none.as_ptr(), count, by_amount.as_ptr(), count,
            m.y.as_mut_ptr(), count, zeros.as_ptr(), count, ones.as_ptr(), count,
            1e-9, 1e-11, null(), 0, 0.0, 10_000, 5, -1, 0.0, 1, 0, 0.0, 0.0, 0.0, 0, 0, null(), 0,
            saves.as_ptr(), count, ones.as_ptr(), count, m.states.as_mut_ptr(), count, ends.as_mut_ptr(), count,
            m.counters.as_mut_ptr(), COUNTERS * count, m.codes.as_mut_ptr(), count, m.recorded.as_mut_ptr(), m.recorded.len(),
        );
    }
    m
}

#[test]
fn a_prepared_model_solves_one_and_many() {
    let handle = decaying();
    for p in [vec![1.0], vec![0.5, 1.0, 2.0, 3.0, 4.0]] {
        let m = solve_all(handle, &p, false);
        assert_eq!(trap(), (0, String::new()));
        for (i, p) in p.iter().enumerate() {
            assert_eq!((m.codes[i], m.counters[COUNTERS * i + 5], m.counters[COUNTERS * i + 7]), (0, 1, 1));
            close(m.y[i], (-p).exp() + (-p / 2.0).exp());
        }
        let (mut which, mut at) = (vec![9; p.len()], vec![0.0; p.len()]);
        // SAFETY: every length is that of its array.
        unsafe { bde_model_jumps(handle, which.as_mut_ptr(), which.len(), at.as_mut_ptr(), at.len()) };
        assert_eq!((which, at), (vec![0; p.len()], vec![0.5; p.len()]));
    }
    assert_eq!(bde_model_free(handle), 1);
}

#[test]
fn states_that_a_solve_did_not_come_to_are_nan() {
    let handle = decaying();
    let m = solve_all(handle, &[1.0, f64::NAN, 2.0], false);
    assert_eq!(m.codes.iter().map(|&code| code == 0).collect::<Vec<_>>(), [true, false, true]);
    assert!(m.states[0] == m.y[0] && m.states[1].is_nan() && m.states[2] == m.y[2]);
    assert_eq!(bde_model_free(handle), 1);
}

#[test]
fn after_a_panic_no_place_looks_like_a_result() {
    let handle = decaying();
    for count in [1, 40] {
        // One solve makes a jump that the model does not have.
        let wrong = count / 2;
        let jumps: Vec<usize> = (0..count).map(|i| if i == wrong { 9 } else { 0 }).collect();
        let m = solve_with(handle, &vec![1.0; count], false, &jumps);
        assert!(trap().0 == 1 && trap().1.contains("out of bounds"));
        for i in 0..count {
            let (code, y, state) = (m.codes[i], m.y[i], m.states[i]);
            assert!(
                if code == 0 { i != wrong && y == state && y < 1.0 } else { code == UNSOLVED && y.is_nan() && state.is_nan() },
                "{i}: {code} {y} {state}"
            );
        }
        assert_eq!(m.codes[wrong], UNSOLVED);
    }
    // The next solve is as always.
    assert_eq!((solve_all(handle, &[1.0], false).codes, trap().0), (vec![0], 0));
    assert_eq!(bde_model_free(handle), 1);
}

#[test]
fn the_way_back_goes_through_a_jump() {
    let handle = decaying();
    // df/dp; the conditions, of which there are none; the state after the jump; its delay; and by its amount.
    let functions = addresses(&[Some(minus_y), None, None, None, Some(zero), Some(one), None, None, Some(one)]);
    let starts = [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    let rows = [0, 0];
    // SAFETY: every length is that of its array.
    unsafe { bde_model_slopes(handle, 1, functions.as_ptr().cast(), functions.len(), starts.as_ptr(), starts.len(), rows.as_ptr(), rows.len()) };
    assert_eq!(trap(), (0, String::new()));

    let p = [1.0_f64, 2.0];
    let m = solve_all(handle, &p, true);
    assert_eq!((trap().0, &m.codes), (0, &vec![0, 0]));
    assert!(m.recorded.iter().all(|&r| r != 0));
    let (mut first, mut gradient, mut codes) = ([0.0; 5], [0.0; 10], [9; 5]);
    // SAFETY: every length is that of its array.
    let mut back = |recorded: &[u64], weights: &[f64]| unsafe {
        bde_model_back(
            handle,
            null(),
            0,
            recorded.as_ptr(),
            5,
            weights.as_ptr(),
            5,
            first.as_mut_ptr(),
            5,
            gradient.as_mut_ptr(),
            10,
            codes.as_mut_ptr(),
            5,
        );
    };
    // The solves come several times, each time with a weight of its own.
    let (which, weights) = ([0, 1, 1, 0, 1], [1.0, 1.0, -2.0, 3.0, 0.0]);
    back(&which.map(|i: usize| m.recorded[i]), &weights);
    assert_eq!((trap(), codes), ((0, String::new()), [0; 5]));
    for (k, (i, by)) in which.into_iter().zip(weights).enumerate() {
        let (whole, half) = ((-p[i]).exp(), (-p[i] / 2.0).exp());
        close(first[k], by * whole);
        close(gradient[2 * k], -by * (whole + half / 2.0));
        close(gradient[2 * k + 1], by * half);
    }
    assert_eq!((bde_recorded_free(m.recorded[0]), bde_recorded_free(m.recorded[0]), bde_model_free(m.recorded[1])), (1, 0, 0));
    assert_eq!((bde_recorded_free(m.recorded[1]), bde_model_free(handle)), (1, 1));
}

#[test]
fn a_wrong_handle_is_a_trap() {
    // SAFETY: an array without values may be anywhere.
    let ask = |handle| unsafe { bde_model_jumps(handle, null_mut(), 0, null_mut(), 0) };
    ask(u64::MAX);
    assert_eq!(trap(), (1, "no such handle, or it was freed".into()));
    // Freeing leaves the message, as Python may do that before it asks.
    assert_eq!((bde_model_free(u64::MAX), trap().0), (0, 1));
}

#[test]
fn handles_are_checked() {
    let all = handles::Handles::new();
    let handle = all.add(1);
    let busy = "this handle is in use";
    all.with(handle, |v| {
        *v = 2;
        assert!(!all.free(handle));
        guard(|| all.with(handle, |_| ()));
        assert_eq!(trap(), (1, busy.into()));
    });
    // The value is back after a panic too.
    guard(|| all.with(handle, |_| -> () { panic!("fault") }));
    assert_eq!(trap(), (1, "fault".into()));
    assert_eq!(all.with(handle, |v| *v), 2);
    assert_eq!((all.free(handle), all.free(handle)), (true, false));
    guard(|| all.with(handle, |_| ()));
    assert_eq!(trap(), (1, "no such handle, or it was freed".into()));
}
