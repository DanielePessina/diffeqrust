//! The border with C: its arrays and functions as those of Rust, and faults that must not cross it.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

#[cfg(not(target_pointer_width = "64"))]
compile_error!("the C interface has u64 for places and counts, and this code reads them as usize");

/// `void f(double t, const double *y, size_t n, double *out, size_t m, void *ctx)`: puts numbers in `out`.
pub type Fill = unsafe extern "C" fn(f64, *const f64, usize, *mut f64, usize, *mut c_void);
/// `int32_t f(uint64_t i, double t, double *y, size_t n, void *ctx)`: may change `y`.
pub type Answer = unsafe extern "C" fn(u64, f64, *mut f64, usize, *mut c_void) -> i32;
/// The form of SymEngine's functions: `void f(double *out, const double *x, void *data)`.
pub type Packed = unsafe extern "C" fn(*mut f64, *const f64, *mut c_void);

/// The address of a function, and of its data. Zero: there is none. C gives them as pairs of `uint64_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Code {
    f: Option<Packed>,
    /// An address as a number, so that threads can share it. The data only gets read.
    pub data: usize,
}

impl Code {
    pub const NONE: Code = Code { f: None, data: 0 };

    pub fn exists(&self) -> bool {
        self.f.is_some()
    }

    pub fn call(&self, x: &[f64], out: &mut [f64]) {
        // Code without formulas writes one zero, and here is no room for it.
        if out.is_empty() {
            return;
        }
        let f = self.f.expect("the model does not have this function");
        // SAFETY: who made the model promises that `f` reads at most the numbers in `x` and writes at most those in `out`, with this data.
        unsafe { f(out.as_mut_ptr(), x.as_ptr(), std::ptr::with_exposed_provenance_mut(self.data)) }
    }
}

/// NumPy can also have arrays at addresses that do not fit their type. Rust may not read those as a slice.
fn check<T>(at: *const T, len: usize) {
    assert!(!at.is_null(), "an array of {len} values is at address 0");
    assert!(at.is_aligned(), "an array of {len} values is not aligned");
}

/// An array from C. The pointer may be anything if there are no numbers.
///
/// # Safety
/// `at` is null, or has `len` values that nobody changes during `'a`.
pub unsafe fn slice<'a, T>(at: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        return &[];
    }
    check(at, len);
    // SAFETY: the caller promises the values, and `check` found the address fit for them.
    unsafe { std::slice::from_raw_parts(at, len) }
}

/// An array from C to write in.
///
/// # Safety
/// `at` is null, or has `len` values that nobody else reads or changes during `'a`.
pub unsafe fn slice_mut<'a, T>(at: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        return &mut [];
    }
    check(at, len);
    // SAFETY: as in `slice`, and the caller promises that nobody else uses them.
    unsafe { std::slice::from_raw_parts_mut(at, len) }
}

thread_local! {
    /// Why the last call of this thread failed. None: it did not.
    static TRAP: RefCell<Option<CString>> = const { RefCell::new(None) };
}

/// Does the work of a call from C. A panic must not go on into C: it becomes a **trap**, a message for `bde_last_trap_msg`, and the call returns a zero.
pub fn guard<T: Default>(work: impl FnOnce() -> T) -> T {
    // What the work left half done cannot do harm: each solve starts from new numbers, and Python makes a new solver after a trap.
    let (result, trap) = match catch_unwind(AssertUnwindSafe(work)) {
        Ok(value) => (value, None),
        Err(why) => (T::default(), Some(message(&*why))),
    };
    TRAP.set(trap);
    result
}

fn message(why: &(dyn Any + Send)) -> CString {
    let text = why.downcast_ref::<String>().map(String::as_str).or_else(|| why.downcast_ref::<&str>().copied()).unwrap_or("unknown fault");
    CString::new(text.replace('\0', " ")).unwrap_or_default()
}

/// Not 0 if the last call of this thread met a fault in the library itself. `bde_model_free` and `bde_recorded_free` do not count: Python may call
/// them at any moment, also between a call and this question. They need no `guard`: they only give memory back, which does not panic.
#[unsafe(no_mangle)]
pub extern "C" fn bde_last_trap_code() -> i32 {
    TRAP.with_borrow(|trap| i32::from(trap.is_some()))
}

/// What the fault was. The text stays until the next call of this thread.
#[unsafe(no_mangle)]
pub extern "C" fn bde_last_trap_msg() -> *const c_char {
    TRAP.with_borrow(|trap| trap.as_deref().unwrap_or(c"").as_ptr())
}
