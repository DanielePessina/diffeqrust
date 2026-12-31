//! Large blocks of the sparse LU through a LAPACK that is on the computer, such as Apple's Accelerate.
//! It is not linked: whoever calls the solver gives the addresses of three of its functions, or none. See `lu::FullBlocks`.

use lu::{FullBlocks, Library};
use std::mem::transmute;
use std::ptr::with_exposed_provenance;
use std::sync::Arc;

// As Fortran has them: every number comes by its address, its integers have 32 bits, and matrices are column after column.
type Getrf = unsafe extern "C" fn(m: &i32, n: &i32, a: *mut f64, lda: &i32, swaps: *mut i32, info: &mut i32);
type Trsm =
    unsafe extern "C" fn(side: &u8, which: &u8, turned: &u8, unit: &u8, m: &i32, n: &i32, by: &f64, a: *const f64, lda: &i32, b: *mut f64, ldb: &i32);
type Gemm = unsafe extern "C" fn(
    turned_a: &u8,
    turned_b: &u8,
    m: &i32,
    n: &i32,
    k: &i32,
    by: &f64,
    a: *const f64,
    lda: &i32,
    b: *const f64,
    ldb: &i32,
    keep: &f64,
    c: *mut f64,
    ldc: &i32,
);

/// `dgetrf` of LAPACK, and `dtrsm` and `dgemm` of BLAS.
struct Lapack {
    getrf: Getrf,
    trsm: Trsm,
    gemm: Gemm,
}

/// `numbers` has the size from which on a block goes to the library, as in `lu::Library`, and then the addresses of the three functions. Or it is empty.
///
/// # Safety
/// The addresses are those of these functions, which stay as long as the library.
pub unsafe fn library(numbers: &[usize]) -> Option<Library> {
    let &[from, getrf, trsm, gemm] = numbers else {
        assert!(numbers.is_empty(), "a library is four numbers");
        return None;
    };
    assert!(getrf != 0 && trsm != 0 && gemm != 0, "a function of the library is at address 0");
    let at = with_exposed_provenance::<()>;
    // SAFETY: the caller promises that these are the functions, and none is at 0.
    let lapack = unsafe {
        Lapack {
            getrf: transmute::<*const (), Getrf>(at(getrf)),
            trsm: transmute::<*const (), Trsm>(at(trsm)),
            gemm: transmute::<*const (), Gemm>(at(gemm)),
        }
    };
    Some(Library { from, blocks: Arc::new(lapack) })
}

fn int(n: usize) -> i32 {
    i32::try_from(n).expect("a block is too large for LAPACK")
}

/// That `x` has `rows` rows of `row` numbers, which begin `step` numbers apart.
fn check(x: &[f64], rows: usize, step: usize, row: usize) {
    assert!(rows > 0 && row > 0 && step >= row && x.len() >= (rows - 1) * step + row);
}

/// For Fortran, our rows of `right` and `below` are the columns of the turned matrices.
impl FullBlocks for Lapack {
    fn eliminate(&self, square: &mut [f64], swap: &mut [usize]) -> bool {
        let w = swap.len();
        check(square, w, w, w);
        let n = int(w);
        let mut swaps = vec![0; w];
        let mut bad = 0;
        // SAFETY: `square` has `n` columns of `n` numbers, and `swaps` has `n`.
        unsafe { (self.getrf)(&n, &n, square.as_mut_ptr(), &n, swaps.as_mut_ptr(), &mut bad) };
        if bad != 0 {
            return false;
        }
        // LAPACK counts from 1.
        for (to, from) in swap.iter_mut().zip(swaps) {
            *to = from as usize - 1;
        }
        true
    }

    fn divide(&self, square: &[f64], right: &mut [f64], step: usize, below: &mut [f64], w: usize, r: usize) {
        check(square, w, w, w);
        check(right, w, step, r);
        check(below, r, w, w);
        let (n, m, step) = (int(w), int(r), int(step));
        // SAFETY: `check` found all three as large as the sizes given here say.
        unsafe {
            (self.trsm)(&b'R', &b'L', &b'T', &b'U', &m, &n, &1.0, square.as_ptr(), &n, right.as_mut_ptr(), &step);
            (self.trsm)(&b'L', &b'U', &b'T', &b'N', &n, &m, &1.0, square.as_ptr(), &n, below.as_mut_ptr(), &n);
        }
    }

    fn subtract(&self, below: &[f64], right: &[f64], step: usize, left_over: &mut [f64], w: usize, r: usize) {
        check(below, r, w, w);
        check(right, w, step, r);
        check(left_over, r, r, r);
        let (n, m, step) = (int(w), int(r), int(step));
        // SAFETY: as in `divide`.
        unsafe {
            (self.gemm)(&b'N', &b'N', &m, &m, &n, &-1.0, right.as_ptr(), &step, below.as_ptr(), &n, &1.0, left_over.as_mut_ptr(), &m);
        }
    }
}
