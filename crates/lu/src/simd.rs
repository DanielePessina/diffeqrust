//! Four numbers that the processor handles at once. On Apple silicon these are two registers of two numbers.

use std::ops::{Add, Div, Mul, Neg, Sub};

#[cfg(target_arch = "aarch64")]
mod lanes {
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct F64x4(float64x2_t, float64x2_t);

    // NEON, the instructions below, is part of this architecture. Calling them is unsafe where it is missing, or where they use memory.
    impl F64x4 {
        #[inline(always)]
        pub fn splat(x: f64) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            unsafe { F64x4(vdupq_n_f64(x), vdupq_n_f64(x)) }
        }
        #[inline(always)]
        pub fn from_array(a: &[f64; 4]) -> F64x4 {
            // SAFETY: the array has four numbers, and this reads two from each half.
            unsafe { F64x4(vld1q_f64(a.as_ptr()), vld1q_f64(a.as_ptr().add(2))) }
        }
        #[inline(always)]
        pub fn write(self, a: &mut [f64; 4]) {
            // SAFETY: the array has four numbers, and this writes two in each half.
            unsafe {
                vst1q_f64(a.as_mut_ptr(), self.0);
                vst1q_f64(a.as_mut_ptr().add(2), self.1);
            }
        }
        /// `a * b + c`, rounded once.
        #[inline(always)]
        pub fn fma(a: F64x4, b: F64x4, c: F64x4) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            unsafe { F64x4(vfmaq_f64(c.0, a.0, b.0), vfmaq_f64(c.1, a.1, b.1)) }
        }
        #[inline(always)]
        fn both(a: F64x4, b: F64x4, f: impl Fn(float64x2_t, float64x2_t) -> float64x2_t) -> F64x4 {
            F64x4(f(a.0, b.0), f(a.1, b.1))
        }
        /// If one of them is not a number, `b`.
        #[inline(always)]
        pub fn max(a: F64x4, b: F64x4) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            F64x4::both(a, b, |x, y| unsafe { vbslq_f64(vcgtq_f64(x, y), x, y) })
        }
        #[inline(always)]
        pub fn plus(a: F64x4, b: F64x4) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            F64x4::both(a, b, |x, y| unsafe { vaddq_f64(x, y) })
        }
        #[inline(always)]
        pub fn minus(a: F64x4, b: F64x4) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            F64x4::both(a, b, |x, y| unsafe { vsubq_f64(x, y) })
        }
        #[inline(always)]
        pub fn times(a: F64x4, b: F64x4) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            F64x4::both(a, b, |x, y| unsafe { vmulq_f64(x, y) })
        }
        #[inline(always)]
        pub fn over(a: F64x4, b: F64x4) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            F64x4::both(a, b, |x, y| unsafe { vdivq_f64(x, y) })
        }
        #[inline(always)]
        pub fn negative(self) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            unsafe { F64x4(vnegq_f64(self.0), vnegq_f64(self.1)) }
        }
        #[inline(always)]
        pub fn abs(self) -> F64x4 {
            // SAFETY: NEON is there, and this uses no memory.
            unsafe { F64x4(vabsq_f64(self.0), vabsq_f64(self.1)) }
        }
    }
}

/// For other processors the compiler finds the instructions. On x86-64, `fma` is fast only with `-C target-cpu=x86-64-v3` or `native`; `build.sh` takes care of that.
#[cfg(not(target_arch = "aarch64"))]
mod lanes {
    use std::array::from_fn;

    #[derive(Clone, Copy)]
    #[repr(align(32))]
    pub struct F64x4([f64; 4]);

    impl F64x4 {
        #[inline(always)]
        pub fn splat(x: f64) -> F64x4 {
            F64x4([x; 4])
        }
        #[inline(always)]
        pub fn from_array(a: &[f64; 4]) -> F64x4 {
            F64x4(*a)
        }
        #[inline(always)]
        pub fn write(self, a: &mut [f64; 4]) {
            *a = self.0;
        }
        /// `a * b + c`, rounded once.
        #[inline(always)]
        pub fn fma(a: F64x4, b: F64x4, c: F64x4) -> F64x4 {
            F64x4(from_fn(|i| a.0[i].mul_add(b.0[i], c.0[i])))
        }
        /// If one of them is not a number, `b`.
        #[inline(always)]
        pub fn max(a: F64x4, b: F64x4) -> F64x4 {
            F64x4(from_fn(|i| if a.0[i] > b.0[i] { a.0[i] } else { b.0[i] }))
        }
        #[inline(always)]
        pub fn plus(a: F64x4, b: F64x4) -> F64x4 {
            F64x4(from_fn(|i| a.0[i] + b.0[i]))
        }
        #[inline(always)]
        pub fn minus(a: F64x4, b: F64x4) -> F64x4 {
            F64x4(from_fn(|i| a.0[i] - b.0[i]))
        }
        #[inline(always)]
        pub fn times(a: F64x4, b: F64x4) -> F64x4 {
            F64x4(from_fn(|i| a.0[i] * b.0[i]))
        }
        #[inline(always)]
        pub fn over(a: F64x4, b: F64x4) -> F64x4 {
            F64x4(from_fn(|i| a.0[i] / b.0[i]))
        }
        #[inline(always)]
        pub fn negative(self) -> F64x4 {
            F64x4(from_fn(|i| -self.0[i]))
        }
        #[inline(always)]
        pub fn abs(self) -> F64x4 {
            F64x4(from_fn(|i| self.0[i].abs()))
        }
    }
}

pub use lanes::F64x4;

impl F64x4 {
    /// The four numbers from `a[i]` on.
    #[inline(always)]
    pub fn load(a: &[f64], i: usize) -> F64x4 {
        F64x4::from_array(a[i..i + 4].try_into().unwrap())
    }
    /// Puts the four numbers at `a[i]` and behind it.
    #[inline(always)]
    pub fn store(self, a: &mut [f64], i: usize) {
        self.write((&mut a[i..i + 4]).try_into().unwrap());
    }
    /// The sum of the four, in the order `((a + b) + c) + d`.
    #[inline(always)]
    pub fn sum(self) -> f64 {
        let mut a = [0.0; 4];
        self.write(&mut a);
        ((a[0] + a[1]) + a[2]) + a[3]
    }
}

impl Add for F64x4 {
    type Output = F64x4;
    #[inline(always)]
    fn add(self, b: F64x4) -> F64x4 {
        F64x4::plus(self, b)
    }
}
impl Sub for F64x4 {
    type Output = F64x4;
    #[inline(always)]
    fn sub(self, b: F64x4) -> F64x4 {
        F64x4::minus(self, b)
    }
}
impl Mul for F64x4 {
    type Output = F64x4;
    #[inline(always)]
    fn mul(self, b: F64x4) -> F64x4 {
        F64x4::times(self, b)
    }
}
impl Div for F64x4 {
    type Output = F64x4;
    #[inline(always)]
    fn div(self, b: F64x4) -> F64x4 {
        F64x4::over(self, b)
    }
}
impl Neg for F64x4 {
    type Output = F64x4;
    #[inline(always)]
    fn neg(self) -> F64x4 {
        self.negative()
    }
}
