//! Allocation-free elementary functions on unmasked [`DispatchedView`]s.
//!
//! Use [`crate::dispatch_view`] for automatic selection, or
//! [`crate::dispatch_view_to`] to force a supported backend. Results follow
//! the scalar Eunomia / libm 0.2.16 evaluation order (zero ULP, including the
//! sign of zero). All NaN results are normalized to the positive quiet NaN.
//! This assumes the default IEEE environment, including gradual underflow.
//! Packed polynomials use separate multiplies and adds in a fixed order.
//!
//! ```
//! use hermes_simd::{dispatch_view, Unaligned};
//! let x = [1.0_f64, 2.0, 3.0];
//! let mut y = [0.0; 3];
//! dispatch_view::<_, Unaligned>(&x).unwrap().ln_into(&mut y).unwrap();
//! assert_eq!(y[0], 0.0);
//! ```

use crate::{
    Alignment, DispatchedView, Simd, SimdArch, SimdError, SimdKernel, SimdStorage, Unmasked, Vector,
};
use core::ops::Deref;
use eunomia::FloatElement;

mod polynomial;
mod trig;

enum Operation<'a, T> {
    Ln,
    Exp,
    Sin,
    Cos,
    Both(&'a mut [T]),
    Pow(&'a [T]),
}

#[inline(always)]
fn load<T: crate::SimdScalar, A: SimdArch + SimdKernel<T>>(
    simd: Simd<T, A>,
    values: &[T],
) -> Vector<T, A> {
    Vector::from_view_chunk(&simd.view(values), 0)
}

// Each function is entered only through a checked view of its own architecture.
// The input type determines the native width. Float trig uses double registers
// for the same rounding points as the reference implementation.
macro_rules! frame {
    ($name:ident, $arch:ty $(,$isa:literal)?) => {
        $(#[target_feature(enable=$isa)])?
        unsafe fn $name(input: &[Real], out: &mut [Real], op: Operation<'_, Real>) {
            type A = $arch;
            const N: usize = <A as SimdStorage<Real>>::LANE_COUNT;
            const D: usize = <A as SimdStorage<f64>>::LANE_COUNT;
            // SAFETY: the caller holds a checked view for A. Native f32 and
            // f64 have the same ISA requirements on every listed target.
            let simd = unsafe { Simd::<Real, A>::assume_supported() };
            match op {
                Operation::Ln => poly::log::<A, N>(simd, input, out),
                Operation::Exp => poly::exp::<A, N>(simd, input, out),
                Operation::Pow(p) => pow::<A, N>(simd, input, p, out),
                _ => {
                    // SAFETY: same per-architecture proof as above.
                    let wide = unsafe { Simd::<f64, A>::assume_supported() };
                    circular::run::<A, D>(wide, input, out, op);
                }
            }
        }
    }
}

macro_rules! precision {
    ($module:ident,$ty:ty) => {
        mod $module {
            use super::*;
            type Real = $ty;
            use polynomial::$module as poly;
            use trig::$module as circular;

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            frame!(avx2, crate::Avx2, "avx2,fma");
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            frame!(avx512, crate::Avx512, "avx512f");
            #[cfg(target_arch = "aarch64")]
            frame!(neon, crate::Neon, "neon");
            frame!(sve, crate::SveArch);

            #[inline(always)]
            fn clean(x: Real) -> Real {
                if x.is_nan() {
                    Real::NAN
                } else {
                    x
                }
            }

            #[inline(always)]
            fn pow<A: SimdArch + SimdKernel<Real>, const N: usize>(
                simd: Simd<Real, A>,
                input: &[Real],
                powers: &[Real],
                out: &mut [Real],
            ) {
                // Preserve pow's negative base, integer parity and endpoint
                // rules. exp(y*ln(x)) also loses accuracy for large exponents.
                for ((xs, ys), dst) in input.chunks(N).zip(powers.chunks(N)).zip(out.chunks_mut(N)) {
                    if xs.len() == N && ys.iter().all(|y| y.to_bits() == ys[0].to_bits()) {
                        let x = load(simd, xs);
                        let packed = match ys[0] {
                            2.0 => Some(x * x),
                            -1.0 => Some(simd.splat(1.) / x),
                            0.5 if xs.iter().all(|v| v.is_sign_positive()) => Some(x.sqrt()),
                            _ => None,
                        };
                        if let Some(y) = packed {
                            dst.copy_from_slice(&y.to_array::<N>().map(clean));
                            continue;
                        }
                    }
                    for ((&x, &y), z) in xs.iter().zip(ys).zip(dst) {
                        *z = clean(FloatElement::powf(x, y));
                    }
                }
            }

            fn scalar(xs: &[Real], out: &mut [Real], mut op: Operation<'_, Real>) {
                for (i, (&x, z)) in xs.iter().zip(out).enumerate() {
                    *z = clean(match &mut op {
                        Operation::Ln => FloatElement::ln(x),
                        Operation::Exp => FloatElement::exp(x),
                        Operation::Sin => FloatElement::sin(x),
                        Operation::Cos => FloatElement::cos(x),
                        Operation::Pow(y) => FloatElement::powf(x, y[i]),
                        Operation::Both(c) => {
                            c[i] = clean(FloatElement::cos(x));
                            FloatElement::sin(x)
                        }
                    });
                }
            }

            impl<'a, L: Alignment, R: Deref<Target = [$ty]> + 'a> DispatchedView<'a, $ty, L, Unmasked, R> {
                fn evaluate(&self, out: &mut [Real], op: Operation<'_, Real>) -> Result<(), SimdError> {
                    let n = out.len();
                    if matches!(&op,Operation::Pow(p) if p.len()!=n)
                        || matches!(&op,Operation::Both(c) if c.len()!=n)
                    {
                        return Err(SimdError::LengthMismatch);
                    }
                    // SAFETY: each SimdView proves host support for exactly
                    // the matching frame. No unvalidated target token enters.
                    unsafe {
                        match self {
                            Self::Scalar(v) if v.len() == n => scalar(v.as_slice(), out, op),
                            Self::Sve(v) if v.len() == n => sve(v.as_slice(), out, op),
                            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                            Self::Avx2(v) if v.len() == n => avx2(v.as_slice(), out, op),
                            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                            Self::Avx512(v) if v.len() == n => avx512(v.as_slice(), out, op),
                            #[cfg(target_arch = "aarch64")]
                            Self::Neon(v) if v.len() == n => neon(v.as_slice(), out, op),
                            _ => return Err(SimdError::LengthMismatch),
                        }
                    }
                    Ok(())
                }
                /// Natural logarithm, lane by lane.
                ///
                /// # Errors
                /// Unequal lengths return [`SimdError::LengthMismatch`] before any write.
                pub fn ln_into(&self, out: &mut [Real]) -> Result<(), SimdError> {
                    self.evaluate(out, Operation::Ln)
                }
                /// Natural exponential, lane by lane.
                ///
                /// # Errors
                /// Unequal lengths return [`SimdError::LengthMismatch`] before any write.
                pub fn exp_into(&self, out: &mut [Real]) -> Result<(), SimdError> {
                    self.evaluate(out, Operation::Exp)
                }
                /// Sine in radians.
                ///
                /// # Errors
                /// Unequal lengths return [`SimdError::LengthMismatch`] before any write.
                pub fn sin_into(&self, out: &mut [Real]) -> Result<(), SimdError> {
                    self.evaluate(out, Operation::Sin)
                }
                /// Cosine in radians.
                ///
                /// # Errors
                /// Unequal lengths return [`SimdError::LengthMismatch`] before any write.
                pub fn cos_into(&self, out: &mut [Real]) -> Result<(), SimdError> {
                    self.evaluate(out, Operation::Cos)
                }
                /// Sine and cosine sharing a single argument reduction.
                ///
                /// # Errors
                /// Unequal lengths return [`SimdError::LengthMismatch`] before any write.
                pub fn sin_cos_into(&self, sin: &mut [Real], cos: &mut [Real]) -> Result<(), SimdError> {
                    self.evaluate(sin, Operation::Both(cos))
                }
                /// Pairwise real power. Squares, reciprocals and nonnegative square roots use packed instructions on uniform blocks.
                /// Other exponents use scalar libm to preserve its domain rules.
                ///
                /// # Errors
                /// Unequal lengths return [`SimdError::LengthMismatch`] before any write.
                pub fn pow_into(&self, powers: &[Real], out: &mut [Real]) -> Result<(), SimdError> {
                    self.evaluate(out, Operation::Pow(powers))
                }
            }
        }
    }
}
precision!(single, f32);
precision!(double, f64);
