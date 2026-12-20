//! Single-operand SIMD elementwise operation strategies.
//!
//! `UnaryOp<T>` is a sealed ZST trait for single-operand transforms. Implementors
//! define how a single vector is transformed (`apply`) and how a single scalar element
//! is transformed (`apply_scalar`). Both paths are `#[inline(always)]`.

use crate::kernel::{SimdArith, SimdBitwise};
use crate::ops::elementwise::Clamp;
use crate::scalar::{FloatElement, NumericElement, Scalar};

// ---------------------------------------------------------------------------
// UnaryOp — single-operand elementwise strategy
// ---------------------------------------------------------------------------

/// Sealed ZST trait for single-operand SIMD elementwise operations.
///
/// Implementors define how a single vector is transformed (`apply`) and how
/// a single scalar element is transformed (`apply_scalar`). Both paths are
/// `#[inline(always)]` — DCE eliminates unused strategies entirely.
///
/// # Zero-Cost Guarantee
///
/// Every `impl UnaryOp<T>` passes through to an `#[inline(always)]`
/// operation-family facet method. The ZST strategy parameter is erased at every
/// monomorphization site: `size_of::<Abs>() == 0`.
pub trait UnaryOp<T: Scalar>: crate::private::SealedOp {
    /// Apply the operation to a vector: `self.apply::<Arch>(v) -> result`.
    ///
    /// Takes `self` by value so `Clamp<T>` can access its bounds; for true ZST
    /// strategies (`Abs`, `Neg`, `Sqrt`), `self` has size zero and the compiler
    /// removes it entirely from the generated code.
    ///
    /// # Safety
    /// Processor must support the target feature of `Arch`.
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector;

    /// Apply the operation to a single scalar element.
    ///
    /// Used for the SIMD tail (elements that do not fill a complete vector).
    /// Requires only `T: Scalar` — no unsafe, no vector loads or stores.
    fn apply_scalar(self, a: T) -> T;
}

// ---------------------------------------------------------------------------
// Concrete unary ZSTs
// ---------------------------------------------------------------------------

/// Elementwise absolute value: `|a[i]|`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Abs;

/// Elementwise negation: `-a[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neg;

/// Elementwise square root: `sqrt(a[i])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sqrt;

/// Elementwise reciprocal square root: `1.0 / sqrt(a[i])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecipSqrt;

/// Elementwise population count: count of set bits in each lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Popcount;

/// Elementwise floor: the largest integer ≤ each lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Floor;

/// Elementwise ceiling: the smallest integer ≥ each lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ceil;

/// Elementwise round to the nearest integer, ties to the even neighbor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Round;

/// Elementwise truncation toward zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trunc;

// ---------------------------------------------------------------------------
// Sealing impls
// ---------------------------------------------------------------------------

impl crate::private::Sealed for Abs {}
impl crate::private::Sealed for Neg {}
impl crate::private::Sealed for Sqrt {}
impl crate::private::Sealed for RecipSqrt {}
impl crate::private::Sealed for Popcount {}
impl crate::private::Sealed for Floor {}
impl crate::private::Sealed for Ceil {}
impl crate::private::Sealed for Round {}
impl crate::private::Sealed for Trunc {}

// ---------------------------------------------------------------------------
// UnaryOp impls
// ---------------------------------------------------------------------------

impl<T: Scalar> UnaryOp<T> for Abs {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::abs(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        a.abs()
    }
}

impl<T: Scalar> UnaryOp<T> for Neg {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::neg(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        // The NaN sentinel classifies the sealed scalar type, not the input.
        // A sign-bit flip preserves signed zero and floating NaN payloads.
        if T::NAN.is_nan() {
            a.bitxor(T::SIGN_MASK)
        } else {
            T::ZERO - a
        }
    }
}

impl<T: Scalar> UnaryOp<T> for Sqrt {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::sqrt(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        a.sqrt()
    }
}

impl<T: Scalar> UnaryOp<T> for RecipSqrt {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::recip_sqrt(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        T::ONE / a.sqrt()
    }
}

impl<T: Scalar + PartialOrd + NumericElement> UnaryOp<T> for Clamp<T> {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        // clamp(v, lo, hi) = max(lo, min(v, hi))
        let lo_vec = Arch::splat(self.lo);
        let hi_vec = Arch::splat(self.hi);
        let clamped_hi = Arch::min(v, hi_vec);
        Arch::max(clamped_hi, lo_vec)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        a.min_scalar(self.hi).max_scalar(self.lo)
    }
}

impl<T: Scalar> UnaryOp<T> for Popcount {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::popcount(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        crate::kernel_helpers::popcount_element(a)
    }
}

impl<T: FloatElement> UnaryOp<T> for Floor {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::floor(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        a.floor()
    }
}

impl<T: FloatElement> UnaryOp<T> for Ceil {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::ceil(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        a.ceil()
    }
}

impl<T: crate::scalar::RoundTiesEven> UnaryOp<T> for Round {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::round(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        crate::scalar::RoundTiesEven::round_ties_even(a)
    }
}

impl<T: FloatElement> UnaryOp<T> for Trunc {
    #[inline(always)]
    unsafe fn apply<Arch: SimdArith<T> + SimdBitwise<T>>(self, v: Arch::Vector) -> Arch::Vector {
        Arch::trunc(v)
    }
    #[inline(always)]
    fn apply_scalar(self, a: T) -> T {
        a.trunc()
    }
}
