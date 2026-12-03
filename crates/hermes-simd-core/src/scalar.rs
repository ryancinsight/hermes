//! Sealed element-type trait for SIMD-eligible scalars.

use crate::private::Sealed;

/// Backward-compatible alias for `NumericElement`.
pub use eunomia::NumericElement as Scalar;
pub use eunomia::{Bf16, Bf4, Bf8, F16, F32, F4, F64, F8, I16, I32, I8};
pub use eunomia::{FloatElement, NumericElement};

/// Float scalars with an exact round-to-nearest-ties-to-even primitive.
///
/// Backs [`crate::kernel::SimdArith::round`], whose contract is banker's
/// rounding: x86 `roundps`/`vrndscaleps` `_MM_FROUND_TO_NEAREST_INT` and NEON
/// `FRINTN` both resolve exact halfway values to the even neighbor. Use
/// the native primitive with `std` and Eunomia's portable half-even
/// operation in minimal builds. Reduced-precision values round at their
/// native surrogate precision before narrowing.
pub trait RoundTiesEven: Sealed + FloatElement {
    /// Round to the nearest integer, ties to the even neighbor.
    #[must_use]
    fn round_ties_even(self) -> Self;
}

impl Sealed for f32 {}
impl Sealed for f64 {}
impl Sealed for I32 {}
impl Sealed for I16 {}
impl Sealed for I8 {}
impl Sealed for i32 {}
impl Sealed for i16 {}
impl Sealed for i8 {}
impl Sealed for F16 {}
impl Sealed for F32 {}
impl Sealed for Bf16 {}
impl Sealed for F64 {}
impl Sealed for F8 {}
impl Sealed for F4 {}
impl Sealed for Bf8 {}
impl Sealed for Bf4 {}

#[inline]
fn round_f32(value: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        f32::round_ties_even(value)
    }
    #[cfg(not(feature = "std"))]
    {
        FloatElement::round_ties_even(value)
    }
}

#[inline]
fn round_f64(value: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        f64::round_ties_even(value)
    }
    #[cfg(not(feature = "std"))]
    {
        FloatElement::round_ties_even(value)
    }
}

impl RoundTiesEven for f32 {
    fn round_ties_even(self) -> Self {
        round_f32(self)
    }
}

impl RoundTiesEven for f64 {
    fn round_ties_even(self) -> Self {
        round_f64(self)
    }
}

impl RoundTiesEven for F32 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}

impl RoundTiesEven for F64 {
    fn round_ties_even(self) -> Self {
        Self::from_f64(round_f64(self.to_f64()))
    }
}

impl RoundTiesEven for F16 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}

impl RoundTiesEven for Bf16 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}

impl RoundTiesEven for F8 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}

impl RoundTiesEven for F4 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}

impl RoundTiesEven for Bf8 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}

impl RoundTiesEven for Bf4 {
    fn round_ties_even(self) -> Self {
        Self::from_f32(round_f32(self.to_f32()))
    }
}
