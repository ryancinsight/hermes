//! Complex-by-complex inner products over interleaved lane pairs.

use hermes_simd_core::{
    arch::SimdArch,
    kernel::{SimdArith, SimdLoadStore, SimdPermute},
    scalar::Scalar,
    view::SimdError,
};

use super::{complex_mul_vector, mul_pair, MAX_STACK_LANES};

/// Computes an interleaved complex dot product using architecture `A`.
///
/// Inputs must have identical even lengths in `[re0, im0, re1, im1, ...]`
/// primitive lane order. The returned tuple is `(re, im)` for
/// `sum(a[k] * b[k])`; when `CONJ_B` is true, the operation is
/// `sum(a[k] * conj(b[k]))`.
///
/// # Errors
///
/// Returns [`SimdError::LengthMismatch`] when the slices have different
/// lengths or their common length is odd.
///
/// # Panics
///
/// Panics if the selected SIMD architecture reports more lanes than the fixed
/// stack scratch buffer supports; that is a violated architecture contract.
///
/// # Examples
///
/// ```
/// use hermes_simd::{interleaved_complex_dot, Scalar};
///
/// let lhs = [1.0_f64, 2.0, 3.0, 4.0];
/// let rhs = [5.0_f64, 6.0, 7.0, 8.0];
///
/// let product_sum = interleaved_complex_dot::<f64, Scalar, false>(&lhs, &rhs).unwrap();
///
/// assert_eq!(product_sum, (-18.0, 68.0));
/// ```
#[inline(always)]
pub fn interleaved_complex_dot<T, A, const CONJ_B: bool>(
    a: &[T],
    b: &[T],
) -> Result<(T, T), SimdError>
where
    T: Scalar,
    A: SimdArch + SimdArith<T> + SimdLoadStore<T> + SimdPermute<T>,
{
    if a.len() != b.len() || (a.len() & 1) != 0 {
        return Err(SimdError::LengthMismatch);
    }

    if A::REGISTER_WIDTH_BITS == 0 {
        // Scalar backend: run the body inside an x86 FMA target-feature
        // frame when the host has FMA3, for the same reason as
        // `interleaved_complex_mul_assign` — the baseline target lowers
        // every `scalar_fmadd` in the reduction to a libm `fma` call.
        // The framed body is the identical reduction (same accumulation
        // order, same per-pair products; hardware FMA and libm `fma` are
        // both exactly rounded), so results are bit-identical.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if crate::cpu::has_fma3() {
                // SAFETY: the cached probe just verified host FMA3 support,
                // which is the framed body's only added requirement;
                // lengths were validated above.
                return Ok(unsafe { dot_scalar_fma::<T, A, CONJ_B>(a, b) });
            }
        }
    }

    Ok(interleaved_complex_dot_impl::<T, A, CONJ_B>(a, b))
}

/// Body of [`interleaved_complex_dot`] after length validation, split out
/// so the scalar backend can execute the identical code inside an FMA
/// target-feature frame (see [`dot_scalar_fma`]). Forced inlining is
/// load-bearing for the same reason as on
/// [`super::interleaved_complex_mul_assign`]: it places the body inside the
/// `#[runtime_dispatch]` target-feature frames, where the backend's
/// `#[target_feature]` primitives become inlinable.
#[inline(always)]
fn interleaved_complex_dot_impl<T, A, const CONJ_B: bool>(a: &[T], b: &[T]) -> (T, T)
where
    T: Scalar,
    A: SimdArch + SimdArith<T> + SimdLoadStore<T> + SimdPermute<T>,
{
    let lanes = A::LANE_COUNT;
    let mut offset = 0usize;
    let mut re = T::ZERO;
    let mut im = T::ZERO;

    if lanes >= 2 && lanes & 1 == 0 && offset + lanes <= a.len() {
        assert!(
            lanes <= MAX_STACK_LANES,
            "SIMD lane count exceeds stack buffer"
        );
        // Two independent accumulators break the loop-carried add dependency
        // so consecutive FMAs can overlap in the pipeline.
        // SAFETY: feature availability is guaranteed by the dispatching caller.
        let (mut acc0, mut acc1) = unsafe { (A::zero(), A::zero()) };
        while offset + 2 * lanes <= a.len() {
            // SAFETY: offset + 2*lanes <= len was checked above; `a` and `b`
            // are valid for reads of `2*lanes` primitive values.
            unsafe {
                let av0 = A::load_unaligned(a.as_ptr().add(offset));
                let bv0 = A::load_unaligned(b.as_ptr().add(offset));
                acc0 = A::add(acc0, complex_mul_vector::<T, A, CONJ_B>(av0, bv0));
                let av1 = A::load_unaligned(a.as_ptr().add(offset + lanes));
                let bv1 = A::load_unaligned(b.as_ptr().add(offset + lanes));
                acc1 = A::add(acc1, complex_mul_vector::<T, A, CONJ_B>(av1, bv1));
            }
            offset += 2 * lanes;
        }
        while offset + lanes <= a.len() {
            // SAFETY: offset + lanes <= len was checked above; `a` and `b` are
            // valid for reads of `lanes` primitive values.
            unsafe {
                let av = A::load_unaligned(a.as_ptr().add(offset));
                let bv = A::load_unaligned(b.as_ptr().add(offset));
                acc0 = A::add(acc0, complex_mul_vector::<T, A, CONJ_B>(av, bv));
            }
            offset += lanes;
        }
        // SAFETY: same feature contract as above.
        let acc = unsafe { A::add(acc0, acc1) };

        // Single spill: fold even lanes into re, odd lanes into im.
        let mut buf = [T::ZERO; MAX_STACK_LANES];
        // SAFETY: buf holds at least `lanes` elements (asserted above).
        unsafe { A::store_unaligned(buf.as_mut_ptr(), acc) };
        let mut lane = 0usize;
        while lane < lanes {
            re = re + buf[lane];
            im = im + buf[lane + 1];
            lane += 2;
        }
    }

    let mut lane = offset;
    while lane < a.len() {
        let (prod_re, prod_im) = mul_pair::<T, CONJ_B>(a[lane], a[lane + 1], b[lane], b[lane + 1]);
        re = re + prod_re;
        im = im + prod_im;
        lane += 2;
    }

    (re, im)
}

/// Executes [`interleaved_complex_dot_impl`] inside an x86 FMA
/// target-feature frame so its `scalar_fmadd` products lower to hardware
/// `vfmadd` instead of libm `fma` calls.
///
/// # Safety
///
/// The host processor must support FMA3; the caller discharges this with
/// the cached [`crate::cpu::has_fma3`] probe.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn dot_scalar_fma<T, A, const CONJ_B: bool>(a: &[T], b: &[T]) -> (T, T)
where
    T: Scalar,
    A: SimdArch + SimdArith<T> + SimdLoadStore<T> + SimdPermute<T>,
{
    interleaved_complex_dot_impl::<T, A, CONJ_B>(a, b)
}
