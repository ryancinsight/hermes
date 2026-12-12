//! Integration tests for `SimdCow` math extensions:
//! `norm_sq`, norm, normalize, add/sub/mul/div scalar broadcast, `div_cow`.
//!
//! All tests run against the `Scalar` arch (lane=1) for portability.
//! The scalar fallback is the authoritative correctness reference.

#![expect(
    clippy::float_cmp,
    reason = "These integration tests assert exact manufactured scalar reference values"
)]
#![expect(
    clippy::needless_pass_by_value,
    reason = "The shared error helper consumes heterogeneous Result values to inspect their error variant"
)]

use hermes_simd::{Scalar, SimdCow, SimdError, Unaligned};

type Cow<'a, T> = SimdCow<'a, T, Scalar, Unaligned>;

fn assert_simd_error<T>(result: Result<T, SimdError>, expected: SimdError) {
    match result {
        Err(actual) => assert_eq!(actual, expected),
        Ok(_) => panic!("expected {expected:?}"),
    }
}

// ---------------------------------------------------------------------------
// Scalar-broadcast arithmetic
// ---------------------------------------------------------------------------

#[test]
fn test_add_scalar_cow_f32() {
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.add_scalar_cow(10.0);
    assert_eq!(result.as_ref(), &[11.0f32, 12.0, 13.0, 14.0, 15.0]);
}

#[test]
fn test_sub_scalar_cow_f32() {
    let data = vec![10.0f32, 20.0, 30.0, 40.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.sub_scalar_cow(5.0);
    assert_eq!(result.as_ref(), &[5.0f32, 15.0, 25.0, 35.0]);
}

#[test]
fn test_mul_scalar_cow_f32() {
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.mul_scalar_cow(3.0);
    assert_eq!(result.as_ref(), &[3.0f32, 6.0, 9.0, 12.0]);
}

#[test]
fn test_div_scalar_cow_f32() {
    let data = vec![10.0f32, 20.0, 30.0, 40.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.div_scalar_cow(10.0);
    let expected = [1.0f32, 2.0, 3.0, 4.0];
    for (a, b) in result.as_ref().iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-6, "got={a}, expected={b}");
    }
}

#[test]
fn test_scalar_broadcast_empty() {
    let data: Vec<f32> = vec![];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    assert!(cow.add_scalar_cow(5.0).is_empty());
    assert!(cow.sub_scalar_cow(5.0).is_empty());
    assert!(cow.mul_scalar_cow(5.0).is_empty());
    assert!(cow.div_scalar_cow(5.0).is_empty());
}

#[test]
fn test_scalar_broadcast_tail_handling() {
    // 5 elements — exercises scalar tail with Scalar arch (lane=1 → no tail)
    // but tests correctness for non-power-of-2 lengths with wider arches.
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let cow = Cow::<f32>::from_slice(&data);
    let result = cow.add_scalar_cow(100.0);
    assert_eq!(result.as_ref(), &[101.0f32, 102.0, 103.0, 104.0, 105.0]);
}

// ---------------------------------------------------------------------------
// div_cow (elementwise division)
// ---------------------------------------------------------------------------

#[test]
fn test_div_cow_f32() {
    let a_data = vec![10.0f32, 20.0, 30.0, 40.0];
    let b_data = vec![2.0f32, 4.0, 5.0, 8.0];
    let a = Cow::<f32>::borrow_slice(&a_data).unwrap();
    let b = Cow::<f32>::borrow_slice(&b_data).unwrap();
    let result = a.div_cow(&b).unwrap();
    let expected = [5.0f32, 5.0, 6.0, 5.0];
    for (got, exp) in result.as_ref().iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-5, "got={got}, expected={exp}");
    }
}

#[test]
fn test_div_cow_length_mismatch() {
    let a = Cow::<f32>::from_slice(&[1.0, 2.0]);
    let b = Cow::<f32>::from_slice(&[1.0, 2.0, 3.0]);
    assert_simd_error(a.div_cow(&b), SimdError::LengthMismatch);
}

// ---------------------------------------------------------------------------
// norm_sq, norm
// ---------------------------------------------------------------------------

#[test]
fn test_norm_sq_f32() {
    let data = vec![3.0f32, 4.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    // ‖(3,4)‖² = 9 + 16 = 25
    let ns = cow.norm_sq();
    assert!((ns - 25.0f32).abs() < 1e-5, "norm_sq={ns}");
}

#[test]
fn test_norm_f32() {
    let data = vec![3.0f32, 4.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    // ‖(3,4)‖ = 5
    let n = cow.norm();
    assert!((n - 5.0f32).abs() < 1e-5, "norm={n}");
}

#[test]
fn test_norm_sq_unit_vector() {
    // Unit vector — norm_sq must be 1.0
    let s = 1.0f32 / 2.0f32.sqrt();
    let data = vec![s, s];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let ns = cow.norm_sq();
    assert!((ns - 1.0f32).abs() < 1e-5, "norm_sq of unit vec = {ns}");
}

#[test]
fn test_norm_zero_vector() {
    let data = vec![0.0f32, 0.0, 0.0, 0.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    assert_eq!(cow.norm_sq(), 0.0f32);
    assert_eq!(cow.norm(), 0.0f32);
}

// ---------------------------------------------------------------------------
// normalize
// ---------------------------------------------------------------------------

#[test]
fn test_normalize_f32() {
    let data = vec![3.0f32, 4.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let unit = cow.normalize();
    // Normalized (3,4)/5 → (0.6, 0.8)
    let expected = [0.6f32, 0.8];
    for (got, exp) in unit.as_ref().iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-5, "got={got}, expected={exp}");
    }
    // Re-norm of result should be 1
    let renormed = SimdCow::<f32, Scalar, Unaligned>::borrow_slice(unit.as_ref()).unwrap();
    let n = renormed.norm();
    assert!((n - 1.0f32).abs() < 1e-5, "re-norm={n}");
}

#[test]
fn test_normalize_zero_vector_safe() {
    // Zero vector → normalize returns zeros, no NaN/panic
    let data = vec![0.0f32, 0.0, 0.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.normalize();
    assert_eq!(result.as_ref(), &[0.0f32, 0.0, 0.0]);
}

#[test]
fn test_normalize_empty_vector_safe() {
    let data: Vec<f32> = vec![];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.normalize();
    assert!(result.is_empty());
}

#[test]
fn test_normalize_single_positive() {
    // (5.0) → (1.0)
    let cow = Cow::<f32>::from_slice(&[5.0f32]);
    let unit = cow.normalize();
    assert!((unit.as_ref()[0] - 1.0f32).abs() < 1e-5);
}

#[test]
fn test_normalize_owned_returned() {
    // normalize always returns SimdCow::Owned regardless of input variant
    let data = vec![3.0f32, 4.0];
    let cow = Cow::<f32>::borrow_slice(&data).unwrap();
    let result = cow.normalize();
    assert!(matches!(result, SimdCow::Owned(_)));
}

// ---------------------------------------------------------------------------
// ZST size invariants — math extension marker types
// ---------------------------------------------------------------------------

#[test]
fn test_math_fn_zero_runtime_state() {
    use core::mem::size_of;
    // The broadcast_op helper is generic — verify no strategy type adds state.
    // Clamp<T> is the only stateful UnaryOp; all ElementOp ZSTs are size 0.
    use hermes_simd::{Add, Div, Mul, Sub};
    assert_eq!(size_of::<Add>(), 0);
    assert_eq!(size_of::<Sub>(), 0);
    assert_eq!(size_of::<Mul>(), 0);
    assert_eq!(size_of::<Div>(), 0);
}

// Independent manufactured directions and range boundaries.
fn extreme_l2<Arch>()
where
    Arch: hermes_simd_core::arch::SimdArch
        + hermes_simd_core::kernel::SimdKernel<f32>
        + hermes_simd_core::kernel::SimdKernel<f64>
        + hermes_simd_core::kernel::SimdKernel<eunomia::F16>,
{
    use eunomia::F16;
    for x in [1e20_f32, 1e-30, f32::MAX, f32::from_bits(1)] {
        let data = [x, -x];
        let cow = SimdCow::<f32, Arch, Unaligned>::borrow_slice(&data).unwrap();
        let unit = cow.normalize();
        assert!(matches!(unit, SimdCow::Owned(_)));
        assert!((unit.as_ref()[0] - 0.5_f32.sqrt()).abs() <= f32::EPSILON);
        assert!((unit.as_ref()[1] + 0.5_f32.sqrt()).abs() <= f32::EPSILON);
        let expected = (f64::from(x) * 2.0_f64.sqrt()) as f32;
        assert_eq!(cow.norm(), expected);
    }
    for x in [1e200_f64, 1e-200, f64::MAX, f64::from_bits(1)] {
        let data = [x, -x];
        let cow = SimdCow::<f64, Arch, Unaligned>::borrow_slice(&data).unwrap();
        let unit = cow.normalize();
        assert!((unit.as_ref()[0] - 0.5_f64.sqrt()).abs() <= f64::EPSILON);
        assert!((unit.as_ref()[1] + 0.5_f64.sqrt()).abs() <= f64::EPSILON);
        let expected = x.hypot(x);
        if expected.is_infinite() {
            assert_eq!(cow.norm(), expected);
        } else {
            assert!((cow.norm() - expected).abs() <= x * (4.0 * f64::EPSILON));
        }
    }
    // Exercise the scaled binary64 vector loops, not only singleton tails.
    for n in [33, 257] {
        for x in [f64::MAX, f64::from_bits(1), 1e-200, 1e200] {
            let data = vec![-x; n];
            let cow = SimdCow::<f64, Arch, Unaligned>::borrow_slice(&data).unwrap();
            let unit = cow.normalize();
            let expected = -1.0 / (n as f64).sqrt();
            assert!(unit
                .as_ref()
                .iter()
                .all(|x| (*x - expected).abs() <= 4.0 * f64::EPSILON));
        }
    }
    // Full native blocks, non-multiple tails and reduced-precision accumulation.
    for n in [2, 17, 255, 256, 257, 70_000] {
        let data = vec![F16::from_f32(300.0); n];
        let cow = SimdCow::<F16, Arch, Unaligned>::borrow_slice(&data).unwrap();
        let unit = cow.normalize();
        let expected = F16::from_f64(1.0 / (n as f64).sqrt());
        assert!(unit.as_ref().iter().all(|x| *x == expected));
    }
    for n in [33, 257] {
        let data = vec![1e20_f32; n];
        let cow = SimdCow::<f32, Arch, Unaligned>::borrow_slice(&data).unwrap();
        let unit = cow.normalize();
        let expected = (1.0 / (n as f64).sqrt()) as f32;
        assert!(unit
            .as_ref()
            .iter()
            .all(|x| (*x - expected).abs() <= f32::EPSILON));
        let mut data = data;
        data[0] = f32::INFINITY;
        data[n - 1] = f32::NAN;
        let cow = SimdCow::<f32, Arch, Unaligned>::borrow_slice(&data).unwrap();
        assert!(cow.norm().is_nan());
        assert!(cow.norm_sq().is_nan());
        assert!(cow.normalize().as_ref().iter().all(|x| x.is_nan()));
        data[n - 1] = -1.0;
        let cow = SimdCow::<f32, Arch, Unaligned>::borrow_slice(&data).unwrap();
        assert_eq!(cow.norm(), f32::INFINITY);
        let unit = cow.normalize();
        assert!(unit.as_ref()[0].is_nan());
        assert_eq!(unit.as_ref()[n - 1].to_bits(), (-0.0_f32).to_bits());
    }
}

#[test]
fn stable_l2_scalar() {
    extreme_l2::<Scalar>();
}

#[cfg(target_arch = "x86_64")]
#[test]
fn stable_l2_x86() {
    use hermes_simd::{Avx2, Avx512};
    use hermes_simd_core::arch::SimdArch;
    if Avx2::is_runtime_supported() {
        extreme_l2::<Avx2>();
        exhaustive_half_blocks::<Avx2>();
    }
    if Avx512::is_runtime_supported() {
        extreme_l2::<Avx512>();
        exhaustive_half_blocks::<Avx512>();
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn stable_l2_neon() {
    use hermes_simd::Neon;
    use hermes_simd_core::arch::SimdArch;
    if Neon::is_runtime_supported() {
        extreme_l2::<Neon>();
        exhaustive_half_blocks::<Neon>();
    }
}

#[test]
fn stable_l2_exhaustive_binary16_singletons() {
    use eunomia::F16;
    for bits in 0..=u16::MAX {
        let x = F16::from_bits(bits);
        let v = x.to_f32();
        let data = [x];
        let cow = Cow::<F16>::borrow_slice(&data).unwrap();
        let normalized = cow.normalize().as_ref()[0].to_f32();
        if v.is_nan() {
            assert!(cow.norm().to_f32().is_nan());
            assert!(normalized.is_nan());
        } else if v.is_infinite() {
            assert_eq!(cow.norm().to_f32(), f32::INFINITY);
            assert!(normalized.is_nan());
        } else {
            assert_eq!(cow.norm().to_f32(), v.abs());
            let expected = F16::from_f64(f64::from(v) * f64::from(v));
            assert_eq!(cow.norm_sq().to_bits(), expected.to_bits());
            assert_eq!(normalized, if v == 0.0 { 0.0 } else { v.signum() });
        }
    }
}

fn exhaustive_half_blocks<Arch>()
where
    Arch: hermes_simd_core::arch::SimdArch + hermes_simd_core::kernel::SimdKernel<eunomia::F16>,
{
    use eunomia::F16;
    // 32 identical lanes force full native reduction blocks (including AVX-512).
    for bits in 0..=u16::MAX {
        let x = F16::from_bits(bits);
        let v = x.to_f32();
        let data = [x; 32];
        let cow = SimdCow::<F16, Arch, Unaligned>::borrow_slice(&data).unwrap();
        let unit = cow.normalize();
        if v.is_nan() || v.is_infinite() {
            assert!(unit.as_ref().iter().all(|x| x.to_f32().is_nan()));
        } else {
            let expected = F16::from_f64(if v == 0.0 {
                0.0
            } else {
                f64::from(v.signum()) / 32.0_f64.sqrt()
            });
            assert!(unit.as_ref().iter().all(|x| *x == expected));
            assert_eq!(
                cow.norm().to_bits(),
                F16::from_f64(f64::from(v.abs()) * 32.0_f64.sqrt()).to_bits()
            );
        }
    }
}

#[test]
fn stable_l2_scalar_half_blocks() {
    exhaustive_half_blocks::<Scalar>();
}

// Test output conversion independently of the reduction, including values on
// either side of a midpoint that round to the same intermediate binary32.
#[cfg(target_arch = "x86_64")]
#[test]
fn stable_l2_f16_output_midpoints() {
    use eunomia::F16;
    use hermes_simd::Avx2;
    use hermes_simd_core::{arch::SimdArch, kernel::SimdReduce};
    if !Avx2::is_runtime_supported() {
        return;
    }
    let input = [F16::from_f32(1.0); 9];
    for bits in 0..0x3c00_u16 {
        let a = f64::from(F16::from_bits(bits).to_f32());
        let b = f64::from(F16::from_bits(bits + 1).to_f32());
        let midpoint = (a + b) * 0.5;
        for value in [
            f64::from_bits(midpoint.to_bits() - 1),
            midpoint,
            f64::from_bits(midpoint.to_bits() + 1),
        ] {
            let mut output = [core::mem::MaybeUninit::uninit(); 9];
            // SAFETY: runtime support and disjoint, equal-length buffers.
            unsafe {
                <Avx2 as SimdReduce<F16>>::wide_l2_write(&input, &mut output, 1.0, value);
            }
            for element in output {
                // SAFETY: the output operation initialized every element.
                let got = unsafe { element.assume_init() };
                assert_eq!(got.to_bits(), F16::from_f64(value).to_bits());
            }
        }
    }
}

#[path = "math_tests/overflow.rs"]
mod stable_l2_overflow;
