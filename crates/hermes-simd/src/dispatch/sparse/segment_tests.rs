use super::{dispatch_segment_kernel, SegmentProduct, SimdArch};
use alloc::{vec, vec::Vec};
#[cfg(target_arch = "aarch64")]
use hermes_simd_intrinsics::Neon;
use hermes_simd_intrinsics::Scalar;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use hermes_simd_intrinsics::{Avx2, Avx512};

macro_rules! cases {
    ($name:ident,$t:ty) => {
        #[test]
        fn $name() {
            fn check<const N: usize>() {
                for n in [0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 65] {
                    let mut actual = vec![0 as $t; n];
                    let mut reference = actual.clone();
                    let rows: [Vec<$t>; N] = core::array::from_fn(|j| {
                        (0..n)
                            .map(|i| {
                                if i % 2 == 0 {
                                    1.0
                                } else if j == 0 {
                                    1.000_000_3
                                } else {
                                    0.713_259 + (i + j) as $t / 128.0
                                }
                            })
                            .collect()
                    });
                    for c in [1e16 as $t, 1.0, -1e16, 0.332_661, -0.91] {
                        let before = actual.clone();
                        <$t>::segment_add(c, rows.each_ref().map(Vec::as_slice), &mut actual)
                            .expect("valid rows");
                        for (i, v) in reference.iter_mut().enumerate() {
                            let mut p = c;
                            for row in &rows {
                                p *= row[i];
                            }
                            *v += p;
                        }
                        macro_rules! force {
                            ($arch:ty) => {
                                if <$arch as SimdArch>::is_runtime_supported() {
                                    let mut z = before.clone();
                                    dispatch_segment_kernel::<$t, N, $arch>(
                                        c,
                                        rows.each_ref().map(Vec::as_slice),
                                        &mut z,
                                    )
                                    .expect("equal lengths");
                                    for (a, b) in z.iter().zip(&reference) {
                                        assert_eq!(a.to_bits(), b.to_bits());
                                    }
                                }
                            };
                        }
                        force!(Scalar);
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        {
                            force!(Avx2);
                            force!(Avx512);
                        }
                        #[cfg(target_arch = "aarch64")]
                        force!(Neon);
                        for (a, b) in actual.iter().zip(&reference) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                }
            }
            check::<1>();
            check::<2>();
            check::<3>();
            check::<4>();
            let mut out = [3.0 as $t];
            assert!(<$t>::segment_add(2.0, [&[]], &mut out).is_err());
            assert_eq!(out[0].to_bits(), (3.0 as $t).to_bits());
        }
    };
}
cases!(single, f32);
cases!(double, f64);

#[cfg(all(target_arch = "aarch64", feature = "std"))]
#[test]
fn segment_neon_must_be_exercised() {
    assert!(<Neon as SimdArch>::is_runtime_supported());
}
