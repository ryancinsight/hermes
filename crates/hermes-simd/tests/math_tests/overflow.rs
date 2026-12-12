//! Integer identities distinguish range failures from ordinary rounding errors.
use hermes_simd::{FloatElement, Scalar, SimdArch, SimdCow, SimdKernel, Unaligned};
use tracing::info_span;

fn check<T: FloatElement, A: SimdArch + SimdKernel<T>>(data: &[T], expected: T) {
    let x = info_span!(
        "arrange",
        arch = A::NAME,
        lanes = data.len(),
        scalar = std::any::type_name::<T>()
    )
    .in_scope(|| SimdCow::<T, A, Unaligned>::borrow_slice(data).unwrap());
    let got = info_span!("act").in_scope(|| x.norm());
    info_span!("assert")
        .in_scope(|| assert_eq!(got, expected, "{} with {} lanes", A::NAME, data.len()));
}

fn run(test: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, test);
}

#[test]
fn exact_maximum_and_true_overflow() {
    run(|| {
        // In units of 2^971 the six smaller squares add up to 2^55 - 8.
        let max = (1u64 << 53) - 1;
        let c = [
            max - 2,
            77_490_643,
            77_490_639,
            77_492_599,
            77_488_683,
            77_503_978,
            77_477_304,
        ];
        assert_eq!(
            c.iter().map(|&x| u128::from(x).pow(2)).sum::<u128>(),
            u128::from(max).pow(2)
        );
        // Every coefficient has at most 53 significant bits.
        let exact = c.map(|a| a as f64 * 2f64.powi(971));
        let mut over = [7. * 2f64.powi(994); 7];
        over[0] = f64::MAX;
        // 6 * 49 * 2^46 > 2^54 - 1, the gap to 2^2048 in squared units.
        for (v, expected) in [(exact, f64::MAX), (over, f64::INFINITY)] {
            for stride in [1, 8, 256] {
                let mut data = vec![0.; v.len() * stride];
                for (x, a) in data.iter_mut().step_by(stride).zip(v) {
                    *x = a;
                }
                for _ in 0..2 {
                    check::<_, Scalar>(&data, expected);
                    #[cfg(target_arch = "aarch64")]
                    if hermes_simd::Neon::is_runtime_supported() {
                        check::<_, hermes_simd::Neon>(&data, expected);
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        if hermes_simd::Avx2::is_runtime_supported() {
                            check::<_, hermes_simd::Avx2>(&data, expected);
                        }
                        if hermes_simd::Avx512::is_runtime_supported() {
                            check::<_, hermes_simd::Avx512>(&data, expected);
                        }
                    }
                    data.reverse();
                }
            }
        }
    });
}

#[test]
fn overflow_midpoint_neighbors() {
    run(|| {
        // In units of 2^103, MAX = 2^25 - 2. The five other squares
        // add up to 2^26 - 3, placing the norm exactly at the overflow tie.
        let u = 2f32.powi(103);
        for (tail, expected) in [
            (u.next_down(), f32::MAX),
            (u, f32::INFINITY),
            (u.next_up(), f32::INFINITY),
        ] {
            check::<_, Scalar>(
                &[f32::MAX, 8191. * u, 127. * u, 15. * u, 5. * u, tail],
                expected,
            );
        }
    });
}

#[test]
fn direct_owned_storage_obeys_the_architecture_contract() {
    use hermes_simd::AlignedVec;
    run(|| {
        let x = info_span!("arrange", arch = Scalar::NAME).in_scope(|| {
            SimdCow::<f32, Scalar, Unaligned>::Owned(AlignedVec::from_slice(&[3., -4.]))
        });
        let (square, length, unit) =
            info_span!("act").in_scope(|| (x.norm_sq(), x.norm(), x.normalize()));
        info_span!("assert").in_scope(|| {
            assert_eq!(square, 25.);
            assert_eq!(length, 5.);
            assert_eq!(unit.as_ref(), &[0.6, -0.8]);
        });
        #[cfg(target_arch = "x86_64")]
        {
            use hermes_simd::Avx512;
            if !Avx512::is_runtime_supported() {
                // Empty storage cannot reach an unsupported kernel even if
                // the check regresses. Construct the public variant directly.
                let unsupported = info_span!("arrange", arch = Avx512::NAME).in_scope(|| {
                    SimdCow::<f32, Avx512, Unaligned>::Owned(AlignedVec::from_slice(&[]))
                });
                let rejected = info_span!("act").in_scope(|| {
                    [
                        std::panic::catch_unwind(|| unsupported.norm_sq()).is_err(),
                        std::panic::catch_unwind(|| unsupported.norm()).is_err(),
                        std::panic::catch_unwind(|| unsupported.normalize()).is_err(),
                    ]
                });
                info_span!("assert").in_scope(|| assert_eq!(rejected, [true; 3]));
            }
        }
    });
}

#[test]
fn squared_length_at_the_finite_limit() {
    run(|| {
        // In units of 2^918 the total is exactly (2^53 - 1) * 2^53.
        // One more squared 2^485 reaches the overflow midpoint.
        let mut data = info_span!("arrange").in_scope(|| {
            let c = [
                (1_u64 << 53) - 2,
                67_108_865,
                67_108_865,
                67_108_865,
                67_108_865,
                94_906_262,
                12_290,
                115,
                10,
                1,
                1,
                1,
            ];
            assert_eq!(
                c.iter().map(|&v| u128::from(v).pow(2)).sum::<u128>(),
                ((1_u128 << 53) - 1) << 53
            );
            let mut row = [0.; 96];
            // Every coefficient has at most 53 bits. Padding places
            // contributions in one accumulation lane.
            for (x, v) in row.iter_mut().step_by(8).zip(c) {
                *x = v as f64 * 2f64.powi(459);
            }
            row
        });
        for (tail, expected) in [(0., f64::MAX), (2f64.powi(485), f64::INFINITY)] {
            data[95] = tail;
            let actual = info_span!("act").in_scope(|| {
                SimdCow::<f64, Scalar, Unaligned>::borrow_slice(&data)
                    .unwrap()
                    .norm_sq()
            });
            info_span!("assert").in_scope(|| assert_eq!(actual, expected));
        }
    });
}

#[test]
fn squared_length_straddles_the_zero_midpoint() {
    run(|| {
        // One extra minimum subnormal makes the exact squared sum
        // strictly larger than the tie between zero and its successor.
        for bit in [0, 1] {
            let (a, b) = info_span!("arrange", bit).in_scope(|| {
                (
                    [2f32.powi(-75), f32::from_bits(bit)],
                    [
                        2f64.powi(-538),
                        2f64.powi(-538),
                        f64::from_bits(u64::from(bit)),
                    ],
                )
            });
            let (small, wide) = info_span!("act").in_scope(|| {
                (
                    SimdCow::<_, Scalar, Unaligned>::borrow_slice(&a)
                        .unwrap()
                        .norm_sq(),
                    SimdCow::<_, Scalar, Unaligned>::borrow_slice(&b)
                        .unwrap()
                        .norm_sq(),
                )
            });
            info_span!("assert")
                .in_scope(|| assert_eq!((small.to_bits(), wide.to_bits()), (bit, u64::from(bit))));
        }
    });
}

#[test]
fn normalization_rounds_the_smallest_lane_after_scaling() {
    run(|| {
        // The second component is just below 5/9 of a least subnormal
        // after normalization. Rounding it at the scale step loses it.
        let row =
            info_span!("arrange").in_scope(|| [2.25 * 2f64.powi(1022), 1.25 * 2f64.powi(-52)]);
        let unit = info_span!("act").in_scope(|| {
            SimdCow::<_, Scalar, Unaligned>::borrow_slice(&row)
                .unwrap()
                .normalize()
        });
        info_span!("assert").in_scope(|| assert_eq!(unit.as_ref(), &[1., f64::from_bits(1)]));
    });
}
