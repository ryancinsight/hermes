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
