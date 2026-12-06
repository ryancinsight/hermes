//! Compare stable L2 with the historical dot/sqrt/scale path.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use hermes_simd::{Scalar, SimdCow, Unaligned};
use hermes_simd_core::{arch::SimdArch, kernel::SimdKernel};
use std::hint::black_box;

fn bench_arch<Arch: SimdArch + SimdKernel<f32>>(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("l2/{}", Arch::NAME));
    for n in [32, 256, 4_096, 65_536, 1_048_576] {
        let data: Vec<f32> = (0..n).map(|i| (i % 31) as f32 / 31.0 + 0.1).collect();
        let cow = SimdCow::<f32, Arch, Unaligned>::borrow_slice(&data).unwrap();
        group.bench_with_input(BenchmarkId::new("legacy_norm", n), &cow, |b, x| {
            b.iter(|| black_box(x.dot(x).unwrap().sqrt()));
        });
        group.bench_with_input(BenchmarkId::new("stable_norm", n), &cow, |b, x| {
            b.iter(|| black_box(x.norm()));
        });
        group.bench_with_input(BenchmarkId::new("legacy_normalize", n), &cow, |b, x| {
            b.iter(|| black_box(x.mul_scalar_cow(1.0 / x.dot(x).unwrap().sqrt())));
        });
        group.bench_with_input(BenchmarkId::new("stable_normalize", n), &cow, |b, x| {
            b.iter(|| black_box(x.normalize()));
        });
    }
    group.finish();
}

fn l2(c: &mut Criterion) {
    bench_arch::<Scalar>(c);
    #[cfg(target_arch = "x86_64")]
    {
        use hermes_simd::{Avx2, Avx512};
        if Avx2::is_runtime_supported() {
            bench_arch::<Avx2>(c);
        }
        if Avx512::is_runtime_supported() {
            bench_arch::<Avx512>(c);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use hermes_simd::Neon;
        if Neon::is_runtime_supported() {
            bench_arch::<Neon>(c);
        }
    }
}

criterion_group!(benches, l2);
criterion_main!(benches);
