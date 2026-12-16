//! Compare stable L2 with historical dot/sqrt/scale on each native backend.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use eunomia::{FloatElement, F16};
use hermes_simd::{Scalar, SimdCow, Unaligned};
use hermes_simd_core::{arch::SimdArch, kernel::SimdKernel};
use std::hint::black_box;

fn bench_format<T: FloatElement, Arch: SimdArch + SimdKernel<T>>(c: &mut Criterion, format: &str) {
    let mut group = c.benchmark_group(format!("l2/{}/{format}", Arch::NAME));
    for n in [32, 256, 4_096, 65_536, 1_048_576] {
        // The legacy F16 sum can lose accuracy even on this bounded input.
        // It is a timing baseline, not a correctness oracle.
        let data: Vec<T> = (0..n)
            .map(|i| T::from_f64(0.0625 + f64::from(i % 31) / 256.0))
            .collect();
        let cow = SimdCow::<T, Arch, Unaligned>::borrow_slice(&data).unwrap();
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("legacy_norm", n), &cow, |b, x| {
            b.iter(|| black_box(x.dot(x).unwrap().sqrt()));
        });
        group.bench_with_input(BenchmarkId::new("stable_norm", n), &cow, |b, x| {
            b.iter(|| black_box(x.norm()));
        });
        group.bench_with_input(BenchmarkId::new("legacy_normalize", n), &cow, |b, x| {
            b.iter(|| black_box(x.mul_scalar_cow(T::ONE / x.dot(x).unwrap().sqrt())));
        });
        group.bench_with_input(BenchmarkId::new("stable_normalize", n), &cow, |b, x| {
            b.iter(|| black_box(x.normalize()));
        });
    }
    group.finish();
}

fn bench_arch<Arch>(c: &mut Criterion)
where
    Arch: SimdArch + SimdKernel<f32> + SimdKernel<f64> + SimdKernel<F16>,
{
    bench_format::<f32, Arch>(c, "f32");
    bench_format::<f64, Arch>(c, "f64");
    bench_format::<F16, Arch>(c, "f16");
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
