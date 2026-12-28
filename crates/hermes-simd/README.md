# hermes-simd

The public facade of the [Hermes](https://github.com/ryancinsight/hermes) SIMD
workspace: a zero-overhead, stable-Rust abstraction over lane-parallel CPU
kernels. Traits, ZST markers, const generics, and full monomorphization keep the
generated machine code identical to a hand-written per-ISA specialization.

Hermes is the Atlas CPU SIMD substrate. It owns per-core vector work, scalar
fallbacks, and ISA dispatch; thread-level scheduling belongs to Moirai and
device execution to Hephaestus.

## What this crate exposes

- The sealed `SimdOps` extension trait over slices.
- Runtime-dispatched free functions — `sum`, `dot`, `masked_dot`,
  `interleaved_complex_*`, `real_mul_to_interleaved_complex_runtime`,
  `spmv_*`, `axpy`, `axpy_rows`, `axpy_rows_batch`, `gemm`.
  `interleaved_complex_*`, `real_interleaved_complex_*`, `spmv_*`, `axpy`,
  `axpy_rows`, `axpy_rows_batch`, `gemm`.
- `dispatch_view` CPUID routing, plus `TargetId` / `dispatch_view_to` for
  forcing a specific backend when the host can execute it.
- Flat re-exports of the core abstractions (`hermes-simd-core`), the
  architecture kernels (`hermes-simd-intrinsics`), the monomorphized aliases
  (`hermes-simd-types`), and the Eunomia precision ladder.

```rust
use hermes_simd::sum;

let data = vec![1.0f32; 1024];
assert_eq!(sum(&data), 1024.0);
```

## Feature flags

| Feature | Description |
|---------|-------------|
| `std` (default) | Runtime CPU feature detection (`is_x86_feature_detected!`); without it dispatch uses compile-time `cfg!(target_feature)` only |
| `mnemosyne-memory` (default) | Routes `AlignedVec` allocation through the Mnemosyne allocator |
| `libnuma` | Linux NUMA affinity and residency probes via libnuma (links `-lnuma`) |

Compiles on stable Rust; no nightly prerequisites.

## Documentation

- API reference: [docs.rs/hermes-simd](https://docs.rs/hermes-simd)
- Workspace overview, verification policy, and Intel AMX quarantine status:
  the [repository README](https://github.com/ryancinsight/hermes#readme)

## License

MIT OR Apache-2.0

## Reproducible transcendental functions

Unmasked dispatched views of native f32 and f64 slices expose `ln_into`,
`exp_into`, `sin_into`, `cos_into`, `sin_cos_into` and pairwise `pow_into`.
Supply separate output slices of exactly the input length. A mismatch leaves
all outputs untouched. Empty and unaligned slices are supported.

```rust
use hermes_simd::{dispatch_view, Unaligned};
let angles = [0.0_f64, 0.5, 1.0];
let mut sin = [0.0; 3];
let mut cos = [0.0; 3];
dispatch_view::<_, Unaligned>(&angles).unwrap()
    .sin_cos_into(&mut sin, &mut cos).unwrap();
```

The per-backend contract is zero ULP versus libm 0.2.16 with default IEEE
rounding and gradual underflow. Preserve signed zero and normalize NaN
results to the positive quiet NaN. Unlike a reduction, the evaluation
order never depends on vector length. The implementation uses Hermes
registers for polynomial evaluation, quadrant selection, and blocks of
equal square, reciprocal or positive square-root powers. General powers,
large-angle reduction, exceptional lanes and tails use Eunomia scalar
math. These paths preserve the scalar edge cases and rounding order.
No heap storage is required.

Run `cargo test --release --locked -p hermes-simd --test transcendental -- --nocapture`
to see the executed targets. The matching example times 11 retained rounds
after two warmups. SVE is a lane emulator. Its measurements do not establish
native SVE performance.
