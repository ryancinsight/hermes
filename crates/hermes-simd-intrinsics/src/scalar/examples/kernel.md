## Lane count

```rust
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::kernel::BackendKernel;

// SAFETY: `Scalar` requires no special ISA features.
let splat4: <Scalar as BackendKernel<f32>>::Vector =
    unsafe { <Scalar as BackendKernel<f32>>::splat(1.0_f32) };
let sum: f32 = unsafe { <Scalar as BackendKernel<f32>>::sum_reduce(splat4) };
assert_eq!(sum, <Scalar as BackendKernel<f32>>::LANE_COUNT as f32);
assert_eq!(core::mem::size_of::<Scalar>(), 0);
```

## Aligned load

```rust
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::kernel::BackendKernel;

#[repr(align(64))]
struct AlignedBuf([f32; 4]);

let buf = AlignedBuf([1.0, 2.0, 3.0, 4.0]);
// SAFETY: buf is 64-byte aligned and valid for LANE_COUNT reads.
let v = unsafe { <Scalar as BackendKernel<f32>>::load_aligned(buf.0.as_ptr()) };
let sum: f32 = unsafe { <Scalar as BackendKernel<f32>>::sum_reduce(v) };
assert_eq!(sum, 10.0_f32);
```

## Horizontal sum

```rust
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::kernel::BackendKernel;

let data = [1.0_f32, 2.0, 3.0, 4.0];
// SAFETY: Scalar requires no ISA feature; pointer is valid for LANE_COUNT reads.
let v = unsafe { <Scalar as BackendKernel<f32>>::load_unaligned(data.as_ptr()) };
let total: f32 = unsafe { <Scalar as BackendKernel<f32>>::sum_reduce(v) };
assert_eq!(total, 10.0_f32);
```

## Broadcast

```rust
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::kernel::BackendKernel;

// SAFETY: Scalar backend requires no ISA feature.
let v = unsafe { <Scalar as BackendKernel<f32>>::splat(42.0_f32) };
let sum: f32 = unsafe { <Scalar as BackendKernel<f32>>::sum_reduce(v) };
assert_eq!(sum, 42.0_f32 * <Scalar as BackendKernel<f32>>::LANE_COUNT as f32);
```

## Leading lane mask

```rust
use hermes_simd_core::mask::BitMask;
use hermes_simd_core::kernel::SimdStorage;
use hermes_simd_intrinsics::Scalar;

let bm = BitMask::<4>::leading_k(3);
// SAFETY: `Scalar` has no target-feature precondition.
let native: <Scalar as SimdStorage<f32>>::Mask =
    unsafe { bm.to_native_mask::<f32, Scalar>() };

assert_eq!(native, [true, true, true, false]);
```
