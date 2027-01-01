## Dense view length

```rust
use hermes_simd_core::compute::ComputeView;
use hermes_simd_core::view::SimdView;
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::align::Unaligned;
use hermes_simd_core::execution::Unmasked;

let data = [1.0_f32; 16];
let view: SimdView<'_, f32, Scalar, Unaligned, Unmasked, &[f32]> =
    SimdView::new(&data).unwrap();
assert_eq!(view.len(), 16);
assert!(!view.is_empty());
```

## Dense sum

```rust
use hermes_simd_core::compute::{ComputeView, ComputeReduce};
use hermes_simd_core::view::SimdView;
use hermes_simd_core::ops::Sum;
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::align::Unaligned;
use hermes_simd_core::execution::Unmasked;

let data = [1.0_f32; 8];
let view: SimdView<'_, f32, Scalar, Unaligned, Unmasked, &[f32]> =
    SimdView::new(&data).unwrap();
let total: f32 = view.compute_reduce(Sum);
assert_eq!(total, 8.0_f32);
```

## Borrowed tensor storage

```rust
use hermes_simd_core::tensor::TensorView;
use hermes_simd_intrinsics::Scalar;
use hermes_simd_core::align::Unaligned;

let data = [1.0f32, 2.0, 3.0, 4.0];
let t = TensorView::<f32, 1>::new(&data, [4]).unwrap();
let view = t.into_simd_view::<Scalar, Unaligned>().unwrap();
assert_eq!(view.as_slice(), &data);
assert!(core::ptr::eq(view.as_slice(), data.as_slice()));
```
