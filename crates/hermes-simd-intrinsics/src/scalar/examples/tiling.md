## Tiling strategy

```rust
use hermes_simd_core::tiling::{TilingPolicy, TilingStrategy};
use hermes_simd_core::view::SimdView;
use hermes_simd_core::align::Unaligned;
use hermes_simd_intrinsics::Scalar;

let a = [1.0_f32; 4];
let b = [2.0_f32; 4];
let va = SimdView::<f32, Scalar, Unaligned>::new(&a).unwrap();
let vb = SimdView::<f32, Scalar, Unaligned>::new(&b).unwrap();
let dot = <TilingPolicy<1, 1> as TilingStrategy<f32, Scalar, Unaligned>>::dot(&va, &vb)
    .expect("lengths equal");
assert_eq!(dot, 8.0_f32);
```

## Tiled dot product

```rust
use hermes_simd_core::tiling::tiled_dot;
use hermes_simd_core::view::SimdView;
use hermes_simd_core::align::Unaligned;
use hermes_simd_intrinsics::Scalar;

let a = [1.0_f32, 2.0, 3.0, 4.0];
let b = [1.0_f32, 1.0, 1.0, 1.0];
let va = SimdView::<f32, Scalar, Unaligned>::new(&a).unwrap();
let vb = SimdView::<f32, Scalar, Unaligned>::new(&b).unwrap();
// TILE_M = 4 unrolls into 4 independent FMA accumulators.
let result = tiled_dot::<f32, Scalar, Unaligned, 4>(&va, &vb).unwrap();
assert_eq!(result, 10.0_f32);
```
