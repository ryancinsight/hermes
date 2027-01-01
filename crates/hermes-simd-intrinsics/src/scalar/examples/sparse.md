## Borrowed sparse matrix

```rust
use hermes_simd_core::{Csr, CsrData, Validated};
use hermes_simd_core::sparse::{SparseCow, SparseSpMv};
use hermes_simd_intrinsics::Scalar;

let values = [1.0_f64, 2.0, 3.0];
let col_indices = [0, 2, 1];
let row_ptr = [0, 2, 3];
let data = CsrData::new(&values, &col_indices, &row_ptr, 2, 3);
let matrix = SparseCow::<f64, Validated<Csr>, Scalar>::try_borrowed(data).unwrap();

let x = [10.0, 20.0, 30.0];
let mut y = [0.0; 2];
matrix.spmv(&x, &mut y);

assert_eq!(matrix.nrows(), 2);
assert_eq!(matrix.ncols(), 3);
assert!(matrix.is_borrowed());
assert_eq!(y, [70.0, 60.0]);
```

## Scaled sparse product

```rust
use hermes_simd_core::sparse::{Csr, CsrData, SparseScaledSpMv, SparseView, Validated, ValidatedData};
use hermes_simd_intrinsics::Scalar;

let csr = CsrData::new(&[2.0f64, 3.0][..], &[0, 1][..], &[0, 2][..], 1, 2);
let data = ValidatedData::new(csr).expect("invariant: the fixture is valid CSR");
let view = SparseView::<f64, Validated<Csr>, Scalar>::from_validated_csr(data);
let mut y = [4.0];
view.spmv_scaled(0.5, &[2.0, 4.0], &mut y);
assert_eq!(y, [12.0]);
```
