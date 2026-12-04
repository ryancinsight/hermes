use super::*;

#[test]
fn test_spmv_csr_identity() {
    // 3x3 identity
    let values = [1.0f32, 1.0, 1.0];
    let col_indices = [0i32, 1, 2];
    let row_ptr = [0i32, 1, 2, 3];
    let data = CsrData::new(&values[..], &col_indices[..], &row_ptr[..], 3, 3);
    let x = [5.0f32, 7.0, 11.0];
    let mut y = [0.0f32; 3];
    spmv_csr::<f32>(validated(data), &x, &mut y);
    assert_eq!(y, [5.0, 7.0, 11.0]);
}

#[test]
fn test_spmv_csr_rejects_out_of_range_column() {
    // A column index of 3 is out of range for a 3-column matrix; the SIMD gather
    // would otherwise read out of bounds, so the kernel must reject it.
    let values = [1.0f32, 1.0, 1.0];
    let col_indices = [0i32, 3, 2]; // 3 >= ncols
    let row_ptr = [0i32, 1, 2, 3];
    let data = CsrData::new(&values[..], &col_indices[..], &row_ptr[..], 3, 3);
    assert_eq!(
        ValidatedData::new(data).err(),
        Some(SimdError::IndexOutOfBounds)
    );
}

#[test]
fn test_spmv_csr_accumulates() {
    // 2x2 all-ones matrix
    let values = [1.0f32, 1.0, 1.0, 1.0];
    let col_indices = [0i32, 1, 0, 1];
    let row_ptr = [0i32, 2, 4];
    let data = CsrData::new(&values[..], &col_indices[..], &row_ptr[..], 2, 2);
    let x = [3.0f32, 4.0];
    let mut y = [1.0f32; 2]; // y starts at 1.0 to test accumulation
    spmv_csr::<f32>(validated(data), &x, &mut y);
    // y[0] = 1 + (1*3 + 1*4) = 8; y[1] = 1 + (1*3 + 1*4) = 8
    assert_eq!(y, [8.0, 8.0]);
}

#[test]
fn unsigned_csr_borrows_storage_and_dispatches() {
    fn check<T: SimdOps>()
    where
        Scalar: SimdKernel<T>,
    {
        let values = [exact_element::<T>(2), exact_element::<T>(-1)];
        let columns = [1_u32, 0];
        let offsets = [0_u32, 1, 1, 2];
        let data = ValidatedData::try_from_unsigned_indices(&values, &columns, &offsets, 3, 2)
            .expect("invariant: the unsigned CSR fixture is valid");

        assert_eq!(data.values.as_ptr(), values.as_ptr());
        assert_eq!(data.col_indices.as_ptr().cast::<u32>(), columns.as_ptr());
        assert_eq!(data.row_ptr.as_ptr().cast::<u32>(), offsets.as_ptr());

        let x = [exact_element::<T>(3), exact_element::<T>(5)];
        let initial = [exact_element::<T>(4); 4];
        let mut dispatched = initial;
        let mut scalar = initial;
        let alpha = exact_element::<T>(2);
        spmv_scaled_csr(data.clone(), alpha, &x, &mut dispatched);
        SparseView::<T, Validated<Csr>, Scalar>::from_validated_csr(data).spmv_scaled(
            alpha,
            &x,
            &mut scalar,
        );
        let expected = [24, 4, -2, 4].map(exact_element::<T>);
        assert_eq!(dispatched, expected);
        assert_eq!(scalar, expected);
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn unsigned_csr_checks_signed_range_and_shape() {
    let values = [1.0_f32];
    let max_signed = i32::MAX.unsigned_abs();
    let first_unsigned_only = max_signed + 1;
    let wide_columns = first_unsigned_only as usize + 1;
    let boundary_columns = [max_signed];
    let boundary_offsets = [0, 1];
    let boundary = ValidatedData::try_from_unsigned_indices(
        &values,
        &boundary_columns,
        &boundary_offsets,
        1,
        wide_columns,
    )
    .expect("invariant: a column index of i32::MAX is in the signed range");
    assert_eq!(boundary.col_indices, [i32::MAX]);
    assert_eq!(boundary.row_ptr, [0, 1]);
    assert_eq!((boundary.nrows, boundary.ncols), (1, wide_columns));
    for (columns, offsets, nrows, ncols, error) in [
        (
            [first_unsigned_only],
            &[0_u32, 1][..],
            1,
            wide_columns,
            SimdError::IndexOutOfBounds,
        ),
        (
            [0],
            &[0, first_unsigned_only, 1],
            2,
            1,
            SimdError::IndexOutOfBounds,
        ),
        (
            [0],
            &[0, first_unsigned_only],
            1,
            1,
            SimdError::LengthMismatch,
        ),
        ([1], &[0, 1], 1, 1, SimdError::IndexOutOfBounds),
        ([0], &[0, 1], 2, 1, SimdError::LengthMismatch),
    ] {
        assert_eq!(
            ValidatedData::try_from_unsigned_indices(&values, &columns, offsets, nrows, ncols)
                .err(),
            Some(error)
        );
    }
}
