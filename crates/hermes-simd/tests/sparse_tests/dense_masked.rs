use super::*;

#[test]
fn test_spmv_dense_masked() {
    let values = [1.0f32, 0.0, 0.0, 1.0]; // 2x2 identity
    let mask = PackedMask::from_bools(&[true, false, false, true]);
    let data = DenseWithMaskData::new(&values[..], mask.as_view(), 2, 2);
    let x = [6.0f32, 9.0];
    let mut y = [0.0f32; 2];
    spmv_dense_masked::<f32>(data, &x, &mut y);
    assert_eq!(y, [6.0, 9.0]);
}

#[test]
fn test_spmv_dense_masked_word_boundary_rows() {
    // ncols = 70: each row's packed-mask window spans a 64-bit word boundary
    // and leaves a non-multiple-of-lane-width scalar tail. Verified against an
    // independent dense reference.
    let (nrows, ncols) = (3, 70);
    let values: Vec<f32> = (0..nrows * ncols).map(|i| (i % 7) as f32 - 3.0).collect();
    let mask_bools: Vec<bool> = (0..nrows * ncols).map(|i| i % 3 != 1).collect();
    let x: Vec<f32> = (0..ncols).map(|c| (c % 5) as f32 + 0.5).collect();

    let mask = PackedMask::from_bools(&mask_bools);
    let data = DenseWithMaskData::new(&values, mask.as_view(), nrows, ncols);
    let mut y = vec![0.0f32; nrows];
    spmv_dense_masked::<f32>(data, &x, &mut y);

    let mut want = vec![0.0f32; nrows];
    for r in 0..nrows {
        for c in 0..ncols {
            if mask_bools[r * ncols + c] {
                want[r] += values[r * ncols + c] * x[c];
            }
        }
    }
    assert_eq!(y, want);
}

#[test]
fn test_spmv_dense_masked_skips_empty_groups_and_preserves_accumulation() {
    let (nrows, ncols) = (4, 259);
    let mut bits = vec![false; nrows * ncols];
    for column in [1, 2, 66, 257] {
        bits[ncols + column] = true;
    }
    bits[2 * ncols + 64..2 * ncols + 128].fill(true);
    bits[3 * ncols + 1..].fill(true);

    let values: Vec<f32> = bits
        .iter()
        .enumerate()
        .map(|(i, &active)| {
            if active {
                (i % 7) as f32 + 1.0
            } else {
                f32::NAN
            }
        })
        .collect();
    let mut x: Vec<f32> = (0..ncols).map(|i| (i % 3) as f32 + 1.0).collect();
    x[0] = f32::NAN;
    let mask = PackedMask::from_bools(&bits);
    let data = DenseWithMaskData::new(&values, mask.as_view(), nrows, ncols);
    let mut actual = [1.0f32, 2.0, 3.0, 4.0];
    let mut expected = actual;
    for (row, output) in expected.iter_mut().enumerate() {
        for column in 0..ncols {
            let index = row * ncols + column;
            if bits[index] {
                *output += values[index] * x[column];
            }
        }
    }

    spmv_dense_masked(data, &x, &mut actual);
    assert_eq!(actual, expected);
}

fn assert_dense_masked_short_rows<T: SimdOps + FloatElement>() {
    const WIDTHS: [usize; 6] = [3, 4, 5, 6, 7, 15];
    const NROWS: usize = 3;

    for ncols in WIDTHS {
        let values: Vec<T> = (0..NROWS * ncols)
            .map(|index| T::from_count(index % 5 + 1))
            .collect();
        let x: Vec<T> = (0..ncols)
            .map(|column| T::from_count(column % 4 + 1))
            .collect();
        let mask_bits: Vec<bool> = (0..NROWS * ncols).map(|index| index % 3 != 1).collect();
        let mask = PackedMask::from_bools(&mask_bits);
        let data = DenseWithMaskData::new(&values, mask.as_view(), NROWS, ncols);
        let mut actual = vec![T::from_count(2); NROWS];
        let mut expected = actual.clone();

        for row in 0..NROWS {
            for column in 0..ncols {
                let index = row * ncols + column;
                if mask_bits[index] {
                    expected[row] += values[index] * x[column];
                }
            }
        }

        spmv_dense_masked::<T>(data, &x, &mut actual);
        assert_eq!(actual, expected, "DenseWithMask short-row width {ncols}");
    }
}

#[test]
fn test_spmv_dense_masked_short_rows_all_float_precisions() {
    // All products and sums are small integers, so both reduction orders are
    // exact in f32 and f64. The widths straddle the measured scalar/masked
    // crossover and include the one-full-vector-plus-tail regime.
    assert_dense_masked_short_rows::<f32>();
    assert_dense_masked_short_rows::<f64>();
}

#[test]
fn test_dense_masked_validation_requires_exact_logical_shape() {
    let exact_values = [1.0f32, 2.0, 3.0, 4.0];
    let exact_mask = PackedMask::from_bools(&[true, false, true, false]);
    let exact = ValidatedData::new(DenseWithMaskData::new(
        &exact_values,
        exact_mask.as_view(),
        2,
        2,
    ))
    .expect("exact DenseWithMask shape must validate");
    assert_eq!(exact.storage().values, exact_values);
    assert_eq!(exact.storage().mask.len(), 4);

    let short_values = [1.0f32, 2.0, 3.0];
    assert_eq!(
        ValidatedData::new(DenseWithMaskData::new(
            &short_values,
            exact_mask.as_view(),
            2,
            2,
        ))
        .err(),
        Some(SimdError::LengthMismatch)
    );

    let long_values = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let long_mask = PackedMask::from_bools(&[true, false, true, false, true]);
    assert_eq!(
        ValidatedData::new(DenseWithMaskData::new(
            &long_values,
            exact_mask.as_view(),
            2,
            2,
        ))
        .err(),
        Some(SimdError::LengthMismatch)
    );

    let short_mask = PackedMask::from_bools(&[true, false, true]);
    assert_eq!(
        ValidatedData::new(DenseWithMaskData::new(
            &exact_values,
            short_mask.as_view(),
            2,
            2,
        ))
        .err(),
        Some(SimdError::LengthMismatch)
    );
    assert_eq!(
        ValidatedData::new(DenseWithMaskData::new(
            &exact_values,
            long_mask.as_view(),
            2,
            2,
        ))
        .err(),
        Some(SimdError::LengthMismatch)
    );

    let empty_values: [f32; 0] = [];
    let empty_mask = PackedMask::from_bools(&[]);
    assert_eq!(
        ValidatedData::new(DenseWithMaskData::new(
            &empty_values,
            empty_mask.as_view(),
            usize::MAX,
            2,
        ))
        .err(),
        Some(SimdError::LengthMismatch)
    );
}

#[test]
#[should_panic(expected = "DenseWithMask spmv: values 5, mask 5, and shape 2x2")]
fn test_spmv_dense_masked_rejects_oversized_storage() {
    let values = [1.0f32; 5];
    let mask = PackedMask::from_bools(&[true; 5]);
    let data = DenseWithMaskData::new(&values, mask.as_view(), 2, 2);
    let mut y = [0.0f32; 2];
    spmv_dense_masked(data, &[1.0; 2], &mut y);
}

#[test]
#[should_panic(expected = "DenseWithMask nnz: values 5, mask 5, and shape 2x2")]
fn test_dense_masked_nnz_rejects_oversized_storage() {
    let values = [1.0f32; 5];
    let mask = PackedMask::from_bools(&[true; 5]);
    let data = DenseWithMaskData::new(&values, mask.as_view(), 2, 2);
    let _ = data.nnz();
}

#[test]
#[should_panic(expected = "DenseWithMask sum_values: values 5, mask 5, and shape 2x2")]
fn test_dense_masked_sum_rejects_oversized_storage() {
    let values = [1.0f32; 5];
    let mask = PackedMask::from_bools(&[true; 5]);
    let data = DenseWithMaskData::new(&values, mask.as_view(), 2, 2);
    let cow: SparseCow<f32, DenseWithMask, Scalar> = SparseCow::borrowed(data);
    let _ = cow.sum_values();
}

#[test]
#[should_panic(expected = "DenseWithMask elementwise_mul_dense: values 5, mask 5, and shape 2x2")]
fn test_dense_masked_elementwise_rejects_oversized_storage() {
    let values = [1.0f32; 5];
    let mask = PackedMask::from_bools(&[true; 5]);
    let data = DenseWithMaskData::new(&values, mask.as_view(), 2, 2);
    let cow: SparseCow<f32, DenseWithMask, Scalar> = SparseCow::borrowed(data);
    let mut out = [0.0f32; 5];
    cow.elementwise_mul_dense(&[1.0; 5], &mut out);
}
