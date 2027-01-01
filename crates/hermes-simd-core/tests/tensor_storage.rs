//! Public tensor boundaries with independently enumerated addressing.
use hermes_simd_core::{ColMajor, RowMajor, TensorError, TensorView};
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn strided_admission_matches_all_reachable_offsets() {
    let _trace = trace();
    let mut storage =
        info_span!("arrange").in_scope(|| core::array::from_fn::<_, 13, _>(|i| i + 11));
    let _act = info_span!("act").entered();
    let _check = info_span!("assert").entered();
    for rows in 0..=3 {
        for cols in 0..=3 {
            for a in 0..=4 {
                for b in 0..=4 {
                    for len in 0..=storage.len() {
                        check_layout(&mut storage[..len], [rows, cols], [a, b]);
                    }
                }
            }
        }
    }
}

fn check_layout(data: &mut [usize], shape: [usize; 2], strides: [usize; 2]) {
    let [rows, cols] = shape;
    let [a, b] = strides;
    let len = data.len();
    let valid = rows * cols <= len && (0..rows).all(|i| (0..cols).all(|j| i * a + j * b < len));
    let mutable = TensorView::<_, 2, RowMajor, &mut [_]>::with_strides_mut(data, shape, strides);
    assert_eq!(mutable.is_ok(), valid, "{shape:?} {strides:?} {len}");
    let view = TensorView::<_, 2>::with_strides(data, shape, strides);
    assert_eq!(view.is_ok(), valid, "{shape:?} {strides:?} {len}");
    if let Ok(t) = view {
        for i in 0..rows {
            for j in 0..cols {
                let expected = 11 + i * a + j * b;
                assert_eq!(t.get([i, j]), Ok(expected));
                // SAFETY: both indices are in shape and the independent
                // enumeration above established that the offset is in storage.
                assert_eq!(unsafe { t.get_unchecked([i, j]) }, expected);
            }
        }
    } else {
        assert_eq!(view.err(), Some(TensorError::ShapeMismatch));
    }
}

#[test]
fn unrepresentable_products_and_spans_are_rejected() {
    let _trace = trace();
    let (max, mut data) = info_span!("arrange").in_scope(|| (usize::MAX, [2, 3, 5, 7, 11, 13]));
    let overflow = [max / 2 + 1, 2];
    let cases = info_span!("act").in_scope(|| {
        [
            TensorView::<_, 2>::new(&data, overflow).err(),
            TensorView::<_, 2, ColMajor>::new_col_major(&data, overflow).err(),
            TensorView::<_, 1>::new(&data, [0])
                .unwrap()
                .reshape(overflow)
                .err(),
            TensorView::<_, 2>::with_strides(&data, [2, 2], [max, 1]).err(),
            TensorView::<_, 2>::with_strides(&data, [3, 2], [max / 2 + 1, 0]).err(),
            TensorView::<_, 2, RowMajor, &mut [_]>::new_mut(&mut data, overflow).err(),
            TensorView::<_, 2, RowMajor, &mut [_]>::with_strides_mut(&mut data, overflow, [0, 0])
                .err(),
        ]
    });
    info_span!("assert").in_scope(|| assert_eq!(cases, [Some(TensorError::ShapeMismatch); 7]));
}

#[test]
fn empty_and_singleton_axes_never_address_unused_strides() {
    let _trace = trace();
    let max = info_span!("arrange").in_scope(|| usize::MAX);
    let (empty, one, rows) = info_span!("act").in_scope(|| {
        let empty = TensorView::<i32, 3>::new(&[], [max, 2, 0]).unwrap();
        let one = TensorView::<_, 2>::with_strides(&[17], [1, 1], [max, max]).unwrap();
        let rows = TensorView::<i32, 2>::with_strides(&[], [3, 0], [max, max]).unwrap();
        (empty, one, rows)
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(empty.num_elements(), 0);
        assert!(empty.matrix_at(max - 1).unwrap().is_empty());
        let mut data = [31];
        let mut batches =
            TensorView::<_, 3, RowMajor, &mut [_]>::new_mut(&mut data, [max, 2, 0]).unwrap();
        assert!(batches.matrix_at_mut(max - 1).unwrap().is_empty());
        assert_eq!(data, [31]);
        assert!(rows.row_view(2).unwrap().is_empty());
        assert_eq!(rows.diag_iter().count(), 0);
        assert_eq!(one.diag_iter().collect::<Vec<_>>(), [17]);
        assert_eq!(one.row_view(0).unwrap().as_slice(), [17]);
        assert_eq!(TensorView::<_, 0>::new(&[23], []).unwrap().get([]), Ok(23));
    });
}

#[test]
fn rows_and_columns_use_the_parent_layout() {
    let _trace = trace();
    let mut data = info_span!("arrange").in_scope(|| [10, 11, 20, 21, 30, 31]);
    let column = info_span!("act")
        .in_scope(|| TensorView::<_, 2, ColMajor>::new_col_major(&data, [2, 3]).unwrap());
    let transposed = TensorView::<_, 2>::new(&data, [3, 2])
        .unwrap()
        .transpose_view();
    info_span!("assert").in_scope(|| {
        for t in [column, transposed] {
            for j in 0..3 {
                assert_eq!(
                    t.col_iter(j).unwrap().collect::<Vec<_>>(),
                    [data[2 * j], data[2 * j + 1]]
                );
            }
            for i in 0..2 {
                assert_eq!(t.row_view(i).err(), Some(TensorError::NotContiguous));
            }
        }
    });
    for stride in [0, 2] {
        let mut t = TensorView::<_, 2, RowMajor, &mut [_]>::with_strides_mut(
            &mut data,
            [2, 3],
            [1, stride],
        )
        .unwrap();
        assert_eq!(t.row_view_mut(1).err(), Some(TensorError::NotContiguous));
        assert_eq!(t.row_view_mut(2).err(), Some(TensorError::IndexOutOfBounds));
    }
    assert_eq!(data, [10, 11, 20, 21, 30, 31]);
}

#[test]
fn mutable_rows_preserve_slack_and_empty_rows() {
    let _trace = trace();
    let mut a = info_span!("arrange").in_scope(|| [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    info_span!("act").in_scope(|| {
        let mut t = TensorView::<_, 2, RowMajor, &mut [_]>::new_mut(&mut a, [2, 3]).unwrap();
        for (i, row) in t.iter_rows_mut().unwrap().enumerate() {
            row.fill(20 + i);
        }
    });
    info_span!("assert").in_scope(|| {
        assert_eq!(a, [20, 20, 20, 21, 21, 21, 7, 8, 9, 10]);
        let mut t = TensorView::<_, 2, RowMajor, &mut [_]>::new_mut(&mut a, [3, 0]).unwrap();
        assert_eq!(
            t.iter_rows_mut()
                .unwrap()
                .map(|row| row.len())
                .collect::<Vec<_>>(),
            [0, 0, 0]
        );
        let mut padded =
            TensorView::<_, 2, RowMajor, &mut [_]>::with_strides_mut(&mut a, [2, 3], [5, 1])
                .unwrap();
        padded.row_view_mut(1).unwrap().set([2], 42).unwrap();
        assert_eq!(a, [20, 20, 20, 21, 21, 21, 7, 42, 9, 10]);
    });
}

#[test]
fn owned_reshape_rechecks_public_storage_metadata() {
    use hermes_simd_core::{AlignedVec, TensorCow};
    let _trace = trace();
    let owned = info_span!("arrange")
        .in_scope(|| TensorCow::<i32, 2>::owned(AlignedVec::from_slice(&[13, 17, 19]), [2, 2]));
    let result = info_span!("act").in_scope(|| owned.reshape([4]));
    info_span!("assert").in_scope(|| {
        assert_eq!(result.err(), Some(TensorError::ShapeMismatch));
        let empty = TensorCow::<i32, 3>::owned(AlignedVec::from_slice(&[]), [usize::MAX, 2, 0]);
        assert_eq!(empty.len(), 0);
        assert!(empty.reshape([0]).unwrap().is_empty());
    });
}
