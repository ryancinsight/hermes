//! Private stride and offset helpers shared across tensor modules.

use super::error::TensorError;

/// Rank zero contains one scalar. Any empty axis makes the entire domain
/// empty, including when a partial product before that axis overflows.
#[inline]
pub(super) fn cardinality<const N: usize>(shape: &[usize; N]) -> Result<usize, TensorError> {
    match shape.iter().copied().try_fold(1usize, usize::checked_mul) {
        Some(count) => Ok(count),
        None if shape.contains(&0) => Ok(0),
        None => Err(TensorError::ShapeMismatch),
    }
}

/// Preserve the API's logical count bound even for repeated (broadcast) offsets.
#[inline]
pub(super) fn validate_count<const N: usize>(
    shape: &[usize; N],
    len: usize,
) -> Result<usize, TensorError> {
    let count = cardinality(shape)?;
    if count > len {
        Err(TensorError::ShapeMismatch)
    } else {
        Ok(count)
    }
}

/// Nonnegative strides attain their largest offset at the componentwise
/// last index. Every intermediate partial sum for every legal index is
/// bounded by that maximum, so checked admission proves unchecked indexing
/// cannot wrap. An empty domain has no last index and imposes no stride bound.
#[inline]
pub(super) fn validate_storage<const N: usize>(
    shape: &[usize; N],
    strides: &[usize; N],
    len: usize,
) -> Result<(), TensorError> {
    if validate_count(shape, len)? == 0 {
        return Ok(());
    }
    let last = shape
        .iter()
        .zip(strides)
        .try_fold(0usize, |sum, (&size, &step)| {
            sum.checked_add((size - 1).checked_mul(step)?)
        });
    if last.is_some_and(|offset| offset < len) {
        Ok(())
    } else {
        Err(TensorError::ShapeMismatch)
    }
}

/// Compute row-major strides for `shape`: `strides[i] = ∏_{j=i+1..N} shape[j]`.
#[inline(always)]
pub(super) fn row_major_strides<const N: usize>(shape: [usize; N]) -> [usize; N] {
    let mut strides = [1usize; N];
    let mut acc = 1usize;
    let mut i = N;
    while i > 0 {
        i -= 1;
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}

/// Compute flat offset: `∑ idx[i] * strides[i]`.
#[inline(always)]
pub(super) fn compute_offset(idx: &[usize], strides: &[usize]) -> usize {
    let mut offset = 0usize;
    for i in 0..idx.len() {
        offset += idx[i] * strides[i];
    }
    offset
}
