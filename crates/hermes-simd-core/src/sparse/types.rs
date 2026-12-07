//! Concrete data structures for sparse matrix formats.

use crate::mask::PackedMask;
use core::marker::PhantomData;

/// Trait providing uniform row/column dimension access for sparse data structs.
pub trait SparseShape {
    /// Number of rows in the matrix.
    fn nrows(&self) -> usize;
    /// Number of columns in the matrix.
    fn ncols(&self) -> usize;
}

/// Generic CSR matrix storage.
#[derive(Clone)]
pub struct CsrMatrix<T, V, I> {
    /// Non-zero values, length `nnz`.
    pub values: V,
    /// Column indices for each non-zero, length `nnz`.
    pub col_indices: I,
    /// Row pointers, length `nrows + 1`.
    pub row_ptr: I,
    /// Number of matrix rows.
    pub nrows: usize,
    /// Number of matrix columns.
    pub ncols: usize,
    pub(crate) _marker: PhantomData<T>,
}

impl<T, V, I> CsrMatrix<T, V, I> {
    /// Create a new `CsrMatrix`.
    #[inline(always)]
    pub fn new(values: V, col_indices: I, row_ptr: I, nrows: usize, ncols: usize) -> Self {
        Self {
            values,
            col_indices,
            row_ptr,
            nrows,
            ncols,
            _marker: PhantomData,
        }
    }
}

impl<T, V: AsRef<[T]>, I> CsrMatrix<T, V, I> {
    /// Number of stored non-zero elements.
    #[inline(always)]
    pub fn nnz(&self) -> usize {
        self.values.as_ref().len()
    }

    /// Fraction of entries that are zero (structural sparsity estimate).
    #[inline]
    pub fn sparsity(&self) -> f64 {
        let total = self.nrows * self.ncols;
        if total == 0 {
            return 0.0;
        }
        1.0 - (self.nnz() as f64 / total as f64)
    }
}

impl<T, V, I> SparseShape for CsrMatrix<T, V, I> {
    #[inline(always)]
    fn nrows(&self) -> usize {
        self.nrows
    }
    #[inline(always)]
    fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<T, V: AsRef<[T]>, I: AsRef<[i32]>> CsrMatrix<T, V, I> {
    /// Return a borrowed representation of this CSR data.
    #[inline]
    pub fn as_borrowed(&self) -> CsrMatrix<T, &[T], &[i32]> {
        CsrMatrix {
            values: self.values.as_ref(),
            col_indices: self.col_indices.as_ref(),
            row_ptr: self.row_ptr.as_ref(),
            nrows: self.nrows,
            ncols: self.ncols,
            _marker: PhantomData,
        }
    }
}

/// Backward-compatible type alias.
pub type CsrData<'a, T> = CsrMatrix<T, &'a [T], &'a [i32]>;

/// Generic Sliced ELLPACK matrix storage.
#[derive(Clone)]
pub struct SellPMatrix<T, const C: usize, V, I> {
    /// Padded non-zero values.
    pub values: V,
    /// Padded column indices.
    pub col_indices: I,
    /// Offsets into `values`/`col_indices` for each row-slice.
    pub slice_ptr: I,
    /// Maximum column count per slice (determines padding).
    pub slice_col_count: I,
    /// Number of matrix rows.
    pub nrows: usize,
    /// Number of matrix columns.
    pub ncols: usize,
    pub(crate) _marker: PhantomData<T>,
}

impl<T, const C: usize, V, I> SellPMatrix<T, C, V, I> {
    /// Create a new `SellPMatrix`.
    #[inline(always)]
    pub fn new(
        values: V,
        col_indices: I,
        slice_ptr: I,
        slice_col_count: I,
        nrows: usize,
        ncols: usize,
    ) -> Self {
        Self {
            values,
            col_indices,
            slice_ptr,
            slice_col_count,
            nrows,
            ncols,
            _marker: PhantomData,
        }
    }

    /// Number of row slices `ceil(nrows / C)`.
    #[inline(always)]
    pub fn nslices(&self) -> usize {
        self.nrows.div_ceil(C)
    }
}

impl<T, const C: usize, V, I> SparseShape for SellPMatrix<T, C, V, I> {
    #[inline(always)]
    fn nrows(&self) -> usize {
        self.nrows
    }
    #[inline(always)]
    fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<T, const C: usize, V: AsRef<[T]>, I: AsRef<[i32]>> SellPMatrix<T, C, V, I> {
    /// Return a borrowed representation of this SELL-p data.
    #[inline]
    pub fn as_borrowed(&self) -> SellPMatrix<T, C, &[T], &[i32]> {
        SellPMatrix {
            values: self.values.as_ref(),
            col_indices: self.col_indices.as_ref(),
            slice_ptr: self.slice_ptr.as_ref(),
            slice_col_count: self.slice_col_count.as_ref(),
            nrows: self.nrows,
            ncols: self.ncols,
            _marker: PhantomData,
        }
    }
}

/// Backward-compatible type alias.
pub type SellPData<'a, T, const C: usize> = SellPMatrix<T, C, &'a [T], &'a [i32]>;

/// Generic Blocked COO matrix storage.
#[derive(Clone)]
pub struct BlockedCooMatrix<T, const BM: usize, const BN: usize, V, I> {
    /// Flattened dense block data.
    pub blocks: V,
    /// Block row indices.
    pub block_row: I,
    /// Block column indices.
    pub block_col: I,
    /// Number of stored blocks.
    pub nblocks: usize,
    /// Number of matrix rows.
    pub nrows: usize,
    /// Number of matrix columns.
    pub ncols: usize,
    pub(crate) _marker: PhantomData<T>,
}

impl<T, const BM: usize, const BN: usize, V, I> BlockedCooMatrix<T, BM, BN, V, I> {
    /// Create a new `BlockedCooMatrix`.
    #[inline(always)]
    pub fn new(
        blocks: V,
        block_row: I,
        block_col: I,
        nblocks: usize,
        nrows: usize,
        ncols: usize,
    ) -> Self {
        Self {
            blocks,
            block_row,
            block_col,
            nblocks,
            nrows,
            ncols,
            _marker: PhantomData,
        }
    }

    /// Total number of stored non-zeros.
    #[inline(always)]
    pub fn nnz(&self) -> usize {
        self.nblocks * BM * BN
    }
}

impl<T, const BM: usize, const BN: usize, V, I> SparseShape for BlockedCooMatrix<T, BM, BN, V, I> {
    #[inline(always)]
    fn nrows(&self) -> usize {
        self.nrows
    }
    #[inline(always)]
    fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<T, const BM: usize, const BN: usize, V: AsRef<[T]>, I: AsRef<[i32]>>
    BlockedCooMatrix<T, BM, BN, V, I>
{
    /// Return a borrowed representation of this Blocked COO data.
    #[inline]
    pub fn as_borrowed(&self) -> BlockedCooMatrix<T, BM, BN, &[T], &[i32]> {
        BlockedCooMatrix {
            blocks: self.blocks.as_ref(),
            block_row: self.block_row.as_ref(),
            block_col: self.block_col.as_ref(),
            nblocks: self.nblocks,
            nrows: self.nrows,
            ncols: self.ncols,
            _marker: PhantomData,
        }
    }
}

/// Backward-compatible type alias.
pub type BlockedCooData<'a, T, const BM: usize, const BN: usize> =
    BlockedCooMatrix<T, BM, BN, &'a [T], &'a [i32]>;

/// Generic Dense matrix with a bit-packed structural non-zero mask.
#[derive(Clone)]
pub struct DenseWithMaskMatrix<T, V, M> {
    /// Dense value array, row-major.
    pub values: V,
    /// Bit-packed non-zero mask ([`PackedMask`]): one bit per element in
    /// row-major element order.
    pub mask: M,
    /// Number of matrix rows.
    pub nrows: usize,
    /// Number of matrix columns.
    pub ncols: usize,
    pub(crate) _marker: PhantomData<T>,
}

impl<T, V, M> DenseWithMaskMatrix<T, V, M> {
    /// Create a new `DenseWithMaskMatrix`.
    #[inline(always)]
    pub fn new(values: V, mask: M, nrows: usize, ncols: usize) -> Self {
        Self {
            values,
            mask,
            nrows,
            ncols,
            _marker: PhantomData,
        }
    }
}

impl<T, V: AsRef<[T]>, W: AsRef<[u64]>> DenseWithMaskMatrix<T, V, PackedMask<W>> {
    /// Count of structurally non-zero entries.
    ///
    /// # Panics
    /// Panics if the value count, mask length, and matrix dimensions do not
    /// describe exactly the same logical matrix shape.
    #[track_caller]
    #[inline]
    pub fn nnz(&self) -> usize {
        self.assert_valid_shape("nnz");
        self.mask.popcount()
    }

    /// Structural sparsity.
    ///
    /// # Panics
    /// Panics if the value count, mask length, and matrix dimensions do not
    /// describe exactly the same logical matrix shape.
    #[track_caller]
    #[inline]
    pub fn sparsity(&self) -> f64 {
        let total = self.assert_valid_shape("sparsity");
        if total == 0 {
            return 0.0;
        }
        1.0 - (self.mask.popcount() as f64 / total as f64)
    }

    /// Return a borrowed representation of this Dense-with-Mask data.
    #[inline]
    pub fn as_borrowed(&self) -> DenseWithMaskMatrix<T, &[T], PackedMask<&[u64]>> {
        DenseWithMaskMatrix {
            values: self.values.as_ref(),
            mask: self.mask.as_view(),
            nrows: self.nrows,
            ncols: self.ncols,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn checked_logical_len(&self) -> Result<usize, crate::SimdError> {
        let Some(required) = self.nrows.checked_mul(self.ncols) else {
            return Err(crate::SimdError::LengthMismatch);
        };
        if self.values.as_ref().len() != required || self.mask.len() != required {
            return Err(crate::SimdError::LengthMismatch);
        }
        Ok(required)
    }

    #[track_caller]
    #[inline]
    pub(crate) fn assert_valid_shape(&self, operation: &str) -> usize {
        self.checked_logical_len().unwrap_or_else(|_| {
            panic!(
                "DenseWithMask {operation}: values {}, mask {}, and shape {}x{} must have the same logical length",
                self.values.as_ref().len(),
                self.mask.len(),
                self.nrows,
                self.ncols
            )
        })
    }
}

impl<T, V, M> SparseShape for DenseWithMaskMatrix<T, V, M> {
    #[inline(always)]
    fn nrows(&self) -> usize {
        self.nrows
    }
    #[inline(always)]
    fn ncols(&self) -> usize {
        self.ncols
    }
}

/// Borrowed dense-with-mask storage: dense values plus a bit-packed mask view.
pub type DenseWithMaskData<'a, T> = DenseWithMaskMatrix<T, &'a [T], PackedMask<&'a [u64]>>;

/// Sparse storage whose structural invariants have been checked once at
/// construction.
#[derive(Clone)]
pub struct ValidatedData<S> {
    inner: S,
}

impl<S> ValidatedData<S> {
    /// Validate sparse storage and wrap it in the validated typestate.
    ///
    /// # Errors
    /// Returns the format-specific validation error if `inner` is malformed.
    #[inline]
    pub fn new(inner: S) -> Result<Self, crate::SimdError>
    where
        S: SparseValidate,
    {
        inner.validate()?;
        Ok(Self { inner })
    }

    pub(crate) fn new_unchecked(inner: S) -> Self {
        Self { inner }
    }

    /// Borrow the validated storage.
    #[inline(always)]
    pub fn storage(&self) -> &S {
        &self.inner
    }

    /// Consume the typestate wrapper and return the underlying storage.
    #[inline(always)]
    pub fn into_inner(self) -> S {
        self.inner
    }
}

impl<'a, T> ValidatedData<CsrData<'a, T>> {
    /// Validate borrowed CSR with unsigned 32-bit column indices and row offsets.
    ///
    /// The values and both index slices are borrowed for the lifetime of the
    /// returned view. Hermes reuses the signed CSR validator and kernels, and
    /// each index and offset must fit in `i32`. Retain the validated view to
    /// reuse it across multiplications.
    ///
    /// # Errors
    /// Returns the same structural errors as [`Self::new`]. An unsigned
    /// column or intermediate offset above `i32::MAX` is rejected as
    /// [`crate::SimdError::IndexOutOfBounds`]. A terminal offset above
    /// `i32::MAX` is rejected as [`crate::SimdError::LengthMismatch`].
    #[inline]
    pub fn try_from_unsigned_indices(
        values: &'a [T],
        col_indices: &'a [u32],
        row_ptr: &'a [u32],
        nrows: usize,
        ncols: usize,
    ) -> Result<Self, crate::SimdError> {
        // u32 and i32 have identical size and alignment. If the high bit is
        // set, the signed validator rejects the resulting negative index.
        Self::new(CsrData::new(
            values,
            eunomia::layout::cast_slice(col_indices),
            eunomia::layout::cast_slice(row_ptr),
            nrows,
            ncols,
        ))
    }
}

impl<S> core::ops::Deref for ValidatedData<S> {
    type Target = S;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<S: SparseShape> SparseShape for ValidatedData<S> {
    #[inline(always)]
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    #[inline(always)]
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }
}

impl<S> SparseValidate for ValidatedData<S> {
    #[inline(always)]
    fn validate(&self) -> Result<(), crate::SimdError> {
        Ok(())
    }
}

/// Trait for validating the structural soundness of sparse matrices.
pub trait SparseValidate {
    /// Validate structural correctness and bounds checks.
    ///
    /// # Errors
    /// Returns [`crate::SimdError::LengthMismatch`] when storage lengths or
    /// row-pointer endpoints are inconsistent, or
    /// [`crate::SimdError::IndexOutOfBounds`] when an index is invalid.
    fn validate(&self) -> Result<(), crate::SimdError>;
}

impl<T, V: AsRef<[T]>, I: AsRef<[i32]>> SparseValidate for CsrMatrix<T, V, I> {
    fn validate(&self) -> Result<(), crate::SimdError> {
        let values = self.values.as_ref();
        let col_indices = self.col_indices.as_ref();
        let row_ptr = self.row_ptr.as_ref();

        if col_indices.len() != values.len() {
            return Err(crate::SimdError::LengthMismatch);
        }
        let Some((&first, row_ends)) = row_ptr.split_first() else {
            return Err(crate::SimdError::LengthMismatch);
        };
        if row_ends.len() != self.nrows {
            return Err(crate::SimdError::LengthMismatch);
        }
        if first != 0 {
            return Err(crate::SimdError::IndexOutOfBounds);
        }
        if usize::try_from(row_ptr[self.nrows]).ok() != Some(values.len()) {
            return Err(crate::SimdError::LengthMismatch);
        }

        // A nondecreasing sequence from zero to values.len() bounds every
        // intermediate offset. Carry the preceding offset across iterations.
        let mut previous = first;
        for &end in row_ends {
            if end < previous {
                return Err(crate::SimdError::IndexOutOfBounds);
            }
            previous = end;
        }
        for &col in col_indices {
            // Compare in `usize` after the sign check: an `i32` bound
            // (`ncols as i32`) would truncate for 2^31 or more columns and
            // misreport valid indices.
            if col < 0 || col as usize >= self.ncols {
                return Err(crate::SimdError::IndexOutOfBounds);
            }
        }
        Ok(())
    }
}

impl<T, const C: usize, V: AsRef<[T]>, I: AsRef<[i32]>> SparseValidate for SellPMatrix<T, C, V, I> {
    fn validate(&self) -> Result<(), crate::SimdError> {
        let values = self.values.as_ref();
        let col_indices = self.col_indices.as_ref();
        let slice_ptr = self.slice_ptr.as_ref();
        let slice_col_count = self.slice_col_count.as_ref();

        if col_indices.len() != values.len() {
            return Err(crate::SimdError::LengthMismatch);
        }
        let nslices = self.nslices();
        if slice_ptr.len() < nslices + 1 {
            return Err(crate::SimdError::LengthMismatch);
        }
        if slice_col_count.len() < nslices {
            return Err(crate::SimdError::LengthMismatch);
        }
        if slice_ptr[0] != 0 {
            return Err(crate::SimdError::IndexOutOfBounds);
        }
        for s in 0..nslices {
            let start = slice_ptr[s];
            let end = slice_ptr[s + 1];
            if start < 0 || end < start || end as usize > values.len() {
                return Err(crate::SimdError::IndexOutOfBounds);
            }
            let col_count = slice_col_count[s];
            if col_count < 0 {
                return Err(crate::SimdError::IndexOutOfBounds);
            }
            // Checked slice extent: on 32-bit targets `col_count * C` can wrap
            // `usize`, which would make this guard pass vacuously.
            let Some(slice_end) = (col_count as usize)
                .checked_mul(C)
                .and_then(|elems| elems.checked_add(start as usize))
            else {
                return Err(crate::SimdError::LengthMismatch);
            };
            if slice_end > values.len() {
                return Err(crate::SimdError::LengthMismatch);
            }
        }
        for &col in col_indices {
            // Compare in `usize` after the sign check: an `i32` bound
            // (`ncols as i32`) would truncate for 2^31 or more columns and
            // misreport valid indices.
            if col < 0 || col as usize >= self.ncols {
                return Err(crate::SimdError::IndexOutOfBounds);
            }
        }
        Ok(())
    }
}

impl<T, const BM: usize, const BN: usize, V: AsRef<[T]>, I: AsRef<[i32]>> SparseValidate
    for BlockedCooMatrix<T, BM, BN, V, I>
{
    fn validate(&self) -> Result<(), crate::SimdError> {
        let blocks = self.blocks.as_ref();
        let block_row = self.block_row.as_ref();
        let block_col = self.block_col.as_ref();

        // Checked product (mirroring `DenseWithMask::checked_logical_len`): a
        // wrapped `nblocks * BM * BN` would make this guard pass vacuously for
        // pathological descriptors.
        let Some(block_elems) = self
            .nblocks
            .checked_mul(BM)
            .and_then(|blocks| blocks.checked_mul(BN))
        else {
            return Err(crate::SimdError::LengthMismatch);
        };
        if blocks.len() < block_elems {
            return Err(crate::SimdError::LengthMismatch);
        }
        if block_row.len() < self.nblocks {
            return Err(crate::SimdError::LengthMismatch);
        }
        if block_col.len() < self.nblocks {
            return Err(crate::SimdError::LengthMismatch);
        }
        if self.nblocks == 0 {
            return Ok(());
        }
        // Compute the largest valid origin instead of adding a block
        // dimension to each untrusted coordinate.
        let last_row = self
            .nrows
            .checked_sub(BM)
            .ok_or(crate::SimdError::IndexOutOfBounds)?;
        let last_col = self
            .ncols
            .checked_sub(BN)
            .ok_or(crate::SimdError::IndexOutOfBounds)?;
        // The unsigned representations of negative coordinates are all above
        // i32::MAX. Cap the bounds so one comparison per axis rejects both
        // negative origins and origins beyond the matrix.
        let last_row = last_row.min(i32::MAX as usize) as u32;
        let last_col = last_col.min(i32::MAX as usize) as u32;
        for (&row, &col) in block_row[..self.nblocks]
            .iter()
            .zip(&block_col[..self.nblocks])
        {
            if row.cast_unsigned() > last_row || col.cast_unsigned() > last_col {
                return Err(crate::SimdError::IndexOutOfBounds);
            }
        }
        Ok(())
    }
}

impl<T, V: AsRef<[T]>, W: AsRef<[u64]>> SparseValidate
    for DenseWithMaskMatrix<T, V, PackedMask<W>>
{
    fn validate(&self) -> Result<(), crate::SimdError> {
        self.checked_logical_len()?;
        Ok(())
    }
}
