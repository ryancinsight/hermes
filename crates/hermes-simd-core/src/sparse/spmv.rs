//! Sparse matrix-vector multiplication (`SpMV`) kernels.
//!
//! # Safety
//!
//! Every kernel call in the format-owned child modules is
//! `#[target_feature]`-gated and is therefore sound only on a host implementing
//! `Arch`. That holds by construction rather than by inspection:
//! [`SimdView::new`](crate::view::SimdView::new) returns `None` for an
//! architecture the host cannot execute, and the sparse and copy-on-write
//! constructors assert the same condition. Per-site `SAFETY` comments record
//! only the obligations beyond that capability proof.

mod blocked_coo;
mod csr;
mod dense_with_mask;
mod sellp;

use crate::kernel::SimdStorage;
use crate::scalar::Scalar;

/// Unified trait for sparse matrix-vector multiplication.
pub trait SparseSpMv<T> {
    /// Perform matrix-vector multiplication: `y += A * x`.
    ///
    /// # Overflow
    ///
    /// The following sites for primitive `i8`, `i16`, and `i32` panic
    /// under overflow checks and wrap otherwise:
    ///
    /// - CSR: the sites of [`SparseScaledSpMv::spmv_scaled`] except scaling.
    /// - Blocked COO: scalar products and row sums, vector products, the
    ///   pairwise combine in a double-width block, horizontal reduction, and
    ///   accumulation into `y`.
    /// - SELL-p: scalar products and row sums, vector accumulator combines,
    ///   and full or partial slice accumulation into `y`.
    /// - Dense-with-mask: scalar products and row sums (including a scalar
    ///   tail), vector accumulator combines, full and masked-tail horizontal
    ///   reductions, addition of the masked-tail sum, and accumulation into
    ///   `y`.
    ///
    /// Integer lane multiply-adds in CSR, SELL-p and dense-with-mask wrap in
    /// every profile, for both the product and its accumulation. The
    /// `I8`, `I16` and `I32` newtypes wrap at every arithmetic site.
    ///
    /// # Panics
    /// Panics if the dimensions of `x` or `y` are incompatible with the matrix,
    /// if a raw storage representation is structurally invalid, or under
    /// overflow checks at the primitive-integer sites named under `# Overflow`.
    fn spmv(&self, x: &[T], y: &mut [T]);
}

/// Fused scaled sparse matrix-vector multiplication.
///
/// Implemented only by formats with a fused `y += alpha * A * x` kernel, so a
/// single row pass scales the dot product before the single `y[r]` write
/// instead of replaying the row for a separate `axpy`. Formats without a
/// fused kernel keep [`SparseSpMv`].
pub trait SparseScaledSpMv<T> {
    /// Perform scaled matrix-vector multiplication: `y += alpha * A * x`.
    ///
    /// `alpha == 0` (either sign) returns after the size checks with `y`
    /// bit-for-bit unchanged like BLAS level 2: `x` and the stored values
    /// are not read, so a non-finite `x` or an overflowing dot product cannot
    /// reach `y`. Otherwise IEEE 754 applies to floats: NaN, infinity or
    /// overflow in a row's dot product, or a NaN `alpha`, propagates into that
    /// row's `y` entry. Rows without stored entries are skipped, so they leave
    /// `y` untouched whatever `alpha` is, a NaN or infinite one included.
    ///
    /// # Floating-point error
    ///
    /// For primitive `f32` and `f64`, let `y₀` be the initial destination
    /// entry and `pⱼ = aᵣⱼ · xⱼ` the exact product for each stored entry
    /// (including any repeated columns). For finite inputs and round-to-nearest
    /// arithmetic without intermediate underflow or overflow, the absolute
    /// error from `y₀ + alpha · Σ pⱼ` is bounded by
    ///
    /// `u · |y₀| + γₖ · |alpha| · Σ |pⱼ|`, where `γₖ = k·u / (1 − k·u)`
    /// for `k·u < 1`. The unit roundoff `u` is 2⁻²⁴ for `f32` and
    /// 2⁻⁵³ for `f64`. The bound holds under cancellation.
    ///
    /// For a row with `n` entries and the backend's `L` lanes, write
    /// `n = 4·L·g + L·b + r` with `0 ≤ b < 4` and `0 ≤ r < L`.
    /// When `n ≥ L`, use `k = g + 2 + b + (L − 1) + r + 2`. Along the
    /// longest path for a vector term this counts at most `g` fused
    /// multiply-adds, two combines, `b` residual lane blocks, `L − 1`
    /// horizontal additions, `r` tail additions, then the scale and final
    /// addition. A scalar tail term undergoes at most `r + 3` roundings
    /// (its product, the tail additions, the scale and the final addition).
    /// Use `k = n + 3` when `0 < n < L`. Empty rows and zero scale are
    /// exact no-ops. The bound uses the standard product-of-rounding-errors
    /// analysis for [inner products](https://doi.org/10.1137/1.9780898718027.ch3).
    ///
    /// # Overflow
    /// For an integer `T` the caller keeps every product, partial sum,
    /// `alpha * dot` and updated `y` entry inside the range of `T`. Otherwise
    /// the result is unspecified and memory-safe. For the primitive `i8`,
    /// `i16` and `i32`, every dispatched backend shares one emulated kernel
    /// with these sites. The lane multiply-add wraps in every profile, also
    /// where it adds a product to a lane accumulator. The vector `+` that
    /// combines the four lane accumulators, the left-to-right horizontal
    /// reduction of the lanes, the scalar tail, the scaling and the `y` update
    /// panic under overflow checks (dev and test profiles) and wrap otherwise;
    /// row length and lane count decide which site an overflow reaches. The
    /// `I8`, `I16` and `I32` newtypes wrap at every site in every profile and
    /// never panic on overflow.
    ///
    /// # Panics
    /// Panics if `x` or `y` is shorter than the column or row count (also for
    /// a zero `alpha`), or, for a primitive integer `T`, on integer overflow
    /// under overflow checks in the accumulator combine, the horizontal
    /// reduction, the scalar tail, the scaling or the `y` update. The lane
    /// multiply-add wraps (see `# Overflow`).
    ///
    /// # Examples
    ///
    /// ```
    /// use hermes_simd_core::sparse::{Csr, CsrData, SparseScaledSpMv, SparseView, Validated, ValidatedData};
    /// use hermes_simd_intrinsics::Scalar;
    ///
    /// let csr = CsrData::new(&[2.0f64, 3.0][..], &[0, 1][..], &[0, 2][..], 1, 2);
    /// let data = ValidatedData::new(csr).expect("invariant: the fixture is valid CSR");
    /// let view = SparseView::<f64, Validated<Csr>, Scalar>::from_validated_csr(data);
    /// let mut y = [4.0];
    /// view.spmv_scaled(0.5, &[2.0, 4.0], &mut y);
    /// assert_eq!(y, [12.0]);
    /// ```
    fn spmv_scaled(&self, alpha: T, x: &[T], y: &mut [T]);
}

/// Build an `Arch::IndexVector` from a slice of `i32` column indices.
///
/// # Safety
/// All implementations of `SimdStorage` in this workspace define `IndexVector`
/// with the layout `[i32; LANE_COUNT]`. This function reads `&[i32]` of length
/// `>= LANE_COUNT` as one `Arch::IndexVector` via an unaligned read (so element
/// alignment, not vector alignment, is the only requirement). The size half of
/// the layout invariant is enforced at compile time per backend by the
/// `const` assert below; the length contract is enforced at runtime.
#[inline(always)]
pub(crate) unsafe fn build_index_vector<T: Scalar, Arch: SimdStorage<T>>(
    cols: &[i32],
) -> Arch::IndexVector {
    const {
        assert!(
            core::mem::size_of::<Arch::IndexVector>()
                == Arch::LANE_COUNT * core::mem::size_of::<i32>(),
            "IndexVector size must equal LANE_COUNT * size_of::<i32>()"
        );
    };
    assert!(
        cols.len() >= Arch::LANE_COUNT,
        "cols slice length {} is less than LANE_COUNT {}",
        cols.len(),
        Arch::LANE_COUNT
    );
    let ptr = cols.as_ptr().cast::<Arch::IndexVector>();
    // SAFETY: the size assertion and caller-provided slice length establish a
    // complete IndexVector byte range; unaligned access permits slice alignment.
    unsafe { core::ptr::read_unaligned(ptr) }
}

#[inline(always)]
fn validated_index(index: i32) -> usize {
    usize::try_from(index.cast_unsigned()).expect("invariant: validated sparse indices fit usize")
}

#[inline(never)]
fn validate_spmv_sizes(x_len: usize, y_len: usize, ncols: usize, nrows: usize, format_name: &str) {
    assert!(
        x_len >= ncols,
        "x too short for {format_name} ncols (got {x_len}, expected >= {ncols})"
    );
    assert!(
        y_len >= nrows,
        "y too short for {format_name} nrows (got {y_len}, expected >= {nrows})"
    );
}
