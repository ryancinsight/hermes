//! Error type for tensor construction and indexing.

/// Error type for tensor construction and indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorError {
    /// The logical count or reachable span exceeds storage, or a reshape changes the count.
    ShapeMismatch,
    /// A row or slice index is out of bounds.
    IndexOutOfBounds,
    /// The requested slice or reshape requires contiguous elements.
    NotContiguous,
}
