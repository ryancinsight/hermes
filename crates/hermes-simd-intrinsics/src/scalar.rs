//! Portable SIMD kernels for [`Scalar`](crate::Scalar).
//!
//! These examples exercise the Core interfaces with the concrete scalar backend.
//! All intermediate sums and products in the dense reductions are small integers
//! exactly representable in binary32, regardless of the reduction order.
//!
//! # Examples
#![doc = include_str!("scalar/examples/views.md")]
#![doc = include_str!("scalar/examples/kernel.md")]
#![doc = include_str!("scalar/examples/sparse.md")]
#![doc = include_str!("scalar/examples/tiling.md")]

#[macro_use]
mod float_kernel;

mod emulated;
pub mod f16;
pub mod f32;
pub mod f64;
pub mod tiling;
