//! Hardware intrinsics and backend-specific implementations of SIMD kernels.
//!
//! This crate provides concrete [`BackendKernel`](hermes_simd_core::kernel::BackendKernel)
//! implementations for every
//! supported architecture marker:
//!
//! | Marker          | ISA          | f32 lanes | f64 lanes |
//! |-----------------|--------------|-----------|-----------|
//! | [`Scalar`]      | scalar loop  | 4         | 2         |
//! | [`Avx2`]        | x86 AVX2     | 8         | 4         |
//! | [`Avx512`]      | x86 AVX-512F | 16        | 8         |
//! | [`Neon`]        | `AArch64` NEON | 4         | 2         |
//! | [`SveArch`]    | `AArch64` SVE shape, emulated | 16 | 8 |
//!
//! Also here: the AVX-512 VNNI and 256-bit AVX-VNNI tile multipliers, packed
//! 4-bit hardware unpacking, sliding-attack bitboard backends, and the Intel
//! AMX engine, whose kernels dispatch only where the x86 probe
//! `x86_64::amx::probe` establishes the full CPUID / `XCR0` /
//! OS-permission chain (see the repository README for why all three are
//! required, and for the probe's one-time opt-in side effect).

#![cfg_attr(not(feature = "std"), no_std)]
// Lint policy is inherited from the workspace table (`[lints] workspace = true`).
// `missing_safety_doc` is deliberately NOT suppressed here any more: it had been
// off across the whole crate, which is how `unsafe` public functions came to
// ship without a `# Safety` section.
//
// Library-only denials; see the note in hermes-simd-core's crate root. In-crate
// `#[cfg(test)]` modules print skip notices when the host lacks an ISA, which is
// test output rather than library output.
#![deny(missing_docs)]
#![deny(clippy::unwrap_used, clippy::print_stdout, clippy::print_stderr)]
#![cfg_attr(
    test,
    allow(clippy::unwrap_used, clippy::print_stdout, clippy::print_stderr)
)]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

// `#[runtime_dispatch]` emits absolute paths to the architecture markers
// (`hermes_simd_intrinsics::Avx512`, …). This alias lets an expansion inside
// this crate resolve those paths to the crate itself.
extern crate self as hermes_simd_intrinsics;

use hermes_simd_core::arch::SimdArch;

/// Defines a transparent SIMD wrapper newtype and its `Send + Sync` impls.
///
/// The wrappers in this crate are plain register containers; keeping the
/// boilerplate in one macro avoids repeating the same safety claim for each ISA
/// width while preserving the exact public struct shapes.
macro_rules! define_simd_newtype {
    ($cfg:meta; $(#[$meta:meta])* $vis:vis struct $name:ident(pub $inner:ty);) => {
        #[$cfg]
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Copy, Clone)]
        $vis struct $name(pub $inner);

        #[$cfg]
        unsafe impl Send for $name {}

        #[$cfg]
        unsafe impl Sync for $name {}
    };
}

pub(crate) use define_simd_newtype;

/// Implements `BackendKernel<$t>` for `$arch` as a lane-emulated `[T; N]` backend.
///
/// Used for the `Scalar` marker and for `(type, arch)` pairs without native
/// register support; each method is a per-lane loop the optimizer is free to
/// auto-vectorize.
#[macro_export]
macro_rules! impl_emulated_kernel {
    ($arch:ty, $t:ty, $lanes:expr, $cfg:meta) => {
        #[$cfg]
        impl hermes_simd_core::kernel::BackendKernel<$t> for $arch {
            type Vector = [$t; $lanes];
            type Mask = [bool; $lanes];
            type IndexVector = [i32; $lanes];
            const LANE_COUNT: usize = $lanes;
            const UNROLL_FACTOR: usize = 4;

            #[inline(always)]
            unsafe fn load_aligned(ptr: *const $t) -> Self::Vector {
                let mut v = [<$t as hermes_simd_core::scalar::NumericElement>::ZERO; $lanes];
                core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), $lanes);
                v
            }

            #[inline(always)]
            unsafe fn load_unaligned(ptr: *const $t) -> Self::Vector {
                let mut v = [<$t as hermes_simd_core::scalar::NumericElement>::ZERO; $lanes];
                core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr(), $lanes);
                v
            }

            #[inline(always)]
            unsafe fn store_aligned(ptr: *mut $t, val: Self::Vector) {
                core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, $lanes);
            }

            #[inline(always)]
            unsafe fn store_unaligned(ptr: *mut $t, val: Self::Vector) {
                core::ptr::copy_nonoverlapping(val.as_ptr(), ptr, $lanes);
            }

            #[inline(always)]
            unsafe fn add(a: Self::Vector, b: Self::Vector) -> Self::Vector {
                core::array::from_fn(|i| a[i] + b[i])
            }

            #[inline(always)]
            unsafe fn mul(a: Self::Vector, b: Self::Vector) -> Self::Vector {
                core::array::from_fn(|i| a[i] * b[i])
            }

            #[inline(always)]
            unsafe fn sub(a: Self::Vector, b: Self::Vector) -> Self::Vector {
                core::array::from_fn(|i| a[i] - b[i])
            }

            #[inline(always)]
            unsafe fn neg(a: Self::Vector) -> Self::Vector {
                core::array::from_fn(|i| {
                    hermes_simd_core::ops::UnaryOp::apply_scalar(hermes_simd_core::ops::Neg, a[i])
                })
            }

            #[inline(always)]
            unsafe fn fmadd(a: Self::Vector, b: Self::Vector, c: Self::Vector) -> Self::Vector {
                core::array::from_fn(|i| {
                    <$t as hermes_simd_core::scalar::NumericElement>::scalar_fmadd(a[i], b[i], c[i])
                })
            }

            #[inline(always)]
            unsafe fn sum_reduce(v: Self::Vector) -> $t {
                v.iter().copied().fold(
                    <$t as hermes_simd_core::scalar::NumericElement>::ZERO,
                    |acc, x| acc + x,
                )
            }

            // masked_load_unaligned / masked_store_unaligned / masked_add /
            // masked_mul / masked_fmadd / masked_sum_reduce are inherited from the
            // `BackendKernel` scalar-emulated defaults (blend / generic_masked_*),
            // which are bit-identical to the per-element loops they replaced.

            #[inline(always)]
            unsafe fn compress(src: Self::Vector, mask: Self::Mask) -> Self::Vector {
                let mut out = [<$t as hermes_simd_core::scalar::NumericElement>::ZERO; $lanes];
                let mut k = 0;
                for i in 0..$lanes {
                    if mask[i] {
                        out[k] = src[i];
                        k += 1;
                    }
                }
                out
            }

            #[inline(always)]
            unsafe fn expand(
                src: Self::Vector,
                mask: Self::Mask,
                fill: Self::Vector,
            ) -> Self::Vector {
                let mut out = fill;
                let mut k = 0;
                for i in 0..$lanes {
                    if mask[i] {
                        out[i] = src[k];
                        k += 1;
                    }
                }
                out
            }

            #[inline(always)]
            unsafe fn gather(base: *const $t, indices: Self::IndexVector) -> Self::Vector {
                core::array::from_fn(|i| *base.add(indices[i] as usize))
            }

            #[inline(always)]
            unsafe fn gather_masked(
                base: *const $t,
                indices: Self::IndexVector,
                mask: Self::Mask,
                src: Self::Vector,
            ) -> Self::Vector {
                core::array::from_fn(|i| {
                    if mask[i] {
                        *base.add(indices[i] as usize)
                    } else {
                        src[i]
                    }
                })
            }

            #[inline(always)]
            unsafe fn mask_from_bools(bits: &[bool]) -> Self::Mask {
                debug_assert_eq!(bits.len(), $lanes);
                core::array::from_fn(|i| bits[i])
            }

            #[inline(always)]
            unsafe fn leading_k_mask(k: usize) -> Self::Mask {
                core::array::from_fn(|i| i < k)
            }

            #[inline(always)]
            unsafe fn zero() -> Self::Vector {
                [<$t as hermes_simd_core::scalar::NumericElement>::ZERO; $lanes]
            }

            #[inline(always)]
            unsafe fn splat(val: $t) -> Self::Vector {
                [val; $lanes]
            }

            #[inline(always)]
            unsafe fn mask_to_bitmask(mask: Self::Mask) -> u64 {
                let mut m = 0u64;
                for i in 0..$lanes {
                    if mask[i] {
                        m |= 1u64 << i;
                    }
                }
                m
            }

            #[inline(always)]
            unsafe fn mask_to_vector(mask: Self::Mask) -> Self::Vector {
                core::array::from_fn(|i| {
                    if mask[i] {
                        <$t as hermes_simd_core::scalar::NumericElement>::ALL_ONES
                    } else {
                        <$t as hermes_simd_core::scalar::NumericElement>::ZERO
                    }
                })
            }

            #[inline(always)]
            unsafe fn vector_to_mask(v: Self::Vector) -> Self::Mask {
                core::array::from_fn(|i| {
                    // Masking with `SIGN_MASK` and counting bits keeps the test
                    // bit-level for every element type: comparing the masked
                    // lane against `ZERO` would misreport floating-point lanes,
                    // whose sign-only pattern is `-0.0` and compares *equal* to
                    // `ZERO` under IEEE semantics.
                    <$t as hermes_simd_core::scalar::NumericElement>::count_ones(
                        <$t as hermes_simd_core::scalar::NumericElement>::bitand(
                            v[i],
                            <$t as hermes_simd_core::scalar::NumericElement>::SIGN_MASK,
                        ),
                    ) != 0
                })
            }
        }
    };
}

pub mod aarch64;
pub mod bitboard;
mod popcount_bytes;
pub mod scalar;
mod unpack;
pub mod x86_64;

pub use unpack::unpack_int4;

// Re-export SVE marker at crate root for ergonomic access.
pub use aarch64::sve::SveArch;

// Re-export bitboard backend markers.
pub use bitboard::hybrid::HybridSwarMagic;
pub use bitboard::hyperbola::Hyperbola;
pub use bitboard::kogge_stone::KoggeStone;
pub use bitboard::magic::Magic;
pub use bitboard::swar::{Swar, SwarUtils};

/// Returns whether the current x86 host supports native AVX-512 BF16 dot products.
///
/// This is the capability SSOT for the intrinsic backend. It is deliberately
/// separate from the AVX-512F/BW/VL conversion fallback and includes the OS
/// register-state checks provided by Rust's runtime feature detector.
#[inline]
#[must_use]
pub fn has_avx512_bf16() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHED: AtomicU8 = AtomicU8::new(0);
        match CACHED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let supported = std::is_x86_feature_detected!("avx512bf16");
                CACHED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
                supported
            }
        }
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        cfg!(target_feature = "avx512bf16")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86_64::amx::{AmxBatchSession, AmxBf16, AmxConfig, AmxInt8, AmxSession, AmxSessionError};

/// AMX capability SSOT: the CPUID / `XCR0` / OS-permission chain that decides
/// whether tile instructions may execute in this process. See
/// [`x86_64::amx::probe`] for what each platform checks and why CPUID alone is
/// unsound.
#[cfg(target_arch = "x86_64")]
pub use x86_64::amx::{has_amx_bf16, has_amx_int8, has_amx_tile};

// ---------------------------------------------------------------------------
// ZST Architecture Markers
// ---------------------------------------------------------------------------

/// Fallback scalar implementation marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scalar;

/// `x86_64` AVX2 instruction set architecture marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Avx2;

/// `x86_64` AVX-512F instruction set architecture marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Avx512;

/// `x86_64` AVX-VNNI (256-bit VEX-encoded VNNI) instruction set marker.
///
/// Distinct from [`Avx512`]: AVX-VNNI provides `vpdpbusd`/`vpdpwssd` on 256-bit
/// YMM registers without requiring AVX-512, so it accelerates integer dot/GEMM
/// on client CPUs (Alder Lake and newer) that lack AVX-512. The int8 tile kernel
/// uses the unsigned-signed `vpdpbusd` with a `+128` operand bias correction
/// (base AVX-VNNI has no signed-signed `vpdpbssd`; that is the separate
/// `avxvnniint8` feature).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvxVnni;

/// `AArch64` NEON instruction set architecture marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Neon;

// ---------------------------------------------------------------------------
// SimdArch impls
// ---------------------------------------------------------------------------

impl SimdArch for Scalar {
    const NAME: &'static str = "scalar";
    const REGISTER_WIDTH_BITS: u32 = 0;
    const ISA_FAMILY: hermes_simd_core::arch::IsaFamily = hermes_simd_core::arch::IsaFamily::Scalar;
    const FMA_THROUGHPUT_HINT: u32 = 1;

    #[inline]
    fn is_runtime_supported() -> bool {
        true
    }
}

impl SimdArch for Avx2 {
    const NAME: &'static str = "avx2";
    const REGISTER_WIDTH_BITS: u32 = 256;
    const ISA_FAMILY: hermes_simd_core::arch::IsaFamily = hermes_simd_core::arch::IsaFamily::X86;
    const FMA_THROUGHPUT_HINT: u32 = 4;

    #[inline]
    fn is_runtime_supported() -> bool {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
        {
            cfg!(target_feature = "avx2") && cfg!(target_feature = "fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[inline]
    unsafe fn popcount_bytes(data: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx2::<{ popcount_bytes::OP_UNARY }>(data, &[])
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_UNARY }>(data, &[])
        }
    }

    #[inline]
    unsafe fn popcount_bytes_and(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx2::<{ popcount_bytes::OP_AND }>(a, b)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_AND }>(a, b)
        }
    }

    #[inline]
    unsafe fn popcount_bytes_or(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx2::<{ popcount_bytes::OP_OR }>(a, b)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_OR }>(a, b)
        }
    }

    #[inline]
    unsafe fn popcount_bytes_xor(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx2::<{ popcount_bytes::OP_XOR }>(a, b)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_XOR }>(a, b)
        }
    }
}

impl SimdArch for Avx512 {
    const NAME: &'static str = "avx512";
    const REGISTER_WIDTH_BITS: u32 = 512;
    const ISA_FAMILY: hermes_simd_core::arch::IsaFamily = hermes_simd_core::arch::IsaFamily::X86;
    const FMA_THROUGHPUT_HINT: u32 = 8;

    #[inline]
    fn is_runtime_supported() -> bool {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        {
            std::is_x86_feature_detected!("avx512f")
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
        {
            cfg!(target_feature = "avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[inline]
    unsafe fn popcount_bytes(data: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx512::<{ popcount_bytes::OP_UNARY }>(data, &[])
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_UNARY }>(data, &[])
        }
    }

    #[inline]
    unsafe fn popcount_bytes_and(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx512::<{ popcount_bytes::OP_AND }>(a, b)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_AND }>(a, b)
        }
    }

    #[inline]
    unsafe fn popcount_bytes_or(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx512::<{ popcount_bytes::OP_OR }>(a, b)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_OR }>(a, b)
        }
    }

    #[inline]
    unsafe fn popcount_bytes_xor(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        {
            popcount_bytes::popcount_bytes_avx512::<{ popcount_bytes::OP_XOR }>(a, b)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_XOR }>(a, b)
        }
    }
}

impl SimdArch for AvxVnni {
    const NAME: &'static str = "avx_vnni";
    const REGISTER_WIDTH_BITS: u32 = 256;
    const ISA_FAMILY: hermes_simd_core::arch::IsaFamily = hermes_simd_core::arch::IsaFamily::X86;
    // Two 256-bit `vpdpbusd` per cycle on current client cores (Golden Cove / Zen 4).
    const FMA_THROUGHPUT_HINT: u32 = 4;

    #[inline]
    fn is_runtime_supported() -> bool {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        {
            std::is_x86_feature_detected!("avxvnni")
        }
        #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
        {
            false
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[inline]
    unsafe fn popcount_bytes(data: &[u8]) -> usize {
        <Avx2 as SimdArch>::popcount_bytes(data)
    }

    #[inline]
    unsafe fn popcount_bytes_and(a: &[u8], b: &[u8]) -> usize {
        <Avx2 as SimdArch>::popcount_bytes_and(a, b)
    }

    #[inline]
    unsafe fn popcount_bytes_or(a: &[u8], b: &[u8]) -> usize {
        <Avx2 as SimdArch>::popcount_bytes_or(a, b)
    }

    #[inline]
    unsafe fn popcount_bytes_xor(a: &[u8], b: &[u8]) -> usize {
        <Avx2 as SimdArch>::popcount_bytes_xor(a, b)
    }
}

impl SimdArch for Neon {
    const NAME: &'static str = "neon";
    const REGISTER_WIDTH_BITS: u32 = 128;
    const ISA_FAMILY: hermes_simd_core::arch::IsaFamily =
        hermes_simd_core::arch::IsaFamily::AArch64;
    const FMA_THROUGHPUT_HINT: u32 = 4;

    #[inline]
    fn is_runtime_supported() -> bool {
        cfg!(target_arch = "aarch64")
    }

    #[inline]
    unsafe fn popcount_bytes(data: &[u8]) -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            popcount_bytes::popcount_bytes_neon::<{ popcount_bytes::OP_UNARY }>(data, &[])
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_UNARY }>(data, &[])
        }
    }

    #[inline]
    unsafe fn popcount_bytes_and(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            popcount_bytes::popcount_bytes_neon::<{ popcount_bytes::OP_AND }>(a, b)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_AND }>(a, b)
        }
    }

    #[inline]
    unsafe fn popcount_bytes_or(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            popcount_bytes::popcount_bytes_neon::<{ popcount_bytes::OP_OR }>(a, b)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_OR }>(a, b)
        }
    }

    #[inline]
    unsafe fn popcount_bytes_xor(a: &[u8], b: &[u8]) -> usize {
        #[cfg(target_arch = "aarch64")]
        {
            popcount_bytes::popcount_bytes_neon::<{ popcount_bytes::OP_XOR }>(a, b)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            popcount_bytes::scalar_tail::<{ popcount_bytes::OP_XOR }>(a, b)
        }
    }
}

impl hermes_simd_core::private::Sealed for Scalar {}
impl hermes_simd_core::private::Sealed for Avx2 {}
impl hermes_simd_core::private::Sealed for Avx512 {}
impl hermes_simd_core::private::Sealed for AvxVnni {}
impl hermes_simd_core::private::Sealed for Neon {}
impl hermes_simd_core::private::Sealed for SveArch {}
