//! Target architecture definition trait with architecture-level constants.
//!
//! `SimdArch` is a sealed-by-convention trait implemented by ZST markers.
//! Constants here are architecture-wide and do not require a scalar type `T` binding,
//! unlike `SimdKernel<T>` which is type-parameterized.

/// ISA family classification for architecture markers.
///
/// Used for compile-time routing and documentation. Does not affect code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IsaFamily {
    /// x86 and `x86_64` (SSE, AVX, AVX-512 families).
    X86,
    /// `AArch64` (NEON, SVE, SME families).
    AArch64,
    /// RISC-V (V extension).
    RiscV,
    /// No vector ISA; pure scalar fallback.
    Scalar,
    /// Other or experimental architecture.
    Other,
}

/// Trait representing a SIMD instruction set architecture.
///
/// Implemented by Zero-Sized Types (ZSTs). Constants are queryable without a scalar
/// type parameter — contrast with `SimdKernel<T>` which requires `T` to be known.
pub trait SimdArch: crate::private::SimdMarker {
    /// Human-readable ISA name (`"avx2"`, `"avx512"`, `"neon"`, `"scalar"`).
    const NAME: &'static str;

    /// Width of vector registers in bits.
    ///
    /// | Architecture | Width |
    /// |---|---|
    /// | `Scalar` | `0` |
    /// | `Neon` | `128` |
    /// | `Avx2` | `256` |
    /// | `Avx512` | `512` |
    const REGISTER_WIDTH_BITS: u32;

    /// ISA family for this architecture.
    const ISA_FAMILY: IsaFamily;

    /// Suggested `TILE_M` value for `tiled_dot` to saturate FMA throughput.
    ///
    /// This is a hint, not a constraint. Optimal values:
    /// - `Scalar`: 1 (no tiling benefit)
    /// - `Neon`: 4 (4 NEON regs × 4-cycle FMA latency)
    /// - `Avx2`: 4 (16 YMM / `TILE_M=4` leaves headroom for loop overhead)
    /// - `Avx512`: 8 (32 ZMM / `TILE_M=8` saturates two FMA ports)
    const FMA_THROUGHPUT_HINT: u32;

    /// Returns true when the current host may execute this architecture's
    /// native instructions from safe wrappers.
    ///
    /// Emulated backends return `true`; native ISA backends must include the
    /// OS-enabled register-state checks covered by the platform feature probe.
    fn is_runtime_supported() -> bool;

    /// Counts the total number of set bits in `data`.
    ///
    /// # Safety
    /// The caller must ensure the host supports this architecture's target
    /// features (guaranteed by [`Self::is_runtime_supported`] checks on view
    /// construction or by runtime dispatch).
    #[inline]
    #[must_use]
    unsafe fn popcount_bytes(data: &[u8]) -> usize {
        popcount_bytes_scalar(data)
    }

    /// Counts the total number of set bits in `a[i] & b[i]` over the shared
    /// prefix `a.len().min(b.len())`.
    ///
    /// # Safety
    /// Same as [`Self::popcount_bytes`].
    #[inline]
    #[must_use]
    unsafe fn popcount_bytes_and(a: &[u8], b: &[u8]) -> usize {
        popcount_bytes_binop_scalar::<{ ByteOp::And as u8 }>(a, b)
    }

    /// Counts the total number of set bits in `a[i] | b[i]` over the shared
    /// prefix `a.len().min(b.len())`.
    ///
    /// # Safety
    /// Same as [`Self::popcount_bytes`].
    #[inline]
    #[must_use]
    unsafe fn popcount_bytes_or(a: &[u8], b: &[u8]) -> usize {
        popcount_bytes_binop_scalar::<{ ByteOp::Or as u8 }>(a, b)
    }

    /// Counts the total number of set bits in `a[i] ^ b[i]` over the shared
    /// prefix `a.len().min(b.len())`.
    ///
    /// # Safety
    /// Same as [`Self::popcount_bytes`].
    #[inline]
    #[must_use]
    unsafe fn popcount_bytes_xor(a: &[u8], b: &[u8]) -> usize {
        popcount_bytes_binop_scalar::<{ ByteOp::Xor as u8 }>(a, b)
    }
}

#[repr(u8)]
enum ByteOp {
    And = 1,
    Or = 2,
    Xor = 3,
}

#[inline(always)]
fn combine_u64<const OP: u8>(a: u64, b: u64) -> u64 {
    match OP {
        1 => a & b,
        2 => a | b,
        _ => a ^ b,
    }
}

#[inline(always)]
fn combine_u8<const OP: u8>(a: u8, b: u8) -> u8 {
    match OP {
        1 => a & b,
        2 => a | b,
        _ => a ^ b,
    }
}

/// Portable `no_std` raw-byte popcount fallback using unrolled `u64` words.
#[inline]
pub(crate) fn popcount_bytes_scalar(data: &[u8]) -> usize {
    let mut total: usize = 0;
    let mut chunks32 = data.chunks_exact(32);
    for c in &mut chunks32 {
        let w0 = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let w1 = u64::from_ne_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        let w2 = u64::from_ne_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
        let w3 = u64::from_ne_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
        total += (w0.count_ones() + w1.count_ones() + w2.count_ones() + w3.count_ones()) as usize;
    }
    let mut chunks8 = chunks32.remainder().chunks_exact(8);
    for c in &mut chunks8 {
        let w = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        total += w.count_ones() as usize;
    }
    for &b in chunks8.remainder() {
        total += b.count_ones() as usize;
    }
    total
}

/// Portable `no_std` binary raw-byte popcount fallback using unrolled `u64` words.
#[inline]
fn popcount_bytes_binop_scalar<const OP: u8>(a: &[u8], b: &[u8]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];
    let mut total: usize = 0;
    let mut chunks32_a = a.chunks_exact(32);
    let mut chunks32_b = b.chunks_exact(32);
    for (ca, cb) in (&mut chunks32_a).zip(&mut chunks32_b) {
        let a0 = u64::from_ne_bytes([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let b0 = u64::from_ne_bytes([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        let a1 = u64::from_ne_bytes([ca[8], ca[9], ca[10], ca[11], ca[12], ca[13], ca[14], ca[15]]);
        let b1 = u64::from_ne_bytes([cb[8], cb[9], cb[10], cb[11], cb[12], cb[13], cb[14], cb[15]]);
        let a2 = u64::from_ne_bytes([
            ca[16], ca[17], ca[18], ca[19], ca[20], ca[21], ca[22], ca[23],
        ]);
        let b2 = u64::from_ne_bytes([
            cb[16], cb[17], cb[18], cb[19], cb[20], cb[21], cb[22], cb[23],
        ]);
        let a3 = u64::from_ne_bytes([
            ca[24], ca[25], ca[26], ca[27], ca[28], ca[29], ca[30], ca[31],
        ]);
        let b3 = u64::from_ne_bytes([
            cb[24], cb[25], cb[26], cb[27], cb[28], cb[29], cb[30], cb[31],
        ]);
        total += (combine_u64::<OP>(a0, b0).count_ones()
            + combine_u64::<OP>(a1, b1).count_ones()
            + combine_u64::<OP>(a2, b2).count_ones()
            + combine_u64::<OP>(a3, b3).count_ones()) as usize;
    }
    let mut chunks8_a = chunks32_a.remainder().chunks_exact(8);
    let mut chunks8_b = chunks32_b.remainder().chunks_exact(8);
    for (ca, cb) in (&mut chunks8_a).zip(&mut chunks8_b) {
        let wa = u64::from_ne_bytes([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
        let wb = u64::from_ne_bytes([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        total += combine_u64::<OP>(wa, wb).count_ones() as usize;
    }
    for (&ba, &bb) in chunks8_a
        .remainder()
        .iter()
        .zip(chunks8_b.remainder().iter())
    {
        total += combine_u8::<OP>(ba, bb).count_ones() as usize;
    }
    total
}

/// Panics unless `Arch` can execute on this host.
///
/// Kernel methods are `#[target_feature]`-gated, so invoking one on a host
/// lacking those features is undefined behavior. Types parameterized by `Arch`
/// call this where they are built, which turns "the host supports `Arch`" into
/// an invariant of holding the value — the discharge every `unsafe` kernel call
/// downstream relies on. Constructors that can report failure return `None`
/// instead of calling this.
///
/// The probe caches its CPUID result, so repeated calls are a relaxed load.
///
/// # Panics
/// If `Arch::is_runtime_supported()` is false.
#[inline]
pub(crate) fn assert_arch_executable<Arch: SimdArch>() {
    assert!(
        Arch::is_runtime_supported(),
        "SIMD target {} is not supported or enabled on this host",
        Arch::NAME
    );
}
