//! Raw-byte SIMD population count kernels (`u64` / byte-lane accumulation).
//!
//! Operating on raw bytes guarantees exact counts independent of element type
//! `T` and eliminates narrow-accumulator overflow (`i8`, `i16`, `F16`, `Bf16`,
//! `f32`). All kernels return exact `usize` counts bounded by `8 * len`.

/// Bitwise combination mode for raw-byte popcount kernels.
pub(crate) const OP_UNARY: u8 = 0;
pub(crate) const OP_AND: u8 = 1;
pub(crate) const OP_OR: u8 = 2;
pub(crate) const OP_XOR: u8 = 3;

#[inline]
pub(crate) fn scalar_tail<const OP: u8>(a: &[u8], b: &[u8]) -> usize {
    let mut total: usize = 0;
    if OP == OP_UNARY {
        let mut chunks8 = a.chunks_exact(8);
        for c in &mut chunks8 {
            let w = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            total += w.count_ones() as usize;
        }
        for &byte in chunks8.remainder() {
            total += byte.count_ones() as usize;
        }
    } else {
        let len = a.len().min(b.len());
        let mut chunks8_a = a[..len].chunks_exact(8);
        let mut chunks8_b = b[..len].chunks_exact(8);
        for (ca, cb) in (&mut chunks8_a).zip(&mut chunks8_b) {
            let wa = u64::from_ne_bytes([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]]);
            let wb = u64::from_ne_bytes([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
            let w = match OP {
                OP_AND => wa & wb,
                OP_OR => wa | wb,
                _ => wa ^ wb,
            };
            total += w.count_ones() as usize;
        }
        for (&ba, &bb) in chunks8_a
            .remainder()
            .iter()
            .zip(chunks8_b.remainder().iter())
        {
            let v = match OP {
                OP_AND => ba & bb,
                OP_OR => ba | bb,
                _ => ba ^ bb,
            };
            total += v.count_ones() as usize;
        }
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn popcount_bytes_neon<const OP: u8>(a: &[u8], b: &[u8]) -> usize {
    use core::arch::aarch64::{
        uint8x16_t, vaddlvq_u8, vaddq_u64, vaddq_u8, vandq_u8, vcntq_u8, vdupq_n_u16, vdupq_n_u64,
        veorq_u8, vgetq_lane_u64, vld1q_u8, vorrq_u8, vpadalq_u8, vpaddlq_u16, vpaddlq_u32,
    };

    // 4 x 16 = 64 bytes per iteration. Each byte of `sum4` is at most 4 * 8 = 32,
    // so `vpadalq_u8` adds at most 64 per `u16` lane per iteration. Flushing every
    // 1000 iterations caps each `u16` lane at 64_000 <= u16::MAX (65_535).
    const BATCH_ITERS: usize = 1000;

    let len = if OP == OP_UNARY {
        a.len()
    } else {
        debug_assert_eq!(a.len(), b.len());
        a.len().min(b.len())
    };
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut total = vdupq_n_u64(0);

    let load_combine = |offset: usize| -> uint8x16_t {
        // SAFETY: callers bound `offset + 16 <= len <= a.len()` (and `b.len()` for binary ops).
        let va = vld1q_u8(ap.add(offset));
        if OP == OP_UNARY {
            va
        } else {
            let vb = vld1q_u8(bp.add(offset));
            match OP {
                OP_AND => vandq_u8(va, vb),
                OP_OR => vorrq_u8(va, vb),
                _ => veorq_u8(va, vb),
            }
        }
    };

    while i + 64 <= len {
        let mut acc16 = vdupq_n_u16(0);
        let mut iters = 0usize;
        while iters < BATCH_ITERS && i + 64 <= len {
            let p0 = vcntq_u8(load_combine(i));
            let p1 = vcntq_u8(load_combine(i + 16));
            let p2 = vcntq_u8(load_combine(i + 32));
            let p3 = vcntq_u8(load_combine(i + 48));
            let sum01 = vaddq_u8(p0, p1);
            let sum23 = vaddq_u8(p2, p3);
            let sum4 = vaddq_u8(sum01, sum23);
            acc16 = vpadalq_u8(acc16, sum4);
            i += 64;
            iters += 1;
        }
        let sum32 = vpaddlq_u16(acc16);
        total = vaddq_u64(total, vpaddlq_u32(sum32));
    }

    let mut sum = (vgetq_lane_u64::<0>(total) + vgetq_lane_u64::<1>(total)) as usize;

    while i + 16 <= len {
        sum += usize::from(vaddlvq_u8(vcntq_u8(load_combine(i))));
        i += 16;
    }

    if i < len {
        let b_tail = if OP == OP_UNARY { &[] } else { &b[i..len] };
        sum += scalar_tail::<OP>(&a[i..len], b_tail);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn popcount_bytes_avx2<const OP: u8>(a: &[u8], b: &[u8]) -> usize {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_add_epi8, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_or_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256, _mm256_xor_si256,
    };

    // 4 x 32 = 128 bytes per iteration. Each byte of `sum4` is at most 4 * 8 = 32,
    // so 7 inner iterations cap each byte lane at 224 <= u8::MAX (255) before
    // `vpsadbw` widens into the four `u64` lanes.
    const BATCH_ITERS: usize = 7;

    let len = if OP == OP_UNARY {
        a.len()
    } else {
        debug_assert_eq!(a.len(), b.len());
        a.len().min(b.len())
    };
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;

    let low_mask = _mm256_set1_epi8(0x0F);
    let lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let zero = _mm256_setzero_si256();
    let mut total = _mm256_setzero_si256();

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_loadu_si256 accepts unaligned byte pointers"
    )]
    let load_combine = |offset: usize| -> __m256i {
        // SAFETY: callers bound `offset + 32 <= len <= a.len()` (and `b.len()` for binary ops).
        let va = _mm256_loadu_si256(ap.add(offset).cast::<__m256i>());
        if OP == OP_UNARY {
            va
        } else {
            let vb = _mm256_loadu_si256(bp.add(offset).cast::<__m256i>());
            match OP {
                OP_AND => _mm256_and_si256(va, vb),
                OP_OR => _mm256_or_si256(va, vb),
                _ => _mm256_xor_si256(va, vb),
            }
        }
    };

    let pop_bytes = |v: __m256i| -> __m256i {
        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        _mm256_add_epi8(
            _mm256_shuffle_epi8(lookup, lo),
            _mm256_shuffle_epi8(lookup, hi),
        )
    };

    while i + 128 <= len {
        let mut local = _mm256_setzero_si256();
        let mut iters = 0usize;
        while iters < BATCH_ITERS && i + 128 <= len {
            let p0 = pop_bytes(load_combine(i));
            let p1 = pop_bytes(load_combine(i + 32));
            let p2 = pop_bytes(load_combine(i + 64));
            let p3 = pop_bytes(load_combine(i + 96));
            let sum4 = _mm256_add_epi8(_mm256_add_epi8(p0, p1), _mm256_add_epi8(p2, p3));
            local = _mm256_add_epi8(local, sum4);
            i += 128;
            iters += 1;
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(local, zero));
    }

    while i + 32 <= len {
        let p = pop_bytes(load_combine(i));
        total = _mm256_add_epi64(total, _mm256_sad_epu8(p, zero));
        i += 32;
    }

    let mut lanes = [0u64; 4];
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm256_storeu_si256 accepts unaligned destination pointers"
    )]
    _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), total);
    let mut sum = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) as usize;

    if i < len {
        let b_tail = if OP == OP_UNARY { &[] } else { &b[i..len] };
        sum += scalar_tail::<OP>(&a[i..len], b_tail);
    }
    sum
}

#[cfg(all(
    target_arch = "x86_64",
    any(feature = "std", target_feature = "avx512vpopcntdq")
))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
pub(crate) unsafe fn popcount_bytes_avx512_vpopcntdq<const OP: u8>(a: &[u8], b: &[u8]) -> usize {
    use core::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_or_si512,
        _mm512_popcnt_epi64, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_xor_si512,
    };

    let len = if OP == OP_UNARY {
        a.len()
    } else {
        debug_assert_eq!(a.len(), b.len());
        a.len().min(b.len())
    };
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    let mut total0 = _mm512_setzero_si512();
    let mut total1 = _mm512_setzero_si512();
    let mut total2 = _mm512_setzero_si512();
    let mut total3 = _mm512_setzero_si512();

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm512_loadu_si512 accepts unaligned byte pointers"
    )]
    let load_combine = |offset: usize| -> __m512i {
        // SAFETY: callers bound `offset + 64 <= len <= a.len()` (and `b.len()` for binary ops).
        let va = _mm512_loadu_si512(ap.add(offset).cast::<__m512i>());
        if OP == OP_UNARY {
            va
        } else {
            let vb = _mm512_loadu_si512(bp.add(offset).cast::<__m512i>());
            match OP {
                OP_AND => _mm512_and_si512(va, vb),
                OP_OR => _mm512_or_si512(va, vb),
                _ => _mm512_xor_si512(va, vb),
            }
        }
    };

    while i + 256 <= len {
        total0 = _mm512_add_epi64(total0, _mm512_popcnt_epi64(load_combine(i)));
        total1 = _mm512_add_epi64(total1, _mm512_popcnt_epi64(load_combine(i + 64)));
        total2 = _mm512_add_epi64(total2, _mm512_popcnt_epi64(load_combine(i + 128)));
        total3 = _mm512_add_epi64(total3, _mm512_popcnt_epi64(load_combine(i + 192)));
        i += 256;
    }
    let mut total = _mm512_add_epi64(
        _mm512_add_epi64(total0, total1),
        _mm512_add_epi64(total2, total3),
    );
    while i + 64 <= len {
        total = _mm512_add_epi64(total, _mm512_popcnt_epi64(load_combine(i)));
        i += 64;
    }

    let mut lanes = [0u64; 8];
    #[expect(
        clippy::cast_ptr_alignment,
        reason = "_mm512_storeu_si512 accepts unaligned destination pointers"
    )]
    _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), total);
    let mut sum = lanes.iter().copied().sum::<u64>() as usize;

    if i < len {
        let b_tail = if OP == OP_UNARY { &[] } else { &b[i..len] };
        sum += scalar_tail::<OP>(&a[i..len], b_tail);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
pub(crate) unsafe fn popcount_bytes_avx512<const OP: u8>(a: &[u8], b: &[u8]) -> usize {
    #[cfg(feature = "std")]
    if std::is_x86_feature_detected!("avx512vpopcntdq") {
        // SAFETY: `avx512f` is active and `avx512vpopcntdq` was just confirmed at runtime.
        return popcount_bytes_avx512_vpopcntdq::<OP>(a, b);
    }
    #[cfg(all(not(feature = "std"), target_feature = "avx512vpopcntdq"))]
    {
        // SAFETY: `avx512f` is active and `avx512vpopcntdq` is enabled at compile time.
        return popcount_bytes_avx512_vpopcntdq::<OP>(a, b);
    }
    #[cfg(any(feature = "std", not(target_feature = "avx512vpopcntdq")))]
    {
        // SAFETY: every AVX-512F processor implements AVX2.
        popcount_bytes_avx2::<OP>(a, b)
    }
}
