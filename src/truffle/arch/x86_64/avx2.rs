#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::ssse3::{rsearch_short, search_short};

// One AVX2 vector (32 bytes), unrolled 4x to 128 bytes (two 64-byte cache lines) per iteration.
// 4x unrolling amortizes `vpaddb`/`vpmovmskb` and branches on miss iterations via `vpor` + one
// `vptest`, while keeping Truffle's 4-5 table/mask constants, 4 lane masks, and temporaries inside
// x86-64's 16 YMM registers (8x would spill registers to the stack).
const VECTOR_SIZE: usize = 32;
const UNROLL_SIZE: usize = 4 * VECTOR_SIZE;

/// Forward AVX2 entry point. Handles any slice length.
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(in super::super) fn truffle_avx2<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::search_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: AVX2 is enabled, both tables are 16 bytes, and `len >= 4`.
    unsafe {
        search::<REVERT>(
            _mm_loadu_si128(lower.as_ptr().cast()),
            _mm_loadu_si128(upper.as_ptr().cast()),
            haystack,
        )
    }
}

// Forward AVX2 scan:
// - 4..16 bytes:  short overlapping loads (`search_short`)
// - 16..32 bytes: two overlapping 16-byte loads (`mask32_overlap`)
// - >= 32 bytes:
//
//   haystack: [  block 1 (32 B)  | ... 128 B / 32 B aligned loop ... |  block 3 (32 B)  ]
//             ^ptr               ^ptr+start (32 B aligned)           ^ptr+last (len-32)
//                  |<-- overlap -->|                                 |<-- overlap -->|
#[inline(always)]
unsafe fn search<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified AVX2 support (which implies SSSE3) and `len >= 4`.
    // Every load below stays inside `haystack`; interior loads are 32-byte aligned.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 16 {
            return search_short::<REVERT>(lower, upper, haystack);
        }
        if len < 32 {
            let mask = mask32_overlap::<REVERT>(lower, upper, haystack);
            return if mask != 0 {
                Some(mask.trailing_zeros() as usize)
            } else {
                None
            };
        }

        let lo_table = _mm256_broadcastsi128_si256(lower);
        let hi_table = _mm256_broadcastsi128_si256(upper);
        let top = _mm256_set1_epi8(0b1000_0000u8 as i8);
        let bits = _mm256_set1_epi64x(u64::from_le_bytes([
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        ]) as i64);

        // 1. Check the first 32 bytes (may be unaligned).
        let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
            lo_table,
            hi_table,
            top,
            bits,
            _mm256_loadu_si256(ptr.cast()),
        ));
        if mask != 0 {
            return Some(mask.trailing_zeros() as usize);
        }
        let last = len - VECTOR_SIZE;
        if last == 0 {
            return None;
        }
        // 2. Step to the next 32-byte-aligned address (32 bytes ahead if already
        // aligned). Any bytes re-read from block 1 already failed to match.
        let mut start = VECTOR_SIZE - (ptr as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks with `vpor` and test once with `vptest`
        // so miss iterations skip `bitmask32` (`vpaddb` + `vpmovmskb`). Guarding on `len > UNROLL_SIZE`
        // prevents `usize` underflow and ensures `start + UNROLL_SIZE < len` (all 4 loads stay in bounds).
        if len > UNROLL_SIZE {
            let unrolled_end = len - UNROLL_SIZE;
            while start < unrolled_end {
                let v0 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    top,
                    bits,
                    _mm256_load_si256(ptr.add(start).cast()),
                );
                let v1 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    top,
                    bits,
                    _mm256_load_si256(ptr.add(start + VECTOR_SIZE).cast()),
                );
                let v2 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    top,
                    bits,
                    _mm256_load_si256(ptr.add(start + VECTOR_SIZE * 2).cast()),
                );
                let v3 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    top,
                    bits,
                    _mm256_load_si256(ptr.add(start + VECTOR_SIZE * 3).cast()),
                );
                let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
                if _mm256_testz_si256(any, any) == 0 {
                    // At least one byte matched; unpack masks in order to return the first hit.
                    let m0 = bitmask32::<REVERT>(v0);
                    if m0 != 0 {
                        return Some(start + m0.trailing_zeros() as usize);
                    }
                    let m1 = bitmask32::<REVERT>(v1);
                    if m1 != 0 {
                        return Some(start + VECTOR_SIZE + m1.trailing_zeros() as usize);
                    }
                    let m2 = bitmask32::<REVERT>(v2);
                    if m2 != 0 {
                        return Some(start + VECTOR_SIZE * 2 + m2.trailing_zeros() as usize);
                    }
                    let m3 = bitmask32::<REVERT>(v3);
                    return Some(start + VECTOR_SIZE * 3 + m3.trailing_zeros() as usize);
                }
                start += UNROLL_SIZE;
            }
        }
        // Clean up the 0..3 remaining aligned blocks that are shorter than `UNROLL_SIZE`.
        while start < last {
            let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                top,
                bits,
                _mm256_load_si256(ptr.add(start).cast()),
            ));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += VECTOR_SIZE;
        }
        // 3. Check the final 32 bytes ending at the slice boundary.
        let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
            lo_table,
            hi_table,
            top,
            bits,
            _mm256_loadu_si256(ptr.add(last).cast()),
        ));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

// Reverse AVX2 entry point. Handles any slice length.
#[target_feature(enable = "avx2")]
pub(in super::super) fn rtruffle_avx2<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::rsearch_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: AVX2 is enabled, both tables are 16 bytes, and `len >= 4`.
    unsafe {
        rsearch::<REVERT>(
            _mm_loadu_si128(lower.as_ptr().cast()),
            _mm_loadu_si128(upper.as_ptr().cast()),
            haystack,
        )
    }
}

// Reverse AVX2 scan (walks right -> left; < 32 B uses `rsearch_short`/`mask32_overlap`):
//
//   haystack: [  block 3 (32 B)  | ... 128 B / 32 B aligned loop ... |  block 1 (32 B)  ]
//             ^ptr               ^ptr+end (32 B aligned)             ^ptr+last (len-32)
//                  |<-- overlap -->|                                 |<-- overlap -->|
#[inline(always)]
unsafe fn rsearch<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified AVX2 support (which implies SSSE3) and `len >= 4`.
    // Every load below stays inside `haystack`; interior loads are 32-byte aligned.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 16 {
            return rsearch_short::<REVERT>(lower, upper, haystack);
        }
        if len < 32 {
            let mask = mask32_overlap::<REVERT>(lower, upper, haystack);
            return if mask != 0 {
                // `mask` is u32: highest set bit = 31 - leading_zeros().
                Some((31 - mask.leading_zeros()) as usize)
            } else {
                None
            };
        }

        let lo_table = _mm256_broadcastsi128_si256(lower);
        let hi_table = _mm256_broadcastsi128_si256(upper);
        let top = _mm256_set1_epi8(0b1000_0000u8 as i8);
        let bits = _mm256_set1_epi64x(u64::from_le_bytes([
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        ]) as i64);

        // 1. Check the last 32 bytes (may be unaligned).
        let last = len - VECTOR_SIZE;
        let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
            lo_table,
            hi_table,
            top,
            bits,
            _mm256_loadu_si256(ptr.add(last).cast()),
        ));
        if mask != 0 {
            return Some(last + (31 - mask.leading_zeros()) as usize);
        }
        if last == 0 {
            return None;
        }
        // 2. Step back to the preceding 32-byte-aligned boundary (skipping the full
        // block already checked in step 1 when `ptr + len` is aligned).
        // `len > 32` and remainder <= 31, so `end >= 1` (never underflows).
        let mut end = (len - 1) - (ptr.add(len - 1) as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks and test once with `vptest`.
        while end > UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let v3 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                top,
                bits,
                _mm256_load_si256(ptr.add(end + VECTOR_SIZE * 3).cast()),
            );
            let v2 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                top,
                bits,
                _mm256_load_si256(ptr.add(end + VECTOR_SIZE * 2).cast()),
            );
            let v1 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                top,
                bits,
                _mm256_load_si256(ptr.add(end + VECTOR_SIZE).cast()),
            );
            let v0 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                top,
                bits,
                _mm256_load_si256(ptr.add(end).cast()),
            );
            let any = _mm256_or_si256(_mm256_or_si256(v3, v2), _mm256_or_si256(v1, v0));
            if _mm256_testz_si256(any, any) == 0 {
                // At least one byte matched; unpack masks from right to left for the last hit.
                let m3 = bitmask32::<REVERT>(v3);
                if m3 != 0 {
                    return Some(end + VECTOR_SIZE * 3 + (31 - m3.leading_zeros()) as usize);
                }
                let m2 = bitmask32::<REVERT>(v2);
                if m2 != 0 {
                    return Some(end + VECTOR_SIZE * 2 + (31 - m2.leading_zeros()) as usize);
                }
                let m1 = bitmask32::<REVERT>(v1);
                if m1 != 0 {
                    return Some(end + VECTOR_SIZE + (31 - m1.leading_zeros()) as usize);
                }
                let m0 = bitmask32::<REVERT>(v0);
                return Some(end + (31 - m0.leading_zeros()) as usize);
            }
        }
        // Clean up the 0..3 remaining aligned blocks ahead of the opening 32-byte block.
        while end > VECTOR_SIZE {
            end -= VECTOR_SIZE;
            let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                top,
                bits,
                _mm256_load_si256(ptr.add(end).cast()),
            ));
            if mask != 0 {
                return Some(end + (31 - mask.leading_zeros()) as usize);
            }
        }
        // 3. Check the first 32 bytes (covers any remaining prefix `0..end`).
        let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
            lo_table,
            hi_table,
            top,
            bits,
            _mm256_loadu_si256(ptr.cast()),
        ));
        if mask != 0 {
            Some((31 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

/// Classifies a 16..=31 byte slice with two overlapping 16-byte loads, returning
/// 1 bit per input byte (bit i = byte i) with all bits at or above `len` clear.
///
/// # Safety
/// The CPU must support AVX2, and `haystack` must contain 16 to 31 bytes.
#[inline(always)]
unsafe fn mask32_overlap<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> u32 {
    // SAFETY: AVX2 is enabled and `16 <= len < 32`, so both 16-byte unaligned
    // loads stay inside `haystack` and fill all 32 vector lanes.
    unsafe {
        let last = haystack.len() - 16;
        // Pack [prefix (0..16) | suffix (last..len)] into one 32-byte vector.
        let prefix = _mm_loadu_si128(haystack.as_ptr().cast());
        let suffix = _mm_loadu_si128(haystack.as_ptr().add(last).cast());
        let bytes = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(prefix), suffix);
        let mask = mask32::<REVERT>(lower, upper, bytes);
        // Move suffix flags from bits 16..31 to input positions `last..len`.
        // Example for len = 31 (last = 15):
        //   mask:        [b30 .. b15 | b15 .. b0]  (bits 31..16 | 15..0)
        //   prefix:      [0   .. 0   | b15 .. b0]  (mask & 0xFFFF)
        //   >> 16 << 15: [0 b30..b16 | b15 0..0 ]  (align suffix to bit 15)
        //   OR:          [0 b30..b16 | b15 .. b0]  (duplicate b15 merged, bit 31 stays 0)
        (mask & 0b1111_1111_1111_1111) | ((mask >> 16) << last)
    }
}

// Classifies 32 bytes with Truffle and returns a 32-bit mask (bit i = byte i).
#[inline(always)]
unsafe fn mask32<const REVERT: bool>(lower: __m128i, upper: __m128i, bytes: __m256i) -> u32 {
    // SAFETY: caller verified AVX2 support.
    unsafe {
        let top = _mm256_set1_epi8(0b1000_0000u8 as i8);
        let bits = _mm256_set1_epi64x(u64::from_le_bytes([
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        ]) as i64);
        bitmask32::<REVERT>(lane_mask32::<REVERT>(
            _mm256_broadcastsi128_si256(lower),
            _mm256_broadcastsi128_si256(upper),
            top,
            bits,
            bytes,
        ))
    }
}

// Classifies 32 bytes with Truffle into a lane-mask vector whose lane i is nonzero iff
// byte i matches (for REVERT=false: power of two in 1..=128; for REVERT=true: 0xFF on mismatch).
// Keeping the result in vector form lets the 4x unrolled loop OR four vectors and check
// all 128 bytes with one `vptest`, avoiding `vpaddb` and `vpmovmskb` on miss iterations.
#[inline(always)]
unsafe fn lane_mask32<const REVERT: bool>(
    lo_table: __m256i,
    hi_table: __m256i,
    top: __m256i,
    bits: __m256i,
    bytes: __m256i,
) -> __m256i {
    // SAFETY: caller verified AVX2 support.
    unsafe {
        // Step 1: PSHUFB returns `0` when index bit 7 is 1, else `table[index & 0x0F]`.
        let lower = _mm256_shuffle_epi8(lo_table, bytes);
        let upper = _mm256_shuffle_epi8(hi_table, _mm256_xor_si256(bytes, top));
        // Step 2: compute `b >> 4` via 64-bit shift and clear bit 7 so neighbor spill
        // cannot trigger PSHUFB zeroing (PSHUFB ignores bits 6..4).
        let index = _mm256_andnot_si256(top, _mm256_srli_epi64::<4>(bytes));
        let selected = _mm256_shuffle_epi8(bits, index);
        // Step 3: OR the mutually exclusive `lower`/`upper` bytes, then test `selected`'s bit.
        let member = _mm256_and_si256(_mm256_or_si256(lower, upper), selected);
        if REVERT {
            _mm256_cmpeq_epi8(member, _mm256_setzero_si256()) // mismatch: member == 0 -> 0xFF
        } else {
            member // find: 0 or power of two in 1..=128
        }
    }
}

// Compresses a `lane_mask32` vector into a 32-bit scalar bitmask (bit i = byte i).
#[inline(always)]
unsafe fn bitmask32<const REVERT: bool>(lanes: __m256i) -> u32 {
    // SAFETY: caller verified AVX2 support.
    unsafe {
        let bits = if REVERT {
            lanes
        } else {
            // `0 + 127 = 127` (bit 7 = 0); `(1..=128) + 127 = 128..=255` (bit 7 = 1).
            _mm256_add_epi8(lanes, _mm256_set1_epi8(0b0111_1111))
        };
        _mm256_movemask_epi8(bits) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::{
        _mm256_set1_epi8, _mm_loadu_si128, _mm_set1_epi8, mask32, mask32_overlap, rsearch, search,
    };
    use crate::{truffle::TruffleTable, SimdBackend};

    #[test]
    fn mask32_selects_the_top_membership_bit_in_either_table() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        // 0x70 and 0xf0 use different tables, but both select membership bit 7.
        for byte in [0b0111_0000u8, 0b1111_0000] {
            // SAFETY: AVX2 is available; all vector values are initialized.
            let actual = unsafe {
                let table = _mm_set1_epi8(0b1000_0000u8 as i8);
                mask32::<false>(table, table, _mm256_set1_epi8(byte as i8))
            };
            assert_eq!(actual, u32::MAX, "every lane must select byte {byte:#010b}");
        }
    }

    #[test]
    fn search_returns_none_when_the_overlapping_input_has_no_member() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        let haystack = [b'!'; 31];
        for len in 16..=31 {
            // SAFETY: AVX2 is available, the table loads cover complete arrays,
            // and search handles each slice length with in-bounds loads.
            let position = unsafe {
                search::<false>(
                    _mm_loadu_si128(table.lower().as_ptr().cast()),
                    _mm_loadu_si128(table.upper().as_ptr().cast()),
                    &haystack[..len],
                )
            };
            // No 'a' exists; unused mask bits must not produce a match.
            assert_eq!(position, None);
        }
    }

    #[test]
    fn rsearch_excludes_bits_past_the_overlapping_input() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        let haystack = [b'a'; 31];
        for len in 16..=31 {
            // SAFETY: AVX2 is available, both arrays contain sixteen entries,
            // and rsearch handles the input length before its vector loads.
            let position = unsafe {
                rsearch::<false>(
                    _mm_loadu_si128(table.lower().as_ptr().cast()),
                    _mm_loadu_si128(table.upper().as_ptr().cast()),
                    &haystack[..len],
                )
            };
            // Inversion must not make an out-of-input bit the last match.
            assert_eq!(position, Some(len - 1));
        }
    }

    #[test]
    fn mask32_overlap_preserves_each_nonmembers_position() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        // Vary the overlap from sixteen duplicate bytes down to one. Only '!'
        // is a nonmember, so exactly its original position must be set.
        for len in 16..=31 {
            for position in 0..len {
                let mut haystack = [b'a'; 31];
                haystack[position] = b'!';
                // SAFETY: AVX2 is available, both table loads cover complete
                // arrays, and the classifier receives between 16 and 31 bytes.
                let mask = unsafe {
                    mask32_overlap::<true>(
                        _mm_loadu_si128(table.lower().as_ptr().cast()),
                        _mm_loadu_si128(table.upper().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1u32 << position, "len={len}, position={position}");
            }
        }
    }

    #[test]
    fn mask32_overlap_preserves_each_members_position() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        for len in 16..32 {
            for position in 0..len {
                let mut haystack = [b'!'; 31];
                haystack[position] = b'a';
                // SAFETY: AVX2 is available, both tables are complete, and
                // each slice bounds both overlapping 16-byte loads.
                let mask = unsafe {
                    mask32_overlap::<false>(
                        _mm_loadu_si128(table.lower().as_ptr().cast()),
                        _mm_loadu_si128(table.upper().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask32_overlap_clears_bits_past_the_input() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        let haystack = [b'!'; 31];
        // SAFETY: AVX2 is available, both table arrays contain sixteen bytes,
        // and this 31-byte input satisfies the overlapping load requirements.
        let mask = unsafe {
            mask32_overlap::<true>(
                _mm_loadu_si128(table.lower().as_ptr().cast()),
                _mm_loadu_si128(table.upper().as_ptr().cast()),
                &haystack,
            )
        };
        // All 31 input bytes are nonmembers. Suffix flags move from SIMD lanes
        // 16..31 to input positions 15..30, leaving result bit 31 clear.
        assert_eq!(mask, 0b0111_1111_1111_1111_1111_1111_1111_1111);
    }
}
