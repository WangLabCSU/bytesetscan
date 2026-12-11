#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::ssse3::{rsearch_short, search_short};

// One AVX2 vector (32 bytes), unrolled 4x to 128 bytes (two 64-byte cache lines) per iteration.
// 4x unrolling amortizes `vpaddb`/`vpmovmskb` and branches on miss iterations via `vpor` + one
// `vptest`, while keeping tables, 4 lane masks, and temporaries inside x86-64's 16 YMM registers
// without spilling.
const VECTOR_SIZE: usize = 32;
const UNROLL_SIZE: usize = 4 * VECTOR_SIZE;

/// Forward AVX2 entry point. Handles any slice length.
///
/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub(in super::super) fn shufti_avx2<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::search_fallback::<REVERT>(low, high, haystack);
    }
    if haystack.len() < 16 {
        // SAFETY: AVX2 implies SSSE3, both tables are 16 bytes, and `4 <= len < 16`.
        return unsafe {
            search_short::<REVERT>(
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
                haystack,
            )
        };
    }
    // SAFETY: AVX2 is enabled, both tables are 16 bytes, and `len >= 16`.
    unsafe {
        search::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
            haystack,
        )
    }
}

// Forward AVX2 scan for `len >= 16`:
// - 16..=32 bytes: two overlapping 16-byte blocks (`mask16_avx2`)
// - > 32 bytes:
//
//   haystack: [  block 1 (32 B)  | ... 128 B / 32 B aligned loop ... |  block 3 (32 B)  ]
//             ^ptr               ^ptr+start (32 B aligned)           ^ptr+last (len-32)
//                  |<-- overlap -->|                                 |<-- overlap -->|
#[inline(always)]
unsafe fn search<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified AVX2 support and `len >= 16`. Every load below
    // stays inside `haystack`; interior loads use 32-byte-aligned addresses.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        // Cover 16..=32 bytes with one 16-byte load at each end.
        if len <= 32 {
            let mask = mask16_avx2::<REVERT>(low, high, _mm_loadu_si128(ptr.cast()));
            if mask != 0 {
                return Some(mask.trailing_zeros() as usize);
            }
            let last = len - 16;
            if last == 0 {
                return None;
            }
            let mask = mask16_avx2::<REVERT>(low, high, _mm_loadu_si128(ptr.add(last).cast()));
            return if mask != 0 {
                Some(last + mask.trailing_zeros() as usize)
            } else {
                None
            };
        }
        let lo_table = _mm256_broadcastsi128_si256(low);
        let hi_table = _mm256_broadcastsi128_si256(high);
        let nibble = _mm256_set1_epi8(0b0000_1111);
        // 1. Check the first 32 bytes (may be unaligned).
        let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
            lo_table,
            hi_table,
            nibble,
            _mm256_loadu_si256(ptr.cast()),
        ));
        if mask != 0 {
            return Some(mask.trailing_zeros() as usize);
        }
        // 2. Step to the next 32-byte-aligned address (32 bytes ahead if already
        // aligned). Any bytes re-read from block 1 already failed to match.
        let mut start = VECTOR_SIZE - (ptr as usize & (VECTOR_SIZE - 1));
        let last = len - VECTOR_SIZE;
        // 4x unrolled aligned loop: merge 4 lane masks with `vpor` and test once with `vptest`
        // so miss iterations skip `bitmask32` (`vpaddb` + `vpmovmskb`). Guarding on `len > UNROLL_SIZE`
        // prevents `usize` underflow and ensures `start + UNROLL_SIZE < len` (all 4 loads stay in bounds).
        if len > UNROLL_SIZE {
            let unrolled_end = len - UNROLL_SIZE;
            while start < unrolled_end {
                let v0 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    nibble,
                    _mm256_load_si256(ptr.add(start).cast()),
                );
                let v1 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    nibble,
                    _mm256_load_si256(ptr.add(start + VECTOR_SIZE).cast()),
                );
                let v2 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    nibble,
                    _mm256_load_si256(ptr.add(start + VECTOR_SIZE * 2).cast()),
                );
                let v3 = lane_mask32::<REVERT>(
                    lo_table,
                    hi_table,
                    nibble,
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
                nibble,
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
            nibble,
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
pub(in super::super) fn rshufti_avx2<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::rsearch_fallback::<REVERT>(low, high, haystack);
    }
    if haystack.len() < 16 {
        // SAFETY: AVX2 implies SSSE3, both tables are 16 bytes, and `4 <= len < 16`.
        return unsafe {
            rsearch_short::<REVERT>(
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
                haystack,
            )
        };
    }
    // SAFETY: AVX2 is enabled, both tables are 16 bytes, and `len >= 16`.
    unsafe {
        rsearch::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
            haystack,
        )
    }
}

// Reverse AVX2 scan for `len >= 16` (walks right -> left; 16..=32 uses two 16 B blocks):
//
//   haystack: [  block 3 (32 B)  | ... 128 B / 32 B aligned loop ... |  block 1 (32 B)  ]
//             ^ptr               ^ptr+end (32 B aligned)             ^ptr+last (len-32)
//                  |<-- overlap -->|                                 |<-- overlap -->|
#[inline(always)]
unsafe fn rsearch<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified AVX2 support and `len >= 16`. Every load below
    // stays inside `haystack`; interior loads use 32-byte-aligned addresses.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        // Cover 16..=32 bytes with one 16-byte load at each end (suffix first).
        if len <= 32 {
            let last = len - 16;
            let mask = mask16_avx2::<REVERT>(low, high, _mm_loadu_si128(ptr.add(last).cast()));
            if mask != 0 {
                // `mask` is u16 zero-extended to u32 (bits 31..16 are 0), so
                // `31 - leading_zeros()` gives the highest set bit in 0..16.
                return Some(last + (31 - (mask as u32).leading_zeros()) as usize);
            }
            if last == 0 {
                return None;
            }
            let mask = mask16_avx2::<REVERT>(low, high, _mm_loadu_si128(ptr.cast()));
            return if mask != 0 {
                Some((31 - (mask as u32).leading_zeros()) as usize)
            } else {
                None
            };
        }
        let lo_table = _mm256_broadcastsi128_si256(low);
        let hi_table = _mm256_broadcastsi128_si256(high);
        let nibble = _mm256_set1_epi8(0b0000_1111);
        // 1. Check the last 32 bytes (may be unaligned).
        let last = len - VECTOR_SIZE;
        let mask = bitmask32::<REVERT>(lane_mask32::<REVERT>(
            lo_table,
            hi_table,
            nibble,
            _mm256_loadu_si256(ptr.add(last).cast()),
        ));
        if mask != 0 {
            // `mask` is u32: highest set bit = 31 - leading_zeros().
            return Some(last + (31 - mask.leading_zeros()) as usize);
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
                nibble,
                _mm256_load_si256(ptr.add(end + VECTOR_SIZE * 3).cast()),
            );
            let v2 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                nibble,
                _mm256_load_si256(ptr.add(end + VECTOR_SIZE * 2).cast()),
            );
            let v1 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                nibble,
                _mm256_load_si256(ptr.add(end + VECTOR_SIZE).cast()),
            );
            let v0 = lane_mask32::<REVERT>(
                lo_table,
                hi_table,
                nibble,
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
                nibble,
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
            nibble,
            _mm256_loadu_si256(ptr.cast()),
        ));
        if mask != 0 {
            Some((31 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

// Classifies 32 bytes with Shufti into a lane-mask vector whose lane i is nonzero iff
// byte i matches (for REVERT=false: member in 1..=128; for REVERT=true: 0xFF on mismatch).
// Keeping the result in vector form lets the 4x unrolled loop OR four vectors and check
// all 128 bytes with one `vptest`, avoiding `vpaddb` and `vpmovmskb` on miss iterations.
#[inline(always)]
unsafe fn lane_mask32<const REVERT: bool>(
    lo_table: __m256i,
    hi_table: __m256i,
    nibble: __m256i,
    bytes: __m256i,
) -> __m256i {
    // SAFETY: caller verified AVX2 support.
    unsafe {
        // Step 1: look up `low[b & 0x0F]` in each 128-bit lane independently.
        let low = _mm256_shuffle_epi8(lo_table, _mm256_and_si256(bytes, nibble));
        // Step 2: look up `high[b >> 4]` (clear low nibbles before 64-bit shift).
        let high = _mm256_shuffle_epi8(
            hi_table,
            _mm256_srli_epi64::<4>(_mm256_andnot_si256(nibble, bytes)),
        );
        // Step 3: intersect low/high group masks (0 or a power of two <= 128).
        let member = _mm256_and_si256(low, high);
        if REVERT {
            // REVERT = true (mismatch): `0 -> 0xFF` (bit 7 = 1), nonzero -> `0x00`.
            _mm256_cmpeq_epi8(member, _mm256_setzero_si256())
        } else {
            member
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

// Classifies 16 bytes with a SINGLE AVX2 shuffle by putting `low` and `high`
// into the two 128-bit halves of one 256-bit register:
//   table: [ high (16 B)          | low (16 B)   ]  (upper 128b | lower 128b)
//   index: [ (bytes >> 4) & 0x0F  | bytes & 0x0F ]  (same 16 input bytes!)
//   flags: [ high[b >> 4]         | low[b & 0x0F]]
#[inline(always)]
unsafe fn mask16_avx2<const REVERT: bool>(low: __m128i, high: __m128i, bytes: __m128i) -> u16 {
    // SAFETY: caller verified AVX2 support.
    unsafe {
        // `_mm256_set_m128i(hi, lo)` places `lo` in lane 0 (low 128b) and `hi` in lane 1 (high 128b).
        let table = _mm256_set_m128i(high, low);
        // Put unshifted `bytes` in lane 0 and `bytes >> 4` (via 64-bit shift) in lane 1.
        // Masking both halves with 0x0F below removes any cross-byte spill from the 64-bit shift.
        let index = _mm256_set_m128i(_mm_srli_epi64::<4>(bytes), bytes);
        let flags =
            _mm256_shuffle_epi8(table, _mm256_and_si256(index, _mm256_set1_epi8(0b00001111)));
        // Intersect lane 0 (`low[b & 0x0F]`) with lane 1 (`high[b >> 4]`) for each byte.
        let member = _mm_and_si128(
            _mm256_castsi256_si128(flags),
            _mm256_extracti128_si256::<1>(flags),
        );
        // Set bit 7 on selected lanes (same `+ 127` trick as `bitmask32`) and extract 16-bit mask.
        let selected = if REVERT {
            _mm_cmpeq_epi8(member, _mm_setzero_si128())
        } else {
            _mm_add_epi8(member, _mm_set1_epi8(0b0111_1111))
        };
        _mm_movemask_epi8(selected) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::{
        __m128i, __m256i, _mm256_broadcastsi128_si256, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm_set1_epi8, _mm_setzero_si128, bitmask32, lane_mask32, mask16_avx2,
    };
    use crate::SimdBackend;

    #[target_feature(enable = "avx2")]
    unsafe fn mask32<const REVERT: bool>(low: __m128i, high: __m128i, bytes: __m256i) -> u32 {
        // SAFETY: caller verified AVX2 support.
        unsafe {
            bitmask32::<REVERT>(lane_mask32::<REVERT>(
                _mm256_broadcastsi128_si256(low),
                _mm256_broadcastsi128_si256(high),
                _mm256_set1_epi8(0b0000_1111),
                bytes,
            ))
        }
    }

    #[test]
    fn mask32_selects_each_group_flag() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        // Exercise every group, including bit 7: 128 + 127 must select the lane.
        for group in 0..8 {
            let flag = 1u8 << group;
            // SAFETY: AVX2 is available; all vector values are initialized.
            let actual = unsafe {
                let table = _mm_set1_epi8(flag as i8);
                mask32::<false>(table, table, _mm256_setzero_si256())
            };
            assert_eq!(actual, u32::MAX, "every lane must select flag {flag:#010b}");
        }
    }

    #[test]
    fn mask16_avx2_selects_each_group_flag() {
        if !SimdBackend::Avx2.is_available() {
            return;
        }
        // The combined lookup must select all eight possible group flags.
        for group in 0..8 {
            let flag = 1u8 << group;
            // SAFETY: AVX2 is available; all vector values are initialized.
            let actual = unsafe {
                let table = _mm_set1_epi8(flag as i8);
                mask16_avx2::<false>(table, table, _mm_setzero_si128())
            };
            assert_eq!(actual, u16::MAX, "every lane must select flag {flag:#010b}");
        }
    }
}
