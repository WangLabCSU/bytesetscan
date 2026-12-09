#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::ssse3::{rsearch_short, search_short};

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
//   haystack: [  block 1 (32 B)  | ... 32 B aligned loop ... |  block 3 (32 B)  ]
//             ^ptr               ^ptr+start (32 B aligned)   ^ptr+last (len-32)
//                  |<-- overlap -->|                         |<-- overlap -->|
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
            let mask = mask16_avx2::<REVERT>(low, high, _mm_loadu_si128(ptr.add(last).cast()));
            return if mask != 0 {
                Some(last + mask.trailing_zeros() as usize)
            } else {
                None
            };
        }
        // 1. Check the first 32 bytes (may be unaligned).
        let mask = mask32::<REVERT>(low, high, _mm256_loadu_si256(ptr.cast()));
        if mask != 0 {
            return Some(mask.trailing_zeros() as usize);
        }
        // 2. Step to the next 32-byte-aligned address (32 bytes ahead if already
        // aligned). Any bytes re-read from block 1 already failed to match.
        let mut start = 32 - (ptr as usize & 0b00011111);
        let last = len - 32;
        while start < last {
            let mask = mask32::<REVERT>(low, high, _mm256_load_si256(ptr.add(start).cast()));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += 32;
        }
        // 3. Check the final 32 bytes ending at the slice boundary.
        let mask = mask32::<REVERT>(low, high, _mm256_loadu_si256(ptr.add(last).cast()));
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
//   haystack: [  block 3 (32 B)  | ... 32 B aligned loop ... |  block 1 (32 B)  ]
//             ^ptr               ^ptr+end (32 B aligned)     ^ptr+last (len-32)
//                  |<-- overlap -->|                         |<-- overlap -->|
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
            let mask = mask16_avx2::<REVERT>(low, high, _mm_loadu_si128(ptr.cast()));
            return if mask != 0 {
                Some((31 - (mask as u32).leading_zeros()) as usize)
            } else {
                None
            };
        }
        // 1. Check the last 32 bytes (may be unaligned).
        let last = len - 32;
        let mask = mask32::<REVERT>(low, high, _mm256_loadu_si256(ptr.add(last).cast()));
        if mask != 0 {
            // `mask` is u32: highest set bit = 31 - leading_zeros().
            return Some(last + (31 - mask.leading_zeros()) as usize);
        }
        // 2. Round `ptr + len` down to a 32-byte boundary and walk backwards.
        // `len > 32` and remainder <= 31, so `end >= 2` (never underflows).
        let mut end = len - (ptr.add(len) as usize & 0b00011111);
        while end > 32 {
            end -= 32;
            let mask = mask32::<REVERT>(low, high, _mm256_load_si256(ptr.add(end).cast()));
            if mask != 0 {
                return Some(end + (31 - mask.leading_zeros()) as usize);
            }
        }
        // 3. Check the first 32 bytes (covers any remaining prefix `0..end`).
        let mask = mask32::<REVERT>(low, high, _mm256_loadu_si256(ptr.cast()));
        if mask != 0 {
            Some((31 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

// Classifies 32 bytes with Shufti and returns a 32-bit mask (bit i = byte i).
// Same algorithm as `ssse3::mask16`, widened to two 128-bit lanes.
#[inline(always)]
unsafe fn mask32<const REVERT: bool>(low: __m128i, high: __m128i, bytes: __m256i) -> u32 {
    // SAFETY: caller verified AVX2 support.
    unsafe {
        let nibble = _mm256_set1_epi8(0b00001111);
        // Step 1: look up `low[b & 0x0F]` in each 128-bit lane independently.
        // `_mm256_broadcastsi128_si256` copies the 16-byte table into both 128-bit lanes.
        let low = _mm256_shuffle_epi8(
            _mm256_broadcastsi128_si256(low),
            _mm256_and_si256(bytes, nibble),
        );
        // Step 2: look up `high[b >> 4]`.
        // Clear each byte's low nibble (`bytes & 0xF0`) before the 64-bit shift so
        // byte `i+1`'s low nibble does not spill into byte `i`'s high bits.
        let high = _mm256_shuffle_epi8(
            _mm256_broadcastsi128_si256(high),
            _mm256_srli_epi64::<4>(_mm256_andnot_si256(nibble, bytes)),
        );
        // Step 3: intersect low/high group masks (result is 0 or a power of two <= 128).
        let member = _mm256_and_si256(low, high);
        // Step 4: set bit 7 on selected lanes for `_mm256_movemask_epi8`.
        let selected = if REVERT {
            // REVERT = true (mismatch): `0 -> 0xFF` (bit 7 = 1), nonzero -> `0x00`.
            _mm256_cmpeq_epi8(member, _mm256_setzero_si256())
        } else {
            // REVERT = false (find): `0 + 127 = 127` (bit 7 = 0),
            // `(1..=128) + 127 = 128..=255` (bit 7 = 1, never wraps).
            _mm256_add_epi8(member, _mm256_set1_epi8(0b0111_1111))
        };
        // Step 5: pack bit 7 of each byte lane into bits 0..31.
        _mm256_movemask_epi8(selected) as u32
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
        // Set bit 7 on selected lanes (same `+ 127` trick as `mask32`) and extract 16-bit mask.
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
    use super::{_mm256_setzero_si256, _mm_set1_epi8, _mm_setzero_si128, mask16_avx2, mask32};
    use crate::SimdBackend;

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
