#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// Forward SSSE3/SSE4.2 entry point. Handles any slice length.
#[target_feature(enable = "ssse3")]
pub(in super::super) fn shufti_ssse3<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::search_fallback::<REVERT>(low, high, haystack);
    }
    if haystack.len() < 16 {
        // SAFETY: SSSE3 is enabled, both tables are 16 bytes, and `4 <= len < 16`.
        return unsafe {
            search_short::<REVERT>(
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
                haystack,
            )
        };
    }
    // SAFETY: SSSE3 is enabled, both tables are 16 bytes, and `len >= 16`.
    unsafe {
        search128::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
            haystack,
        )
    }
}

// Forward 16-byte scan for `len >= 16`:
//
//   haystack: [  block 1 (16 B)  | ... 16 B aligned loop ... |  block 3 (16 B)  ]
//             ^ptr               ^ptr+start (16 B aligned)   ^ptr+last (len-16)
//                  |<-- overlap -->|                         |<-- overlap -->|
#[inline(always)]
unsafe fn search128<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified SSSE3 support and `len >= 16`. Every load below
    // stays inside `haystack`; interior loads use 16-byte-aligned addresses.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        // 1. Check the first 16 bytes (may be unaligned).
        let mask = mask16::<REVERT>(low, high, _mm_loadu_si128(ptr.cast()));
        if mask != 0 {
            return Some(mask.trailing_zeros() as usize);
        }
        // 2. Step to the next 16-byte-aligned address (16 bytes ahead if already
        // aligned). Any bytes re-read from block 1 already failed to match.
        let mut start = 16 - (ptr as usize & 0b00001111);
        let last = len - 16;
        while start < last {
            let mask = mask16::<REVERT>(low, high, _mm_load_si128(ptr.add(start).cast()));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += 16;
        }
        // 3. Check the final 16 bytes ending at the slice boundary.
        let mask = mask16::<REVERT>(low, high, _mm_loadu_si128(ptr.add(last).cast()));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

// Reverse SSSE3/SSE4.2 entry point. Handles any slice length.
#[target_feature(enable = "ssse3")]
pub(in super::super) fn rshufti_ssse3<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::rsearch_fallback::<REVERT>(low, high, haystack);
    }
    if haystack.len() < 16 {
        // SAFETY: SSSE3 is enabled, both tables are 16 bytes, and `4 <= len < 16`.
        return unsafe {
            rsearch_short::<REVERT>(
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
                haystack,
            )
        };
    }
    // SAFETY: SSSE3 is enabled, both tables are 16 bytes, and `len >= 16`.
    unsafe {
        rsearch128::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
            haystack,
        )
    }
}

// Reverse 16-byte scan for `len >= 16` (walks right -> left):
//
//   haystack: [  block 3 (16 B)  | ... 16 B aligned loop ... |  block 1 (16 B)  ]
//             ^ptr               ^ptr+end (16 B aligned)     ^ptr+last (len-16)
//                  |<-- overlap -->|                         |<-- overlap -->|
#[inline(always)]
unsafe fn rsearch128<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified SSSE3 support and `len >= 16`. Every load below
    // stays inside `haystack`; interior loads use 16-byte-aligned addresses.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        // 1. Check the last 16 bytes (may be unaligned).
        let last = len - 16;
        let mask = mask16::<REVERT>(low, high, _mm_loadu_si128(ptr.add(last).cast()));
        if mask != 0 {
            // `mask` is u16 zero-extended to u32 (bits 31..16 are 0), so
            // `31 - leading_zeros()` gives the highest set bit in 0..16
            // (e.g., bit 3 set -> 28 leading zeros -> 31 - 28 = 3).
            return Some(last + (31 - (mask as u32).leading_zeros()) as usize);
        }
        // 2. Round `ptr + len` down to a 16-byte boundary and walk backwards.
        // `len >= 16` and remainder <= 15, so `end >= 1` (never underflows).
        let mut end = len - (ptr.add(len) as usize & 0b00001111);
        while end > 16 {
            end -= 16;
            let mask = mask16::<REVERT>(low, high, _mm_load_si128(ptr.add(end).cast()));
            if mask != 0 {
                return Some(end + (31 - (mask as u32).leading_zeros()) as usize);
            }
        }
        // 3. Check the first 16 bytes (covers any remaining prefix `0..end`).
        let mask = mask16::<REVERT>(low, high, _mm_loadu_si128(ptr.cast()));
        if mask != 0 {
            Some((31 - (mask as u32).leading_zeros()) as usize)
        } else {
            None
        }
    }
}

/// Finds the first member, or the first nonmember when `REVERT` is true.
/// Returns `None` if no such byte exists.
///
/// # Safety
/// The CPU must support SSSE3, and `haystack` must contain 4 to 15 bytes.
#[inline(always)]
pub(super) unsafe fn search_short<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 8 {
        // SAFETY: SSSE3 is enabled and `4 <= len < 8`.
        let mask = unsafe { mask8_overlap::<REVERT>(low, high, haystack) };
        return if mask != 0 {
            Some(mask.trailing_zeros() as usize)
        } else {
            None
        };
    }
    // SAFETY: SSSE3 is enabled and `8 <= len < 16`.
    let mask = unsafe { mask16_overlap::<REVERT>(low, high, haystack) };
    if mask != 0 {
        Some(mask.trailing_zeros() as usize)
    } else {
        None
    }
}

/// Finds the last member, or the last nonmember when `REVERT` is true.
/// Returns `None` if no such byte exists.
///
/// # Safety
/// The CPU must support SSSE3, and `haystack` must contain 4 to 15 bytes.
#[inline(always)]
pub(super) unsafe fn rsearch_short<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 8 {
        // SAFETY: SSSE3 is enabled and `4 <= len < 8`.
        let mask = unsafe { mask8_overlap::<REVERT>(low, high, haystack) };
        return if mask != 0 {
            // `mask` is u8: highest set bit = 7 - leading_zeros().
            Some((7 - mask.leading_zeros()) as usize)
        } else {
            None
        };
    }
    // SAFETY: SSSE3 is enabled and `8 <= len < 16`.
    let mask = unsafe { mask16_overlap::<REVERT>(low, high, haystack) };
    if mask != 0 {
        // `mask` is u16: highest set bit = 15 - leading_zeros().
        Some((15 - mask.leading_zeros()) as usize)
    } else {
        None
    }
}

/// Classifies a 4..=7 byte slice with two overlapping 4-byte loads, returning
/// 1 bit per input byte (bit i = byte i) with all bits at or above `len` clear.
///
/// # Safety
/// The CPU must support SSSE3, and `haystack` must contain 4 to 7 bytes.
#[inline(always)]
unsafe fn mask8_overlap<const REVERT: bool>(low: __m128i, high: __m128i, haystack: &[u8]) -> u8 {
    // SAFETY: SSSE3 is enabled and `4 <= len < 8`, so both 4-byte unaligned loads
    // stay inside `haystack`. `_mm_loadu_si32` zero-extends to 128 bits, and
    // `_mm_unpacklo_epi32` packs [prefix (4 B) | suffix (4 B) | zeros (8 B)].
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 4;
        let prefix = _mm_loadu_si32(ptr.cast());
        let suffix = _mm_loadu_si32(ptr.add(last).cast());
        // Casting to u8 drops flags from the 8 zero-filled lanes (bits 8..15).
        let mask = mask16::<REVERT>(low, high, _mm_unpacklo_epi32(prefix, suffix)) as u8;
        // Move suffix flags from bits 4..7 to input positions `last..len`.
        // Example for len = 6 (last = 2):
        //   mask:      [b5 b4 b3 b2 | b3 b2 b1 b0]  (bits 7..4 | 3..0)
        //   prefix:    [0  0  0  0  | b3 b2 b1 b0]  (mask & 0x0F)
        //   >> 4 << 2: [0  0  b5 b4 | b3 b2 0  0 ]  (align suffix to bit 2)
        //   OR:        [0  0  b5 b4 | b3 b2 b1 b0]  (overlap merged, bits >= len stay 0)
        (mask & 0b0000_1111) | ((mask >> 4) << last)
    }
}

/// Classifies an 8..=15 byte slice with two overlapping 8-byte loads, returning
/// 1 bit per input byte (bit i = byte i) with all bits at or above `len` clear.
///
/// # Safety
/// The CPU must support SSSE3, and `haystack` must contain 8 to 15 bytes.
#[inline(always)]
unsafe fn mask16_overlap<const REVERT: bool>(low: __m128i, high: __m128i, haystack: &[u8]) -> u16 {
    // SAFETY: SSSE3 is enabled and `8 <= len < 16`, so both 8-byte unaligned loads
    // stay inside `haystack` and fill all 16 lanes via `_mm_unpacklo_epi64`.
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 8;
        // Pack [prefix (0..8) | suffix (last..len)] into one 16-byte vector.
        let prefix = _mm_loadl_epi64(ptr.cast());
        let suffix = _mm_loadl_epi64(ptr.add(last).cast());
        let mask = mask16::<REVERT>(low, high, _mm_unpacklo_epi64(prefix, suffix));
        // Move suffix flags from bits 8..15 to input positions `last..len`.
        // Example for len = 15 (last = 7):
        //   mask:      [b14 .. b7 | b7 .. b0]  (bits 15..8 | 7..0)
        //   prefix:    [0   .. 0  | b7 .. b0]  (mask & 0xFF)
        //   >> 8 << 7: [0 b14..b8 | b7 0..0 ]  (align suffix to bit 7)
        //   OR:        [0 b14..b8 | b7 .. b0]  (duplicate b7 merged, bit 15 stays 0)
        (mask & 0b1111_1111) | ((mask >> 8) << last)
    }
}

// Classifies 16 bytes with Shufti and returns a 16-bit mask (bit i = byte i).
//
// How Shufti tests a byte `b` (e.g. `b = 0x42`, low nibble `2`, high nibble `4`):
//   1. `low[b & 0x0F]`  -> bitmask of groups accepting low nibble `2`.
//   2. `high[b >> 4]`   -> single-bit group mask assigned to high nibble `4` (at most 1 bit set).
//   3. `lo & hi != 0`   -> `b` belongs to the byte set.
#[inline(always)]
unsafe fn mask16<const REVERT: bool>(low: __m128i, high: __m128i, bytes: __m128i) -> u16 {
    // SAFETY: caller verified SSSE3 support.
    unsafe {
        let nibble = _mm_set1_epi8(0b0000_1111);
        // Step 1: look up `low[b & 0x0F]` via PSHUFB (`_mm_shuffle_epi8`).
        // Masking with 0x0F keeps bit 7 clear so PSHUFB never zeroes a lane.
        let low = _mm_shuffle_epi8(low, _mm_and_si128(bytes, nibble));
        // Step 2: look up `high[b >> 4]`.
        // x86 has no per-byte right shift, so we use a 64-bit shift (`_mm_srli_epi64::<4>`).
        // Clearing each byte's low nibble first (`andnot(0x0F, bytes) == bytes & 0xF0`)
        // stops byte `i+1`'s low nibble from spilling into byte `i`:
        //
        //   adjacent bytes [b0=0x42, b1=0x53] as LE u16:  0x5342
        //   without mask:   0x5342 >> 4 = 0x0534  -> b0 becomes 0x34 (spilled `3`!)
        //   with `& 0xF0`:  0x5040 >> 4 = 0x0504  -> b0 becomes 0x04 (clean `b0 >> 4`, bit 7 = 0)
        let high = _mm_shuffle_epi8(high, _mm_srli_epi64::<4>(_mm_andnot_si128(nibble, bytes)));
        // Step 3: intersect the two group masks.
        // Because `high` has at most one bit set per entry, `member` is either 0
        // or a power of two (`1, 2, 4, ..., 128`).
        let member = _mm_and_si128(low, high);
        // Step 4: set bit 7 on selected lanes so `_mm_movemask_epi8` can extract them.
        let selected = if REVERT {
            // REVERT = true (mismatch): `0 -> 0xFF` (bit 7 = 1), nonzero -> `0x00` (bit 7 = 0).
            _mm_cmpeq_epi8(member, _mm_setzero_si128())
        } else {
            // REVERT = false (find): since `member` is 0 or 1..=128, adding 127 never wraps:
            //   member  | + 127  | hex  | bit 7 (read by movemask)
            //   --------+--------+------+-------------------------
            //      0    |  127   | 0x7F | 0 (not selected)
            //      1    |  128   | 0x80 | 1 (selected)
            //    ...    |  ...   | ...  | 1 (selected)
            //    128    |  255   | 0xFF | 1 (selected)
            _mm_add_epi8(member, _mm_set1_epi8(0b0111_1111))
        };
        // Step 5: pack bit 7 of each byte lane into bits 0..15.
        _mm_movemask_epi8(selected) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::{
        _mm_loadu_si128, _mm_set1_epi8, _mm_setzero_si128, mask16, mask16_overlap, mask8_overlap,
        rsearch_short, search_short,
    };
    use crate::{shufti::ShuftiTable, SimdBackend};

    #[test]
    fn mask16_selects_each_group_flag() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        // A high-table entry selects one of eight groups. Include bit 7,
        // which a signed greater-than-zero comparison would incorrectly reject.
        for group in 0..8 {
            let flag = 1u8 << group;
            // SAFETY: SSSE3 is available; the initialized vectors need no loads.
            let actual = unsafe {
                let table = _mm_set1_epi8(flag as i8);
                mask16::<false>(table, table, _mm_setzero_si128())
            };
            assert_eq!(actual, u16::MAX, "every lane must select flag {flag:#010b}");
        }
    }

    #[test]
    fn search_short_returns_none_when_no_bytes_match() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        let haystack = [b'!'; 15];
        for len in 4..16 {
            // SAFETY: SSSE3 is available, the table arrays contain sixteen
            // initialized bytes, and the input has 4..15 bytes.
            let actual = unsafe {
                search_short::<false>(
                    _mm_loadu_si128(table.low().as_ptr().cast()),
                    _mm_loadu_si128(table.high().as_ptr().cast()),
                    &haystack[..len],
                )
            };
            assert_eq!(actual, None);
        }
    }

    #[test]
    fn rsearch_short_excludes_bits_past_the_input() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        // Every byte matches; overlap handling must keep the last match at len - 1.
        let haystack = [b'a'; 15];
        for len in 4..16 {
            // SAFETY: SSSE3 is available, both table loads are in bounds, and
            // each input slice meets the 4..15-byte short-search requirement.
            let actual = unsafe {
                rsearch_short::<false>(
                    _mm_loadu_si128(table.low().as_ptr().cast()),
                    _mm_loadu_si128(table.high().as_ptr().cast()),
                    &haystack[..len],
                )
            };
            assert_eq!(actual, Some(len - 1));
        }
    }

    #[test]
    fn mask8_overlap_preserves_each_nonmembers_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        for len in 4..8 {
            for position in 0..len {
                let mut haystack = [b'a'; 7];
                haystack[position] = b'!';
                // SAFETY: SSSE3 is available; table loads are in bounds and
                // each input slice has 4..7 initialized bytes.
                let mask = unsafe {
                    mask8_overlap::<true>(
                        _mm_loadu_si128(table.low().as_ptr().cast()),
                        _mm_loadu_si128(table.high().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask8_overlap_preserves_each_members_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        for len in 4..8 {
            for position in 0..len {
                let mut haystack = [b'!'; 7];
                haystack[position] = b'a';
                // SAFETY: SSSE3 is available, table loads are in bounds, and
                // each 4..7-byte slice bounds both overlapping four-byte loads.
                let mask = unsafe {
                    mask8_overlap::<false>(
                        _mm_loadu_si128(table.low().as_ptr().cast()),
                        _mm_loadu_si128(table.high().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask8_overlap_excludes_matching_zero_filled_lanes() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(&[0]).unwrap();
        // Only zero matches. The input has no zero, but the SIMD load fills
        // unused lanes with it; selecting members must still yield no bits.
        let haystack = [b'!'; 7];
        for len in 4..8 {
            // SAFETY: SSSE3 is available, table loads are in bounds, and
            // each slice has the four bytes required by both loads.
            let mask = unsafe {
                mask8_overlap::<false>(
                    _mm_loadu_si128(table.low().as_ptr().cast()),
                    _mm_loadu_si128(table.high().as_ptr().cast()),
                    &haystack[..len],
                )
            };
            assert_eq!(mask, 0, "len={len}");
        }
    }

    #[test]
    fn mask8_overlap_excludes_zero_filled_lanes() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        // All input bytes are members; zero-filled lanes are nonmembers.
        // Their flags must not leak into the returned input mask.
        let haystack = [b'a'; 7];
        // SAFETY: SSSE3 is available, table loads are in bounds, and the
        // seven-byte input bounds both overlapping four-byte loads.
        let mask = unsafe {
            mask8_overlap::<true>(
                _mm_loadu_si128(table.low().as_ptr().cast()),
                _mm_loadu_si128(table.high().as_ptr().cast()),
                &haystack,
            )
        };
        assert_eq!(mask, 0);
    }

    #[test]
    fn mask16_overlap_preserves_each_nonmembers_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        for len in 8..16 {
            for position in 0..len {
                let mut haystack = [b'a'; 15];
                haystack[position] = b'!';
                // SAFETY: SSSE3 is available; table loads are in bounds and
                // each input slice has 8..15 initialized bytes.
                let mask = unsafe {
                    mask16_overlap::<true>(
                        _mm_loadu_si128(table.low().as_ptr().cast()),
                        _mm_loadu_si128(table.high().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask16_overlap_preserves_each_members_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        for len in 8..16 {
            for position in 0..len {
                let mut haystack = [b'!'; 15];
                haystack[position] = b'a';
                // SAFETY: SSSE3 is available, both tables are complete, and
                // each slice bounds both overlapping 8-byte loads.
                let mask = unsafe {
                    mask16_overlap::<false>(
                        _mm_loadu_si128(table.low().as_ptr().cast()),
                        _mm_loadu_si128(table.high().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask16_overlap_clears_bits_past_the_input() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = ShuftiTable::new(b"a").unwrap();
        // Fifteen nonmembers set bits 0..14; the duplicate lane adds no bit.
        let haystack = [b'!'; 15];
        // SAFETY: SSSE3 is available; both table loads and the two eight-byte
        // overlapping loads stay inside their respective arrays.
        let mask = unsafe {
            mask16_overlap::<true>(
                _mm_loadu_si128(table.low().as_ptr().cast()),
                _mm_loadu_si128(table.high().as_ptr().cast()),
                &haystack,
            )
        };
        assert_eq!(mask, 0b0111_1111_1111_1111);
    }
}
