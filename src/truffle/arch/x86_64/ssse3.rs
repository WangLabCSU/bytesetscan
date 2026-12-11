#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// One SSSE3 vector (16 bytes), unrolled 4x to one 64-byte cache line per iteration.
// 4x unrolling amortizes `pmovmskb` and branch overhead to once per 64 bytes while keeping
// Truffle's tables, 4 lane masks, and temporaries inside x86-64's 16 XMM registers without spilling.
const VECTOR_SIZE: usize = 16;
const UNROLL_SIZE: usize = 4 * VECTOR_SIZE;

// Forward SSSE3/SSE4.2 entry point. Handles any slice length.
#[target_feature(enable = "ssse3")]
pub(in super::super) fn truffle_ssse3<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::search_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: SSSE3 is enabled, both tables are 16 bytes, and `len >= 4`.
    unsafe {
        search128::<REVERT>(
            _mm_loadu_si128(lower.as_ptr().cast()),
            _mm_loadu_si128(upper.as_ptr().cast()),
            haystack,
        )
    }
}

// Forward 16-byte scan:
// - 4..16 bytes: short overlapping loads (`search_short`)
// - >= 16 bytes:
//
//   haystack: [  block 1 (16 B)  | ... 64 B / 16 B aligned loop ... |  block 3 (16 B)  ]
//             ^ptr               ^ptr+start (16 B aligned)          ^ptr+last (len-16)
//                  |<-- overlap -->|                                |<-- overlap -->|
#[inline(always)]
unsafe fn search128<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified SSSE3 support and `len >= 4`. Every load below
    // stays inside `haystack`; interior loads use 16-byte-aligned addresses.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 16 {
            return search_short::<REVERT>(lower, upper, haystack);
        }
        // 1. Check the first 16 bytes (may be unaligned).
        let mask = mask16::<REVERT>(lower, upper, _mm_loadu_si128(ptr.cast()));
        if mask != 0 {
            return Some(mask.trailing_zeros() as usize);
        }
        let last = len - VECTOR_SIZE;
        if last == 0 {
            return None;
        }
        // 2. Step to the next 16-byte-aligned address (16 bytes ahead if already
        // aligned). Any bytes re-read from block 1 already failed to match.
        let mut start = VECTOR_SIZE - (ptr as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks with `por` and extract one `pmovmskb`
        // per 64 bytes on misses. Guarding on `len > UNROLL_SIZE` prevents `usize` underflow
        // and ensures `start + UNROLL_SIZE < len` so all 4 aligned loads stay in bounds.
        if len > UNROLL_SIZE {
            let unrolled_end = len - UNROLL_SIZE;
            while start < unrolled_end {
                let v0 = lane_mask16::<REVERT>(lower, upper, _mm_load_si128(ptr.add(start).cast()));
                let v1 = lane_mask16::<REVERT>(
                    lower,
                    upper,
                    _mm_load_si128(ptr.add(start + VECTOR_SIZE).cast()),
                );
                let v2 = lane_mask16::<REVERT>(
                    lower,
                    upper,
                    _mm_load_si128(ptr.add(start + VECTOR_SIZE * 2).cast()),
                );
                let v3 = lane_mask16::<REVERT>(
                    lower,
                    upper,
                    _mm_load_si128(ptr.add(start + VECTOR_SIZE * 3).cast()),
                );
                let any = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
                if _mm_movemask_epi8(any) != 0 {
                    // At least one byte matched; unpack masks in order to return the first hit.
                    let m0 = _mm_movemask_epi8(v0) as u16;
                    if m0 != 0 {
                        return Some(start + m0.trailing_zeros() as usize);
                    }
                    let m1 = _mm_movemask_epi8(v1) as u16;
                    if m1 != 0 {
                        return Some(start + VECTOR_SIZE + m1.trailing_zeros() as usize);
                    }
                    let m2 = _mm_movemask_epi8(v2) as u16;
                    if m2 != 0 {
                        return Some(start + VECTOR_SIZE * 2 + m2.trailing_zeros() as usize);
                    }
                    let m3 = _mm_movemask_epi8(v3) as u16;
                    return Some(start + VECTOR_SIZE * 3 + m3.trailing_zeros() as usize);
                }
                start += UNROLL_SIZE;
            }
        }
        // Clean up the 0..3 remaining aligned blocks that are shorter than `UNROLL_SIZE`.
        while start < last {
            let mask = mask16::<REVERT>(lower, upper, _mm_load_si128(ptr.add(start).cast()));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += VECTOR_SIZE;
        }
        // 3. Check the final 16 bytes ending at the slice boundary.
        let mask = mask16::<REVERT>(lower, upper, _mm_loadu_si128(ptr.add(last).cast()));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

// Reverse SSSE3/SSE4.2 entry point. Handles any slice length.
#[target_feature(enable = "ssse3")]
pub(in super::super) fn rtruffle_ssse3<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::rsearch_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: SSSE3 is enabled, both tables are 16 bytes, and `len >= 4`.
    unsafe {
        rsearch128::<REVERT>(
            _mm_loadu_si128(lower.as_ptr().cast()),
            _mm_loadu_si128(upper.as_ptr().cast()),
            haystack,
        )
    }
}

// Reverse 16-byte scan (walks right -> left; 4..16 bytes uses `rsearch_short`):
//
//   haystack: [  block 3 (16 B)  | ... 64 B / 16 B aligned loop ... |  block 1 (16 B)  ]
//             ^ptr               ^ptr+end (16 B aligned)            ^ptr+last (len-16)
//                  |<-- overlap -->|                                |<-- overlap -->|
#[inline(always)]
unsafe fn rsearch128<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified SSSE3 support and `len >= 4`. Every load below
    // stays inside `haystack`; interior loads use 16-byte-aligned addresses.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 16 {
            return rsearch_short::<REVERT>(lower, upper, haystack);
        }
        // 1. Check the last 16 bytes (may be unaligned).
        let last = len - VECTOR_SIZE;
        let mask = mask16::<REVERT>(lower, upper, _mm_loadu_si128(ptr.add(last).cast()));
        if mask != 0 {
            // `mask` is u16 zero-extended to u32 (bits 31..16 are 0), so
            // `31 - leading_zeros()` gives the highest set bit in 0..16
            // (e.g., bit 3 set -> 28 leading zeros -> 31 - 28 = 3).
            return Some(last + (31 - (mask as u32).leading_zeros()) as usize);
        }
        if last == 0 {
            return None;
        }
        // 2. Step back to the preceding 16-byte-aligned boundary (skipping the full
        // block already checked in step 1 when `ptr + len` is aligned).
        // `len > 16` and remainder <= 15, so `end >= 1` (never underflows).
        let mut end = (len - 1) - (ptr.add(len - 1) as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks and extract one `pmovmskb` per 64 bytes.
        while end > UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let v3 = lane_mask16::<REVERT>(
                lower,
                upper,
                _mm_load_si128(ptr.add(end + VECTOR_SIZE * 3).cast()),
            );
            let v2 = lane_mask16::<REVERT>(
                lower,
                upper,
                _mm_load_si128(ptr.add(end + VECTOR_SIZE * 2).cast()),
            );
            let v1 = lane_mask16::<REVERT>(
                lower,
                upper,
                _mm_load_si128(ptr.add(end + VECTOR_SIZE).cast()),
            );
            let v0 = lane_mask16::<REVERT>(lower, upper, _mm_load_si128(ptr.add(end).cast()));
            let any = _mm_or_si128(_mm_or_si128(v3, v2), _mm_or_si128(v1, v0));
            if _mm_movemask_epi8(any) != 0 {
                // At least one byte matched; unpack masks from right to left for the last hit.
                let m3 = _mm_movemask_epi8(v3) as u16;
                if m3 != 0 {
                    return Some(
                        end + VECTOR_SIZE * 3 + (31 - (m3 as u32).leading_zeros()) as usize,
                    );
                }
                let m2 = _mm_movemask_epi8(v2) as u16;
                if m2 != 0 {
                    return Some(
                        end + VECTOR_SIZE * 2 + (31 - (m2 as u32).leading_zeros()) as usize,
                    );
                }
                let m1 = _mm_movemask_epi8(v1) as u16;
                if m1 != 0 {
                    return Some(end + VECTOR_SIZE + (31 - (m1 as u32).leading_zeros()) as usize);
                }
                let m0 = _mm_movemask_epi8(v0) as u16;
                return Some(end + (31 - (m0 as u32).leading_zeros()) as usize);
            }
        }
        // Clean up the 0..3 remaining aligned blocks ahead of the opening 16-byte block.
        while end > VECTOR_SIZE {
            end -= VECTOR_SIZE;
            let mask = mask16::<REVERT>(lower, upper, _mm_load_si128(ptr.add(end).cast()));
            if mask != 0 {
                return Some(end + (31 - (mask as u32).leading_zeros()) as usize);
            }
        }
        // 3. Check the first 16 bytes (covers any remaining prefix `0..end`).
        let mask = mask16::<REVERT>(lower, upper, _mm_loadu_si128(ptr.cast()));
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
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: SSSE3 is enabled and `4 <= len < 16`.
    unsafe {
        let len = haystack.len();
        if len < 8 {
            let mask = mask8_overlap::<REVERT>(lower, upper, haystack);
            return if mask != 0 {
                Some(mask.trailing_zeros() as usize)
            } else {
                None
            };
        }
        let mask = mask16_overlap::<REVERT>(lower, upper, haystack);
        if mask != 0 {
            Some(mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

/// Finds the last member, or the last nonmember when `REVERT` is true.
/// Returns `None` if no such byte exists.
///
/// # Safety
/// The CPU must support SSSE3, and `haystack` must contain 4 to 15 bytes.
#[inline(always)]
pub(super) unsafe fn rsearch_short<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: SSSE3 is enabled and `4 <= len < 16`.
    unsafe {
        let len = haystack.len();
        if len < 8 {
            let mask = mask8_overlap::<REVERT>(lower, upper, haystack);
            return if mask != 0 {
                // `mask` is u8: highest set bit = 7 - leading_zeros().
                Some((7 - mask.leading_zeros()) as usize)
            } else {
                None
            };
        }
        let mask = mask16_overlap::<REVERT>(lower, upper, haystack);
        if mask != 0 {
            // `mask` is u16: highest set bit = 15 - leading_zeros().
            Some((15 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

/// Classifies a 4..=7 byte slice with two overlapping 4-byte loads, returning
/// 1 bit per input byte (bit i = byte i) with all bits at or above `len` clear.
///
/// # Safety
/// The CPU must support SSSE3, and `haystack` must contain 4 to 7 bytes.
#[inline(always)]
unsafe fn mask8_overlap<const REVERT: bool>(lower: __m128i, upper: __m128i, haystack: &[u8]) -> u8 {
    // SAFETY: SSSE3 is enabled and `4 <= len < 8`, so both 4-byte unaligned loads
    // stay inside `haystack`. `_mm_loadu_si32` zero-extends to 128 bits, and
    // `_mm_unpacklo_epi32` packs [prefix (4 B) | suffix (4 B) | zeros (8 B)].
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 4;
        let prefix = _mm_loadu_si32(ptr.cast());
        let suffix = _mm_loadu_si32(ptr.add(last).cast());
        // Casting to u8 drops flags from the 8 zero-filled lanes (bits 8..15).
        let mask = mask16::<REVERT>(lower, upper, _mm_unpacklo_epi32(prefix, suffix)) as u8;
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
unsafe fn mask16_overlap<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> u16 {
    // SAFETY: SSSE3 is enabled and `8 <= len < 16`, so both 8-byte unaligned loads
    // stay inside `haystack` and fill all 16 lanes via `_mm_unpacklo_epi64`.
    unsafe {
        let last = haystack.len() - 8;
        // Pack [prefix (0..8) | suffix (last..len)] into one 16-byte vector.
        let prefix = _mm_loadl_epi64(haystack.as_ptr().cast());
        let suffix = _mm_loadl_epi64(haystack.as_ptr().add(last).cast());
        let bytes = _mm_unpacklo_epi64(prefix, suffix);
        let mask = mask16::<REVERT>(lower, upper, bytes);
        // Move suffix flags from bits 8..15 to input positions `last..len`.
        // Example for len = 15 (last = 7):
        //   mask:      [b14 .. b7 | b7 .. b0]  (bits 15..8 | 7..0)
        //   prefix:    [0   .. 0  | b7 .. b0]  (mask & 0xFF)
        //   >> 8 << 7: [0 b14..b8 | b7 0..0 ]  (align suffix to bit 7)
        //   OR:        [0 b14..b8 | b7 .. b0]  (duplicate b7 merged, bit 15 stays 0)
        (mask & 0b1111_1111) | ((mask >> 8) << last)
    }
}

// Classifies 16 bytes with Truffle into a lane-mask vector whose lane i has bit 7 set iff
// byte i matches. Keeping the flags in vector form lets the 4x unrolled loop OR four vectors
// and extract one `pmovmskb` per 64 bytes.
#[inline(always)]
unsafe fn lane_mask16<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    bytes: __m128i,
) -> __m128i {
    // SAFETY: caller verified SSSE3 support (also holds when inlined into AVX2).
    unsafe {
        let top = _mm_set1_epi8(0b1000_0000u8 as i8);
        // Two copies of [1<<0, ..., 1<<7] in one 16-byte register, mapping
        // high nibble `h` (0..16) to bit mask `1 << (h & 7)`.
        let bits = _mm_set1_epi64x(u64::from_le_bytes([
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        ]) as i64);
        // Step 1: PSHUFB (`_mm_shuffle_epi8`) zeroes the lane whenever index bit 7 is 1,
        // and looks up `table[index & 0x0F]` when bit 7 is 0 (ignoring bits 6..4):
        //
        //   input `b`      | bit 7 | PSHUFB(lower, b) | PSHUFB(upper, b ^ 0x80) | OR result
        //   ---------------+-------+------------------+-------------------------+----------
        //   0x41 ('A',<128)|   0   | lower[1]         | 0 (bit 7 flipped to 1)  | lower[1]
        //   0xC1 (>= 128)  |   1   | 0 (bit 7 is 1)   | upper[1] (flipped to 0) | upper[1]
        let lower = _mm_shuffle_epi8(lower, bytes);
        let upper = _mm_shuffle_epi8(upper, _mm_xor_si128(bytes, top));
        // Step 2: compute `b >> 4` via 64-bit shift, then clear bit 7 (`andnot(0x80, ...)`):
        //   adjacent bytes [b0=0x42, b1=0x53] -> LE u16 0x5342 >> 4 = 0x0534
        //   low byte = 0x34 = 0b0011_0100: bits 6..4 hold neighbor spill (ignored by PSHUFB),
        //   bit 7 is cleared to 0 (prevents PSHUFB zeroing), and bits 3..0 = 4 (`b0 >> 4`).
        let index = _mm_andnot_si128(top, _mm_srli_epi64::<4>(bytes));
        let selected = _mm_shuffle_epi8(bits, index);
        // Step 3: OR the mutually exclusive `lower`/`upper` bytes, then test `selected`'s bit.
        let member = _mm_and_si128(_mm_or_si128(lower, upper), selected);
        // Step 4: `member` is either `0` (not in set) or equal to `selected` (in set,
        // including when `selected == 0x80` where signed `cmpgt(member, 0)` would fail).
        if REVERT {
            _mm_cmpeq_epi8(member, _mm_setzero_si128()) // mismatch: member == 0 -> 0xFF
        } else {
            _mm_cmpeq_epi8(member, selected) // find: member == selected -> 0xFF
        }
    }
}

/// Classifies 16 bytes with Truffle and returns a 16-bit scalar bitmask (bit i = byte i).
///
/// # Safety
/// The CPU must support SSSE3.
#[inline(always)]
unsafe fn mask16<const REVERT: bool>(lower: __m128i, upper: __m128i, bytes: __m128i) -> u16 {
    // SAFETY: caller verified SSSE3 support (also holds when inlined into AVX2).
    unsafe { _mm_movemask_epi8(lane_mask16::<REVERT>(lower, upper, bytes)) as u16 }
}

#[cfg(test)]
mod tests {
    use super::{
        _mm_loadu_si128, _mm_set1_epi8, mask16, mask16_overlap, mask8_overlap, rsearch_short,
        search_short,
    };
    use crate::{truffle::TruffleTable, SimdBackend};

    #[test]
    fn mask16_selects_the_top_membership_bit_in_either_table() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        // 0x70 and 0xf0 use different tables, but both select membership bit 7.
        for byte in [0b0111_0000u8, 0b1111_0000] {
            // SAFETY: SSSE3 is available; all vector values are initialized.
            let actual = unsafe {
                let table = _mm_set1_epi8(0b1000_0000u8 as i8);
                mask16::<false>(table, table, _mm_set1_epi8(byte as i8))
            };
            assert_eq!(actual, u16::MAX, "every lane must select byte {byte:#010b}");
        }
    }

    #[test]
    fn search_short_returns_none_when_no_short_input_byte_matches() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        let haystack = [b'!'; 15];
        for len in 4..=15 {
            // SAFETY: SSSE3 is available, both table arrays contain 16 bytes,
            // and search_short handles this slice length without reading outside it.
            let position = unsafe {
                search_short::<false>(
                    _mm_loadu_si128(table.lower().as_ptr().cast()),
                    _mm_loadu_si128(table.upper().as_ptr().cast()),
                    &haystack[..len],
                )
            };
            // No input byte matches, so the selected mask must be empty.
            assert_eq!(position, None);
        }
    }

    #[test]
    fn rsearch_short_returns_the_last_of_fifteen_members() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        let haystack = [b'a'; 15];
        // SAFETY: SSSE3 is available and both table arrays contain 16 bytes.
        // rsearch_short handles this short slice with in-bounds eight-byte loads.
        let position = unsafe {
            rsearch_short::<false>(
                _mm_loadu_si128(table.lower().as_ptr().cast()),
                _mm_loadu_si128(table.upper().as_ptr().cast()),
                &haystack,
            )
        };
        // The overlapping loads must map the final match to index 14, not 15.
        assert_eq!(position, Some(14));
    }

    #[test]
    fn mask8_overlap_preserves_each_nonmembers_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        for len in 4..8 {
            for position in 0..len {
                let mut haystack = [b'a'; 7];
                haystack[position] = b'!';
                // SAFETY: SSSE3 is available, both table loads are in bounds,
                // and the input contains 4..7 initialized bytes.
                let mask = unsafe {
                    mask8_overlap::<true>(
                        _mm_loadu_si128(table.lower().as_ptr().cast()),
                        _mm_loadu_si128(table.upper().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, position={position}");
            }
        }
    }

    #[test]
    fn mask8_overlap_preserves_each_members_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        for len in 4..8 {
            for position in 0..len {
                let mut haystack = [b'!'; 7];
                haystack[position] = b'a';
                // SAFETY: SSSE3 is available, table loads are in bounds, and
                // each 4..7-byte slice bounds both overlapping four-byte loads.
                let mask = unsafe {
                    mask8_overlap::<false>(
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
    fn mask8_overlap_excludes_matching_zero_filled_lanes() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(&[0]);
        // Only zero matches. The input has no zero, but the SIMD load fills
        // unused lanes with it; selecting members must still yield no bits.
        let haystack = [b'!'; 7];
        for len in 4..8 {
            // SAFETY: SSSE3 is available, table loads are in bounds, and
            // each slice has the four bytes required by both loads.
            let mask = unsafe {
                mask8_overlap::<false>(
                    _mm_loadu_si128(table.lower().as_ptr().cast()),
                    _mm_loadu_si128(table.upper().as_ptr().cast()),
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
        // All input bytes are members. The eight zero-filled vector lanes
        // are nonmembers, but none of their flags may reach the result.
        let table = TruffleTable::new(b"a");
        let haystack = [b'a'; 7];
        // SAFETY: SSSE3 is available; both tables and both four-byte input
        // loads are entirely inside their initialized arrays.
        let mask = unsafe {
            mask8_overlap::<true>(
                _mm_loadu_si128(table.lower().as_ptr().cast()),
                _mm_loadu_si128(table.upper().as_ptr().cast()),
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
        let table = TruffleTable::new(b"a");
        // Vary the overlap from eight duplicate bytes down to one. Only '!'
        // is a nonmember, so exactly its original position must be set.
        for len in 8..=15 {
            for position in 0..len {
                let mut haystack = [b'a'; 15];
                haystack[position] = b'!';
                // SAFETY: SSSE3 is available, the tables each contain 16 bytes,
                // and the short classifier receives between 8 and 15 bytes.
                let mask = unsafe {
                    mask16_overlap::<true>(
                        _mm_loadu_si128(table.lower().as_ptr().cast()),
                        _mm_loadu_si128(table.upper().as_ptr().cast()),
                        &haystack[..len],
                    )
                };
                assert_eq!(mask, 1 << position, "len={len}, position={position}");
            }
        }
    }

    #[test]
    fn mask16_overlap_preserves_each_members_position() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        for len in 8..16 {
            for position in 0..len {
                let mut haystack = [b'!'; 15];
                haystack[position] = b'a';
                // SAFETY: SSSE3 is available, both tables are complete, and
                // each slice bounds both overlapping 8-byte loads.
                let mask = unsafe {
                    mask16_overlap::<false>(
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
    fn mask16_overlap_excludes_the_sixteenth_lane_for_fifteen_nonmembers() {
        if !SimdBackend::Ssse3.is_available() {
            return;
        }
        let table = TruffleTable::new(b"a");
        let haystack = [b'!'; 15];
        // SAFETY: SSSE3 is available, both table loads cover initialized arrays,
        // and the 15-byte slice meets the short classifier's length contract.
        let mask = unsafe {
            mask16_overlap::<true>(
                _mm_loadu_si128(table.lower().as_ptr().cast()),
                _mm_loadu_si128(table.upper().as_ptr().cast()),
                &haystack,
            )
        };
        // Fifteen real bytes are nonmembers. The duplicated byte in the
        // sixteenth SIMD lane must not create an out-of-slice result bit.
        assert_eq!(mask, 0b0111_1111_1111_1111);
    }
}
