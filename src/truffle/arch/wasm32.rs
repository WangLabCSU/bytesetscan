// WebAssembly SIMD128 search.
//
// WebAssembly linear memory and SIMD128 lanes are always little-endian:
// `v128_load` loads memory bytes [b0, b1, ..., b15] into lanes 0..16, and
// `i8x16_bitmask` packs each lane's top bit into bit i of a u16 mask:
//
//   bit:   15  | 14  | ... |  1  |  0
//   byte:  b15 | b14 | ... | b1  | b0
//
// Forward search therefore uses `trailing_zeros()`, and reverse search uses
// `15 - leading_zeros()` (or `7 - leading_zeros()` for the 8-bit short mask).
//
// Reference: https://doc.rust-lang.org/core/arch/wasm32/fn.u8x16_swizzle.html

use core::arch::wasm32::*;

// One SIMD128 vector (16 bytes), unrolled 4x to 64 bytes per iteration (a power-of-two stride
// compatible with both 64-byte and 128-byte host cache lines).
// 4x unrolling merges 4 lane masks with `v128_or` and checks them with a single `v128_any_true`,
// avoiding 4 `i8x16_bitmask` extractions and branches on miss iterations without bloating code size.
const VECTOR_SIZE: usize = 16;
const UNROLL_SIZE: usize = 4 * VECTOR_SIZE;

pub(super) fn search<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::search_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: this module is only compiled with `simd128` enabled and `len >= 4`.
    // All table arrays are 16 bytes, and `scan` keeps every load in bounds.
    unsafe {
        let lower = v128_load(lower.as_ptr().cast());
        let upper = v128_load(upper.as_ptr().cast());
        // Maps high nibble `h = b >> 4` (0..16) to bit mask `1 << (h & 7)`.
        let bits = v128_load(
            [
                1u8 << 0,
                1 << 1,
                1 << 2,
                1 << 3,
                1 << 4,
                1 << 5,
                1 << 6,
                1 << 7,
                1 << 0,
                1 << 1,
                1 << 2,
                1 << 3,
                1 << 4,
                1 << 5,
                1 << 6,
                1 << 7,
            ]
            .as_ptr()
            .cast(),
        );
        scan(haystack, |bytes| {
            // Classify 16 bytes with Truffle:
            // - `lower[0..16]` covers bytes 0x00..=0x7F (b < 128)
            // - `upper[0..16]` covers bytes 0x80..=0xFF (b >= 128)
            // Example for `b = 0xC1` (`0b1100_0001`):
            //   1. `b >= 128` -> pick `upper`.
            //   2. `b & 0x0F = 1` -> look up `upper[1]`.
            //   3. `b >> 4 = 12` -> `bits[12] = 1 << (12 & 7) = 0b0001_0000`.
            //   4. `upper[1] & 0b0001_0000 != 0` iff `0xC1` is in the byte set.
            //
            // `u8x16_swizzle(t, idx)` looks up 16 bytes in parallel (values shown as A..P; idx >= 16 -> 0):
            //   addr (low -> high):  mem[0]  mem[1]  ...  mem[14]  mem[15]
            //   slot number:           0       1     ...    14       15
            //   value in `t`:          A       B     ...     O        P
            //   `idx = [1, 15, ..., 0, 14]` -> result `[B, P, ..., A, O]`
            let flags = v128_and(
                // Step 1: look up `b & 0x0F` in both half-tables, then blend per lane with
                // `v128_bitselect(yes, no, mask)`: unsigned `bytes < 128` picks `lower`, else `upper`.
                v128_bitselect(
                    u8x16_swizzle(lower, v128_and(bytes, u8x16_splat(0b00001111))),
                    u8x16_swizzle(upper, v128_and(bytes, u8x16_splat(0b00001111))),
                    u8x16_lt(bytes, u8x16_splat(0b10000000)),
                ),
                // Step 2: map high nibble `h = b >> 4` (0..16) to `1 << (h & 7)` via `bits`.
                // All table indices stay in 0..16, so `u8x16_swizzle` never zeros out-of-range lanes.
                u8x16_swizzle(bits, u8x16_shr(bytes, 4)),
            );
            // Step 3: convert nonzero/zero flags into 0xFF (selected) or 0x00 (ignored) per lane.
            let zero = u8x16_splat(0b00000000);
            if REVERT {
                // REVERT = true (mismatch): select bytes NOT in the set (flags == 0).
                u8x16_eq(flags, zero)
            } else {
                // REVERT = false (find): select bytes IN the set (flags != 0).
                u8x16_ne(flags, zero)
            }
        })
    }
}

// Forward 16-byte scan:
// - 4..8 bytes:  two overlapping 4-byte loads (`mask8_overlap`)
// - 8..16 bytes: two overlapping 8-byte loads (`mask16_overlap`)
// - >= 16 bytes:
//
//   haystack: [  block 1 (16 B)  | ... 64 B / 16 B aligned loop ... |  block 3 (16 B)  ]
//             ^ptr               ^ptr+start (16 B aligned)          ^ptr+last (len-16)
//                  |<-- overlap -->|                                |<-- overlap -->|
#[inline(always)]
unsafe fn scan(haystack: &[u8], lane_mask: impl Fn(v128) -> v128) -> Option<usize> {
    // SAFETY: `simd128` is enabled and `len >= 4`. Every load below stays inside
    // `haystack` (`v128_load` allows unaligned addresses).
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 8 {
            let mask = mask8_overlap(haystack, |bytes| i8x16_bitmask(lane_mask(bytes)));
            return if mask != 0 {
                Some(mask.trailing_zeros() as usize)
            } else {
                None
            };
        }
        if len < 16 {
            let mask = mask16_overlap(haystack, |bytes| i8x16_bitmask(lane_mask(bytes)));
            return if mask != 0 {
                Some(mask.trailing_zeros() as usize)
            } else {
                None
            };
        }
        // 1. Check the first 16 bytes (may be unaligned).
        let mask = i8x16_bitmask(lane_mask(v128_load(ptr.cast())));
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
        // 4x unrolled aligned loop: merge 4 lane masks with `v128_or` and test once with
        // `v128_any_true` so miss iterations skip `i8x16_bitmask`. Guarding on `len > UNROLL_SIZE`
        // prevents `usize` underflow and ensures `start + UNROLL_SIZE < len` (all 4 loads in bounds).
        if len > UNROLL_SIZE {
            let unrolled_end = len - UNROLL_SIZE;
            while start < unrolled_end {
                let v0 = lane_mask(v128_load(ptr.add(start).cast()));
                let v1 = lane_mask(v128_load(ptr.add(start + VECTOR_SIZE).cast()));
                let v2 = lane_mask(v128_load(ptr.add(start + VECTOR_SIZE * 2).cast()));
                let v3 = lane_mask(v128_load(ptr.add(start + VECTOR_SIZE * 3).cast()));
                let any = v128_or(v128_or(v0, v1), v128_or(v2, v3));
                if v128_any_true(any) {
                    // At least one byte matched; unpack bitmasks in order to return the first hit.
                    let m0 = i8x16_bitmask(v0);
                    if m0 != 0 {
                        return Some(start + m0.trailing_zeros() as usize);
                    }
                    let m1 = i8x16_bitmask(v1);
                    if m1 != 0 {
                        return Some(start + VECTOR_SIZE + m1.trailing_zeros() as usize);
                    }
                    let m2 = i8x16_bitmask(v2);
                    if m2 != 0 {
                        return Some(start + VECTOR_SIZE * 2 + m2.trailing_zeros() as usize);
                    }
                    let m3 = i8x16_bitmask(v3);
                    return Some(start + VECTOR_SIZE * 3 + m3.trailing_zeros() as usize);
                }
                start += UNROLL_SIZE;
            }
        }
        // Clean up the 0..3 remaining aligned blocks that are shorter than `UNROLL_SIZE`.
        while start < last {
            let mask = i8x16_bitmask(lane_mask(v128_load(ptr.add(start).cast())));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += VECTOR_SIZE;
        }
        // 3. Check the final 16 bytes ending at the slice boundary.
        let mask = i8x16_bitmask(lane_mask(v128_load(ptr.add(last).cast())));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

pub(super) fn rsearch<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::rsearch_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: this module is only compiled with `simd128` enabled and `len >= 4`.
    // All table arrays are 16 bytes, and `rscan` keeps every load in bounds.
    unsafe {
        let lower = v128_load(lower.as_ptr().cast());
        let upper = v128_load(upper.as_ptr().cast());
        // Maps high nibble `h = b >> 4` (0..16) to bit mask `1 << (h & 7)`.
        let bits = v128_load(
            [
                1u8 << 0,
                1 << 1,
                1 << 2,
                1 << 3,
                1 << 4,
                1 << 5,
                1 << 6,
                1 << 7,
                1 << 0,
                1 << 1,
                1 << 2,
                1 << 3,
                1 << 4,
                1 << 5,
                1 << 6,
                1 << 7,
            ]
            .as_ptr()
            .cast(),
        );
        rscan(haystack, |bytes| {
            // Same Truffle classification as `search`; returns a 0x00/0xFF lane-mask vector.
            let flags = v128_and(
                v128_bitselect(
                    u8x16_swizzle(lower, v128_and(bytes, u8x16_splat(0b00001111))),
                    u8x16_swizzle(upper, v128_and(bytes, u8x16_splat(0b00001111))),
                    u8x16_lt(bytes, u8x16_splat(0b10000000)),
                ),
                u8x16_swizzle(bits, u8x16_shr(bytes, 4)),
            );
            let zero = u8x16_splat(0b00000000);
            if REVERT {
                u8x16_eq(flags, zero) // mismatch: select nonmembers (flags == 0)
            } else {
                u8x16_ne(flags, zero) // find: select members (flags != 0)
            }
        })
    }
}

// Reverse 16-byte scan (walks right -> left; short slices use `mask8/16_overlap`):
//
//   haystack: [  block 3 (16 B)  | ... 64 B / 16 B aligned loop ... |  block 1 (16 B)  ]
//             ^ptr               ^ptr+end (16 B aligned)            ^ptr+last (len-16)
//                  |<-- overlap -->|                                |<-- overlap -->|
#[inline(always)]
unsafe fn rscan(haystack: &[u8], lane_mask: impl Fn(v128) -> v128) -> Option<usize> {
    // SAFETY: `simd128` is enabled and `len >= 4`. Every load below stays inside
    // `haystack` (`v128_load` allows unaligned addresses).
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 8 {
            let mask = mask8_overlap(haystack, |bytes| i8x16_bitmask(lane_mask(bytes)));
            return if mask != 0 {
                // `mask` is u8: highest set bit = 7 - leading_zeros()
                // (e.g., bit 2 set -> 0b0000_0100 -> 7 - 5 = 2).
                Some(7 - mask.leading_zeros() as usize)
            } else {
                None
            };
        }
        if len < 16 {
            let mask = mask16_overlap(haystack, |bytes| i8x16_bitmask(lane_mask(bytes)));
            return if mask != 0 {
                // `mask` is u16: highest set bit = 15 - leading_zeros().
                Some(15 - mask.leading_zeros() as usize)
            } else {
                None
            };
        }
        // 1. Check the last 16 bytes (may be unaligned).
        let last = len - VECTOR_SIZE;
        let mask = i8x16_bitmask(lane_mask(v128_load(ptr.add(last).cast())));
        if mask != 0 {
            return Some(last + 15 - mask.leading_zeros() as usize);
        }
        if last == 0 {
            return None;
        }
        // 2. Step back to the preceding 16-byte-aligned boundary (skipping the full
        // block already checked in step 1 when `ptr + len` is aligned).
        // `len > 16` and remainder <= 15, so `end >= 1` (never underflows).
        let mut end = (len - 1) - (ptr.add(len - 1) as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks with `v128_or` and check once per 64 bytes.
        while end > UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let v3 = lane_mask(v128_load(ptr.add(end + VECTOR_SIZE * 3).cast()));
            let v2 = lane_mask(v128_load(ptr.add(end + VECTOR_SIZE * 2).cast()));
            let v1 = lane_mask(v128_load(ptr.add(end + VECTOR_SIZE).cast()));
            let v0 = lane_mask(v128_load(ptr.add(end).cast()));
            let any = v128_or(v128_or(v3, v2), v128_or(v1, v0));
            if v128_any_true(any) {
                // At least one byte matched; unpack bitmasks from right to left for the last hit.
                let m3 = i8x16_bitmask(v3);
                if m3 != 0 {
                    return Some(end + VECTOR_SIZE * 3 + 15 - m3.leading_zeros() as usize);
                }
                let m2 = i8x16_bitmask(v2);
                if m2 != 0 {
                    return Some(end + VECTOR_SIZE * 2 + 15 - m2.leading_zeros() as usize);
                }
                let m1 = i8x16_bitmask(v1);
                if m1 != 0 {
                    return Some(end + VECTOR_SIZE + 15 - m1.leading_zeros() as usize);
                }
                let m0 = i8x16_bitmask(v0);
                return Some(end + 15 - m0.leading_zeros() as usize);
            }
        }
        // Clean up the 0..3 remaining aligned blocks ahead of the opening 16-byte block.
        while end > VECTOR_SIZE {
            end -= VECTOR_SIZE;
            let mask = i8x16_bitmask(lane_mask(v128_load(ptr.add(end).cast())));
            if mask != 0 {
                return Some(end + 15 - mask.leading_zeros() as usize);
            }
        }
        // 3. Check the first 16 bytes (covers any remaining prefix `0..end`).
        let mask = i8x16_bitmask(lane_mask(v128_load(ptr.cast())));
        if mask != 0 {
            Some(15 - mask.leading_zeros() as usize)
        } else {
            None
        }
    }
}

/// Classifies a 4..=7 byte slice with two overlapping 4-byte loads, returning
/// 1 bit per input byte (bit i = byte i) with all bits at or above `len` clear.
///
/// # Safety
/// `haystack.len()` must be in `4..8`, and `classify` must classify each byte
/// independently and return its flag in the corresponding bit of the mask.
#[inline(always)]
unsafe fn mask8_overlap(haystack: &[u8], classify: impl Fn(v128) -> u16) -> u8 {
    // SAFETY: `simd128` is enabled and `4 <= len < 8`, so both 4-byte unaligned
    // loads stay inside `haystack`. `load32_zero` zeroes lanes 4..16; `load32_lane::<1>`
    // fills lanes 4..8.
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 4;
        // Pack [prefix (0..4) | suffix (last..len) | 8 zero bytes] into one vector.
        let prefix = v128_load32_zero(ptr.cast());
        let bytes = v128_load32_lane::<1>(prefix, ptr.add(last).cast());
        // Casting to u8 drops flags from the 8 zero-filled lanes (bits 8..15).
        let mask = classify(bytes) as u8;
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
/// `haystack.len()` must be in `8..16`, and `classify` must classify each byte
/// independently and return its flag in the corresponding bit of the mask.
#[inline(always)]
unsafe fn mask16_overlap(haystack: &[u8], classify: impl Fn(v128) -> u16) -> u16 {
    // SAFETY: `simd128` is enabled and `8 <= len < 16`, so both 8-byte unaligned
    // loads stay inside `haystack` and fill all 16 vector lanes.
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 8;
        // Pack [prefix (0..8) | suffix (last..len)] into one 16-byte vector.
        let prefix = v128_load64_zero(ptr.cast());
        let bytes = v128_load64_lane::<1>(prefix, ptr.add(last).cast());
        let mask = classify(bytes);
        // Move suffix flags from bits 8..15 to input positions `last..len`.
        // Example for len = 15 (last = 7):
        //   mask:      [b14 .. b7 | b7 .. b0]  (bits 15..8 | 7..0)
        //   prefix:    [0   .. 0  | b7 .. b0]  (mask & 0xFF)
        //   >> 8 << 7: [0 b14..b8 | b7 0..0 ]  (align suffix to bit 7)
        //   OR:        [0 b14..b8 | b7 .. b0]  (duplicate b7 merged, bit 15 stays 0)
        (mask & 0b1111_1111) | ((mask >> 8) << last)
    }
}

#[cfg(test)]
mod tests {
    use super::{i8x16_bitmask, mask16_overlap, mask8_overlap, rscan, scan, u8x16_eq, u8x16_splat};

    #[test]
    fn scan_returns_the_first_selected_byte_in_overlapping_input() {
        let mut flags = [0u8; 15];
        flags[3] = 0b11111111;
        flags[12] = 0b11111111;
        // SAFETY: the input contains fifteen bytes and simd128 is enabled.
        let actual = unsafe { scan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(3));
    }

    #[test]
    fn rscan_returns_the_last_selected_byte_in_overlapping_input() {
        let mut flags = [0u8; 15];
        flags[3] = 0b11111111;
        flags[12] = 0b11111111;
        // SAFETY: the input contains fifteen bytes and simd128 is enabled.
        let actual = unsafe { rscan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(12));
    }

    #[test]
    fn mask8_overlap_preserves_each_selected_bytes_position() {
        for len in 4..8 {
            for position in 0..len {
                let mut flags = [0u8; 7];
                flags[position] = 0b11111111;
                // SAFETY: each slice has 4..7 bytes; bitmask extracts one
                // flag per byte independently, preserving lane order.
                let mask = unsafe { mask8_overlap(&flags[..len], |bytes| i8x16_bitmask(bytes)) };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask8_overlap_excludes_matching_zero_filled_lanes() {
        // The input has no zero bytes. Every unused vector lane is zero,
        // but those matching flags must be absent from the returned mask.
        let haystack = [1u8; 7];
        for len in 4..8 {
            // SAFETY: the slice has 4..7 bytes and classify returns one
            // selected bit for each zero byte, independently of other lanes.
            let mask = unsafe {
                mask8_overlap(&haystack[..len], |bytes| {
                    i8x16_bitmask(u8x16_eq(bytes, u8x16_splat(0)))
                })
            };
            assert_eq!(mask, 0);
        }
    }

    #[test]
    fn mask16_overlap_preserves_each_selected_bytes_position() {
        for len in 8..16 {
            for position in 0..len {
                let mut flags = [0u8; 15];
                flags[position] = 0b11111111;
                // SAFETY: each slice has 8..15 bytes; bitmask extracts one
                // flag from each byte independently, preserving lane order.
                let mask = unsafe { mask16_overlap(&flags[..len], |bytes| i8x16_bitmask(bytes)) };
                assert_eq!(mask, 1 << position, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask16_overlap_clears_bits_past_the_input() {
        // Fifteen selected bytes must set only bits 0..14, even though
        // the classifier sees sixteen selected lanes before overlap is merged.
        let flags = [0b11111111; 15];
        // SAFETY: the slice has fifteen bytes and bitmask preserves lane order.
        let mask = unsafe { mask16_overlap(&flags, |bytes| i8x16_bitmask(bytes)) };
        assert_eq!(mask, 0b0111_1111_1111_1111);
    }
}
