// Little-endian AArch64 NEON search.
//
// `vld1q_u8` loads memory bytes [b0, b1, ..., b15] in order, and `bitmask`
// compresses each byte's 0x00/0xFF match flag into a 4-bit nibble in a u64
// from LSB to MSB:
//
//   bits:  63..60 | 59..56 | ... | 7..4 | 3..0
//   byte:   b15   |  b14   | ... |  b1  |  b0
//
// Forward search therefore counts `trailing_zeros() / 4`, and reverse search
// counts `(63 - leading_zeros()) / 4`.

use core::arch::aarch64::*;

// One NEON vector (16 bytes), unrolled 4x to 64 bytes per iteration (one 64-byte cache line on
// typical ARM cores, or half a 128-byte line on Apple Silicon).
// 4x unrolling merges 4 lane masks with `vorrq_u8` so the cross-domain `vshrn_n_u16` + `fmov`
// (`bitmask`) runs once per 64 bytes on misses instead of every 16 bytes, without bloating the
// loop or overshooting short matches.
const VECTOR_SIZE: usize = 16;
const UNROLL_SIZE: usize = 4 * VECTOR_SIZE;

#[target_feature(enable = "neon")]
pub(in crate::truffle::arch) fn search<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::search_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: caller verified NEON support and `haystack.len() >= 4`.
    // All table arrays are 16 bytes, and `scan` keeps every load in bounds.
    unsafe {
        let lower = vld1q_u8(lower.as_ptr());
        let upper = vld1q_u8(upper.as_ptr());
        // Maps high nibble `h = b >> 4` (0..16) to bit mask `1 << (h & 7)`.
        let bits = vld1q_u8(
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
            .as_ptr(),
        );
        scan(haystack, |bytes| {
            lane_mask::<REVERT>(lower, upper, bits, bytes)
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
//   (Bytes in an overlap already failed the earlier check, so re-scanning them is harmless.)
#[inline(always)]
unsafe fn scan(haystack: &[u8], lane_mask: impl Fn(uint8x16_t) -> uint8x16_t) -> Option<usize> {
    // SAFETY: caller verified NEON support and `len >= 4`. Every load below
    // stays within `haystack` (vld1q_u8 allows unaligned addresses).
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 8 {
            let mask = mask8_overlap(haystack, |bytes| bitmask(lane_mask(bytes)));
            return if mask != 0 {
                Some(first_index(mask))
            } else {
                None
            };
        }
        if len < 16 {
            let mask = mask16_overlap(haystack, |bytes| bitmask(lane_mask(bytes)));
            return if mask != 0 {
                Some(first_index(mask))
            } else {
                None
            };
        }
        // 1. Check the first 16 bytes (may be unaligned).
        let mask = bitmask(lane_mask(vld1q_u8(ptr)));
        if mask != 0 {
            return Some(first_index(mask));
        }
        let last = len - VECTOR_SIZE;
        if last == 0 {
            return None;
        }
        // 2. Step to the next 16-byte-aligned address (16 bytes ahead if already
        // aligned). Any bytes re-read from block 1 already failed to match.
        let mut start = VECTOR_SIZE - (ptr as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks with `vorrq_u8` so miss iterations run
        // one cross-domain `bitmask` per 64 bytes. Guarding on `len > UNROLL_SIZE` prevents `usize`
        // underflow and ensures `start + UNROLL_SIZE < len` so all 4 loads stay in bounds.
        if len > UNROLL_SIZE {
            let unrolled_end = len - UNROLL_SIZE;
            while start < unrolled_end {
                let v0 = lane_mask(vld1q_u8(ptr.add(start)));
                let v1 = lane_mask(vld1q_u8(ptr.add(start + VECTOR_SIZE)));
                let v2 = lane_mask(vld1q_u8(ptr.add(start + VECTOR_SIZE * 2)));
                let v3 = lane_mask(vld1q_u8(ptr.add(start + VECTOR_SIZE * 3)));
                let any = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                if bitmask(any) != 0 {
                    // At least one byte matched; unpack masks in order to return the first hit.
                    let m0 = bitmask(v0);
                    if m0 != 0 {
                        return Some(start + first_index(m0));
                    }
                    let m1 = bitmask(v1);
                    if m1 != 0 {
                        return Some(start + VECTOR_SIZE + first_index(m1));
                    }
                    let m2 = bitmask(v2);
                    if m2 != 0 {
                        return Some(start + VECTOR_SIZE * 2 + first_index(m2));
                    }
                    let m3 = bitmask(v3);
                    return Some(start + VECTOR_SIZE * 3 + first_index(m3));
                }
                start += UNROLL_SIZE;
            }
        }
        // Clean up the 0..3 remaining aligned blocks that are shorter than `UNROLL_SIZE`.
        while start < last {
            let mask = bitmask(lane_mask(vld1q_u8(ptr.add(start))));
            if mask != 0 {
                return Some(start + first_index(mask));
            }
            start += VECTOR_SIZE;
        }
        // 3. Check the final 16 bytes ending at the slice boundary.
        let mask = bitmask(lane_mask(vld1q_u8(ptr.add(last))));
        if mask != 0 {
            Some(last + first_index(mask))
        } else {
            None
        }
    }
}

// First matching byte index (0..16) in a nonzero 4-bit-per-byte mask.
#[inline(always)]
fn first_index(mask: u64) -> usize {
    // Byte 0 is in bits 3..0, byte 1 in bits 7..4, etc.
    // Example: only byte 2 matched -> mask = 0x0000_0000_0000_0F00 -> 8 / 4 = 2.
    mask.trailing_zeros() as usize / 4
}

#[target_feature(enable = "neon")]
pub(in crate::truffle::arch) fn rsearch<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 4 {
        return super::super::rsearch_fallback::<REVERT>(lower, upper, haystack);
    }
    // SAFETY: caller verified NEON support and `haystack.len() >= 4`.
    // All table arrays are 16 bytes, and `rscan` keeps every load in bounds.
    unsafe {
        let lower = vld1q_u8(lower.as_ptr());
        let upper = vld1q_u8(upper.as_ptr());
        // Maps high nibble `h = b >> 4` (0..16) to bit mask `1 << (h & 7)`.
        let bits = vld1q_u8(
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
            .as_ptr(),
        );
        rscan(haystack, |bytes| {
            lane_mask::<REVERT>(lower, upper, bits, bytes)
        })
    }
}

// Reverse 16-byte scan (walks right -> left; short slices use `mask8/16_overlap`):
//
//   haystack: [  block 3 (16 B)  | ... 64 B / 16 B aligned loop ... |  block 1 (16 B)  ]
//             ^ptr               ^ptr+end (16 B aligned)            ^ptr+last (len-16)
//                  |<-- overlap -->|                                |<-- overlap -->|
#[inline(always)]
unsafe fn rscan(haystack: &[u8], lane_mask: impl Fn(uint8x16_t) -> uint8x16_t) -> Option<usize> {
    // SAFETY: caller verified NEON support and `len >= 4`. Every load below
    // stays within `haystack` (vld1q_u8 allows unaligned addresses).
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len < 8 {
            let mask = mask8_overlap(haystack, |bytes| bitmask(lane_mask(bytes)));
            return if mask != 0 {
                Some(last_index(mask))
            } else {
                None
            };
        }
        if len < 16 {
            let mask = mask16_overlap(haystack, |bytes| bitmask(lane_mask(bytes)));
            return if mask != 0 {
                Some(last_index(mask))
            } else {
                None
            };
        }
        // 1. Check the last 16 bytes (may be unaligned).
        let last = len - VECTOR_SIZE;
        let mask = bitmask(lane_mask(vld1q_u8(ptr.add(last))));
        if mask != 0 {
            return Some(last + last_index(mask));
        }
        if last == 0 {
            return None;
        }
        // 2. Step back to the preceding 16-byte-aligned boundary (skipping the full
        // block already checked in step 1 when `ptr + len` is aligned).
        // `len > 16` and remainder <= 15, so `end >= 1` (never underflows).
        let mut end = (len - 1) - (ptr.add(len - 1) as usize & (VECTOR_SIZE - 1));
        // 4x unrolled aligned loop: merge 4 lane masks with `vorrq_u8` and run one `bitmask` per 64 B.
        while end > UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let v3 = lane_mask(vld1q_u8(ptr.add(end + VECTOR_SIZE * 3)));
            let v2 = lane_mask(vld1q_u8(ptr.add(end + VECTOR_SIZE * 2)));
            let v1 = lane_mask(vld1q_u8(ptr.add(end + VECTOR_SIZE)));
            let v0 = lane_mask(vld1q_u8(ptr.add(end)));
            let any = vorrq_u8(vorrq_u8(v3, v2), vorrq_u8(v1, v0));
            if bitmask(any) != 0 {
                // At least one byte matched; unpack masks from right to left for the last hit.
                let m3 = bitmask(v3);
                if m3 != 0 {
                    return Some(end + VECTOR_SIZE * 3 + last_index(m3));
                }
                let m2 = bitmask(v2);
                if m2 != 0 {
                    return Some(end + VECTOR_SIZE * 2 + last_index(m2));
                }
                let m1 = bitmask(v1);
                if m1 != 0 {
                    return Some(end + VECTOR_SIZE + last_index(m1));
                }
                let m0 = bitmask(v0);
                return Some(end + last_index(m0));
            }
        }
        // Clean up the 0..3 remaining aligned blocks ahead of the opening 16-byte block.
        while end > VECTOR_SIZE {
            end -= VECTOR_SIZE;
            let mask = bitmask(lane_mask(vld1q_u8(ptr.add(end))));
            if mask != 0 {
                return Some(end + last_index(mask));
            }
        }
        // 3. Check the first 16 bytes (covers any remaining prefix `0..end`).
        let mask = bitmask(lane_mask(vld1q_u8(ptr)));
        if mask != 0 {
            Some(last_index(mask))
        } else {
            None
        }
    }
}

// Last matching byte index (0..16) in a nonzero 4-bit-per-byte mask.
#[inline(always)]
fn last_index(mask: u64) -> usize {
    // Byte 15 is in bits 63..60. `mask != 0` guarantees `leading_zeros() <= 63`.
    // Example: only byte 2 matched -> mask = 0x0000_0000_0000_0F00 -> (63 - 52) / 4 = 2.
    (63 - mask.leading_zeros() as usize) / 4
}

// Classifies 16 bytes with Truffle into a lane-mask vector (0x00/0xFF per lane).
//
// Truffle stores a 256-bit membership bitmap across two 16-byte tables:
// - `lower[0..16]` covers bytes 0x00..=0x7F (b < 128)
// - `upper[0..16]` covers bytes 0x80..=0xFF (b >= 128)
// Inside the chosen table, `b & 0x0F` picks the byte and `(b >> 4) & 7` picks the bit.
//
// Example for `b = 0xC1` (`0b1100_0001`):
//   1. `b >= 128` -> pick `upper` (rather than `lower`).
//   2. `b & 0x0F = 1` -> look up `upper[1]`.
//   3. `b >> 4 = 12` -> `bits[12] = 1 << (12 & 7) = 1 << 4 = 0b0001_0000`.
//   4. `upper[1] & 0b0001_0000`: nonzero iff `0xC1` is in the byte set.
#[inline]
#[target_feature(enable = "neon")]
fn lane_mask<const REVERT: bool>(
    lower: uint8x16_t,
    upper: uint8x16_t,
    bits: uint8x16_t,
    bytes: uint8x16_t,
) -> uint8x16_t {
    // `vqtbl1q_u8(t, idx)` looks up 16 bytes at once (values shown as A..P; idx >= 16 -> 0).
    // Little-endian numbers `t` from low addr to high addr (0 .. 15):
    //
    //   addr (low -> high):  mem[0]  mem[1]  ...  mem[14]  mem[15]
    //   slot number:           0       1     ...    14       15
    //   value in `t`:          A       B     ...     O        P
    //
    //   Given `idx = [1, 15, ..., 0, 14]`:
    //     mem[0]:  idx = 1  -> slot 1  (mem[1])  -> B
    //     mem[1]:  idx = 15 -> slot 15 (mem[15]) -> P
    //     mem[14]: idx = 0  -> slot 0  (mem[0])  -> A
    //     mem[15]: idx = 14 -> slot 14 (mem[14]) -> O
    //   Result: [B, P, ..., A, O]
    //
    // Step 3: AND the chosen table byte with the single bit mask for `b >> 4`.
    let flags = vandq_u8(
        // Step 1: look up `b & 0x0F` in both half-tables, then blend per lane with
        // `vbslq_u8(cond, yes, no)`. Unsigned `bytes < 128` produces 0xFF (pick `lower`)
        // or 0x00 (pick `upper`).
        vbslq_u8(
            vcltq_u8(bytes, vdupq_n_u8(0b10000000)),
            vqtbl1q_u8(lower, vandq_u8(bytes, vdupq_n_u8(0b00001111))),
            vqtbl1q_u8(upper, vandq_u8(bytes, vdupq_n_u8(0b00001111))),
        ),
        // Step 2: map high nibble `h = b >> 4` (0..16) to `1 << (h & 7)` via `bits`.
        // All table indices stay in 0..16, so `vqtbl1q_u8` never triggers out-of-range zeroing.
        vqtbl1q_u8(bits, vshrq_n_u8::<4>(bytes)),
    );
    // Step 4: convert nonzero/zero flags into 0xFF (selected) or 0x00 (ignored) per lane,
    // which is the exact format `bitmask` expects.
    let zero = vdupq_n_u8(0b00000000);
    if REVERT {
        // REVERT = true (mismatch): select bytes NOT in the set (flags == 0).
        vceqq_u8(flags, zero)
    } else {
        // REVERT = false (find): select bytes IN the set (unsigned flags > 0).
        vcgtq_u8(flags, zero)
    }
}

/// Classifies a 4..=7 byte slice with two overlapping 4-byte loads, returning
/// 4 bits per input byte (LSB -> MSB) with all bits beyond `haystack.len()` clear.
///
/// # Safety
/// The CPU must support NEON, `haystack.len()` must be in `4..8`, and `classify`
/// must classify each byte independently and pack flags with `bitmask`.
#[inline(always)]
unsafe fn mask8_overlap(haystack: &[u8], classify: impl Fn(uint8x16_t) -> u64) -> u64 {
    // SAFETY: `4 <= len < 8`, so both 4-byte unaligned reads stay inside `haystack`.
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 4;
        let prefix = ptr.cast::<u32>().read_unaligned();
        let suffix = ptr.add(last).cast::<u32>().read_unaligned();
        // Pack [prefix (0..4) | suffix (last..len) | 8 zero bytes] into one vector.
        let halves = vset_lane_u32::<1>(suffix, vdup_n_u32(prefix));
        let bytes = vcombine_u8(vreinterpret_u8_u32(halves), vdup_n_u8(0));
        let mask = classify(bytes);
        // Relocate suffix flags from vector lanes 4..8 to input indices `last..len`
        // and drop flags from the 8 zero-filled lanes.
        // Example for len = 6 (last = 2, shift = 2 * 4 = 8 bits), shown in u64 bits (MSB -> LSB):
        //   mask:   [zeros...][b5 b4 b3 b2][b3 b2 b1 b0]  (bits 63..32 | 31..16 | 15..0)
        //   prefix: [0.......][0  0  0  0 ][b3 b2 b1 b0]  (keep bits 15..0)
        //   suffix: [0.......][0  0  0  0 ][b5 b4 b3 b2]  (>> 16, keep bits 15..0)
        //   << 8:   [0.......][0  0  b5 b4][b3 b2 0  0 ]  (align suffix to index 2)
        //   OR:     [0.......][0  0  b5 b4][b3 b2 b1 b0]  (overlap merged, tail stays 0)
        let prefix = mask & 0b1111_1111_1111_1111;
        let suffix = (mask >> 16) & 0b1111_1111_1111_1111;
        prefix | (suffix << (last * 4))
    }
}

/// Classifies an 8..=15 byte slice with two overlapping 8-byte loads, returning
/// 4 bits per input byte (LSB -> MSB) with all bits beyond `haystack.len()` clear.
///
/// # Safety
/// The CPU must support NEON, `haystack.len()` must be in `8..16`, and `classify`
/// must classify each byte independently and pack flags with `bitmask`.
#[inline(always)]
unsafe fn mask16_overlap(haystack: &[u8], classify: impl Fn(uint8x16_t) -> u64) -> u64 {
    // SAFETY: `8 <= len < 16`, so both 8-byte unaligned loads stay inside `haystack`.
    unsafe {
        let ptr = haystack.as_ptr();
        let last = haystack.len() - 8;
        // Pack [prefix (0..8) | suffix (last..len)] into one 16-byte vector.
        let prefix = vld1_u8(ptr);
        let suffix = vld1_u8(ptr.add(last));
        let bytes = vcombine_u8(prefix, suffix);
        let mask = classify(bytes);
        // Relocate suffix flags from vector lanes 8..16 to input indices `last..len`.
        // Example for len = 15 (last = 7, shift = 28 bits), shown in u64 bits (MSB -> LSB):
        //   mask:   [b14 .. b7][b7 .. b0]  (bits 63..32 | 31..0)
        //   prefix: [0   .. 0 ][b7 .. b0]  (keep low 32 bits)
        //   >> 32:  [0   .. 0 ][b14.. b7]  (bring suffix down to bit 0)
        //   << 28:  [0 b14..b8][b7 0..0 ]  (align suffix to index 7)
        //   OR:     [0 b14..b8][b7 .. b0]  (duplicate b7 merged, bits 63..60 stay 0)
        (mask & 0b1111_1111_1111_1111_1111_1111_1111_1111) | ((mask >> 32) << (last * 4))
    }
}

// Compresses a 16-lane 0x00/0xFF vector into a scalar u64 bitmask (4 bits per byte, LSB -> MSB).
#[inline]
#[target_feature(enable = "neon")]
fn bitmask(lanes: uint8x16_t) -> u64 {
    // View each adjacent memory pair [b0, b1] (low addr -> high addr) as a
    // little-endian u16 `(b1 << 8) | b0`, shift right by 4, and keep the low byte:
    //   [0xFF, 0x00] -> u16 0x00FF -> (>> 4) = 0x000F -> low byte 0x0F (b0 in low nibble)
    //   [0x00, 0xFF] -> u16 0xFF00 -> (>> 4) = 0x0FF0 -> low byte 0xF0 (b1 in high nibble)
    // Reading the 8 resulting bytes as a little-endian u64 places byte i at bits 4*i..4*i+4.
    let packed = vshrn_n_u16::<4>(vreinterpretq_u16_u8(lanes));
    vget_lane_u64::<0>(vreinterpret_u64_u8(packed))
}

#[cfg(test)]
mod tests {
    use super::{bitmask, mask16_overlap, mask8_overlap, rscan, scan, vld1q_u8};
    use crate::SimdBackend;

    #[test]
    fn bitmask_uses_native_byte_order() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        for position in 0..16 {
            let mut flags = [0u8; 16];
            flags[position] = 0b11111111;
            // SAFETY: NEON is available and all sixteen flags are initialized.
            let mask = unsafe { bitmask(vld1q_u8(flags.as_ptr())) };
            let expected = 0b1111u64 << (position * 4);
            assert_eq!(mask, expected, "byte {position}");
        }
    }

    #[test]
    fn scan_returns_the_first_selected_byte() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        let mut flags = [0u8; 16];
        flags[2] = 0b11111111;
        flags[11] = 0b11111111;
        // SAFETY: NEON is available and the input fills one vector.
        let actual = unsafe { scan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(2));
    }

    #[test]
    fn scan_returns_the_first_selected_byte_in_a_later_block() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        let mut flags = [0u8; 64];
        flags[35] = 0b11111111;
        flags[55] = 0b11111111;
        // SAFETY: NEON is available and scan bounds all vector loads.
        let actual = unsafe { scan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(35));
    }

    #[test]
    fn scan_returns_the_first_selected_byte_in_unrolled_blocks() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        // SAFETY: NEON is available and scan bounds all vector loads.
        assert_eq!(unsafe { scan(&[0u8; 160], |bytes| bytes) }, None);
        for position in [16, 33, 50, 67, 84, 101, 118, 135] {
            let mut flags = [0u8; 160];
            flags[position] = 0b11111111;
            flags[159] = 0b11111111;
            // SAFETY: NEON is available and scan bounds all vector loads.
            let actual = unsafe { scan(&flags, |bytes| bytes) };
            assert_eq!(actual, Some(position), "byte {position}");
        }
    }

    #[test]
    fn rscan_returns_the_last_selected_byte() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        let mut flags = [0u8; 16];
        flags[2] = 0b11111111;
        flags[11] = 0b11111111;
        // SAFETY: NEON is available and the input fills one vector.
        let actual = unsafe { rscan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(11));
    }

    #[test]
    fn rscan_returns_the_last_selected_byte_in_an_earlier_block() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        let mut flags = [0u8; 64];
        flags[5] = 0b11111111;
        flags[25] = 0b11111111;
        // SAFETY: NEON is available and rscan bounds all vector loads.
        let actual = unsafe { rscan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(25));
    }

    #[test]
    fn rscan_returns_the_last_selected_byte_in_unrolled_blocks() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        // SAFETY: NEON is available and rscan bounds all vector loads.
        assert_eq!(unsafe { rscan(&[0u8; 160], |bytes| bytes) }, None);
        for position in [16, 33, 50, 67, 84, 101, 118, 135] {
            let mut flags = [0u8; 160];
            flags[0] = 0b11111111;
            flags[position] = 0b11111111;
            // SAFETY: NEON is available and rscan bounds all vector loads.
            let actual = unsafe { rscan(&flags, |bytes| bytes) };
            assert_eq!(actual, Some(position), "byte {position}");
        }
    }

    #[test]
    fn scan_preserves_short_input_positions() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        for len in 4..16 {
            for position in 0..len {
                let mut flags = [0u8; 16];
                flags[position] = 0b11111111;
                // SAFETY: NEON is available and the slice has at least four bytes.
                let actual = unsafe { scan(&flags[..len], |bytes| bytes) };
                assert_eq!(actual, Some(position), "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn rscan_preserves_short_input_positions() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        for len in 4..16 {
            for position in 0..len {
                let mut flags = [0u8; 16];
                flags[position] = 0b11111111;
                // SAFETY: NEON is available and the slice has at least four bytes.
                let actual = unsafe { rscan(&flags[..len], |bytes| bytes) };
                assert_eq!(actual, Some(position), "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn scan_returns_the_first_selected_byte_in_overlapping_input() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        let mut flags = [0u8; 15];
        flags[3] = 0b11111111;
        flags[12] = 0b11111111;
        // SAFETY: NEON is available; scan handles this partial vector.
        let actual = unsafe { scan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(3));
    }

    #[test]
    fn rscan_returns_the_last_selected_byte_in_overlapping_input() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        let mut flags = [0u8; 15];
        flags[3] = 0b11111111;
        flags[12] = 0b11111111;
        // SAFETY: NEON is available; rscan handles this partial vector.
        let actual = unsafe { rscan(&flags, |bytes| bytes) };
        assert_eq!(actual, Some(12));
    }

    #[test]
    fn mask8_overlap_preserves_each_selected_bytes_position() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        for len in 4..8 {
            for position in 0..len {
                let mut flags = [0u8; 7];
                flags[position] = 0b11111111;
                // SAFETY: NEON is available; each slice has 4..7 bytes and
                // bitmask packs these whole-byte flags independently.
                let mask = unsafe { mask8_overlap(&flags[..len], |bytes| bitmask(bytes)) };
                let expected = 0b1111u64 << (position * 4);
                assert_eq!(mask, expected, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask8_overlap_excludes_matching_zero_filled_lanes() {
        use super::{vceqq_u8, vdupq_n_u8};

        if !SimdBackend::Neon.is_available() {
            return;
        }
        // Input bytes never match zero; the unused vector lanes always do.
        let haystack = [1u8; 7];
        for len in 4..8 {
            // SAFETY: NEON is available, the slice has 4..7 bytes, and
            // classify packs one independent group of flags per zero byte.
            let mask = unsafe {
                mask8_overlap(&haystack[..len], |bytes| {
                    bitmask(vceqq_u8(bytes, vdupq_n_u8(0)))
                })
            };
            assert_eq!(mask, 0);
        }
    }

    #[test]
    fn mask16_overlap_preserves_each_selected_bytes_position() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        for len in 8..16 {
            for position in 0..len {
                let mut flags = [0u8; 15];
                flags[position] = 0b11111111;
                // SAFETY: NEON is available; each slice has 8..15 bytes and
                // bitmask packs these whole-byte flags independently.
                let mask = unsafe { mask16_overlap(&flags[..len], |bytes| bitmask(bytes)) };
                let expected = 0b1111u64 << (position * 4);
                assert_eq!(mask, expected, "len={len}, byte={position}");
            }
        }
    }

    #[test]
    fn mask16_overlap_clears_bits_past_the_input() {
        if !SimdBackend::Neon.is_available() {
            return;
        }
        // All fifteen bytes are selected, but the sixteenth group of four
        // bits must stay clear after moving the suffix back to input positions.
        let flags = [0b11111111; 15];
        // SAFETY: NEON is available, the slice has fifteen bytes, and
        // bitmask packs these whole-byte flags independently.
        let mask = unsafe { mask16_overlap(&flags, |bytes| bitmask(bytes)) };
        let expected = u64::MAX >> 4;
        assert_eq!(mask, expected);
    }
}
