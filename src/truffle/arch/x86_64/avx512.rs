#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// One AVX-512 vector (64 bytes), unrolled 2x to 128 bytes (two 64-byte cache lines) per iteration.
// 2x unrolling pairs two independent 64-byte classifications per branch (`(m0 | m1) != 0` via
// `kortestq`) while keeping the unrolled entry threshold at 128 bytes instead of 256 bytes.
const VECTOR_SIZE: usize = 64;
const UNROLL_SIZE: usize = 2 * VECTOR_SIZE;

// Forward AVX-512BW entry point. Handles any slice length (including < 64 via masked loads).
#[target_feature(enable = "avx512bw")]
pub(in super::super) fn truffle_avx512<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.is_empty() {
        return None;
    }
    // SAFETY: AVX-512BW is enabled, both table arrays are 16 bytes, and `haystack` is non-empty.
    unsafe {
        search512::<REVERT>(
            _mm_loadu_si128(lower.as_ptr().cast()),
            _mm_loadu_si128(upper.as_ptr().cast()),
            haystack,
        )
    }
}

// Forward 64-byte scan for non-empty slices:
// - 1..=64 bytes: single masked load touching only `0..len`
// - len > 64:
//
//   haystack: [ masked prefix | ... 128 B / 64 B aligned loop ... |  final 64 B  ]
//             ^ptr            ^ptr+start (64 B aligned)           ^ptr+last (len-64)
//                             |<-- zero overlap ----------------->|<-- overlap -->|
#[inline(always)]
unsafe fn search512<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified AVX-512BW support and `haystack` is non-empty.
    // Masked loads only read memory where `valid` has a 1 bit; full loads stay inside `haystack`.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len <= 64 {
            // Build a bitmask with bits 0..len set (`1 <= len <= 64`, so `64 - len` is in 0..64):
            //   example for len = 3:
            //     valid:  0b0000...0000_0111   (only loads bytes 0, 1, 2; lanes 3..63 become 0)
            //     mask &= valid                (clears any false hits from those padded zero lanes)
            let valid = u64::MAX >> (64 - len);
            let mut mask =
                mask64::<REVERT>(lower, upper, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
            mask &= valid;
            return if mask != 0 {
                Some(mask.trailing_zeros() as usize)
            } else {
                None
            };
        }
        // 1. If `ptr` is not 64-byte aligned, scan the unaligned prefix with a masked load.
        let mut start = 0;
        let misalignment = ptr as usize & 0b00111111;
        if misalignment != 0 {
            start = 64 - misalignment;
            let valid = u64::MAX >> (64 - start);
            let mut mask =
                mask64::<REVERT>(lower, upper, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
            mask &= valid;
            if mask != 0 {
                return Some(mask.trailing_zeros() as usize);
            }
        }
        // 2. Scan 64-byte-aligned interior blocks while a full vector remains ahead of `last`.
        // 2x unrolled loop merges both 64-bit masks (`kortestq`) to halve branch checks on misses.
        // Guarding on `len > UNROLL_SIZE` prevents `usize` underflow and keeps `start + UNROLL_SIZE < len`.
        let last = len - VECTOR_SIZE;
        if len > UNROLL_SIZE {
            let unrolled_end = len - UNROLL_SIZE;
            while start < unrolled_end {
                let m0 = mask64::<REVERT>(lower, upper, _mm512_load_si512(ptr.add(start).cast()));
                let m1 = mask64::<REVERT>(
                    lower,
                    upper,
                    _mm512_load_si512(ptr.add(start + VECTOR_SIZE).cast()),
                );
                if (m0 | m1) != 0 {
                    return Some(if m0 != 0 {
                        start + m0.trailing_zeros() as usize
                    } else {
                        start + VECTOR_SIZE + m1.trailing_zeros() as usize
                    });
                }
                start += UNROLL_SIZE;
            }
        }
        // Clean up the single leftover 64-byte aligned block (if any) ahead of `last`.
        while start < last {
            let mask = mask64::<REVERT>(lower, upper, _mm512_load_si512(ptr.add(start).cast()));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += VECTOR_SIZE;
        }
        // 3. Check the final 64 bytes ending at the slice boundary.
        let mask = mask64::<REVERT>(lower, upper, _mm512_loadu_si512(ptr.add(last).cast()));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

// Reverse AVX-512BW entry point. Handles any slice length.
#[target_feature(enable = "avx512bw")]
pub(in super::super) fn rtruffle_avx512<const REVERT: bool>(
    lower: &[u8; 16],
    upper: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.is_empty() {
        return None;
    }
    // SAFETY: AVX-512BW is enabled, both table arrays are 16 bytes, and `haystack` is non-empty.
    unsafe {
        rsearch512::<REVERT>(
            _mm_loadu_si128(lower.as_ptr().cast()),
            _mm_loadu_si128(upper.as_ptr().cast()),
            haystack,
        )
    }
}

// Reverse 64-byte scan for non-empty slices (walks right -> left):
// - 1..=64 bytes: single masked load touching only `0..len`
// - len > 64:
//
//   haystack: [  first 64 B  | ... 128 B / 64 B aligned loop ... |  last 64 B  ]
//             ^ptr           ^ptr+end (64 B aligned)             ^ptr+last (len-64)
//                 |<-- overlap -->|                              |<-- overlap -->|
#[inline(always)]
unsafe fn rsearch512<const REVERT: bool>(
    lower: __m128i,
    upper: __m128i,
    haystack: &[u8],
) -> Option<usize> {
    // SAFETY: caller verified AVX-512BW support and `haystack` is non-empty.
    // Masked loads only read memory where `valid` has a 1 bit; full loads stay inside `haystack`.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        if len <= 64 {
            // Enable bits 0..len (`1 <= len <= 64`, so `64 - len` is in 0..64) and mask out
            // padded zero lanes after classification.
            let valid = u64::MAX >> (64 - len);
            let mut mask =
                mask64::<REVERT>(lower, upper, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
            mask &= valid;
            return if mask != 0 {
                // `mask` is u64: highest set bit = 63 - leading_zeros().
                Some((63 - mask.leading_zeros()) as usize)
            } else {
                None
            };
        }

        // 1. Check the last 64 bytes (may be unaligned).
        let last = len - VECTOR_SIZE;
        let mask = mask64::<REVERT>(lower, upper, _mm512_loadu_si512(ptr.add(last).cast()));
        if mask != 0 {
            return Some(last + (63 - mask.leading_zeros()) as usize);
        }
        // 2. Step back to the preceding 64-byte-aligned boundary (skipping the full
        // block already checked in step 1 when `ptr + len` is aligned).
        // `len > 64` and remainder <= 63, so `end >= 1` (never underflows).
        // 2x unrolled loop merges both 64-bit masks (`kortestq`) to halve branch checks on misses.
        let mut end = (len - 1) - (ptr.add(len - 1) as usize & (VECTOR_SIZE - 1));
        while end > UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let m1 = mask64::<REVERT>(
                lower,
                upper,
                _mm512_load_si512(ptr.add(end + VECTOR_SIZE).cast()),
            );
            let m0 = mask64::<REVERT>(lower, upper, _mm512_load_si512(ptr.add(end).cast()));
            if (m0 | m1) != 0 {
                return Some(if m1 != 0 {
                    end + VECTOR_SIZE + (63 - m1.leading_zeros()) as usize
                } else {
                    end + (63 - m0.leading_zeros()) as usize
                });
            }
        }
        // Clean up the single leftover 64-byte aligned block ahead of the opening 64-byte block.
        while end > VECTOR_SIZE {
            end -= VECTOR_SIZE;
            let mask = mask64::<REVERT>(lower, upper, _mm512_load_si512(ptr.add(end).cast()));
            if mask != 0 {
                return Some(end + (63 - mask.leading_zeros()) as usize);
            }
        }
        // 3. Check the first 64 bytes (covers any remaining prefix `0..end`).
        let mask = mask64::<REVERT>(lower, upper, _mm512_loadu_si512(ptr.cast()));
        if mask != 0 {
            Some((63 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

// Classifies 64 bytes with Truffle and returns a 64-bit mask (bit i = byte i).
// Same PSHUFB trick as `ssse3::mask16`, widened to four 128-bit lanes and using
// AVX-512 direct-to-mask comparisons (`_mm512_cmp{eq,neq}_epi8_mask`).
#[inline(always)]
unsafe fn mask64<const REVERT: bool>(lower: __m128i, upper: __m128i, bytes: __m512i) -> u64 {
    // SAFETY: caller verified AVX-512BW support.
    unsafe {
        let top = _mm512_set1_epi8(0b10000000u8 as i8);
        // Two copies of [1<<0, ..., 1<<7] in each 128-bit lane, mapping
        // high nibble `h` (0..16) to bit mask `1 << (h & 7)`.
        let bits = _mm512_set1_epi64(u64::from_le_bytes([
            1 << 0,
            1 << 1,
            1 << 2,
            1 << 3,
            1 << 4,
            1 << 5,
            1 << 6,
            1 << 7,
        ]) as i64);
        // Step 1: PSHUFB returns `0` when index bit 7 is 1, else `table[index & 0x0F]`.
        // - `lower` handles `b < 128` (zeroes `b >= 128`).
        // - `upper` flips bit 7 (`bytes ^ 0x80`), handling `b >= 128` (zeroes `b < 128`).
        let lower = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(lower), bytes);
        let upper =
            _mm512_shuffle_epi8(_mm512_broadcast_i32x4(upper), _mm512_xor_si512(bytes, top));
        // Step 2: compute `b >> 4` via 64-bit shift and clear bit 7 so neighbor spill
        // cannot trigger PSHUFB zeroing (PSHUFB ignores bits 6..4).
        let index = _mm512_andnot_si512(top, _mm512_srli_epi64::<4>(bytes));
        let selected = _mm512_shuffle_epi8(bits, index);
        // Step 3: OR the mutually exclusive `lower`/`upper` bytes, then test `selected`'s bit.
        let member = _mm512_and_si512(_mm512_or_si512(lower, upper), selected);
        // Step 4: compare directly into a 64-bit mask (bit i = byte i).
        if REVERT {
            // REVERT = true (mismatch): select bytes NOT in the set (`member == 0`).
            _mm512_cmpeq_epi8_mask(member, _mm512_setzero_si512())
        } else {
            // REVERT = false (find): select bytes IN the set (`member != 0`).
            _mm512_cmpneq_epi8_mask(member, _mm512_setzero_si512())
        }
    }
}
