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
pub(in super::super) fn shufti_avx512<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.is_empty() {
        return None;
    }
    // SAFETY: AVX-512BW is enabled, both table arrays are 16 bytes, and `haystack` is non-empty.
    unsafe {
        search512::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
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
    low: __m128i,
    high: __m128i,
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
            let mut mask = mask64::<REVERT>(low, high, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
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
            let mut mask = mask64::<REVERT>(low, high, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
            mask &= valid;
            if mask != 0 {
                return Some(mask.trailing_zeros() as usize);
            }
        }
        // 2. Scan 64-byte-aligned interior blocks up to the last 64-byte boundary.
        // 2x unrolled loop merges both 64-bit masks (`kortestq`) to halve branch checks on misses.
        let aligned_end = len - (ptr.add(len) as usize & (VECTOR_SIZE - 1));
        while aligned_end - start >= UNROLL_SIZE {
            let m0 = mask64::<REVERT>(low, high, _mm512_load_si512(ptr.add(start).cast()));
            let m1 = mask64::<REVERT>(
                low,
                high,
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
        // Handle the single leftover 64-byte aligned block (if `(aligned_end - start) == VECTOR_SIZE`).
        if start < aligned_end {
            let mask = mask64::<REVERT>(low, high, _mm512_load_si512(ptr.add(start).cast()));
            if mask != 0 {
                return Some(start + mask.trailing_zeros() as usize);
            }
            start += VECTOR_SIZE;
        }
        // 3. If any trailing bytes remain (`start < len`), check the final 64 bytes.
        if start == len {
            return None;
        }
        let last = len - VECTOR_SIZE;
        let mask = mask64::<REVERT>(low, high, _mm512_loadu_si512(ptr.add(last).cast()));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

// Reverse AVX-512BW entry point. Handles any slice length.
#[target_feature(enable = "avx512bw")]
pub(in super::super) fn rshufti_avx512<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.is_empty() {
        return None;
    }
    // SAFETY: AVX-512BW is enabled, both table arrays are 16 bytes, and `haystack` is non-empty.
    unsafe {
        rsearch512::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
            haystack,
        )
    }
}

// Reverse 64-byte scan for non-empty slices (walks right -> left):
// - 1..=64 bytes: single masked load touching only `0..len`
// - len > 64:
//
//   haystack: [  first 64 B  | ... 128 B / 64 B aligned loop ... | masked suffix ]
//             ^ptr           ^ptr+first (64 B aligned)           ^ptr+end (64 B aligned)
//                 |<-- overlap -->|                              |<-- no overlap -->|
#[inline(always)]
unsafe fn rsearch512<const REVERT: bool>(
    low: __m128i,
    high: __m128i,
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
            let mut mask = mask64::<REVERT>(low, high, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
            mask &= valid;
            return if mask != 0 {
                // `mask` is u64: highest set bit = 63 - leading_zeros().
                Some((63 - mask.leading_zeros()) as usize)
            } else {
                None
            };
        }

        // 1. If `ptr + len` is not 64-byte aligned, peel the trailing `suffix` bytes
        // with a masked load so the main loop starts on a 64-byte boundary.
        let suffix = ptr.add(len) as usize & 0b00111111;
        let mut end = len - suffix;
        if suffix != 0 {
            let valid = u64::MAX >> (64 - suffix);
            let mut mask = mask64::<REVERT>(
                low,
                high,
                _mm512_maskz_loadu_epi8(valid, ptr.add(end).cast()),
            );
            mask &= valid;
            if mask != 0 {
                return Some(end + (63 - mask.leading_zeros()) as usize);
            }
        }
        // 2. Compute `first`, the offset of the first 64-byte boundary at or after `ptr`
        // (e.g., `ptr % 64 == 10` -> `first = 54`; `ptr % 64 == 0` -> `& 63` turns 64 into 0).
        // Walk backwards in 128-byte (2x unrolled) steps, merging both masks to halve branches.
        let first = (VECTOR_SIZE - (ptr as usize & (VECTOR_SIZE - 1))) & (VECTOR_SIZE - 1);
        while end - first >= UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let m1 = mask64::<REVERT>(
                low,
                high,
                _mm512_load_si512(ptr.add(end + VECTOR_SIZE).cast()),
            );
            let m0 = mask64::<REVERT>(low, high, _mm512_load_si512(ptr.add(end).cast()));
            if (m0 | m1) != 0 {
                return Some(if m1 != 0 {
                    end + VECTOR_SIZE + (63 - m1.leading_zeros()) as usize
                } else {
                    end + (63 - m0.leading_zeros()) as usize
                });
            }
        }
        // Handle the single leftover 64-byte aligned block (if `(end - first) == VECTOR_SIZE`).
        if end > first {
            end -= VECTOR_SIZE;
            let mask = mask64::<REVERT>(low, high, _mm512_load_si512(ptr.add(end).cast()));
            if mask != 0 {
                return Some(end + (63 - mask.leading_zeros()) as usize);
            }
        }
        // 3. If an unaligned prefix remains (`end > 0`), check the first 64 bytes.
        if end == 0 {
            return None;
        }
        let mask = mask64::<REVERT>(low, high, _mm512_loadu_si512(ptr.cast()));
        if mask != 0 {
            Some((63 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

// Classifies 64 bytes with Shufti and returns a 64-bit mask (bit i = byte i).
// Same algorithm as `ssse3::mask16`, widened to four 128-bit lanes and using
// AVX-512 direct-to-mask comparisons (`_mm512_cmp{eq,neq}_epi8_mask`).
#[inline(always)]
unsafe fn mask64<const REVERT: bool>(low: __m128i, high: __m128i, bytes: __m512i) -> u64 {
    // SAFETY: caller verified AVX-512BW support.
    unsafe {
        let nibble = _mm512_set1_epi8(0b00001111);
        // Step 1: look up `low[b & 0x0F]` in each 128-bit lane independently.
        let low = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(low), _mm512_and_si512(bytes, nibble));
        // Step 2: look up `high[b >> 4]` (clear low nibbles before 64-bit shift
        // to avoid cross-byte spill).
        let high = _mm512_shuffle_epi8(
            _mm512_broadcast_i32x4(high),
            _mm512_srli_epi64::<4>(_mm512_andnot_si512(nibble, bytes)),
        );
        // Step 3: intersect low/high group masks; nonzero means the byte is in the set.
        let member = _mm512_and_si512(low, high);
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
