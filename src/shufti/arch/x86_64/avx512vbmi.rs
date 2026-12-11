#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::avx512::{rshufti_avx512, shufti_avx512};

// One AVX-512 vector (64 bytes), unrolled 2x to 128 bytes (two 64-byte cache lines) per iteration.
// 2x unrolling merges two lane masks with `vpord` and extracts one `vpmovb2m` per 128 bytes on
// misses without raising the unrolled entry threshold to 256 bytes or bloating code size.
const VECTOR_SIZE: usize = 64;
const UNROLL_SIZE: usize = 2 * VECTOR_SIZE;

// Forward AVX-512 VBMI entry point. Handles any slice length.
// Delegates `<= 64` bytes to AVX-512BW so single-block scans skip 128 B table expansion.
#[target_feature(enable = "avx512bw,avx512vbmi")]
pub(in super::super) fn shufti_avx512vbmi<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() <= 64 {
        return shufti_avx512::<REVERT>(low, high, haystack);
    }
    // SAFETY: AVX-512BW and AVX-512 VBMI are enabled, both table arrays are 16 bytes,
    // and `haystack.len() > 64`.
    unsafe {
        let (t0, t1) = build_tables::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
        );
        search512(t0, t1, haystack)
    }
}

// Forward 64-byte VBMI scan for `len > 64` (2x unrolled aligned interior loop):
//
//   haystack: [ masked prefix | ... 128 B / 64 B aligned loop ... |  final 64 B  ]
//             ^ptr            ^ptr+start (64 B aligned)           ^ptr+last (len-64)
//                             |<-- zero overlap ----------------->|<-- overlap -->|
#[inline(always)]
unsafe fn search512(t0: __m512i, t1: __m512i, haystack: &[u8]) -> Option<usize> {
    // SAFETY: caller verified AVX-512BW + AVX-512 VBMI support and `haystack.len() > 64`.
    // Masked loads only read memory where `valid` has a 1 bit; full loads stay inside `haystack`.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        // 1. If `ptr` is not 64-byte aligned, scan the unaligned prefix with a masked load.
        let mut start = 0;
        let misalignment = ptr as usize & 0b0011_1111;
        if misalignment != 0 {
            start = 64 - misalignment;
            let valid = u64::MAX >> (64 - start);
            let mut mask = mask64(t0, t1, _mm512_maskz_loadu_epi8(valid, ptr.cast()));
            mask &= valid;
            if mask != 0 {
                return Some(mask.trailing_zeros() as usize);
            }
        }
        // 2. Scan 64-byte-aligned interior blocks up to the last 64-byte boundary.
        // Because `len > 64` and both `start` and `aligned_end` are 64-byte aligned,
        // `aligned_end >= start` and `(aligned_end - start)` is a multiple of 64.
        // 2x unrolled aligned loop: OR both lane masks so miss iterations run one `vpmovb2m`.
        let aligned_end = len - (ptr.add(len) as usize & (VECTOR_SIZE - 1));
        while aligned_end - start >= UNROLL_SIZE {
            let v0 = lane_mask64(t0, t1, _mm512_load_si512(ptr.add(start).cast()));
            let v1 = lane_mask64(
                t0,
                t1,
                _mm512_load_si512(ptr.add(start + VECTOR_SIZE).cast()),
            );
            if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) != 0 {
                let m0 = _mm512_movepi8_mask(v0);
                return Some(if m0 != 0 {
                    start + m0.trailing_zeros() as usize
                } else {
                    start + VECTOR_SIZE + _mm512_movepi8_mask(v1).trailing_zeros() as usize
                });
            }
            start += UNROLL_SIZE;
        }
        // Handle the single leftover 64-byte aligned block (if `(aligned_end - start) == VECTOR_SIZE`).
        if start < aligned_end {
            let mask = mask64(t0, t1, _mm512_load_si512(ptr.add(start).cast()));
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
        let mask = mask64(t0, t1, _mm512_loadu_si512(ptr.add(last).cast()));
        if mask != 0 {
            Some(last + mask.trailing_zeros() as usize)
        } else {
            None
        }
    }
}

// Reverse AVX-512 VBMI entry point. Handles any slice length.
// Delegates `< 64` bytes to AVX-512BW so single-block scans skip 128 B table expansion.
#[target_feature(enable = "avx512bw,avx512vbmi")]
pub(in super::super) fn rshufti_avx512vbmi<const REVERT: bool>(
    low: &[u8; 16],
    high: &[u8; 16],
    haystack: &[u8],
) -> Option<usize> {
    if haystack.len() < 64 {
        return rshufti_avx512::<REVERT>(low, high, haystack);
    }
    // SAFETY: AVX-512BW and AVX-512 VBMI are enabled, both table arrays are 16 bytes,
    // and `haystack.len() >= 64`.
    unsafe {
        let (t0, t1) = build_tables::<REVERT>(
            _mm_loadu_si128(low.as_ptr().cast()),
            _mm_loadu_si128(high.as_ptr().cast()),
        );
        rsearch512(t0, t1, haystack)
    }
}

// Reverse 64-byte VBMI scan for `len >= 64` (walks right -> left; 2x unrolled aligned loop):
//
//   haystack: [  first 64 B  | ... 128 B / 64 B aligned loop ... | masked suffix ]
//             ^ptr           ^ptr+first (64 B aligned)           ^ptr+end (64 B aligned)
//                 |<-- overlap -->|                              |<-- no overlap -->|
#[inline(always)]
unsafe fn rsearch512(t0: __m512i, t1: __m512i, haystack: &[u8]) -> Option<usize> {
    // SAFETY: caller verified AVX-512BW + AVX-512 VBMI support and `haystack.len() >= 64`.
    // Masked loads only read memory where `valid` has a 1 bit; full loads stay inside `haystack`.
    unsafe {
        let ptr = haystack.as_ptr();
        let len = haystack.len();
        // 1. If `ptr + len` is not 64-byte aligned, peel the trailing `suffix` bytes
        // with a masked load so the main loop starts on a 64-byte boundary.
        let suffix = ptr.add(len) as usize & 0b0011_1111;
        let mut end = len - suffix;
        if suffix != 0 {
            let valid = u64::MAX >> (64 - suffix);
            let mut mask = mask64(t0, t1, _mm512_maskz_loadu_epi8(valid, ptr.add(end).cast()));
            mask &= valid;
            if mask != 0 {
                return Some(end + (63 - mask.leading_zeros()) as usize);
            }
        }
        // 2. Walk backwards across 64-byte-aligned interior blocks until `end == first`.
        // Because `len >= 64` and both `first` and `end` are 64-byte aligned,
        // `end >= first` and `(end - first)` is a multiple of 64.
        // 2x unrolled aligned loop: OR both lane masks so miss iterations run one `vpmovb2m`.
        let first = (VECTOR_SIZE - (ptr as usize & (VECTOR_SIZE - 1))) & (VECTOR_SIZE - 1);
        while end - first >= UNROLL_SIZE {
            end -= UNROLL_SIZE;
            let v1 = lane_mask64(t0, t1, _mm512_load_si512(ptr.add(end + VECTOR_SIZE).cast()));
            let v0 = lane_mask64(t0, t1, _mm512_load_si512(ptr.add(end).cast()));
            if _mm512_movepi8_mask(_mm512_or_si512(v0, v1)) != 0 {
                let m1 = _mm512_movepi8_mask(v1);
                return Some(if m1 != 0 {
                    end + VECTOR_SIZE + (63 - m1.leading_zeros()) as usize
                } else {
                    end + (63 - _mm512_movepi8_mask(v0).leading_zeros()) as usize
                });
            }
        }
        // Handle the single leftover 64-byte aligned block (if `(end - first) == VECTOR_SIZE`).
        if end > first {
            end -= VECTOR_SIZE;
            let mask = mask64(t0, t1, _mm512_load_si512(ptr.add(end).cast()));
            if mask != 0 {
                return Some(end + (63 - mask.leading_zeros()) as usize);
            }
        }
        // 3. If an unaligned prefix remains (`end > 0`), check the first 64 bytes.
        if end == 0 {
            return None;
        }
        let mask = mask64(t0, t1, _mm512_loadu_si512(ptr.cast()));
        if mask != 0 {
            Some((63 - mask.leading_zeros()) as usize)
        } else {
            None
        }
    }
}

// Expands Shufti's two 16-byte tables into a 128-byte VBMI lookup pair `(t0, t1)`.
// Entry `k` in `0..128` (`t0` holds `0..64`, `t1` holds `64..128`) stores:
//   - bit 7 (`0x80`): byte `k`       (`b < 128`) is selected
//   - bit 6 (`0x40`): byte `k | 128` (`b >= 128`) is selected
// `REVERT` is baked directly into the table via `vptestmb` / `vptestnmb`.
#[inline(always)]
unsafe fn build_tables<const REVERT: bool>(low: __m128i, high: __m128i) -> (__m512i, __m512i) {
    #[repr(C, align(64))]
    struct Aligned64([u8; 64]);

    const fn lane_indices(base: u8) -> Aligned64 {
        let mut out = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            out[i] = base + (i / 16) as u8;
            i += 1;
        }
        Aligned64(out)
    }

    const IDX_0_3: Aligned64 = lane_indices(0);
    const IDX_4_7: Aligned64 = lane_indices(4);
    const IDX_8_11: Aligned64 = lane_indices(8);
    const IDX_12_15: Aligned64 = lane_indices(12);

    // SAFETY: caller verified AVX-512BW support. All index constants are 64-byte aligned.
    unsafe {
        let lo_bcast = _mm512_broadcast_i32x4(low);
        let hi_bcast = _mm512_broadcast_i32x4(high);

        // Broadcast `high[h]` across each 16-byte lane so lane `k` tests `low[k & 15] & high[h]`.
        let hi_0_3 = _mm512_shuffle_epi8(hi_bcast, _mm512_load_si512(IDX_0_3.0.as_ptr().cast()));
        let hi_4_7 = _mm512_shuffle_epi8(hi_bcast, _mm512_load_si512(IDX_4_7.0.as_ptr().cast()));
        let hi_8_11 = _mm512_shuffle_epi8(hi_bcast, _mm512_load_si512(IDX_8_11.0.as_ptr().cast()));
        let hi_12_15 =
            _mm512_shuffle_epi8(hi_bcast, _mm512_load_si512(IDX_12_15.0.as_ptr().cast()));

        let (k_lo0, k_lo1, k_hi0, k_hi1) = if REVERT {
            (
                _mm512_testn_epi8_mask(lo_bcast, hi_0_3),
                _mm512_testn_epi8_mask(lo_bcast, hi_4_7),
                _mm512_testn_epi8_mask(lo_bcast, hi_8_11),
                _mm512_testn_epi8_mask(lo_bcast, hi_12_15),
            )
        } else {
            (
                _mm512_test_epi8_mask(lo_bcast, hi_0_3),
                _mm512_test_epi8_mask(lo_bcast, hi_4_7),
                _mm512_test_epi8_mask(lo_bcast, hi_8_11),
                _mm512_test_epi8_mask(lo_bcast, hi_12_15),
            )
        };

        let c80 = _mm512_set1_epi8(0b1000_0000u8 as i8);
        let c40 = _mm512_set1_epi8(0b0100_0000);
        // `0x00 + 0x40 = 0x40`, `0x80 + 0x40 = 0xC0`: combines bits 7 and 6 without carry.
        let t0 = _mm512_maskz_mov_epi8(k_lo0, c80);
        let t0 = _mm512_mask_add_epi8(t0, k_hi0, t0, c40);
        let t1 = _mm512_maskz_mov_epi8(k_lo1, c80);
        let t1 = _mm512_mask_add_epi8(t1, k_hi1, t1, c40);
        (t0, t1)
    }
}

// Classifies 64 bytes into a lane-mask vector (bit 7 of each byte lane) via `vpermi2b` + `vpternlogd`:
//   1. `lut = permutex2var(t0, bytes, t1)` -> bit 7 = match(b & 0x7F), bit 6 = match(b | 0x80)
//   2. `hi  = add(lut, lut)`               -> shifts bit 6 into bit 7
//   3. `ternarylogic::<0xAC>(bytes, lut, hi)` -> bitwise MUX `(!bytes & lut) | (bytes & hi)`,
//      so bit 7 holds the exact match flag for `bytes[i]` (bits 6..0 are ignored by `movepi8_mask`).
// Uses `vpternlogd` instead of a masked shift to avoid LLVM expanding `select(sign, x << 1, x)`
// into an emulated variable 8-bit shift (`vpsllvw`).
#[inline(always)]
unsafe fn lane_mask64(t0: __m512i, t1: __m512i, bytes: __m512i) -> __m512i {
    // SAFETY: caller verified AVX-512BW and AVX-512 VBMI support.
    unsafe {
        let lut = _mm512_permutex2var_epi8(t0, bytes, t1);
        let hi = _mm512_add_epi8(lut, lut);
        _mm512_ternarylogic_epi32::<0xAC>(bytes, lut, hi)
    }
}

// Extracts a 64-bit scalar bitmask (bit i = byte i) from a 64-byte block.
#[inline(always)]
unsafe fn mask64(t0: __m512i, t1: __m512i, bytes: __m512i) -> u64 {
    // SAFETY: caller verified AVX-512BW and AVX-512 VBMI support.
    unsafe { _mm512_movepi8_mask(lane_mask64(t0, t1, bytes)) }
}

#[cfg(test)]
mod tests {
    use super::{
        _mm512_loadu_si512, _mm_loadu_si128, build_tables, mask64, rshufti_avx512vbmi,
        shufti_avx512vbmi,
    };
    use crate::{shufti::ShuftiTable, SimdBackend};

    #[test]
    fn search_and_rsearch_cover_unrolled_and_boundary_positions() {
        if !SimdBackend::Avx512Vbmi.is_available() {
            return;
        }
        let needle = b"\x00\x7F\x80\xFF";
        let table = ShuftiTable::new(needle).unwrap();
        let mut buf = [b'a'; 320];

        // Exercise unaligned prefix, 128 B unrolled loop (both halves),
        // trailing 64 B block, and unaligned suffix for both directions.
        for offset in [0usize, 1, 17, 63] {
            for len in [0usize, 3, 4, 63, 64, 65, 128, 129, 192, 255] {
                let slice = &mut buf[offset..offset + len];
                slice.fill(b'a');
                // SAFETY: Avx512Vbmi availability was checked above.
                unsafe {
                    assert_eq!(
                        shufti_avx512vbmi::<false>(table.low(), table.high(), slice),
                        None
                    );
                    assert_eq!(
                        rshufti_avx512vbmi::<false>(table.low(), table.high(), slice),
                        None
                    );
                }
                if len == 0 {
                    continue;
                }
                for pos in [0, len / 3, len / 2, len - 1] {
                    slice.fill(b'a');
                    slice[pos] = needle[pos % needle.len()];
                    // SAFETY: Avx512Vbmi availability was checked above.
                    unsafe {
                        assert_eq!(
                            shufti_avx512vbmi::<false>(table.low(), table.high(), slice),
                            Some(pos),
                            "find offset={offset}, len={len}, pos={pos}"
                        );
                        assert_eq!(
                            rshufti_avx512vbmi::<false>(table.low(), table.high(), slice),
                            Some(pos),
                            "rfind offset={offset}, len={len}, pos={pos}"
                        );
                    }
                    slice.fill(b'\x80');
                    slice[pos] = b'a';
                    // SAFETY: Avx512Vbmi availability was checked above.
                    unsafe {
                        assert_eq!(
                            shufti_avx512vbmi::<true>(table.low(), table.high(), slice),
                            Some(pos),
                            "mismatch offset={offset}, len={len}, pos={pos}"
                        );
                        assert_eq!(
                            rshufti_avx512vbmi::<true>(table.low(), table.high(), slice),
                            Some(pos),
                            "rmismatch offset={offset}, len={len}, pos={pos}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mask64_matches_every_byte_value() {
        if !SimdBackend::Avx512Vbmi.is_available() {
            return;
        }
        let needle = b"\x00\x01\x3F\x40\x7F\x80\x81\xBF\xC0\xFFAZaz";
        let table = ShuftiTable::new(needle).unwrap();
        let mut all_bytes = [0u8; 256];
        for (i, slot) in all_bytes.iter_mut().enumerate() {
            *slot = i as u8;
        }

        // SAFETY: Avx512Vbmi availability was checked above.
        unsafe {
            assert_all_bytes::<false>(&table, needle, &all_bytes);
            assert_all_bytes::<true>(&table, needle, &all_bytes);
        }

        #[target_feature(enable = "avx512bw,avx512vbmi")]
        unsafe fn assert_all_bytes<const REVERT: bool>(
            table: &ShuftiTable,
            needle: &[u8],
            all_bytes: &[u8; 256],
        ) {
            // SAFETY: AVX-512BW and AVX-512 VBMI are enabled; all slices have exact lengths.
            unsafe {
                let (t0, t1) = build_tables::<REVERT>(
                    _mm_loadu_si128(table.low().as_ptr().cast()),
                    _mm_loadu_si128(table.high().as_ptr().cast()),
                );
                for chunk in 0..4 {
                    let base = chunk * 64;
                    let mask = mask64(
                        t0,
                        t1,
                        _mm512_loadu_si512(all_bytes[base..].as_ptr().cast()),
                    );
                    let mut expected = 0u64;
                    for offset in 0..64 {
                        let byte = (base + offset) as u8;
                        if needle.contains(&byte) != REVERT {
                            expected |= 1u64 << offset;
                        }
                    }
                    assert_eq!(mask, expected, "REVERT={REVERT}, chunk={chunk}");
                }
            }
        }
    }
}
