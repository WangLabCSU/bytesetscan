mod avx2;
mod avx512;
mod avx512vbmi;
mod ssse3;

pub(super) use self::{
    avx2::{rtruffle_avx2, truffle_avx2},
    avx512::{rtruffle_avx512, truffle_avx512},
    avx512vbmi::{rtruffle_avx512vbmi, truffle_avx512vbmi},
    ssse3::{rtruffle_ssse3, truffle_ssse3},
};

// x86 / x86-64 SIMD backends (SSSE3: 16 B, AVX2: 32 B, AVX-512BW / VBMI: 64 B).
// SSE4.2 dispatches to SSSE3; AVX-512 VBMI uses `vpermi2b` for slices > 64 B
// and delegates shorter slices to AVX-512BW.
//
// Layout: x86 and x86-64 are always little-endian, so loading memory bytes
// [b0, b1, ..., bN-1] maps byte i to lane i and to bit i of the result mask:
//
//   bit:   N-1  | ... |  1  |  0
//   byte:  bN-1 | ... | b1  | b0
//
// Forward search therefore finds the lowest set bit (`trailing_zeros()`),
// and reverse search finds the highest set bit (`(W - 1) - leading_zeros()`).
//
// Note on wide shuffles: `_mm256_shuffle_epi8` and `_mm512_shuffle_epi8`
// still run independent 16-byte lookups inside each 128-bit lane, so the
// 16-byte tables are broadcast across every 128-bit lane.
