# Changelog

## 0.0.4

- Make `Shufti::new`, `Shufti::with_case`, `Truffle::new`, and `Truffle::with_case` `const fn`.

## 0.0.3

- Implement AVX-512 VBMI kernels for Shufti and Truffle.
- Unroll SIMD main loops with merged-mask early exit across x86, AArch64 NEON, and WebAssembly SIMD128.
- Avoid redundant scans on exact single-vector lengths and aligned reverse tails.
- Add `ShuftiEngine::needle` and `TruffleEngine::needle`.
- Check prerequisite x86 CPU features in `SimdBackend::is_available`.
- Remove `[profile.release]` from `Cargo.toml`.

## 0.0.2

- Fix NEON table lookups and short-input byte ordering on big-endian AArch64.
- Use the scalar fallback on soft-float AArch64 targets.
- Clarify SIMD byte ordering, mask extraction, and table construction with diagrams.

## 0.0.1

Initial release.

- Shufti matching for byte sets representable by up to eight distinct row groups.
- Truffle matching for arbitrary byte sets.
- Forward and reverse searches for matching and nonmatching bytes.
- Double-ended iterators over matching and nonmatching positions.
- Optional ASCII case-insensitive matching.
- Automatic backend selection and explicitly configured matchers.
- SIMD implementations for x86/x86-64, AArch64 NEON, and WebAssembly SIMD128,
  with a scalar fallback.
- `no_std` support by disabling default features; no runtime dependencies.

Requires Rust 1.89 or later.
