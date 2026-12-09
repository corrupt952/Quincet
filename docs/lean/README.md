# Formal Verification (Lean 4)

> **License**: This documentation and accompanying Lean 4 proofs are dedicated to the public domain under [CC0 1.0 Universal](../../LICENSE-CC0).

The files in this directory are self-contained Lean 4 (`import Init` only — zero Mathlib, zero `sorry`, zero custom axioms) formal proofs verifying the algebraic bijectivity, invertibility, and prefix-code Kraft inequalities of the core transforms and coding primitives used in **Quincet v1.0** (`include/quincet.h`).

| File | Verified Components in Quincet v1.0 |
| :--- | :--- |
| [`CosetNoiseSplit.lean`](CosetNoiseSplit.lean) | Centered Coset Noise-Floor Split bijectivity, canonical residue bounds, and red-black lifting group action |
| [`ColorShearAndTileDir.lean`](ColorShearAndTileDir.lean) | 1-pass Fractional $SL(3,\mathbb{Z})$ color shear bijectivity and deduplicated $O(1)$ tile directory soundness |
| [`Med4RedBlackLift.lean`](Med4RedBlackLift.lean) | Nonlinear `Med4` (`Edge-Median4`) red-black lifting bijectivity and exact step/ramp annihilation |
| [`RowXorAndMultiLevelLift.lean`](RowXorAndMultiLevelLift.lean) | `Row-XOR-Monoid` UI closure bijectivity and 3-level red-black lifting composition (`32×32 → 4×4`) |
| [`CubicLiftAndCompactDir.lean`](CubicLiftAndCompactDir.lean) | 16-bit Deslauriers–Dubuc `CubicRB-3L` lifting, `D8U16` compact directory, and dense-M prefix-code Kraft bound |
| [`MicroBlockCosetAndDeltaS.lean`](MicroBlockCosetAndDeltaS.lean) | `4×4` (16-element) micro-block Coset Split, `Delta-s` prefix-code Kraft inequality, and exact `ediv3` SIMD identity |
| [`Submask64AndQuincunxLift.lean`](Submask64AndQuincunxLift.lean) | Nested `Submask64`, `max_q` prefix-code Kraft bounds, and quincunx lifting foundations |

To check any file locally with Lean 4:

```sh
lean docs/lean/MicroBlockCosetAndDeltaS.lean
```
