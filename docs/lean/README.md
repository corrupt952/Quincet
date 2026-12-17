# Formal Verification (Lean 4)

> **License**: This documentation and accompanying Lean 4 proofs are dedicated to the public domain under [CC0 1.0 Universal](../../LICENSE-CC0).

The files in this directory are self-contained Lean 4 (`import Init` only — zero Mathlib, zero `sorry`, zero custom axioms) formal proofs verifying the algebraic bijectivity, invertibility, and prefix-code Kraft inequalities of the core transforms and coding primitives used in **Quincet v1.0** (`include/quincet.h`).

> **Verification Scope**: These proofs operate over mathematical integers (`Int`/`Nat`) and verify algebraic invertibility, polynomial/edge annihilation, directory lookup soundness, and prefix-code Kraft/prefix-free properties of the core building blocks. Some files also retain exploratory/general foundation theorems (such as 1D `dd4`, clamped-update lifting, `edgeGateHV`, `peel3`, `ballL1`, and `rank2Lift`) alongside the exact Quincet v1.0 primitives. Finite-width integer bounds, bitstream serialization limits (such as the 20-bit `E_rem` shift-bump guard on 16-bit planes), dyadic composition, cross-backend SIMD/scalar bit-exactness, and malformed-input safety in `include/quincet.h` are verified separately by `tests/test_quincet.c` (including ASan/UBSan).

| File | Verified Quincet v1.0 Primitives |
| :--- | :--- |
| [`CosetNoiseSplit.lean`](CosetNoiseSplit.lean) | Centered Coset Noise-Floor Split bijectivity, canonical residue bounds, and general red-black lifting group action |
| [`ColorShearAndTileDir.lean`](ColorShearAndTileDir.lean) | Plane-ordered `(G, R', B')` 1-pass Fractional $SL(3,\mathbb{Z})$ color shear bijectivity (`fracSL3Z_plane_bijective`) and abstract deduplicated $O(1)$ tile directory soundness |
| [`Med4RedBlackLift.lean`](Med4RedBlackLift.lean) | Nonlinear `Med4` red-black lifting bijectivity, exact step/ramp annihilation, and ascending-order $C(8,M)$ ranking matching `quincet_init` over all 256 bytes (`comb8_asc_matches_quincet_init`) |
| [`RowXorAndMultiLevelLift.lean`](RowXorAndMultiLevelLift.lean) | `Row-XOR-Monoid` bijectivity, abstract 3-level lifting composition, 4-point reversible integer WHT (`rwht4`), and sparse $C(8,M)$ prefix code (`[1,2,3,5,5,6,6,6,6]`, Kraft sum = 1) |
| [`CubicLiftAndCompactDir.lean`](CubicLiftAndCompactDir.lean) | 16-bit 2D 8-tap edge-guarded `CubicRB-3L` predictor (`cubic8EdgeGuarded`), `D8U16` entry encode/decode soundness, dense-M prefix code (`dn_pcode`), and 64-color `OS-Monoid × Row-XOR` composition |
| [`MicroBlockCosetAndDeltaS.lean`](MicroBlockCosetAndDeltaS.lean) | Centered 16-element micro-block coset split (`encode16Centered`), 64-element superblock `active_mask` skip (`encode64Centered`), `Delta-s` prefix code (`[1,3,3,4,4,3]`, Kraft sum = 1), and exact `YCoCg-3` `ediv3` multiply-shift identity |
| [`Submask64AndQuincunxLift.lean`](Submask64AndQuincunxLift.lean) | `max_q` (`[1,2,3,4,4]`) and `Submask64` (`[1,2,2]`) prefix-free Kraft proofs, 5-layer magnitude peeling (`peel5`), and centered coset dead-zone characterization |

To check any file locally with Lean 4:

```sh
lean docs/lean/MicroBlockCosetAndDeltaS.lean
```
