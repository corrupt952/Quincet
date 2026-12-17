import Init

/-!
# Quincet Formal Verification: Fractional SL(3,Z) Color Shear & O(1) Tile Directory

Formally verified in Lean 4.36.0 (`import Init` only, zero `sorry`, zero warnings, zero custom axioms):
1. **Fractional $SL(3, \mathbb{Z})$ Shear Bijectivity (`fracSL3Z_bijective`)**:
   - Exact two-sided bijectivity on `Int × Int × Int` for arbitrary fixed-point fractional slopes
     `α β γ : Int`:
       `r' = r - (α * g + 8) / 16`
       `g' = g`
       `b' = b - (β * g + γ * r' + 8) / 16`
   - Includes both `Int.ediv` (`/`) and floor-division (`Int.fdiv`, matching C arithmetic right shift `>> 4`),
     plus the 2-parameter specialization (`γ = 0`).
2. **Rank-2 Unimodular Lifting Bijectivity (`rank2Lift_bijective`)**:
   - Exact two-sided bijectivity of 2-stage outer-product lifting:
       `E2 i j = X i j - f1 (u1 i) (v1 j) - f2 (u2 i) (v2 j)`
     on `Fin R → Fin C → Int` for arbitrary integer kernels `f1 f2 : Int → Int → Int`.
   - Proves equivalence with sequential composition of two Rank-1 lifting stages
     (`rank2Lift_eq_comp_rank1`) and exact Rank-2 separable annihilation
     (`rank2Lift_annihilates_rank2`).
3. **Content-Addressed Deduplicated & Inline-Solid O(1) Tile Directory Soundness (`dedupTileTable_sound`)**:
   - Formalizes `TileDirEntry` (`.solid (c : Int)` | `.ref (idx : Nat)`), O(1) single-tile
     decoder `decodeTileAt`, directory soundness invariant `DedupDirValid`, and a constructive
     content-addressed deduplicating + inline-solid encoder `buildDedupTileTable`.
   - Formally proves that O(1) single-tile decoding `decodeTileAt dec dir payloads i` recovers
     the exact original tile `tiles[i]?` for EVERY tile index `i` (`dedupTileTable_sound` and
     `buildDedupTileTable_sound`), and that deduplication never inflates the payload table
     (`buildDedupTileTable_payloads_le`).
-/

namespace Quincet.Proofs.ColorShearAndTileDir

/-! ## 1. Fractional $SL(3, \mathbb{Z})$ Shear Bijectivity -/

/-- Forward fractional $SL(3, \mathbb{Z})$ lower-triangular integer shear on `(r, g, b)`
    with arbitrary fixed-point slopes `α β γ : Int` (using Lean `Int` division `/ 16`):
      `r' = r - (α * g + 8) / 16`
      `g' = g`
      `b' = b - (β * g + γ * r' + 8) / 16` -/
def fracSL3Z_fwd (α β γ : Int) (rgb : Int × Int × Int) : Int × Int × Int :=
  let (r, g, b) := rgb
  let r' := r - (α * g + 8) / 16
  let b' := b - (β * g + γ * r' + 8) / 16
  (r', g, b')

/-- Exact inverse of `fracSL3Z_fwd`. -/
def fracSL3Z_inv (α β γ : Int) (rgb' : Int × Int × Int) : Int × Int × Int :=
  let (r', g, b') := rgb'
  let b := b' + (β * g + γ * r' + 8) / 16
  let r := r' + (α * g + 8) / 16
  (r, g, b)

/-- Left inverse of `fracSL3Z_fwd` for all slopes `α β γ` and all `(r, g, b) : Int × Int × Int`. -/
theorem fracSL3Z_left_inv (α β γ : Int) (rgb : Int × Int × Int) :
    fracSL3Z_inv α β γ (fracSL3Z_fwd α β γ rgb) = rgb := by
  rcases rgb with ⟨r, g, b⟩
  simp only [fracSL3Z_fwd, fracSL3Z_inv, Prod.mk.injEq, true_and]
  constructor <;> omega

/-- Right inverse of `fracSL3Z_fwd` for all slopes `α β γ` and all `(r', g, b') : Int × Int × Int`. -/
theorem fracSL3Z_right_inv (α β γ : Int) (rgb' : Int × Int × Int) :
    fracSL3Z_fwd α β γ (fracSL3Z_inv α β γ rgb') = rgb' := by
  rcases rgb' with ⟨r', g, b'⟩
  simp only [fracSL3Z_fwd, fracSL3Z_inv, Prod.mk.injEq, true_and]
  have hr : r' + (α * g + 8) / 16 - (α * g + 8) / 16 = r' := by omega
  refine ⟨hr, ?_⟩
  rw [hr]
  omega

/-- Exact two-sided bijectivity of the fractional $SL(3, \mathbb{Z})$ shear on `Int × Int × Int`
    for arbitrary fixed-point slopes `α β γ : Int`. -/
theorem fracSL3Z_bijective (α β γ : Int) :
    (∀ rgb : Int × Int × Int, fracSL3Z_inv α β γ (fracSL3Z_fwd α β γ rgb) = rgb) ∧
    (∀ rgb' : Int × Int × Int, fracSL3Z_fwd α β γ (fracSL3Z_inv α β γ rgb') = rgb') :=
  ⟨fracSL3Z_left_inv α β γ, fracSL3Z_right_inv α β γ⟩

/-- Floor-division variant matching C arithmetic right shift `>> 4` (`Int.fdiv · 16`). -/
def fracSL3Z_fdiv_fwd (α β γ : Int) (rgb : Int × Int × Int) : Int × Int × Int :=
  let (r, g, b) := rgb
  let r' := r - Int.fdiv (α * g + 8) 16
  let b' := b - Int.fdiv (β * g + γ * r' + 8) 16
  (r', g, b')

/-- Exact inverse of `fracSL3Z_fdiv_fwd`. -/
def fracSL3Z_fdiv_inv (α β γ : Int) (rgb' : Int × Int × Int) : Int × Int × Int :=
  let (r', g, b') := rgb'
  let b := b' + Int.fdiv (β * g + γ * r' + 8) 16
  let r := r' + Int.fdiv (α * g + 8) 16
  (r, g, b)

/-- Exact two-sided bijectivity of the C-shift (`Int.fdiv · 16`) fractional $SL(3, \mathbb{Z})$ shear. -/
theorem fracSL3Z_fdiv_bijective (α β γ : Int) :
    (∀ rgb : Int × Int × Int, fracSL3Z_fdiv_inv α β γ (fracSL3Z_fdiv_fwd α β γ rgb) = rgb) ∧
    (∀ rgb' : Int × Int × Int, fracSL3Z_fdiv_fwd α β γ (fracSL3Z_fdiv_inv α β γ rgb') = rgb') := by
  constructor
  · intro ⟨r, g, b⟩
    simp only [fracSL3Z_fdiv_fwd, fracSL3Z_fdiv_inv, Prod.mk.injEq, true_and]
    constructor <;> omega
  · intro ⟨r', g, b'⟩
    simp only [fracSL3Z_fdiv_fwd, fracSL3Z_fdiv_inv, Prod.mk.injEq, true_and]
    have hr : r' + Int.fdiv (α * g + 8) 16 - Int.fdiv (α * g + 8) 16 = r' := by omega
    refine ⟨hr, ?_⟩
    rw [hr]
    omega

/-- Plane-ordered forward fractional $SL(3, \mathbb{Z})$ shear matching `qnc_color_fracsl3z_fwd`
    in `include/quincet.h` (`p0 = g`, `p1 = r'`, `p2 = b'`). -/
def fracSL3Z_plane_fwd (α β γ : Int) (rgb : Int × Int × Int) : Int × Int × Int :=
  let (r, g, b) := rgb
  let r' := r - Int.fdiv (α * g + 8) 16
  let b' := b - Int.fdiv (β * g + γ * r' + 8) 16
  (g, r', b')

/-- Exact inverse of `fracSL3Z_plane_fwd` matching `qnc_color_inv_store_rgb8` (`QNC_COLOR_FRACSL3Z`). -/
def fracSL3Z_plane_inv (α β γ : Int) (p012 : Int × Int × Int) : Int × Int × Int :=
  let (g, r', b') := p012
  let r := r' + Int.fdiv (α * g + 8) 16
  let b := b' + Int.fdiv (β * g + γ * r' + 8) 16
  (r, g, b)

/-- Exact two-sided bijectivity of plane-ordered `(p0=G, p1=R', p2=B')` fractional $SL(3, \mathbb{Z})$ shear. -/
theorem fracSL3Z_plane_bijective (α β γ : Int) :
    (∀ rgb : Int × Int × Int, fracSL3Z_plane_inv α β γ (fracSL3Z_plane_fwd α β γ rgb) = rgb) ∧
    (∀ p012 : Int × Int × Int, fracSL3Z_plane_fwd α β γ (fracSL3Z_plane_inv α β γ p012) = p012) := by
  constructor
  · intro ⟨r, g, b⟩
    simp only [fracSL3Z_plane_fwd, fracSL3Z_plane_inv, Prod.mk.injEq]
    refine ⟨by omega, trivial, by omega⟩
  · intro ⟨g, r', b'⟩
    simp only [fracSL3Z_plane_fwd, fracSL3Z_plane_inv, Prod.mk.injEq]
    have hr : r' + Int.fdiv (α * g + 8) 16 - Int.fdiv (α * g + 8) 16 = r' := by omega
    refine ⟨trivial, hr, ?_⟩
    rw [hr]
    omega

/-- The two-parameter specialization of `fracSL3Z_bijective` with `γ = 0`. -/
theorem fracSL3Z_2param_bijective (α β : Int) :
    (∀ rgb : Int × Int × Int, fracSL3Z_inv α β 0 (fracSL3Z_fwd α β 0 rgb) = rgb) ∧
    (∀ rgb' : Int × Int × Int, fracSL3Z_fwd α β 0 (fracSL3Z_inv α β 0 rgb') = rgb') :=
  fracSL3Z_bijective α β 0

/-! ## 2. Rank-2 Unimodular Lifting Bijectivity -/

/-- 1-stage outer-product lifting (for composition equivalence). -/
def rank1Lift {R C : Nat} (f : Int → Int → Int)
    (u : Fin R → Int) (v : Fin C → Int)
    (X : Fin R → Fin C → Int) : Fin R → Fin C → Int :=
  fun i j => X i j - f (u i) (v j)

/-- 2-stage Rank-2 unimodular outer-product lifting on `Fin R → Fin C → Int`
    for arbitrary integer kernels `f1 f2 : Int → Int → Int`:
      `E2 i j = X i j - f1 (u1 i) (v1 j) - f2 (u2 i) (v2 j)`. -/
def rank2Lift {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int)
    (X : Fin R → Fin C → Int) : Fin R → Fin C → Int :=
  fun i j => X i j - f1 (u1 i) (v1 j) - f2 (u2 i) (v2 j)

/-- Exact inverse of 2-stage Rank-2 outer-product lifting. -/
def rank2Unlift {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int)
    (E2 : Fin R → Fin C → Int) : Fin R → Fin C → Int :=
  fun i j => E2 i j + f2 (u2 i) (v2 j) + f1 (u1 i) (v1 j)

/-- Left inverse of `rank2Lift` for all dimensions, kernels `f1 f2`, side vectors, and matrices `X`. -/
theorem rank2Lift_left_inv {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int) (X : Fin R → Fin C → Int) :
    rank2Unlift f1 f2 u1 u2 v1 v2 (rank2Lift f1 f2 u1 u2 v1 v2 X) = X := by
  funext i j
  simp only [rank2Unlift, rank2Lift]
  omega

/-- Right inverse of `rank2Lift` for all dimensions, kernels `f1 f2`, side vectors, and residuals `E2`. -/
theorem rank2Lift_right_inv {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int) (E2 : Fin R → Fin C → Int) :
    rank2Lift f1 f2 u1 u2 v1 v2 (rank2Unlift f1 f2 u1 u2 v1 v2 E2) = E2 := by
  funext i j
  simp only [rank2Lift, rank2Unlift]
  omega

/-- Exact two-sided bijectivity of 2-stage Rank-2 outer-product lifting for arbitrary integer kernels
    `f1 f2 : Int → Int → Int`. -/
theorem rank2Lift_bijective {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int) :
    (∀ X : Fin R → Fin C → Int, rank2Unlift f1 f2 u1 u2 v1 v2 (rank2Lift f1 f2 u1 u2 v1 v2 X) = X) ∧
    (∀ E2 : Fin R → Fin C → Int, rank2Lift f1 f2 u1 u2 v1 v2 (rank2Unlift f1 f2 u1 u2 v1 v2 E2) = E2) :=
  ⟨rank2Lift_left_inv f1 f2 u1 u2 v1 v2, rank2Lift_right_inv f1 f2 u1 u2 v1 v2⟩

/-- `rank2Lift` equals the sequential composition of two unimodular `rank1Lift` stages. -/
theorem rank2Lift_eq_comp_rank1 {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int) (X : Fin R → Fin C → Int) :
    rank2Lift f1 f2 u1 u2 v1 v2 X = rank1Lift f2 u2 v2 (rank1Lift f1 u1 v1 X) := by
  funext i j
  rfl

/-- Exact Rank-2 Annihilation: any exact Rank-2 signal `X i j = f1 (u1 i) (v1 j) + f2 (u2 i) (v2 j)`
    is annihilated identically to `0`. -/
theorem rank2Lift_annihilates_rank2 {R C : Nat} (f1 f2 : Int → Int → Int)
    (u1 u2 : Fin R → Int) (v1 v2 : Fin C → Int) (X : Fin R → Fin C → Int)
    (hX : ∀ i j, X i j = f1 (u1 i) (v1 j) + f2 (u2 i) (v2 j)) :
    ∀ i j, rank2Lift f1 f2 u1 u2 v1 v2 X i j = 0 := by
  intro i j
  simp only [rank2Lift, hX i j]
  omega

/-! ## 3. Content-Addressed Deduplicated & Inline-Solid O(1) Tile Directory Soundness -/

/-- An entry in the O(1) tile directory:
    - `.solid c` stores a constant tile value inline (0 payload bytes; bit 31 = 1 in container).
    - `.ref idx` references a deduplicated compressed payload at `payloads[idx]`. -/
inductive TileDirEntry where
  | solid (c : Int)
  | ref (idx : Nat)
  deriving Repr, DecidableEq

/-- Constant (solid) tile of `N` samples with value `c`. -/
def solidTile (N : Nat) (c : Int) : Fin N → Int :=
  fun _ => c

/-- O(1) single-tile decoder: looks up `dir[i]?` in O(1), either materializing `.solid c`
    directly or decoding `payloads[idx]?` in O(1) without touching any other tile. -/
def decodeTileAt {N : Nat} {Payload : Type}
    (dec : Payload → Fin N → Int)
    (dir : Array TileDirEntry) (payloads : Array Payload) (i : Nat) : Option (Fin N → Int) :=
  match dir[i]? with
  | none => none
  | some (.solid c) => some (solidTile N c)
  | some (.ref idx) =>
    match payloads[idx]? with
    | none => none
    | some p => some (dec p)

/-- Soundness invariant linking a tile directory `dir` and deduplicated payload table `payloads`
    to the original tile array `tiles` under decoder `dec`. -/
structure DedupDirValid {N : Nat} {Payload : Type}
    (dec : Payload → Fin N → Int)
    (tiles : Array (Fin N → Int))
    (dir : Array TileDirEntry)
    (payloads : Array Payload) : Prop where
  size_eq : dir.size = tiles.size
  entry_ok : ∀ (i : Nat) (hi : i < tiles.size),
    match dir[i]'(by omega) with
    | .solid c => tiles[i]'hi = solidTile N c
    | .ref idx => ∃ (hidx : idx < payloads.size), dec (payloads[idx]'hidx) = tiles[i]'hi

/-- **Main O(1) Tile Directory Soundness Theorem (`dedupTileTable_sound`)**:
    Under `DedupDirValid`, O(1) single-tile decoding `decodeTileAt dec dir payloads i`
    recovers the exact original tile `tiles[i]?` for EVERY tile index `i : Nat`
    (returning `some (tiles[i]'hi)` in-bounds and `none` out-of-bounds). -/
theorem dedupTileTable_sound {N : Nat} {Payload : Type}
    (dec : Payload → Fin N → Int)
    (tiles : Array (Fin N → Int))
    (dir : Array TileDirEntry)
    (payloads : Array Payload)
    (hvalid : DedupDirValid dec tiles dir payloads) :
    ∀ i : Nat, decodeTileAt dec dir payloads i = tiles[i]? := by
  intro i
  by_cases hi : i < tiles.size
  · have hdi : i < dir.size := by rw [hvalid.size_eq]; exact hi
    have hget_dir : dir[i]? = some (dir[i]'hdi) := Array.getElem?_eq_getElem hdi
    have hget_tile : tiles[i]? = some (tiles[i]'hi) := Array.getElem?_eq_getElem hi
    have hok := hvalid.entry_ok i hi
    simp only [decodeTileAt, hget_dir, hget_tile]
    cases h : dir[i]'hdi with
    | solid c =>
      rw [h] at hok
      simp only [hok]
    | ref idx =>
      rw [h] at hok
      rcases hok with ⟨hidx, hdec⟩
      simp only [Array.getElem?_eq_getElem hidx, hdec]
  · have hdi : ¬ i < dir.size := by rw [hvalid.size_eq]; exact hi
    rw [Array.getElem?_eq_none (by omega : tiles.size ≤ i)]
    simp only [decodeTileAt, Array.getElem?_eq_none (by omega : dir.size ≤ i)]

/-- In-bounds specialization: for every `i < tiles.size`, `decodeTileAt` returns `some (tiles[i]'hi)`. -/
theorem dedupTileTable_sound_inbounds {N : Nat} {Payload : Type}
    (dec : Payload → Fin N → Int)
    (tiles : Array (Fin N → Int))
    (dir : Array TileDirEntry)
    (payloads : Array Payload)
    (hvalid : DedupDirValid dec tiles dir payloads)
    (i : Nat) (hi : i < tiles.size) :
    decodeTileAt dec dir payloads i = some (tiles[i]'hi) := by
  rw [dedupTileTable_sound dec tiles dir payloads hvalid i]
  exact Array.getElem?_eq_getElem hi

/-! ### Constructive Content-Addressed Deduplicating + Inline-Solid Directory Builder -/

/-- Decidably checks whether every pixel in a tile `t : Fin N → Int` equals `c`. -/
def isConstTileAux {N : Nat} (t : Fin N → Int) (c : Int) : (k : Nat) → k ≤ N → Bool
  | 0, _ => true
  | k + 1, hk => decide (t ⟨k, by omega⟩ = c) && isConstTileAux t c k (by omega)

theorem isConstTileAux_sound {N : Nat} (t : Fin N → Int) (c : Int) :
    ∀ (k : Nat) (hk : k ≤ N),
      isConstTileAux t c k hk = true →
      ∀ (j : Fin N), j.val < k → t j = c
  | 0, _, _, j, hj => by omega
  | k + 1, hk, htrue, j, hj => by
    simp only [isConstTileAux, Bool.and_eq_true, decide_eq_true_eq] at htrue
    rcases htrue with ⟨hk_eq, hrest⟩
    by_cases hjk : j.val = k
    · have hj_eq : j = ⟨k, by omega⟩ := Fin.ext hjk
      rw [hj_eq]
      exact hk_eq
    · exact isConstTileAux_sound t c k (by omega) hrest j (by omega)

/-- Returns `some c` if `t` is a constant tile with value `c` (when `N > 0`), else `none`. -/
def detectSolidTile {N : Nat} (t : Fin N → Int) : Option Int :=
  if hN : 0 < N then
    if isConstTileAux t (t ⟨0, hN⟩) N (Nat.le_refl N) then some (t ⟨0, hN⟩) else none
  else
    none

theorem detectSolidTile_sound {N : Nat} (t : Fin N → Int) (c : Int)
    (h : detectSolidTile t = some c) : t = solidTile N c := by
  unfold detectSolidTile at h
  split at h
  · rename_i hN
    split at h
    · rename_i hconst
      simp only [Option.some.injEq] at h
      subst h
      funext j
      exact isConstTileAux_sound t (t ⟨0, hN⟩) N (Nat.le_refl N) hconst j j.isLt
    · cases h
  · cases h

/-- Content-addressed lookup in `payloads`: returns the first index `idx < payloads.size`
    with `payloads[idx] = p`, or `none` if `p` is not yet stored. -/
def findPayloadAux {Payload : Type} [DecidableEq Payload]
    (payloads : Array Payload) (p : Payload) : (k : Nat) → k ≤ payloads.size → Option Nat
  | 0, _ => none
  | k + 1, hk =>
    if payloads[k]'(by omega) = p then some k
    else findPayloadAux payloads p k (by omega)

theorem findPayloadAux_sound {Payload : Type} [DecidableEq Payload]
    (payloads : Array Payload) (p : Payload) :
    ∀ (k : Nat) (hk : k ≤ payloads.size) (idx : Nat),
      findPayloadAux payloads p k hk = some idx →
      ∃ (hidx : idx < payloads.size), payloads[idx]'hidx = p
  | 0, _, _, h => by cases h
  | k + 1, hk, idx, h => by
    unfold findPayloadAux at h
    split at h
    · rename_i heq
      simp only [Option.some.injEq] at h
      subst h
      exact ⟨by omega, heq⟩
    · exact findPayloadAux_sound payloads p k (by omega) idx h

/-- Single-step content-addressed insertion of tile `t` into `(dir, payloads)`. -/
def insertTileDedup {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (state : Array TileDirEntry × Array Payload)
    (t : Fin N → Int) : Array TileDirEntry × Array Payload :=
  let (dir, payloads) := state
  match detectSolidTile t with
  | some c => (dir.push (.solid c), payloads)
  | none =>
    let p := enc t
    match findPayloadAux payloads p payloads.size (Nat.le_refl _) with
    | some idx => (dir.push (.ref idx), payloads)
    | none => (dir.push (.ref payloads.size), payloads.push p)

/-- Prefix-indexed builder loop for `buildDedupTileTable`. -/
def buildDedupTileTableAux {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (tiles : Array (Fin N → Int)) :
    (k : Nat) → k ≤ tiles.size → Array TileDirEntry × Array Payload
  | 0, _ => (#[], #[])
  | k + 1, hk =>
    insertTileDedup enc (buildDedupTileTableAux enc tiles k (by omega)) (tiles[k]'(by omega))

/-- Constructive encoder producing a content-addressed deduplicated + inline-solid tile directory
    `(dir, payloads)` from `tiles`. -/
def buildDedupTileTable {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (tiles : Array (Fin N → Int)) : Array TileDirEntry × Array Payload :=
  buildDedupTileTableAux enc tiles tiles.size (Nat.le_refl _)

/-- Prefix validity invariant for `buildDedupTileTableAux`. -/
structure DedupPrefixValid {N : Nat} {Payload : Type}
    (dec : Payload → Fin N → Int)
    (tiles : Array (Fin N → Int))
    (k : Nat)
    (dir : Array TileDirEntry)
    (payloads : Array Payload) : Prop where
  size_eq : dir.size = k
  payloads_le : payloads.size ≤ k
  entry_ok : ∀ (i : Nat) (hi : i < k) (ht : i < tiles.size),
    match dir[i]'(by omega) with
    | .solid c => tiles[i]'ht = solidTile N c
    | .ref idx => ∃ (hidx : idx < payloads.size), dec (payloads[idx]'hidx) = tiles[i]'ht

/-- Single-step preservation lemma for `insertTileDedup`. -/
theorem insertTileDedup_valid {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (dec : Payload → Fin N → Int)
    (h_inv : ∀ t : Fin N → Int, dec (enc t) = t)
    (tiles : Array (Fin N → Int))
    (k : Nat) (hk : k < tiles.size)
    (dir : Array TileDirEntry) (payloads : Array Payload)
    (ih : DedupPrefixValid dec tiles k dir payloads) :
    let res := insertTileDedup enc (dir, payloads) (tiles[k]'hk)
    DedupPrefixValid dec tiles (k + 1) res.1 res.2 := by
  have hsize : dir.size = k := ih.size_eq
  have hple : payloads.size ≤ k := ih.payloads_le
  dsimp only [insertTileDedup]
  cases hsol : detectSolidTile (tiles[k]'hk) with
  | some c =>
    dsimp only
    have ht_solid : tiles[k]'hk = solidTile N c :=
      detectSolidTile_sound (tiles[k]'hk) c hsol
    refine ⟨by simp [hsize], by omega, ?_⟩
    intro i hi ht
    by_cases hik : i < k
    · have hpush : (dir.push (.solid c))[i]'(by simp [hsize]; omega) = dir[i]'(by omega) :=
        Array.getElem_push_lt (by omega)
      simp only [hpush]
      exact ih.entry_ok i hik ht
    · have heq : i = k := by omega
      subst heq
      have hpush : (dir.push (TileDirEntry.solid c))[i]'(by simp [hsize]) = TileDirEntry.solid c := by
        simp [← hsize]
      simp only [hpush]
      exact ht_solid
  | none =>
    dsimp only
    cases hfind : findPayloadAux payloads (enc (tiles[k]'hk)) payloads.size (Nat.le_refl _) with
    | some idx =>
      dsimp only
      have hfound := findPayloadAux_sound payloads (enc (tiles[k]'hk)) payloads.size (Nat.le_refl _) idx hfind
      rcases hfound with ⟨hidx, hp_eq⟩
      refine ⟨by simp [hsize], by omega, ?_⟩
      intro i hi ht
      by_cases hik : i < k
      · have hpush : (dir.push (.ref idx))[i]'(by simp [hsize]; omega) = dir[i]'(by omega) :=
          Array.getElem_push_lt (by omega)
        simp only [hpush]
        exact ih.entry_ok i hik ht
      · have heq : i = k := by omega
        subst heq
        have hpush : (dir.push (TileDirEntry.ref idx))[i]'(by simp [hsize]) = TileDirEntry.ref idx := by
          simp [← hsize]
        simp only [hpush]
        exact ⟨hidx, by rw [hp_eq, h_inv]⟩
    | none =>
      dsimp only
      refine ⟨by simp [hsize], by simp; omega, ?_⟩
      intro i hi ht
      by_cases hik : i < k
      · have hpush : (dir.push (.ref payloads.size))[i]'(by simp [hsize]; omega) = dir[i]'(by omega) :=
          Array.getElem_push_lt (by omega)
        simp only [hpush]
        have hprev := ih.entry_ok i hik ht
        cases hcur : dir[i]'(by omega) with
        | solid c =>
          rw [hcur] at hprev
          exact hprev
        | ref idx =>
          rw [hcur] at hprev
          rcases hprev with ⟨hidx, hdec⟩
          refine ⟨by simp; omega, ?_⟩
          rw [Array.getElem_push_lt hidx]
          exact hdec
      · have heq : i = k := by omega
        subst heq
        have hpush : (dir.push (TileDirEntry.ref payloads.size))[i]'(by simp [hsize]) = TileDirEntry.ref payloads.size := by
          simp [← hsize]
        simp only [hpush]
        refine ⟨by simp, ?_⟩
        rw [Array.getElem_push_eq]
        exact h_inv (tiles[i]'hk)

theorem buildDedupTileTableAux_valid {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (dec : Payload → Fin N → Int)
    (h_inv : ∀ t : Fin N → Int, dec (enc t) = t)
    (tiles : Array (Fin N → Int)) :
    ∀ (k : Nat) (hk : k ≤ tiles.size),
      let res := buildDedupTileTableAux enc tiles k hk
      DedupPrefixValid dec tiles k res.1 res.2
  | 0, _ => by
    refine ⟨rfl, Nat.le_refl 0, ?_⟩
    intro i hi _
    omega
  | k + 1, hk => by
    have ih := buildDedupTileTableAux_valid enc dec h_inv tiles k (by omega)
    exact insertTileDedup_valid enc dec h_inv tiles k (by omega) _ _ ih

/-- The constructive builder satisfies `DedupDirValid`. -/
theorem buildDedupTileTable_valid {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (dec : Payload → Fin N → Int)
    (h_inv : ∀ t : Fin N → Int, dec (enc t) = t)
    (tiles : Array (Fin N → Int)) :
    let res := buildDedupTileTable enc tiles
    DedupDirValid dec tiles res.1 res.2 := by
  have h := buildDedupTileTableAux_valid enc dec h_inv tiles tiles.size (Nat.le_refl _)
  refine ⟨h.size_eq, ?_⟩
  intro i hi
  exact h.entry_ok i hi hi

/-- **Constructive End-to-End O(1) Soundness Theorem (`buildDedupTileTable_sound`)**:
    For any lossless tile codec `(enc, dec)` and any tile array `tiles`, O(1) single-tile
    decoding on the content-addressed deduplicated & inline-solid directory built by
    `buildDedupTileTable enc tiles` recovers `tiles[i]?` identically for EVERY tile index `i`. -/
theorem buildDedupTileTable_sound {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (dec : Payload → Fin N → Int)
    (h_inv : ∀ t : Fin N → Int, dec (enc t) = t)
    (tiles : Array (Fin N → Int)) :
    let res := buildDedupTileTable enc tiles
    ∀ i : Nat, decodeTileAt dec res.1 res.2 i = tiles[i]? :=
  dedupTileTable_sound dec tiles _ _ (buildDedupTileTable_valid enc dec h_inv tiles)

/-- Deduplication never inflates the payload table beyond the number of tiles. -/
theorem buildDedupTileTable_payloads_le {N : Nat} {Payload : Type} [DecidableEq Payload]
    (enc : (Fin N → Int) → Payload)
    (dec : Payload → Fin N → Int)
    (h_inv : ∀ t : Fin N → Int, dec (enc t) = t)
    (tiles : Array (Fin N → Int)) :
    (buildDedupTileTable enc tiles).2.size ≤ tiles.size :=
  (buildDedupTileTableAux_valid enc dec h_inv tiles tiles.size (Nat.le_refl _)).payloads_le

end Quincet.Proofs.ColorShearAndTileDir

/-! ## 4. Axiom Audit (`#print axioms`) -/

#print axioms Quincet.Proofs.ColorShearAndTileDir.fracSL3Z_left_inv
#print axioms Quincet.Proofs.ColorShearAndTileDir.fracSL3Z_right_inv
#print axioms Quincet.Proofs.ColorShearAndTileDir.fracSL3Z_bijective
#print axioms Quincet.Proofs.ColorShearAndTileDir.fracSL3Z_fdiv_bijective
#print axioms Quincet.Proofs.ColorShearAndTileDir.fracSL3Z_plane_bijective
#print axioms Quincet.Proofs.ColorShearAndTileDir.fracSL3Z_2param_bijective
#print axioms Quincet.Proofs.ColorShearAndTileDir.rank2Lift_left_inv
#print axioms Quincet.Proofs.ColorShearAndTileDir.rank2Lift_right_inv
#print axioms Quincet.Proofs.ColorShearAndTileDir.rank2Lift_bijective
#print axioms Quincet.Proofs.ColorShearAndTileDir.rank2Lift_eq_comp_rank1
#print axioms Quincet.Proofs.ColorShearAndTileDir.rank2Lift_annihilates_rank2
#print axioms Quincet.Proofs.ColorShearAndTileDir.dedupTileTable_sound
#print axioms Quincet.Proofs.ColorShearAndTileDir.dedupTileTable_sound_inbounds
#print axioms Quincet.Proofs.ColorShearAndTileDir.buildDedupTileTable_valid
#print axioms Quincet.Proofs.ColorShearAndTileDir.buildDedupTileTable_sound
#print axioms Quincet.Proofs.ColorShearAndTileDir.buildDedupTileTable_payloads_le
