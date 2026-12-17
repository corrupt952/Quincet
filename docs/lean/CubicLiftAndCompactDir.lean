import Init

/-!
# Quincet Formal Verification: 16-Bit CubicRB-3L Lifting, D8U16 Directory & Dense-M Prefix Code
Verified in pure Lean 4 (`import Init` only, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).

1. Deslauriers–Dubuc 4-Tap Cubic Red-Black Lifting (`dd4`) Bijectivity & Degree-3 Polynomial Annihilation
   (`dd4`, `dd4_rbLift_left_inv`, `dd4_rbLift_right_inv`, `dd4_rbLift_bijective`,
    `dd4_annihilates_cubic`, `dd4_cubic_residual_zero`)
2. Dense Center-First `M` Combinadic Code Prefix-Free & Kraft Inequality
   (`kraftNumerator`, `denseMPrefixLens`, `denseMCodeword`,
    `denseM_kraft_sum`, `denseM_kraft_le`, `denseM_codeword_lengths`, `denseM_prefix_free`)
3. Adaptive 1-Bit `Sparse/Dense` Block Selector Bijectivity
   (`encodeMode`, `decodeMode`, `sparseDense_left_inv`, `sparseDense_right_inv`, `sparseDense_bijective`)
4. 64-Color `OS-Monoid × Row-XOR-Monoid` Composition Bijectivity
   (`rowXorFwd`, `rowXorInv`, `rowXor64_left_inv`, `rowXor64_right_inv`, `rowXor64_bijective`,
    `osMonoid64RowXorFwd`, `osMonoid64RowXorInv`,
    `osMonoid64_rowXor_left_inv`, `osMonoid64_rowXor_right_inv`, `osMonoid64_rowXor_bijective`,
    `osMonoid64_palette_roundtrip`)
5. 2D 8-Tap Edge-Guarded `CubicRB-3L` Lifting & `D8U16` Compact Directory Soundness
   (`med4`, `cubic8EdgeGuarded`, `cubic8_rbLift_left_inv`, `cubic8_rbLift_right_inv`,
    `cubic8_rbLift_bijective`, `encodeD8U16Entry`, `decodeD8U16Entry`, `d8u16_lookup_sound`)
-/

namespace Quincet.Proofs.CubicLiftAndCompactDir

def Bijective {α β : Type} (f : α → β) : Prop :=
  (∀ x₁ x₂, f x₁ = f x₂ → x₁ = x₂) ∧ (∀ y, ∃ x, f x = y)

/-! ## 1. Deslauriers–Dubuc 4-Tap Cubic Red-Black Lifting (`dd4`) -/

/-- Deslauriers–Dubuc 4-tap cubic interpolating predictor `(-a + 9b + 9c - d + 8) / 16` (floor div). -/
def dd4 (a b c d : Int) : Int :=
  Int.fdiv (-a + 9 * b + 9 * c - d + 8) 16

/-- Red-Black checkerboard lifting forward transform on `(R, B)` grids with arbitrary 4-neighbor kernel `K`
    and update operator `U`. -/
def rbLiftFwd {α β : Type}
    (nbhd : β → α × α × α × α)
    (K : Int → Int → Int → Int → Int)
    (U : (β → Int) → α → Int)
    (rb : (α → Int) × (β → Int)) : (α → Int) × (β → Int) :=
  let R := rb.1
  let B := rb.2
  let B' : β → Int := fun b =>
    let (n, s, w, e) := nbhd b
    B b - K (R n) (R s) (R w) (R e)
  let R' : α → Int := fun a => R a + U B' a
  (R', B')

/-- Red-Black checkerboard lifting inverse transform on `(R', B')` grids. -/
def rbLiftInv {α β : Type}
    (nbhd : β → α × α × α × α)
    (K : Int → Int → Int → Int → Int)
    (U : (β → Int) → α → Int)
    (rb' : (α → Int) × (β → Int)) : (α → Int) × (β → Int) :=
  let R' := rb'.1
  let B' := rb'.2
  let R : α → Int := fun a => R' a - U B' a
  let B : β → Int := fun b =>
    let (n, s, w, e) := nbhd b
    B' b + K (R n) (R s) (R w) (R e)
  (R, B)

theorem rbLift_left_inv {α β : Type}
    (nbhd : β → α × α × α × α)
    (K : Int → Int → Int → Int → Int)
    (U : (β → Int) → α → Int)
    (rb : (α → Int) × (β → Int)) :
    rbLiftInv nbhd K U (rbLiftFwd nbhd K U rb) = rb := by
  rcases rb with ⟨R, B⟩
  unfold rbLiftInv rbLiftFwd
  dsimp only
  apply Prod.ext
  · funext a
    dsimp only
    omega
  · funext b
    dsimp only
    simp only [Int.add_sub_cancel]
    omega

theorem rbLift_right_inv {α β : Type}
    (nbhd : β → α × α × α × α)
    (K : Int → Int → Int → Int → Int)
    (U : (β → Int) → α → Int)
    (rb' : (α → Int) × (β → Int)) :
    rbLiftFwd nbhd K U (rbLiftInv nbhd K U rb') = rb' := by
  rcases rb' with ⟨R', B'⟩
  unfold rbLiftFwd rbLiftInv
  dsimp only
  have hB : (fun b =>
      B' b + K ((fun a => R' a - U B' a) (nbhd b).1)
               ((fun a => R' a - U B' a) (nbhd b).2.1)
               ((fun a => R' a - U B' a) (nbhd b).2.2.1)
               ((fun a => R' a - U B' a) (nbhd b).2.2.2)
           - K ((fun a => R' a - U B' a) (nbhd b).1)
               ((fun a => R' a - U B' a) (nbhd b).2.1)
               ((fun a => R' a - U B' a) (nbhd b).2.2.1)
               ((fun a => R' a - U B' a) (nbhd b).2.2.2)) = B' := by
    funext b
    omega
  apply Prod.ext
  · funext a
    dsimp only
    rw [hB]
    omega
  · exact hB

theorem rbLift_bijective {α β : Type}
    (nbhd : β → α × α × α × α)
    (K : Int → Int → Int → Int → Int)
    (U : (β → Int) → α → Int) :
    Bijective (rbLiftFwd nbhd K U) := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg (rbLiftInv nbhd K U) hEq
    rw [rbLift_left_inv, rbLift_left_inv] at h
    exact h
  · intro y
    exact ⟨rbLiftInv nbhd K U y, rbLift_right_inv nbhd K U y⟩

theorem dd4_rbLift_left_inv {α β : Type}
    (nbhd : β → α × α × α × α)
    (U : (β → Int) → α → Int)
    (rb : (α → Int) × (β → Int)) :
    rbLiftInv nbhd dd4 U (rbLiftFwd nbhd dd4 U rb) = rb :=
  rbLift_left_inv nbhd dd4 U rb

theorem dd4_rbLift_right_inv {α β : Type}
    (nbhd : β → α × α × α × α)
    (U : (β → Int) → α → Int)
    (rb' : (α → Int) × (β → Int)) :
    rbLiftFwd nbhd dd4 U (rbLiftInv nbhd dd4 U rb') = rb' :=
  rbLift_right_inv nbhd dd4 U rb'

/-- Two-sided bijectivity of Red-Black lifting with the Deslauriers–Dubuc 4-tap predictor `dd4`. -/
theorem dd4_rbLift_bijective {α β : Type}
    (nbhd : β → α × α × α × α)
    (U : (β → Int) → α → Int) :
    Bijective (rbLiftFwd nbhd dd4 U) :=
  rbLift_bijective nbhd dd4 U

/-- Exact integer numerator identity for `dd4` on any degree-≤3 polynomial. -/
theorem dd4_cubic_numerator (c0 c1 c2 c3 x : Int) :
    let p : Int → Int := fun t => c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3;
    -p (x - 3) + 9 * p (x - 1) + 9 * p (x + 1) - p (x + 3) = 16 * p x := by
  dsimp only
  grind

/-- Exact floor-division identity `Int.fdiv (16 * k + 8) 16 = k`. -/
theorem fdiv_sixteen_mul_add_eight (k : Int) :
    Int.fdiv (16 * k + 8) 16 = k := by
  rw [Int.fdiv_eq_ediv_of_nonneg (16 * k + 8) (by omega)]
  omega

/-- Degree-3 polynomial annihilation: `dd4` reproduces any integer cubic polynomial identically. -/
theorem dd4_annihilates_cubic (c0 c1 c2 c3 x : Int) :
    let p : Int → Int := fun t => c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3;
    dd4 (p (x - 3)) (p (x - 1)) (p (x + 1)) (p (x + 3)) = p x := by
  dsimp only [dd4]
  rw [dd4_cubic_numerator c0 c1 c2 c3 x]
  exact fdiv_sixteen_mul_add_eight (c0 + c1 * x + c2 * x ^ 2 + c3 * x ^ 3)

/-- Exact zero prediction residual on all integer polynomials of degree ≤ 3. -/
theorem dd4_cubic_residual_zero (c0 c1 c2 c3 x : Int) :
    let p : Int → Int := fun t => c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3;
    p x - dd4 (p (x - 3)) (p (x - 1)) (p (x + 1)) (p (x + 3)) = 0 := by
  dsimp only
  rw [dd4_annihilates_cubic c0 c1 c2 c3 x]
  dsimp only
  omega

/-! ## 2. Dense Center-First `M` Combinadic Code Prefix-Free & Kraft Inequality -/

def kraftNumerator (maxLen : Nat) : List Nat → Nat
  | [] => 0
  | l :: ls => 2 ^ (maxLen - l) + kraftNumerator maxLen ls

def denseMPrefixLens : List Nat :=
  [6, 5, 4, 2, 2, 3, 4, 5, 6]

theorem denseM_kraft_sum :
    kraftNumerator 6 denseMPrefixLens = 54 := by
  decide

theorem denseM_kraft_le :
    kraftNumerator 6 denseMPrefixLens ≤ 2 ^ 6 := by
  decide

/-- Concrete LSB-first prefix-free binary codewords for `M ∈ Fin 9` matching `dn_pcode`
    and `dn_plen` in `include/quincet.h` (`{0x0B, 0x03, 0x06, 0x00, 0x01, 0x02, 0x0E, 0x13, 0x2B}`,
    lengths `[6, 5, 4, 2, 2, 3, 4, 5, 6]`). -/
def denseMCodeword : Fin 9 → List Bool
  | ⟨0, _⟩ => [true, true, false, true, false, false]
  | ⟨1, _⟩ => [true, true, false, false, false]
  | ⟨2, _⟩ => [false, true, true, false]
  | ⟨3, _⟩ => [false, false]
  | ⟨4, _⟩ => [true, false]
  | ⟨5, _⟩ => [false, true, false]
  | ⟨6, _⟩ => [false, true, true, true]
  | ⟨7, _⟩ => [true, true, false, false, true]
  | ⟨8, _⟩ => [true, true, false, true, false, true]

def isPrefixBool : List Bool → List Bool → Bool
  | [], _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => (a == b) && isPrefixBool as bs

theorem isPrefixBool_eq_true_iff (u v : List Bool) :
    isPrefixBool u v = true ↔ List.IsPrefix u v := by
  induction u generalizing v with
  | nil => simp [isPrefixBool]
  | cons a as ih =>
    cases v with
    | nil => simp [isPrefixBool]
    | cons b bs =>
      simp [isPrefixBool, ih bs]

theorem denseM_codeword_lengths :
    (List.finRange 9).map (fun m => (denseMCodeword m).length) = denseMPrefixLens := by
  decide

theorem denseM_prefix_free :
    ∀ m1 m2 : Fin 9, m1 ≠ m2 → ¬ List.IsPrefix (denseMCodeword m1) (denseMCodeword m2) := by
  have hdec : ∀ m1 m2 : Fin 9, m1 ≠ m2 →
      isPrefixBool (denseMCodeword m1) (denseMCodeword m2) = false := by
    decide
  intro m1 m2 hne hpre
  have ht := (isPrefixBool_eq_true_iff (denseMCodeword m1) (denseMCodeword m2)).mpr hpre
  have hf := hdec m1 m2 hne
  rw [hf] at ht
  cases ht

/-! ## 3. Adaptive 1-Bit `Sparse/Dense` Block Selector Bijectivity -/

/-- Encoded packet with a 1-bit `isDense : Bool` prefix followed by the sparse (`S`) or dense (`D`)
    combinadic payload. -/
abbrev ModePacket (S D : Type) : Type :=
  (isDense : Bool) × (if isDense then D else S)

def encodeMode {B S D : Type}
    (isDense : B → Bool) (encSparse : B → S) (encDense : B → D)
    (b : B) : ModePacket S D :=
  match isDense b with
  | false => ⟨false, encSparse b⟩
  | true  => ⟨true,  encDense b⟩

def decodeMode {B S D : Type}
    (decSparse : S → B) (decDense : D → B) :
    ModePacket S D → B
  | ⟨false, s⟩ => decSparse s
  | ⟨true,  d⟩ => decDense d

theorem sparseDense_left_inv {B S D : Type}
    (isDense : B → Bool)
    (encSparse : B → S) (decSparse : S → B)
    (encDense : B → D) (decDense : D → B)
    (hlS : ∀ b, isDense b = false → decSparse (encSparse b) = b)
    (hlD : ∀ b, isDense b = true → decDense (encDense b) = b)
    (b : B) :
    decodeMode decSparse decDense (encodeMode isDense encSparse encDense b) = b := by
  unfold encodeMode
  cases hm : isDense b with
  | false =>
    exact hlS b hm
  | true =>
    exact hlD b hm

theorem sparseDense_right_inv {B S D : Type}
    (isDense : B → Bool)
    (encSparse : B → S) (decSparse : S → B)
    (encDense : B → D) (decDense : D → B)
    (hrS : ∀ s, isDense (decSparse s) = false ∧ encSparse (decSparse s) = s)
    (hrD : ∀ d, isDense (decDense d) = true ∧ encDense (decDense d) = d)
    (pkt : ModePacket S D) :
    encodeMode isDense encSparse encDense (decodeMode decSparse decDense pkt) = pkt := by
  rcases pkt with ⟨flag, payload⟩
  cases flag with
  | false =>
    dsimp only [decodeMode, encodeMode]
    rcases hrS payload with ⟨hflag, henc⟩
    rw [hflag, henc]
  | true =>
    dsimp only [decodeMode, encodeMode]
    rcases hrD payload with ⟨hflag, henc⟩
    rw [hflag, henc]

theorem sparseDense_bijective {B S D : Type}
    (isDense : B → Bool)
    (encSparse : B → S) (decSparse : S → B)
    (encDense : B → D) (decDense : D → B)
    (hlS : ∀ b, isDense b = false → decSparse (encSparse b) = b)
    (hlD : ∀ b, isDense b = true → decDense (encDense b) = b)
    (hrS : ∀ s, isDense (decSparse s) = false ∧ encSparse (decSparse s) = s)
    (hrD : ∀ d, isDense (decDense d) = true ∧ encDense (decDense d) = d) :
    Bijective (encodeMode isDense encSparse encDense) := by
  constructor
  · intro b₁ b₂ hEq
    have h := congrArg (decodeMode decSparse decDense) hEq
    rw [sparseDense_left_inv isDense encSparse decSparse encDense decDense hlS hlD b₁,
        sparseDense_left_inv isDense encSparse decSparse encDense decDense hlS hlD b₂] at h
    exact h
  · intro pkt
    exact ⟨decodeMode decSparse decDense pkt,
      sparseDense_right_inv isDense encSparse decSparse encDense decDense hrS hrD pkt⟩

/-! ## 4. 64-Color `OS-Monoid × Row-XOR-Monoid` Composition Bijectivity -/

theorem xor64_lt (a b : Fin 64) : Nat.xor a.val b.val < 64 := by
  have ha : a.val < 2 ^ 6 := a.isLt
  have hb : b.val < 2 ^ 6 := b.isLt
  exact Nat.xor_lt_two_pow ha hb

def xor64 (a b : Fin 64) : Fin 64 :=
  ⟨Nat.xor a.val b.val, xor64_lt a b⟩

theorem xor64_cancel_right (a b : Fin 64) : xor64 (xor64 a b) b = a := by
  apply Fin.ext
  change (a.val ^^^ b.val) ^^^ b.val = a.val
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

def rowXorFwdGo (prev : Fin 64) : List (Fin 64) → List (Fin 64)
  | [] => []
  | r :: rs => xor64 r prev :: rowXorFwdGo r rs

def rowXorFwd (rows : List (Fin 64)) : List (Fin 64) :=
  rowXorFwdGo ⟨0, by decide⟩ rows

def rowXorInvGo (prev : Fin 64) : List (Fin 64) → List (Fin 64)
  | [] => []
  | d :: ds =>
    let r := xor64 d prev
    r :: rowXorInvGo r ds

def rowXorInv (diffs : List (Fin 64)) : List (Fin 64) :=
  rowXorInvGo ⟨0, by decide⟩ diffs

theorem rowXorInvGo_rowXorFwdGo (prev : Fin 64) (rows : List (Fin 64)) :
    rowXorInvGo prev (rowXorFwdGo prev rows) = rows := by
  induction rows generalizing prev with
  | nil => rfl
  | cons r rs ih =>
    simp only [rowXorFwdGo, rowXorInvGo]
    rw [xor64_cancel_right, ih r]

theorem rowXor64_left_inv (rows : List (Fin 64)) :
    rowXorInv (rowXorFwd rows) = rows :=
  rowXorInvGo_rowXorFwdGo ⟨0, by decide⟩ rows

theorem rowXorFwdGo_rowXorInvGo (prev : Fin 64) (diffs : List (Fin 64)) :
    rowXorFwdGo prev (rowXorInvGo prev diffs) = diffs := by
  induction diffs generalizing prev with
  | nil => rfl
  | cons d ds ih =>
    simp only [rowXorInvGo, rowXorFwdGo]
    rw [xor64_cancel_right, ih (xor64 d prev)]

theorem rowXor64_right_inv (diffs : List (Fin 64)) :
    rowXorFwd (rowXorInv diffs) = diffs :=
  rowXorFwdGo_rowXorInvGo ⟨0, by decide⟩ diffs

theorem rowXor64_bijective : Bijective rowXorFwd := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg rowXorInv hEq
    rw [rowXor64_left_inv, rowXor64_left_inv] at h
    exact h
  · intro y
    exact ⟨rowXorInv y, rowXor64_right_inv y⟩

/-- Composition of an arbitrary order-statistic rank map `rankMap` on `≤64` colors
    with the `Row-XOR-Monoid` forward transform `rowXorFwd`. -/
def osMonoid64RowXorFwd (rankMap : Fin 64 → Fin 64) (rows : List (Fin 64)) : List (Fin 64) :=
  rowXorFwd (rows.map rankMap)

/-- Inverse of `osMonoid64RowXorFwd`: applies `rowXorInv` followed by `rankInv`. -/
def osMonoid64RowXorInv (rankInv : Fin 64 → Fin 64) (diffs : List (Fin 64)) : List (Fin 64) :=
  (rowXorInv diffs).map rankInv

theorem list_map_comp_id {α β : Type} (f : α → β) (g : β → α)
    (h : ∀ x, g (f x) = x) (xs : List α) :
    (xs.map f).map g = xs := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    simp only [List.map_cons, h, ih]

theorem osMonoid64_rowXor_left_inv
    (rankMap rankInv : Fin 64 → Fin 64)
    (hl : ∀ c, rankInv (rankMap c) = c)
    (rows : List (Fin 64)) :
    osMonoid64RowXorInv rankInv (osMonoid64RowXorFwd rankMap rows) = rows := by
  unfold osMonoid64RowXorInv osMonoid64RowXorFwd
  rw [rowXor64_left_inv]
  exact list_map_comp_id rankMap rankInv hl rows

theorem osMonoid64_rowXor_right_inv
    (rankMap rankInv : Fin 64 → Fin 64)
    (hr : ∀ r, rankMap (rankInv r) = r)
    (diffs : List (Fin 64)) :
    osMonoid64RowXorFwd rankMap (osMonoid64RowXorInv rankInv diffs) = diffs := by
  unfold osMonoid64RowXorFwd osMonoid64RowXorInv
  rw [list_map_comp_id rankInv rankMap hr]
  exact rowXor64_right_inv diffs

/-- Strict two-sided bijectivity of `OS-Monoid (≤64 colors) × Row-XOR-Monoid`. -/
theorem osMonoid64_rowXor_bijective
    (rankMap rankInv : Fin 64 → Fin 64)
    (hl : ∀ c, rankInv (rankMap c) = c)
    (hr : ∀ r, rankMap (rankInv r) = r) :
    Bijective (osMonoid64RowXorFwd rankMap) := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg (osMonoid64RowXorInv rankInv) hEq
    rw [osMonoid64_rowXor_left_inv rankMap rankInv hl x₁,
        osMonoid64_rowXor_left_inv rankMap rankInv hl x₂] at h
    exact h
  · intro y
    exact ⟨osMonoid64RowXorInv rankInv y, osMonoid64_rowXor_right_inv rankMap rankInv hr y⟩

/-- Lossless round-trip for any sub-palette of size `k ≤ 64` embedded into `Fin 64`. -/
theorem osMonoid64_palette_roundtrip
    {k : Nat} (hk : k ≤ 64)
    (rankMap rankInv : Fin 64 → Fin 64)
    (hl : ∀ c, rankInv (rankMap c) = c)
    (rows : List (Fin k)) :
    osMonoid64RowXorInv rankInv (osMonoid64RowXorFwd rankMap (rows.map (Fin.castLE hk))) =
      rows.map (Fin.castLE hk) :=
  osMonoid64_rowXor_left_inv rankMap rankInv hl (rows.map (Fin.castLE hk))

/-! ## 5. 2D 8-Tap Edge-Guarded `CubicRB-3L` Predictor & `D8U16` Compact Directory Soundness -/

/-- Exact 4-neighbor median fallback matching `qnc_pred_med4_i32_scalar` in `include/quincet.h`. -/
def med4 (n s w e : Int) : Int :=
  let mn1 := min n s
  let mx1 := max n s
  let mn2 := min w e
  let mx2 := max w e
  Int.fdiv (max mn1 mn2 + min mx1 mx2 + 1) 2

/-- 2D 8-tap isotropic Deslauriers–Dubuc cubic predictor with gradient-adaptive `med4` fallback
    matching `qnc_pred_cubic_i32_scalar` in `include/quincet.h`. -/
def cubic8EdgeGuarded (n2 n s s2 w2 w e e2 : Int) : Int :=
  let sumIn  := w + e + n + s
  let sumOut := w2 + e2 + n2 + s2
  let corr   := (sumIn - sumOut).natAbs
  let grad   := (w - e).natAbs + (n - s).natAbs
  if (corr : Int) > 2 * (grad : Int) + 384 then
    med4 n s w e
  else
    Int.fdiv (9 * sumIn - sumOut + 16) 32

/-- Predict-only Red-Black lifting step with an arbitrary 8-neighbor predictor `K`. -/
def rbLift8Fwd {α β : Type}
    (nbhd : β → α × α × α × α × α × α × α × α)
    (K : Int → Int → Int → Int → Int → Int → Int → Int → Int)
    (rb : (α → Int) × (β → Int)) : (α → Int) × (β → Int) :=
  let (R, B) := rb
  let B' : β → Int := fun b =>
    let (n2, n, s, s2, w2, w, e, e2) := nbhd b
    B b - K (R n2) (R n) (R s) (R s2) (R w2) (R w) (R e) (R e2)
  (R, B')

/-- Exact inverse of predict-only 8-neighbor Red-Black lifting. -/
def rbLift8Inv {α β : Type}
    (nbhd : β → α × α × α × α × α × α × α × α)
    (K : Int → Int → Int → Int → Int → Int → Int → Int → Int)
    (rb' : (α → Int) × (β → Int)) : (α → Int) × (β → Int) :=
  let (R, B') := rb'
  let B : β → Int := fun b =>
    let (n2, n, s, s2, w2, w, e, e2) := nbhd b
    B' b + K (R n2) (R n) (R s) (R s2) (R w2) (R w) (R e) (R e2)
  (R, B)

theorem cubic8_rbLift_left_inv {α β : Type}
    (nbhd : β → α × α × α × α × α × α × α × α)
    (rb : (α → Int) × (β → Int)) :
    rbLift8Inv nbhd cubic8EdgeGuarded (rbLift8Fwd nbhd cubic8EdgeGuarded rb) = rb := by
  rcases rb with ⟨R, B⟩
  unfold rbLift8Inv rbLift8Fwd
  dsimp only
  apply Prod.ext
  · rfl
  · funext b
    dsimp only
    omega

theorem cubic8_rbLift_right_inv {α β : Type}
    (nbhd : β → α × α × α × α × α × α × α × α)
    (rb' : (α → Int) × (β → Int)) :
    rbLift8Fwd nbhd cubic8EdgeGuarded (rbLift8Inv nbhd cubic8EdgeGuarded rb') = rb' := by
  rcases rb' with ⟨R, B'⟩
  unfold rbLift8Fwd rbLift8Inv
  dsimp only
  apply Prod.ext
  · rfl
  · funext b
    dsimp only
    omega

/-- Two-sided bijectivity of `CubicRB-3L` lifting with the exact 8-tap edge-guarded predictor. -/
theorem cubic8_rbLift_bijective {α β : Type}
    (nbhd : β → α × α × α × α × α × α × α × α) :
    Bijective (rbLift8Fwd nbhd cubic8EdgeGuarded) := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg (rbLift8Inv nbhd cubic8EdgeGuarded) hEq
    rw [cubic8_rbLift_left_inv, cubic8_rbLift_left_inv] at h
    exact h
  · intro y
    exact ⟨rbLift8Inv nbhd cubic8EdgeGuarded y, cubic8_rbLift_right_inv nbhd y⟩

/-- `D8U16` compact directory entry encoding (matching `QUINCET_DIR_D8U16` in `include/quincet.h`):
    bit 15 (`0x8000`) selects an inline-solid entry from `solTbl`; otherwise bits `0..14` hold a
    15-bit payload offset `< 32768`. -/
def encodeD8U16Entry (isSolid : Bool) (val : Nat) : Nat :=
  if isSolid then 32768 + val else val

/-- `D8U16` O(1) entry decoder matching `qnc_lookup_tile_entry` (`QUINCET_DIR_D8U16`). -/
def decodeD8U16Entry (solTbl : Array Nat) (e16 : Nat) : Option Nat :=
  if e16 ≥ 32768 then
    solTbl[e16 - 32768]?
  else
    some e16

/-- Exact soundness of `D8U16` compact directory lookup for both inline-solid and offset entries. -/
theorem d8u16_lookup_sound (solTbl : Array Nat) :
    (∀ (idx : Nat) (hidx : idx < solTbl.size),
      decodeD8U16Entry solTbl (encodeD8U16Entry true idx) = some (solTbl[idx]'hidx)) ∧
    (∀ (off : Nat), off < 32768 →
      decodeD8U16Entry solTbl (encodeD8U16Entry false off) = some off) := by
  constructor
  · intro idx hidx
    unfold encodeD8U16Entry decodeD8U16Entry
    have hge : 32768 + idx ≥ 32768 := by omega
    have hsub : 32768 + idx - 32768 = idx := by omega
    simp only [↓reduceIte, hge, hsub]
    exact Array.getElem?_eq_getElem hidx
  · intro off hoff
    unfold encodeD8U16Entry decodeD8U16Entry
    have hnot : ¬ (off ≥ 32768) := by omega
    simp only [Bool.false_eq_true, ↓reduceIte, hnot]

#print axioms rbLift_left_inv
#print axioms cubic8_rbLift_left_inv
#print axioms cubic8_rbLift_right_inv
#print axioms cubic8_rbLift_bijective
#print axioms d8u16_lookup_sound
#print axioms rbLift_right_inv
#print axioms rbLift_bijective
#print axioms dd4_rbLift_left_inv
#print axioms dd4_rbLift_right_inv
#print axioms dd4_rbLift_bijective
#print axioms dd4_cubic_numerator
#print axioms fdiv_sixteen_mul_add_eight
#print axioms dd4_annihilates_cubic
#print axioms dd4_cubic_residual_zero
#print axioms denseM_kraft_sum
#print axioms denseM_kraft_le
#print axioms denseM_codeword_lengths
#print axioms denseM_prefix_free
#print axioms sparseDense_left_inv
#print axioms sparseDense_right_inv
#print axioms sparseDense_bijective
#print axioms xor64_lt
#print axioms xor64_cancel_right
#print axioms rowXor64_left_inv
#print axioms rowXor64_right_inv
#print axioms rowXor64_bijective
#print axioms osMonoid64_rowXor_left_inv
#print axioms osMonoid64_rowXor_right_inv
#print axioms osMonoid64_rowXor_bijective
#print axioms osMonoid64_palette_roundtrip

end Quincet.Proofs.CubicLiftAndCompactDir
