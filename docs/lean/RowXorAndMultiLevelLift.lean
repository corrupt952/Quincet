import Init

/-!
# Quincet Formal Verification: Row-XOR UI Closure & 3-Level Red-Black Lifting
Verified in pure Lean 4 (`import Init` only, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).

1. `Row-XOR-Monoid` Bijectivity & Constant-Row Annihilation
   (`rowXor_inv`, `rowXor_right_inv`, `rowXor_bijective`, `rowXor_annihilates_repeat`)
2. 4×4 Zero-Block Gate Bijectivity & Zero-Payload Soundness
   (`zeroGate_inv`, `zeroGate_right_inv`, `zeroGate_bijective`, `zeroGate_allZero_payload`, `zeroGate4x4_inv`)
3. 3-Level Red-Black Lifting Composition Bijectivity (`32×32 → 16×16 → 8×8 → 4×4`)
   (`rb3Level_left_inv`, `rb3Level_right_inv`, `rb3Level_bijective`)
4. Compact Zero-First `M` Combinadic Code Prefix-Free & Exact Bit-Width Bounds
   (`binom_16_0`, `binom_16_1`, `binom_16_2`, `binom_16_3`, `combinadic_width_bounds`,
    `combinadic_bit_savings`, `zeroFirst_kraft_sum`, `zeroFirst_kraft_le`, `zeroFirst_prefix_free`)
5. 4-Point Reversible Integer Walsh–Hadamard Transform (`qnc_rwht4_1d_fwd`/`inv`)
   (`rwht4Fwd`, `rwht4Inv`, `rwht4_left_inv`, `rwht4_right_inv`, `rwht4_bijective`)
-/

namespace Quincet.Proofs.RowXorAndMultiLevelLift

def Bijective {α β : Type} (f : α → β) : Prop :=
  (∀ x₁ x₂, f x₁ = f x₂ → x₁ = x₂) ∧ (∀ y, ∃ x, f x = y)

/-! ## 1. Row-XOR-Monoid Bijectivity & Constant-Row Annihilation -/

def rowXorFwdGo (prev : Nat) : List Nat → List Nat
  | [] => []
  | r :: rs => Nat.xor r prev :: rowXorFwdGo r rs

def rowXorFwd (rows : List Nat) : List Nat :=
  rowXorFwdGo 0 rows

def rowXorInvGo (prev : Nat) : List Nat → List Nat
  | [] => []
  | d :: ds =>
    let r := Nat.xor d prev
    r :: rowXorInvGo r ds

def rowXorInv (diffs : List Nat) : List Nat :=
  rowXorInvGo 0 diffs

theorem nat_xor_cancel_right (a b : Nat) : Nat.xor (Nat.xor a b) b = a := by
  change (a ^^^ b) ^^^ b = a
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem rowXorFwdGo_length (prev : Nat) (rows : List Nat) :
    (rowXorFwdGo prev rows).length = rows.length := by
  induction rows generalizing prev with
  | nil => rfl
  | cons r rs ih =>
    simp [rowXorFwdGo, ih r]

theorem rowXorFwd_length (rows : List Nat) :
    (rowXorFwd rows).length = rows.length :=
  rowXorFwdGo_length 0 rows

theorem rowXorInvGo_rowXorFwdGo (prev : Nat) (rows : List Nat) :
    rowXorInvGo prev (rowXorFwdGo prev rows) = rows := by
  induction rows generalizing prev with
  | nil => rfl
  | cons r rs ih =>
    simp only [rowXorFwdGo, rowXorInvGo]
    rw [nat_xor_cancel_right, ih r]

theorem rowXor_inv (rows : List Nat) :
    rowXorInv (rowXorFwd rows) = rows :=
  rowXorInvGo_rowXorFwdGo 0 rows

theorem rowXorFwdGo_rowXorInvGo (prev : Nat) (diffs : List Nat) :
    rowXorFwdGo prev (rowXorInvGo prev diffs) = diffs := by
  induction diffs generalizing prev with
  | nil => rfl
  | cons d ds ih =>
    simp only [rowXorInvGo, rowXorFwdGo]
    rw [nat_xor_cancel_right, ih (Nat.xor d prev)]

theorem rowXor_right_inv (diffs : List Nat) :
    rowXorFwd (rowXorInv diffs) = diffs :=
  rowXorFwdGo_rowXorInvGo 0 diffs

theorem rowXor_bijective : Bijective rowXorFwd := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg rowXorInv hEq
    rw [rowXor_inv, rowXor_inv] at h
    exact h
  · intro y
    exact ⟨rowXorInv y, rowXor_right_inv y⟩

theorem rowXorFwdGo_getElem_zero (prev : Nat) (rows : List Nat) (h : 0 < rows.length) :
    (rowXorFwdGo prev rows)[0]'(by rw [rowXorFwdGo_length]; exact h) =
      Nat.xor (rows[0]'h) prev := by
  cases rows with
  | nil => cases h
  | cons r rs => rfl

theorem rowXorFwdGo_getElem_succ (prev : Nat) (rows : List Nat) (y : Nat)
    (hy : y + 1 < rows.length) :
    (rowXorFwdGo prev rows)[y + 1]'(by rw [rowXorFwdGo_length]; exact hy) =
      Nat.xor (rows[y + 1]'hy) (rows[y]'(by omega)) := by
  induction rows generalizing prev y with
  | nil => cases hy
  | cons r rs ih =>
    cases y with
    | zero =>
      simp only [rowXorFwdGo, List.getElem_cons_succ, List.getElem_cons_zero]
      exact rowXorFwdGo_getElem_zero r rs (by simp only [List.length_cons] at hy; omega)
    | succ k =>
      simp only [rowXorFwdGo, List.getElem_cons_succ]
      exact ih r k (by simp only [List.length_cons] at hy; omega)

theorem rowXor_annihilates_repeat (rows : List Nat) (y : Nat)
    (hy0 : 0 < y) (hy : y < rows.length)
    (hrep : rows[y]'hy = rows[y - 1]'(by omega)) :
    (rowXorFwd rows)[y]'(by rw [rowXorFwd_length]; exact hy) = 0 := by
  cases y with
  | zero => omega
  | succ k =>
    unfold rowXorFwd
    rw [rowXorFwdGo_getElem_succ 0 rows k hy]
    simp only [Nat.add_sub_cancel] at hrep
    rw [hrep]
    change (rows[k]'(by omega)) ^^^ (rows[k]'(by omega)) = 0
    exact Nat.xor_self _

/-! ## 2. 4×4 Zero-Block Gate Bijectivity & Zero-Payload Soundness -/

def isAllZero (xs : List Int) : Bool :=
  xs.all (fun x => x == 0)

def encodeZeroGate (xs : List Int) : Bool × Option (List Int) :=
  if isAllZero xs then (true, none) else (false, some xs)

def decodeZeroGate (n : Nat) (g : Bool × Option (List Int)) : List Int :=
  match g with
  | (true, none) => List.replicate n 0
  | (_, some xs) => xs
  | (false, none) => List.replicate n 0

def ValidZeroGate (n : Nat) (g : Bool × Option (List Int)) : Prop :=
  g = (true, none) ∨
    ∃ xs : List Int, g = (false, some xs) ∧ xs.length = n ∧ ¬ (∀ x ∈ xs, x = 0)

theorem isAllZero_eq_true_iff (xs : List Int) :
    isAllZero xs = true ↔ ∀ x ∈ xs, x = 0 := by
  unfold isAllZero
  induction xs with
  | nil => simp
  | cons a as ih =>
    simp [ih]

theorem eq_replicate_zero_of_all_zero (xs : List Int) (h : ∀ x ∈ xs, x = 0) :
    xs = List.replicate xs.length 0 := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
    have ha : a = 0 := h a (by simp)
    have has : ∀ x ∈ as, x = 0 := fun x hx => h x (by simp [hx])
    rw [ha, List.length_cons, List.replicate_succ]
    exact congrArg (List.cons 0) (ih has)

theorem zeroGate_inv (n : Nat) (xs : List Int) (hlen : xs.length = n) :
    decodeZeroGate n (encodeZeroGate xs) = xs := by
  unfold encodeZeroGate
  cases hz : isAllZero xs with
  | true =>
    simp only [↓reduceIte, decodeZeroGate]
    have hall : ∀ x ∈ xs, x = 0 := (isAllZero_eq_true_iff xs).mp hz
    rw [← hlen]
    exact (eq_replicate_zero_of_all_zero xs hall).symm
  | false =>
    rfl

theorem zeroGate4x4_inv (xs : List Int) (hlen : xs.length = 16) :
    decodeZeroGate 16 (encodeZeroGate xs) = xs :=
  zeroGate_inv 16 xs hlen

theorem zeroGate_right_inv (n : Nat) (g : Bool × Option (List Int))
    (hg : ValidZeroGate n g) :
    encodeZeroGate (decodeZeroGate n g) = g := by
  rcases hg with rfl | ⟨xs, rfl, _hlen, hnotall⟩
  · unfold decodeZeroGate encodeZeroGate
    have hz : isAllZero (List.replicate n 0) = true := by
      rw [isAllZero_eq_true_iff]
      intro x hx
      exact List.eq_of_mem_replicate hx
    rw [hz]
    rfl
  · unfold decodeZeroGate encodeZeroGate
    cases hz : isAllZero xs with
    | true =>
      exact False.elim (hnotall ((isAllZero_eq_true_iff xs).mp hz))
    | false =>
      rfl

theorem encodeZeroGate_valid (n : Nat) (xs : List Int) (hlen : xs.length = n) :
    ValidZeroGate n (encodeZeroGate xs) := by
  unfold encodeZeroGate ValidZeroGate
  cases hz : isAllZero xs with
  | true =>
    exact Or.inl rfl
  | false =>
    refine Or.inr ⟨xs, rfl, hlen, ?_⟩
    intro hall
    have ht := (isAllZero_eq_true_iff xs).mpr hall
    rw [hz] at ht
    cases ht

theorem decodeZeroGate_length (n : Nat) (g : Bool × Option (List Int))
    (hg : ValidZeroGate n g) :
    (decodeZeroGate n g).length = n := by
  rcases hg with rfl | ⟨xs, rfl, hlen, _⟩
  · simp [decodeZeroGate]
  · simpa [decodeZeroGate] using hlen

def encodeZeroGateBlock (n : Nat) (b : { xs : List Int // xs.length = n }) :
    { g : Bool × Option (List Int) // ValidZeroGate n g } :=
  ⟨encodeZeroGate b.val, encodeZeroGate_valid n b.val b.property⟩

def decodeZeroGateBlock (n : Nat) (g : { g : Bool × Option (List Int) // ValidZeroGate n g }) :
    { xs : List Int // xs.length = n } :=
  ⟨decodeZeroGate n g.val, decodeZeroGate_length n g.val g.property⟩

theorem zeroGate_bijective (n : Nat) : Bijective (encodeZeroGateBlock n) := by
  constructor
  · intro b₁ b₂ hEq
    have h := congrArg (decodeZeroGateBlock n) hEq
    apply Subtype.ext
    have hval := congrArg Subtype.val h
    simp only [decodeZeroGateBlock, encodeZeroGateBlock] at hval
    rw [zeroGate_inv n b₁.val b₁.property, zeroGate_inv n b₂.val b₂.property] at hval
    exact hval
  · intro g
    refine ⟨decodeZeroGateBlock n g, ?_⟩
    apply Subtype.ext
    simp only [encodeZeroGateBlock, decodeZeroGateBlock]
    exact zeroGate_right_inv n g.val g.property

theorem zeroGate4x4_bijective : Bijective (encodeZeroGateBlock 16) :=
  zeroGate_bijective 16

theorem zeroGate_allZero_payload (xs : List Int) (hall : ∀ x ∈ xs, x = 0) :
    encodeZeroGate xs = (true, none) := by
  unfold encodeZeroGate
  have hz : isAllZero xs = true := (isAllZero_eq_true_iff xs).mpr hall
  rw [hz]
  rfl

theorem zeroGate_payload_none_iff (xs : List Int) :
    (encodeZeroGate xs).2 = none ↔ ∀ x ∈ xs, x = 0 := by
  unfold encodeZeroGate
  cases hz : isAllZero xs with
  | true =>
    exact ⟨fun _ => (isAllZero_eq_true_iff xs).mp hz, fun _ => rfl⟩
  | false =>
    constructor
    · intro h; cases h
    · intro hall
      have ht := (isAllZero_eq_true_iff xs).mpr hall
      rw [hz] at ht
      cases ht

/-! ## 3. 3-Level Red-Black Lifting Composition Bijectivity (`32×32 → 16×16 → 8×8 → 4×4`) -/

def rb3LevelFwd {T32 T16 T8 T4 H1 H2 H3 : Type}
    (f1 : T32 → T16 × H1) (f2 : T16 → T8 × H2) (f3 : T8 → T4 × H3)
    (x : T32) : T4 × H3 × H2 × H1 :=
  let p1 := f1 x
  let p2 := f2 p1.1
  let p3 := f3 p2.1
  (p3.1, p3.2, p2.2, p1.2)

def rb3LevelInv {T32 T16 T8 T4 H1 H2 H3 : Type}
    (g1 : T16 × H1 → T32) (g2 : T8 × H2 → T16) (g3 : T4 × H3 → T8)
    (y : T4 × H3 × H2 × H1) : T32 :=
  let ll2 := g3 (y.1, y.2.1)
  let ll1 := g2 (ll2, y.2.2.1)
  g1 (ll1, y.2.2.2)

theorem rb3Level_left_inv {T32 T16 T8 T4 H1 H2 H3 : Type}
    (f1 : T32 → T16 × H1) (g1 : T16 × H1 → T32)
    (f2 : T16 → T8 × H2) (g2 : T8 × H2 → T16)
    (f3 : T8 → T4 × H3) (g3 : T4 × H3 → T8)
    (hl1 : ∀ x, g1 (f1 x) = x)
    (hl2 : ∀ x, g2 (f2 x) = x)
    (hl3 : ∀ x, g3 (f3 x) = x)
    (x : T32) :
    rb3LevelInv g1 g2 g3 (rb3LevelFwd f1 f2 f3 x) = x := by
  unfold rb3LevelInv rb3LevelFwd
  simp only [hl3, hl2, hl1]

theorem rb3Level_right_inv {T32 T16 T8 T4 H1 H2 H3 : Type}
    (f1 : T32 → T16 × H1) (g1 : T16 × H1 → T32)
    (f2 : T16 → T8 × H2) (g2 : T8 × H2 → T16)
    (f3 : T8 → T4 × H3) (g3 : T4 × H3 → T8)
    (hr1 : ∀ y, f1 (g1 y) = y)
    (hr2 : ∀ y, f2 (g2 y) = y)
    (hr3 : ∀ y, f3 (g3 y) = y)
    (y : T4 × H3 × H2 × H1) :
    rb3LevelFwd f1 f2 f3 (rb3LevelInv g1 g2 g3 y) = y := by
  rcases y with ⟨ll3, h3, h2, h1⟩
  unfold rb3LevelFwd rb3LevelInv
  simp only [hr1, hr2, hr3]

theorem rb3Level_bijective {T32 T16 T8 T4 H1 H2 H3 : Type}
    (f1 : T32 → T16 × H1) (g1 : T16 × H1 → T32)
    (f2 : T16 → T8 × H2) (g2 : T8 × H2 → T16)
    (f3 : T8 → T4 × H3) (g3 : T4 × H3 → T8)
    (hl1 : ∀ x, g1 (f1 x) = x) (hr1 : ∀ y, f1 (g1 y) = y)
    (hl2 : ∀ x, g2 (f2 x) = x) (hr2 : ∀ y, f2 (g2 y) = y)
    (hl3 : ∀ x, g3 (f3 x) = x) (hr3 : ∀ y, f3 (g3 y) = y) :
    Bijective (rb3LevelFwd f1 f2 f3) := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg (rb3LevelInv g1 g2 g3) hEq
    rw [rb3Level_left_inv f1 g1 f2 g2 f3 g3 hl1 hl2 hl3,
        rb3Level_left_inv f1 g1 f2 g2 f3 g3 hl1 hl2 hl3] at h
    exact h
  · intro y
    exact ⟨rb3LevelInv g1 g2 g3 y, rb3Level_right_inv f1 g1 f2 g2 f3 g3 hr1 hr2 hr3 y⟩

/-! ## 4. Compact Zero-First `M` Combinadic Code Prefix-Free & Exact Bit-Width Bounds -/

def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_16_0 : binom 16 0 = 1 := rfl
theorem binom_16_1 : binom 16 1 = 16 := rfl
theorem binom_16_2 : binom 16 2 = 120 := rfl
theorem binom_16_3 : binom 16 3 = 560 := rfl

theorem combinadic_width_bounds :
    binom 16 0 ≤ 2 ^ 0 ∧
    binom 16 1 ≤ 2 ^ 4 ∧
    binom 16 2 ≤ 2 ^ 7 ∧
    binom 16 3 ≤ 2 ^ 10 := by
  decide

theorem combinadic_bit_savings :
    1 + 0 < 16 ∧
    2 + 4 < 16 ∧
    3 + 7 < 16 ∧
    3 + 10 < 16 := by
  decide

def kraftNumerator (maxLen : Nat) : List Nat → Nat
  | [] => 0
  | l :: ls => 2 ^ (maxLen - l) + kraftNumerator maxLen ls

def zeroFirstPrefixLens : List Nat :=
  [1, 2, 3, 5, 5, 6, 6, 6, 6]

theorem zeroFirst_kraft_sum :
    kraftNumerator 6 zeroFirstPrefixLens = 64 := by
  decide

theorem zeroFirst_kraft_le :
    kraftNumerator 6 zeroFirstPrefixLens ≤ 2 ^ 6 := by
  decide

/-- Concrete LSB-first sparse `C(8,M)` prefix codewords matching `quincet_init`
    in `include/quincet.h` (`p=0: 0x00/1b`, `p=1: 0x01/2b`, `p=2: 0x03/3b`,
    `p=3: 0x07/5b`, `p=4: 0x17/5b`, `p=5..8: (0x0F | ((p-5)<<4))/6b`). -/
def zeroFirstCodeword : Fin 9 → List Bool
  | ⟨0, _⟩ => [false]
  | ⟨1, _⟩ => [true, false]
  | ⟨2, _⟩ => [true, true, false]
  | ⟨3, _⟩ => [true, true, true, false, false]
  | ⟨4, _⟩ => [true, true, true, false, true]
  | ⟨5, _⟩ => [true, true, true, true, false, false]
  | ⟨6, _⟩ => [true, true, true, true, true, false]
  | ⟨7, _⟩ => [true, true, true, true, false, true]
  | ⟨8, _⟩ => [true, true, true, true, true, true]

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

theorem zeroFirst_codeword_lengths :
    (List.finRange 9).map (fun m => (zeroFirstCodeword m).length) = zeroFirstPrefixLens := by
  decide

theorem zeroFirst_prefix_free :
    ∀ m₁ m₂ : Fin 9, m₁ ≠ m₂ → ¬ List.IsPrefix (zeroFirstCodeword m₁) (zeroFirstCodeword m₂) := by
  have hdec : ∀ m₁ m₂ : Fin 9, m₁ ≠ m₂ → isPrefixBool (zeroFirstCodeword m₁) (zeroFirstCodeword m₂) = false := by
    decide
  intro m₁ m₂ hne hpre
  have ht := (isPrefixBool_eq_true_iff (zeroFirstCodeword m₁) (zeroFirstCodeword m₂)).mpr hpre
  have hf := hdec m₁ m₂ hne
  rw [hf] at ht
  cases ht

/-! ## 5. 4-Point Reversible Integer Walsh–Hadamard Transform (`qnc_rwht4_1d_fwd`/`inv`) -/

/-- Forward 1D 4-point reversible integer WHT matching `qnc_rwht4_1d_fwd` in `include/quincet.h`. -/
def rwht4Fwd (x : Int × Int × Int × Int) : Int × Int × Int × Int :=
  let (a, b, c, d) := x
  let a1 := a + d
  let b1 := b - c
  let t  := Int.fdiv (a1 - b1) 2
  let c1 := t - c
  let d1 := t - d
  (a1 - c1, d1, b1 + d1, c1)

/-- Inverse 1D 4-point reversible integer WHT matching `qnc_rwht4_1d_inv` in `include/quincet.h`. -/
def rwht4Inv (y : Int × Int × Int × Int) : Int × Int × Int × Int :=
  let (a2, d1, b2, c1) := y
  let a1 := a2 + c1
  let b1 := b2 - d1
  let t  := Int.fdiv (a1 - b1) 2
  let c  := t - c1
  let d  := t - d1
  (a1 - d, b1 + c, c, d)

theorem rwht4_left_inv (x : Int × Int × Int × Int) : rwht4Inv (rwht4Fwd x) = x := by
  rcases x with ⟨a, b, c, d⟩
  unfold rwht4Inv rwht4Fwd
  dsimp only
  have ha1 : a + d - (Int.fdiv (a + d - (b - c)) 2 - c) + (Int.fdiv (a + d - (b - c)) 2 - c) = a + d := by omega
  have hb1 : b - c + (Int.fdiv (a + d - (b - c)) 2 - d) - (Int.fdiv (a + d - (b - c)) 2 - d) = b - c := by omega
  rw [ha1, hb1]
  simp only [Prod.mk.injEq]
  refine ⟨by omega, by omega, by omega, by omega⟩

theorem rwht4_right_inv (y : Int × Int × Int × Int) : rwht4Fwd (rwht4Inv y) = y := by
  rcases y with ⟨a2, d1, b2, c1⟩
  unfold rwht4Fwd rwht4Inv
  dsimp only
  have ha1 : a2 + c1 - (Int.fdiv (a2 + c1 - (b2 - d1)) 2 - d1) + (Int.fdiv (a2 + c1 - (b2 - d1)) 2 - d1) = a2 + c1 := by omega
  have hb1 : b2 - d1 + (Int.fdiv (a2 + c1 - (b2 - d1)) 2 - c1) - (Int.fdiv (a2 + c1 - (b2 - d1)) 2 - c1) = b2 - d1 := by omega
  rw [ha1, hb1]
  simp only [Prod.mk.injEq]
  refine ⟨by omega, by omega, by omega, by omega⟩

theorem rwht4_bijective : Bijective rwht4Fwd := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg rwht4Inv hEq
    rw [rwht4_left_inv, rwht4_left_inv] at h
    exact h
  · intro y
    exact ⟨rwht4Inv y, rwht4_right_inv y⟩

#print axioms rwht4_left_inv
#print axioms rwht4_right_inv
#print axioms rwht4_bijective
#print axioms nat_xor_cancel_right
#print axioms rowXorFwd_length
#print axioms rowXor_inv
#print axioms rowXor_right_inv
#print axioms rowXor_bijective
#print axioms rowXor_annihilates_repeat
#print axioms zeroGate_inv
#print axioms zeroGate4x4_inv
#print axioms zeroGate_right_inv
#print axioms zeroGate_bijective
#print axioms zeroGate4x4_bijective
#print axioms zeroGate_allZero_payload
#print axioms zeroGate_payload_none_iff
#print axioms rb3Level_left_inv
#print axioms rb3Level_right_inv
#print axioms rb3Level_bijective
#print axioms binom_16_0
#print axioms binom_16_1
#print axioms binom_16_2
#print axioms binom_16_3
#print axioms combinadic_width_bounds
#print axioms combinadic_bit_savings
#print axioms zeroFirst_kraft_sum
#print axioms zeroFirst_kraft_le
#print axioms zeroFirst_codeword_lengths
#print axioms zeroFirst_prefix_free

end Quincet.Proofs.RowXorAndMultiLevelLift
