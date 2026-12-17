import Init

/-!
# Quincet Formal Verification: Nested Submask64, max_q Prefix Codes & Quincunx Lifting
Verified in pure Lean 4 (`import Init` only, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).

1. Nonlinear Clamped Quincunx Red-Black Lifting (Predict + Clamped Update) Bijectivity
   (`clamp`, `intAbs`, `clampedQuincunxFwd`, `clampedQuincunxInv`,
    `clamp_lower`, `clamp_upper`, `clamp_abs_le`, `clamp_natAbs_le`,
    `clamp_eq_self`, `clamp_zero`,
    `clampedQuincunx_left_inv`, `clampedQuincunx_right_inv`, `clampedQuincunx_bijective`,
    `clampedQuincunx_perturbation_bounds`, `clampedQuincunx_abs_perturbation_le`,
    `clampedQuincunx_natAbs_perturbation_le`)
2. Centered Signed Coset Split Bijectivity & Dead-Zone Optimality
   (`cq`, `cr`, `CenteredCosetPair`, `centeredCosetEncode`, `centeredCosetDecode`,
    `centeredCoset_rem_bounds`, `centeredCoset_deadzone`, `centeredCoset_deadzone_iff`,
    `centeredCoset_deadzone_rem`, `centeredCoset_left_inv`, `centeredCoset_right_inv`,
    `centeredCoset_bijective`)
3. Subband Cross-Channel Fixed-Point Shear Bijectivity
   (`shearFwd`, `shearInv`, `subbandShearFwd`, `subbandShearInv`,
    `shear_left_inv`, `shear_right_inv`, `shearFwd_zero_slope`,
    `subbandShear_left_inv`, `subbandShear_right_inv`,
    `subbandShear_bijective`, `subbandShear_inv_bijective`)
4. `max_q` & `Submask64` Prefix-Free Codes and 5-Layer Magnitude Peeling (`include/quincet.h`)
   (`maxQ_kraft_sum`, `maxQ_kraft_le`, `maxQ_codeword_lengths`, `maxQ_prefix_free`,
    `submask64_kraft_sum`, `submask64_prefix_free`, `peel5`, `unpeel5`, `peel5_left_inv`)
-/

namespace Quincet.Proofs.Submask64AndQuincunxLift

/-- Two-sided bijectivity (injective and surjective) in pure `Init`. -/
def Bijective {α β : Type} (f : α → β) : Prop :=
  (∀ x₁ x₂, f x₁ = f x₂ → x₁ = x₂) ∧ (∀ y, ∃ x, f x = y)

/-! ## 1. Nonlinear Clamped Quincunx Red-Black Lifting Bijectivity -/

/-- Symmetric integer clamp to `[-τ, τ]` (for `τ ≥ 0`). -/
def clamp (τ v : Int) : Int :=
  max (-τ) (min τ v)

/-- Integer absolute value in pure `Init`. -/
def intAbs (x : Int) : Int :=
  if x < 0 then -x else x

theorem clamp_lower (τ v : Int) : -τ ≤ clamp τ v := by
  unfold clamp
  omega

theorem clamp_upper (τ v : Int) (hτ : 0 ≤ τ) : clamp τ v ≤ τ := by
  unfold clamp
  omega

theorem clamp_abs_le (τ v : Int) (hτ : 0 ≤ τ) : intAbs (clamp τ v) ≤ τ := by
  unfold intAbs clamp
  omega

theorem clamp_natAbs_le (τ v : Int) (hτ : 0 ≤ τ) : (clamp τ v).natAbs ≤ τ.toNat := by
  unfold clamp
  omega

theorem clamp_eq_self (τ v : Int) (hlo : -τ ≤ v) (hhi : v ≤ τ) : clamp τ v = v := by
  unfold clamp
  omega

theorem clamp_zero (v : Int) : clamp 0 v = 0 := by
  unfold clamp
  omega

/-- Forward 2-stage Red-Black (Quincunx) lifting transform with arbitrary predictor `P`,
    arbitrary update operator `U`, and symmetric clamp bound `τ`:
    - Predict:        `d[i]  = odd[i] - P(even)[i]`
    - Clamped Update: `e'[j] = even[j] + clamp τ (U(d)[j])` -/
def clampedQuincunxFwd {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int)
    (state : (E → Int) × (O → Int)) : (E → Int) × (O → Int) :=
  let (even, odd) := state
  let d : O → Int := fun i => odd i - P even i
  let e' : E → Int := fun j => even j + clamp τ (U d j)
  (e', d)

/-- Exact inverse 2-stage Red-Black (Quincunx) lifting transform:
    - Undo Clamped Update: `even[j] = e'[j] - clamp τ (U(d)[j])`
    - Undo Predict:        `odd[i]  = d[i] + P(even)[i]` -/
def clampedQuincunxInv {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int)
    (state : (E → Int) × (O → Int)) : (E → Int) × (O → Int) :=
  let (e', d) := state
  let even : E → Int := fun j => e' j - clamp τ (U d j)
  let odd : O → Int := fun i => d i + P even i
  (even, odd)

/-- Left inverse: `Inv (Fwd (even, odd)) = (even, odd)` for any `P`, `U`, and `τ`. -/
theorem clampedQuincunx_left_inv {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int)
    (state : (E → Int) × (O → Int)) :
    clampedQuincunxInv P U τ (clampedQuincunxFwd P U τ state) = state := by
  rcases state with ⟨even, odd⟩
  unfold clampedQuincunxFwd clampedQuincunxInv
  dsimp only
  have heven :
      (fun j => even j + clamp τ (U (fun i => odd i - P even i) j) -
          clamp τ (U (fun i => odd i - P even i) j)) = even := by
    funext j
    omega
  refine Prod.ext heven ?_
  dsimp only
  rw [heven]
  funext i
  omega

/-- Right inverse: `Fwd (Inv (e', d)) = (e', d)` for any `P`, `U`, and `τ`. -/
theorem clampedQuincunx_right_inv {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int)
    (state : (E → Int) × (O → Int)) :
    clampedQuincunxFwd P U τ (clampedQuincunxInv P U τ state) = state := by
  rcases state with ⟨e', d⟩
  unfold clampedQuincunxFwd clampedQuincunxInv
  dsimp only
  have hd :
      (fun i => d i + P (fun j => e' j - clamp τ (U d j)) i -
          P (fun j => e' j - clamp τ (U d j)) i) = d := by
    funext i
    omega
  refine Prod.ext ?_ hd
  dsimp only
  rw [hd]
  funext j
  omega

/-- Exact two-sided bijectivity of Nonlinear Clamped Quincunx Red-Black Lifting
    for any predictor `P`, any update operator `U`, and any clamp bound `τ ≥ 0`. -/
theorem clampedQuincunx_bijective {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int) (_hτ : 0 ≤ τ) :
    Bijective (clampedQuincunxFwd P U τ) := by
  constructor
  · intro x₁ x₂ h
    have h' := congrArg (clampedQuincunxInv P U τ) h
    rw [clampedQuincunx_left_inv, clampedQuincunx_left_inv] at h'
    exact h'
  · intro y
    exact ⟨clampedQuincunxInv P U τ y, clampedQuincunx_right_inv P U τ y⟩

/-- Bounded-perturbation invariant (two-sided inequality form):
    `-τ ≤ e'[j] - even[j] ≤ τ` for every even site `j` (zero unbounded ringing across sharp edges). -/
theorem clampedQuincunx_perturbation_bounds {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int) (hτ : 0 ≤ τ)
    (even : E → Int) (odd : O → Int) (j : E) :
    -τ ≤ (clampedQuincunxFwd P U τ (even, odd)).1 j - even j ∧
      (clampedQuincunxFwd P U τ (even, odd)).1 j - even j ≤ τ := by
  unfold clampedQuincunxFwd
  dsimp only
  have hdiff :
      even j + clamp τ (U (fun i => odd i - P even i) j) - even j =
        clamp τ (U (fun i => odd i - P even i) j) := by
    omega
  rw [hdiff]
  exact ⟨clamp_lower τ _, clamp_upper τ _ hτ⟩

/-- Bounded-perturbation invariant (`intAbs` form): `|e'[j] - even[j]| ≤ τ`. -/
theorem clampedQuincunx_abs_perturbation_le {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int) (hτ : 0 ≤ τ)
    (even : E → Int) (odd : O → Int) (j : E) :
    intAbs ((clampedQuincunxFwd P U τ (even, odd)).1 j - even j) ≤ τ := by
  have ⟨hlo, hhi⟩ := clampedQuincunx_perturbation_bounds P U τ hτ even odd j
  unfold intAbs
  omega

/-- Bounded-perturbation invariant (`Int.natAbs` form): `(e'[j] - even[j]).natAbs ≤ τ.toNat`. -/
theorem clampedQuincunx_natAbs_perturbation_le {E O : Type}
    (P : (E → Int) → (O → Int))
    (U : (O → Int) → (E → Int))
    (τ : Int) (hτ : 0 ≤ τ)
    (even : E → Int) (odd : O → Int) (j : E) :
    ((clampedQuincunxFwd P U τ (even, odd)).1 j - even j).natAbs ≤ τ.toNat := by
  have ⟨hlo, hhi⟩ := clampedQuincunx_perturbation_bounds P U τ hτ even odd j
  omega

/-! ## 2. Centered Signed Coset Split Bijectivity & Dead-Zone Optimality -/

private theorem pow2_pos_int (k : Nat) : (0 : Int) < ((2 ^ k : Nat) : Int) := by
  have h : 0 < 2 ^ k := Nat.pow_pos (by decide : 0 < 2)
  omega

private theorem pow2_eq_two_mul_half (s : Nat) (hs : 1 ≤ s) :
    ((2 ^ s : Nat) : Int) = 2 * ((2 ^ (s - 1) : Nat) : Int) := by
  cases s with
  | zero => omega
  | succ k =>
    have hnat : 2 ^ (k + 1) = 2 * 2 ^ k := by
      rw [Nat.pow_succ, Nat.mul_comm]
    simp only [Nat.add_sub_cancel, hnat]
    omega

private theorem fdiv_eq_ediv_pos (x d : Int) (hd : 0 < d) : Int.fdiv x d = x / d :=
  Int.fdiv_eq_ediv_of_nonneg x (Int.le_of_lt hd)

/-- Centered signed coset quotient: `cq s x = ⌊(x + 2^(s-1)) / 2^s⌋`. -/
def cq (s : Nat) (x : Int) : Int :=
  Int.fdiv (x + ((2 ^ (s - 1) : Nat) : Int)) ((2 ^ s : Nat) : Int)

/-- Centered signed coset remainder: `cr s x = x - cq s x * 2^s`. -/
def cr (s : Nat) (x : Int) : Int :=
  x - cq s x * ((2 ^ s : Nat) : Int)

/-- Centered remainder bounds: for all `s ≥ 1` and `x : Int`,
    `-2^(s-1) ≤ cr s x < 2^(s-1)`. -/
theorem centeredCoset_rem_bounds (s : Nat) (hs : 1 ≤ s) (x : Int) :
    -((2 ^ (s - 1) : Nat) : Int) ≤ cr s x ∧ cr s x < ((2 ^ (s - 1) : Nat) : Int) := by
  unfold cr cq
  have hb_pos : (0 : Int) < ((2 ^ s : Nat) : Int) := pow2_pos_int s
  have hb_eq : ((2 ^ s : Nat) : Int) = 2 * ((2 ^ (s - 1) : Nat) : Int) :=
    pow2_eq_two_mul_half s hs
  rw [fdiv_eq_ediv_pos _ _ hb_pos]
  have hdivmod :
      ((2 ^ s : Nat) : Int) * ((x + ((2 ^ (s - 1) : Nat) : Int)) / ((2 ^ s : Nat) : Int)) +
        (x + ((2 ^ (s - 1) : Nat) : Int)) % ((2 ^ s : Nat) : Int) =
        x + ((2 ^ (s - 1) : Nat) : Int) :=
    Int.mul_ediv_add_emod (x + ((2 ^ (s - 1) : Nat) : Int)) ((2 ^ s : Nat) : Int)
  have hmod_lo : 0 ≤ (x + ((2 ^ (s - 1) : Nat) : Int)) % ((2 ^ s : Nat) : Int) :=
    Int.emod_nonneg _ (Int.ne_of_gt hb_pos)
  have hmod_hi : (x + ((2 ^ (s - 1) : Nat) : Int)) % ((2 ^ s : Nat) : Int) < ((2 ^ s : Nat) : Int) :=
    Int.emod_lt_of_pos _ hb_pos
  have hmul_comm :
      ((x + ((2 ^ (s - 1) : Nat) : Int)) / ((2 ^ s : Nat) : Int)) * ((2 ^ s : Nat) : Int) =
        ((2 ^ s : Nat) : Int) * ((x + ((2 ^ (s - 1) : Nat) : Int)) / ((2 ^ s : Nat) : Int)) :=
    Int.mul_comm _ _
  omega

/-- Exact symmetric zero-quotient dead-zone around 0:
    every `x ∈ [-2^(s-1), 2^(s-1))` maps to `cq s x = 0`. -/
theorem centeredCoset_deadzone (s : Nat) (hs : 1 ≤ s) :
    ∀ x : Int,
      -((2 ^ (s - 1) : Nat) : Int) ≤ x ∧ x < ((2 ^ (s - 1) : Nat) : Int) →
        cq s x = 0 := by
  intro x ⟨hlo, hhi⟩
  unfold cq
  have hb_pos : (0 : Int) < ((2 ^ s : Nat) : Int) := pow2_pos_int s
  have hb_eq : ((2 ^ s : Nat) : Int) = 2 * ((2 ^ (s - 1) : Nat) : Int) :=
    pow2_eq_two_mul_half s hs
  rw [fdiv_eq_ediv_pos _ _ hb_pos]
  exact Int.ediv_eq_zero_of_lt (by omega) (by omega)

/-- Exact characterization of the zero-quotient dead-zone:
    `cq s x = 0 ↔ -2^(s-1) ≤ x ∧ x < 2^(s-1)`. -/
theorem centeredCoset_deadzone_iff (s : Nat) (hs : 1 ≤ s) (x : Int) :
    cq s x = 0 ↔ -((2 ^ (s - 1) : Nat) : Int) ≤ x ∧ x < ((2 ^ (s - 1) : Nat) : Int) := by
  constructor
  · intro hq
    have ⟨hlo, hhi⟩ := centeredCoset_rem_bounds s hs x
    unfold cr at hlo hhi
    rw [hq] at hlo hhi
    omega
  · exact centeredCoset_deadzone s hs x

/-- Inside the dead-zone `[-2^(s-1), 2^(s-1))`, the centered remainder equals `x` itself. -/
theorem centeredCoset_deadzone_rem (s : Nat) (hs : 1 ≤ s) (x : Int)
    (hlo : -((2 ^ (s - 1) : Nat) : Int) ≤ x) (hhi : x < ((2 ^ (s - 1) : Nat) : Int)) :
    cr s x = x := by
  unfold cr
  rw [centeredCoset_deadzone s hs x ⟨hlo, hhi⟩]
  omega

/-- Valid centered coset pairs `{(q, r) : Int × Int | -2^(s-1) ≤ r ∧ r < 2^(s-1)}`. -/
abbrev CenteredCosetPair (s : Nat) :=
  { qr : Int × Int // -((2 ^ (s - 1) : Nat) : Int) ≤ qr.2 ∧ qr.2 < ((2 ^ (s - 1) : Nat) : Int) }

/-- Forward centered coset split into `CenteredCosetPair s`. -/
def centeredCosetEncode (s : Nat) (hs : 1 ≤ s) (x : Int) : CenteredCosetPair s :=
  ⟨(cq s x, cr s x), centeredCoset_rem_bounds s hs x⟩

/-- Inverse centered coset reconstruction from `CenteredCosetPair s`. -/
def centeredCosetDecode (s : Nat) (p : CenteredCosetPair s) : Int :=
  p.1.1 * ((2 ^ s : Nat) : Int) + p.1.2

/-- Left inverse: `Decode (Encode x) = x`. -/
theorem centeredCoset_left_inv (s : Nat) (hs : 1 ≤ s) (x : Int) :
    centeredCosetDecode s (centeredCosetEncode s hs x) = x := by
  unfold centeredCosetDecode centeredCosetEncode cr
  dsimp only
  omega

/-- Right inverse: `Encode (Decode (q, r)) = (q, r)` for every valid `(q, r)`. -/
theorem centeredCoset_right_inv (s : Nat) (hs : 1 ≤ s) (p : CenteredCosetPair s) :
    centeredCosetEncode s hs (centeredCosetDecode s p) = p := by
  rcases p with ⟨⟨q, r⟩, ⟨hlo, hhi⟩⟩
  apply Subtype.ext
  unfold centeredCosetEncode centeredCosetDecode
  dsimp only
  have hb_pos : (0 : Int) < ((2 ^ s : Nat) : Int) := pow2_pos_int s
  have hb_eq : ((2 ^ s : Nat) : Int) = 2 * ((2 ^ (s - 1) : Nat) : Int) :=
    pow2_eq_two_mul_half s hs
  have hq : cq s (q * ((2 ^ s : Nat) : Int) + r) = q := by
    unfold cq
    rw [fdiv_eq_ediv_pos _ _ hb_pos]
    have hrearr :
        q * ((2 ^ s : Nat) : Int) + r + ((2 ^ (s - 1) : Nat) : Int) =
          (r + ((2 ^ (s - 1) : Nat) : Int)) + q * ((2 ^ s : Nat) : Int) := by
      omega
    rw [hrearr, Int.add_mul_ediv_right _ _ (Int.ne_of_gt hb_pos)]
    have hzero : (r + ((2 ^ (s - 1) : Nat) : Int)) / ((2 ^ s : Nat) : Int) = 0 :=
      Int.ediv_eq_zero_of_lt (by omega) (by omega)
    omega
  have hr : cr s (q * ((2 ^ s : Nat) : Int) + r) = r := by
    unfold cr
    rw [hq]
    omega
  exact Prod.ext hq hr

/-- Strict two-sided bijectivity between `Int` and
    `{(q, r) : Int × Int | -2^(s-1) ≤ r ∧ r < 2^(s-1)}` for any `s ≥ 1`. -/
theorem centeredCoset_bijective (s : Nat) (hs : 1 ≤ s) :
    Bijective (centeredCosetEncode s hs) := by
  constructor
  · intro x₁ x₂ h
    have h' := congrArg (centeredCosetDecode s) h
    rw [centeredCoset_left_inv, centeredCoset_left_inv] at h'
    exact h'
  · intro p
    exact ⟨centeredCosetDecode s p, centeredCoset_right_inv s hs p⟩

/-! ## 3. Subband Cross-Channel Fixed-Point Shear Bijectivity -/

/-- Forward fixed-point cross-channel shear with slope `k / 8` (rounded via `+4` bias):
    `c' = c - ⌊(k * y + 4) / 8⌋`. -/
def shearFwd (k : Int) (y c : Int) : Int :=
  c - Int.fdiv (k * y + 4) 8

/-- Inverse fixed-point cross-channel shear:
    `c = c' + ⌊(k * y + 4) / 8⌋`. -/
def shearInv (k : Int) (y c' : Int) : Int :=
  c' + Int.fdiv (k * y + 4) 8

theorem shear_left_inv (k y c : Int) :
    shearInv k y (shearFwd k y c) = c := by
  unfold shearInv shearFwd
  omega

theorem shear_right_inv (k y c' : Int) :
    shearFwd k y (shearInv k y c') = c' := by
  unfold shearFwd shearInv
  omega

theorem shearFwd_zero_slope (y c : Int) :
    shearFwd 0 y c = c := by
  unfold shearFwd
  simp only [Int.zero_mul, Int.zero_add]
  have h : Int.fdiv 4 8 = 0 := by decide
  rw [h]
  omega

/-- Forward 2-channel subband shear on `Int × Int`: `(y, c) ↦ (y, shearFwd k y c)`. -/
def subbandShearFwd (k : Int) (p : Int × Int) : Int × Int :=
  (p.1, shearFwd k p.1 p.2)

/-- Inverse 2-channel subband shear on `Int × Int`: `(y, c') ↦ (y, shearInv k y c')`. -/
def subbandShearInv (k : Int) (p : Int × Int) : Int × Int :=
  (p.1, shearInv k p.1 p.2)

/-- Left inverse on `Int × Int` for any fixed-point slope `k : Int`. -/
theorem subbandShear_left_inv (k : Int) (p : Int × Int) :
    subbandShearInv k (subbandShearFwd k p) = p := by
  rcases p with ⟨y, c⟩
  unfold subbandShearInv subbandShearFwd
  exact Prod.ext rfl (shear_left_inv k y c)

/-- Right inverse on `Int × Int` for any fixed-point slope `k : Int`. -/
theorem subbandShear_right_inv (k : Int) (p : Int × Int) :
    subbandShearFwd k (subbandShearInv k p) = p := by
  rcases p with ⟨y, c'⟩
  unfold subbandShearFwd subbandShearInv
  exact Prod.ext rfl (shear_right_inv k y c')

/-- Exact two-sided bijectivity of `subbandShearFwd k` on `Int × Int`
    for any fixed-point slope `k : Int`. -/
theorem subbandShear_bijective (k : Int) :
    Bijective (subbandShearFwd k) := by
  constructor
  · intro p₁ p₂ h
    have h' := congrArg (subbandShearInv k) h
    rw [subbandShear_left_inv, subbandShear_left_inv] at h'
    exact h'
  · intro q
    exact ⟨subbandShearInv k q, subbandShear_right_inv k q⟩

/-- Exact two-sided bijectivity of `subbandShearInv k` on `Int × Int`
    for any fixed-point slope `k : Int`. -/
theorem subbandShear_inv_bijective (k : Int) :
    Bijective (subbandShearInv k) := by
  constructor
  · intro p₁ p₂ h
    have h' := congrArg (subbandShearFwd k) h
    rw [subbandShear_right_inv, subbandShear_right_inv] at h'
    exact h'
  · intro q
    exact ⟨subbandShearFwd k q, subbandShear_left_inv k q⟩

/-! ## 4. `max_q` & `Submask64` Prefix-Free Codes and 5-Layer Peeling (`include/quincet.h`) -/

/-- Five symbols of the `max_q` magnitude-depth prefix code (`g_qnc_maxq_lut` in `include/quincet.h`). -/
inductive MaxQSym where
  | layer0    -- max |q| == 2: 0x0 (1 bit)
  | ternary   -- max |q| == 1: 0x1 (2 bits)
  | layer1    -- max |q| == 3: 0x3 (3 bits)
  | layer2    -- max |q| == 4: 0x7 (4 bits)
  | layer3    -- max |q| >= 5: 0xF (4 bits)
  deriving DecidableEq, Repr

def allMaxQSyms : List MaxQSym :=
  [.layer0, .ternary, .layer1, .layer2, .layer3]

def maxQPrefixLens : List Nat := [1, 2, 3, 4, 4]

/-- Concrete LSB-first codewords matching `qnc_encode_q64_bits` / `g_qnc_maxq_lut`. -/
def maxQCodeword : MaxQSym → List Bool
  | .layer0  => [false]
  | .ternary => [true, false]
  | .layer1  => [true, true, false]
  | .layer2  => [true, true, true, false]
  | .layer3  => [true, true, true, true]

def kraftNumerator (maxLen : Nat) : List Nat → Nat
  | [] => 0
  | l :: ls => 2 ^ (maxLen - l) + kraftNumerator maxLen ls

/-- Exact Kraft sum: `1/2 + 1/4 + 1/8 + 2/16 = 16/16 = 1` (complete prefix code). -/
theorem maxQ_kraft_sum : kraftNumerator 4 maxQPrefixLens = 16 := by
  decide

theorem maxQ_kraft_le : kraftNumerator 4 maxQPrefixLens ≤ 2 ^ 4 := by
  decide

theorem maxQ_codeword_lengths :
    allMaxQSyms.map (fun s => (maxQCodeword s).length) = maxQPrefixLens := by
  decide

theorem maxQ_prefix_free (a b : MaxQSym) (hab : a ≠ b) :
    List.isPrefixOf (maxQCodeword a) (maxQCodeword b) = false := by
  cases a <;> cases b <;> first | exact absurd rfl hab | decide

/-- Three modes of `Submask64` for `M_parent >= 8` (`qnc_bw_put_submask64` in `include/quincet.h`). -/
inductive Submask64Mode where
  | raw     -- 0   (1 bit)
  | sparse  -- 0x1 (2 bits: 1, 0)
  | comb8   -- 0x3 (2 bits: 1, 1)
  deriving DecidableEq, Repr

def submask64Codeword : Submask64Mode → List Bool
  | .raw    => [false]
  | .sparse => [true, false]
  | .comb8  => [true, true]

theorem submask64_kraft_sum : kraftNumerator 2 [1, 2, 2] = 4 := by
  decide

theorem submask64_prefix_free (a b : Submask64Mode) (hab : a ≠ b) :
    List.isPrefixOf (submask64Codeword a) (submask64Codeword b) = false := by
  cases a <;> cases b <;> first | exact absurd rfl hab | decide

/-- 5-layer magnitude peeling matching `qnc_encode_q64_bits` (`mask0, m2, m3, m4, m5, qa - 5`). -/
def peel5 (q : Nat) : Bool × Bool × Bool × Bool × Bool × Nat :=
  (decide (q ≥ 1), decide (q ≥ 2), decide (q ≥ 3), decide (q ≥ 4), decide (q ≥ 5), q - 5)

def unpeel5 (p : Bool × Bool × Bool × Bool × Bool × Nat) : Nat :=
  let (m1, m2, m3, m4, m5, tail) := p
  (if m1 then 1 else 0) + (if m2 then 1 else 0) + (if m3 then 1 else 0) +
  (if m4 then 1 else 0) + (if m5 then 1 + tail else 0)

theorem peel5_left_inv (q : Nat) : unpeel5 (peel5 q) = q := by
  unfold unpeel5 peel5
  dsimp only
  by_cases h1 : q ≥ 1 <;> by_cases h2 : q ≥ 2 <;> by_cases h3 : q ≥ 3 <;>
    by_cases h4 : q ≥ 4 <;> by_cases h5 : q ≥ 5 <;> simp [h1, h2, h3, h4, h5] <;> omega

/-! ## Axiom Audit -/

#print axioms maxQ_kraft_sum
#print axioms maxQ_kraft_le
#print axioms maxQ_codeword_lengths
#print axioms maxQ_prefix_free
#print axioms submask64_kraft_sum
#print axioms submask64_prefix_free
#print axioms peel5_left_inv
#print axioms clamp_lower
#print axioms clamp_upper
#print axioms clamp_abs_le
#print axioms clamp_natAbs_le
#print axioms clamp_eq_self
#print axioms clamp_zero
#print axioms clampedQuincunx_left_inv
#print axioms clampedQuincunx_right_inv
#print axioms clampedQuincunx_bijective
#print axioms clampedQuincunx_perturbation_bounds
#print axioms clampedQuincunx_abs_perturbation_le
#print axioms clampedQuincunx_natAbs_perturbation_le
#print axioms centeredCoset_rem_bounds
#print axioms centeredCoset_deadzone
#print axioms centeredCoset_deadzone_iff
#print axioms centeredCoset_deadzone_rem
#print axioms centeredCoset_left_inv
#print axioms centeredCoset_right_inv
#print axioms centeredCoset_bijective
#print axioms shear_left_inv
#print axioms shear_right_inv
#print axioms shearFwd_zero_slope
#print axioms subbandShear_left_inv
#print axioms subbandShear_right_inv
#print axioms subbandShear_bijective
#print axioms subbandShear_inv_bijective

end Quincet.Proofs.Submask64AndQuincunxLift
