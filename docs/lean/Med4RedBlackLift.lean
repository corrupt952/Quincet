import Init

/-!
# Quincet Formal Verification: Nonlinear Med4 Red-Black Lifting & Bit-Mask Peeling
Verified in pure Lean 4 (`import Init` only, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).

1. Nonlinear `Edge-Median4` Red-Black Checkerboard Lifting Bijectivity & Exact Annihilation
   (`median4`, `edgeGateHV`, `edgeMedian4_rbLift_bijective`, `edgeGateHV_rbLift_bijective`,
    `median4_annihilates_step`, `median4_annihilates_ramp`)
2. `BitCascade-64` 3-Layer Hardware Bit-Mask Peeling Bijectivity
   (`peel3`, `unpeel3`, `bitCascade3_inv`, `bitCascade3_zero_tail`, `bitCascade3_right_inv`)
3. Exact Microcanonical L1-Ball Cardinalities
   (`ballL1`, `ballL1_recurrence`, `ballL1_eq_sum`, `quadShellL1_card_129`,
    `octetShellL1_card_145`, `octaShellL1_card_63`)
4. `C(8, M)` Combinadic Support Bijectivity & Bit-Width Savings
   (`binom`, `combRank`, `combUnrank`, `comb8_rank_unrank`,
    `binom8_sum_256`, `comb8_bit_width_bounds`, `comb8_saves_bits`)
-/

namespace Quincet.Proofs.Med4RedBlackLift

def Bijective {α β : Type} (f : α → β) : Prop :=
  (∀ x₁ x₂, f x₁ = f x₂ → x₁ = x₂) ∧ (∀ y, ∃ x, f x = y)

/-! ## 1. Nonlinear `Edge-Median4` Red-Black Checkerboard Lifting & Exact Annihilation -/

/-- Exact integer 4-neighbor median (average of the two middle values with floor rounding). -/
def median4 (a b c d : Int) : Int :=
  Int.fdiv (a + b + c + d - min (min a b) (min c d) - max (max a b) (max c d) + 1) 2

/-- Edge-gated horizontal/vertical predictor falling back to `median4`. -/
def edgeGateHV (tau a b c d : Int) : Int :=
  let dv := Int.natAbs (a - b)
  let dh := Int.natAbs (c - d)
  if (dv : Int) + tau < (dh : Int) then
    Int.fdiv (a + b + 1) 2
  else if (dh : Int) + tau < (dv : Int) then
    Int.fdiv (c + d + 1) 2
  else
    median4 a b c d

private theorem fdiv_two_mul_add_one (v : Int) : Int.fdiv (2 * v + 1) 2 = v := by
  cases v with
  | ofNat n =>
    have h : 2 * Int.ofNat n + 1 = Int.ofNat (2 * n + 1) := by
      simp only [Int.ofNat_eq_natCast]
      omega
    rw [h]
    change Int.ofNat ((2 * n + 1) / 2) = Int.ofNat n
    congr 1
    omega
  | negSucc n =>
    have h : 2 * Int.negSucc n + 1 = Int.negSucc (2 * n) := by
      simp only [Int.negSucc_eq]
      omega
    rw [h]
    change Int.negSucc ((2 * n) / 2) = Int.negSucc n
    congr 1
    omega

/-- Step-edge annihilation: if any 3 of `(a, b, c, d)` equal `v`, `median4 a b c d = v`. -/
theorem median4_annihilates_step (a b c d v : Int)
    (h : (a = v ∧ b = v ∧ c = v) ∨
         (a = v ∧ b = v ∧ d = v) ∨
         (a = v ∧ c = v ∧ d = v) ∨
         (b = v ∧ c = v ∧ d = v)) :
    median4 a b c d = v := by
  unfold median4
  have hsum : a + b + c + d - min (min a b) (min c d) - max (max a b) (max c d) + 1 = 2 * v + 1 := by
    rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩ <;> omega
  rw [hsum]
  exact fdiv_two_mul_add_one v

/-- Zero residual on any 3-of-4 sharp step edge. -/
theorem median4_step_zero_residual (a b c d v : Int)
    (h : (a = v ∧ b = v ∧ c = v) ∨
         (a = v ∧ b = v ∧ d = v) ∨
         (a = v ∧ c = v ∧ d = v) ∨
         (b = v ∧ c = v ∧ d = v)) :
    v - median4 a b c d = 0 := by
  rw [median4_annihilates_step a b c d v h]
  omega

/-- Linear ramp annihilation: on any 2D linear plane `(v - dy, v + dy, v - dx, v + dx)`,
    `median4` recovers `v` with exact zero residual. -/
theorem median4_annihilates_ramp (v dx dy : Int) :
    median4 (v - dy) (v + dy) (v - dx) (v + dx) = v := by
  unfold median4
  have hsum :
      (v - dy) + (v + dy) + (v - dx) + (v + dx)
      - min (min (v - dy) (v + dy)) (min (v - dx) (v + dx))
      - max (max (v - dy) (v + dy)) (max (v - dx) (v + dx)) + 1 = 2 * v + 1 := by
    omega
  rw [hsum]
  exact fdiv_two_mul_add_one v

/-- Zero residual on any 2D linear ramp. -/
theorem median4_ramp_zero_residual (v dx dy : Int) :
    v - median4 (v - dy) (v + dy) (v - dx) (v + dx) = 0 := by
  rw [median4_annihilates_ramp v dx dy]
  omega

/-- Edge-gated predictor also annihilates any 2D linear ramp (since all 3 branches equal `v`). -/
theorem edgeGateHV_annihilates_ramp (tau v dx dy : Int) :
    edgeGateHV tau (v - dy) (v + dy) (v - dx) (v + dx) = v := by
  unfold edgeGateHV
  dsimp only
  split
  · have h1 : (v - dy) + (v + dy) + 1 = 2 * v + 1 := by omega
    rw [h1]
    exact fdiv_two_mul_add_one v
  · split
    · have h2 : (v - dx) + (v + dx) + 1 = 2 * v + 1 := by omega
      rw [h2]
      exact fdiv_two_mul_add_one v
    · exact median4_annihilates_ramp v dx dy

/-- Red-Black checkerboard lifting forward transform on `(R, B)` grids:
    predicts `B` from `R` using 4-neighbor kernel `K`, then updates `R` from `B'` via `U`. -/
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

/-- Two-sided bijectivity of Red-Black checkerboard lifting with nonlinear `median4`. -/
theorem edgeMedian4_rbLift_bijective {α β : Type}
    (nbhd : β → α × α × α × α)
    (U : (β → Int) → α → Int) :
    Bijective (rbLiftFwd nbhd median4 U) :=
  rbLift_bijective nbhd median4 U

/-- Two-sided bijectivity of Red-Black checkerboard lifting with edge-gated `edgeGateHV`. -/
theorem edgeGateHV_rbLift_bijective {α β : Type}
    (tau : Int)
    (nbhd : β → α × α × α × α)
    (U : (β → Int) → α → Int) :
    Bijective (rbLiftFwd nbhd (edgeGateHV tau) U) :=
  rbLift_bijective nbhd (edgeGateHV tau) U

/-! ## 2. `BitCascade-64` 3-Layer Hardware Bit-Mask Peeling Bijectivity -/

/-- 3-layer hardware bit-mask peeling: emits 3 monotone presence bits plus tail `q - 3`. -/
def peel3 (q : Nat) : Bool × Bool × Bool × Nat :=
  (decide (q ≥ 1), decide (q ≥ 2), decide (q ≥ 3), q - 3)

/-- 3-layer inverse unpeeling from `(m1, m2, m3, tail)`. -/
def unpeel3 (m1 m2 m3 : Bool) (tail : Nat) : Nat :=
  (if m1 then 1 else 0) + (if m2 then 1 else 0) + (if m3 then 1 + tail else 0)

/-- Tuple wrapper for `unpeel3`. -/
def unpeel3Tuple (p : Bool × Bool × Bool × Nat) : Nat :=
  unpeel3 p.1 p.2.1 p.2.2.1 p.2.2.2

/-- Exact round-trip invertibility `unpeel3 (peel3 q) = q` for ALL `q : Nat`. -/
theorem bitCascade3_inv (q : Nat) :
    unpeel3Tuple (peel3 q) = q := by
  unfold unpeel3Tuple unpeel3 peel3
  dsimp only
  by_cases h1 : q ≥ 1 <;> by_cases h2 : q ≥ 2 <;> by_cases h3 : q ≥ 3 <;> simp [h1, h2, h3] <;> omega

/-- Zero tail cost for all `q ∈ {0, 1, 2}`. -/
theorem bitCascade3_zero_tail (q : Nat) (hq : q < 3) :
    (peel3 q).2.2.2 = 0 := by
  unfold peel3
  dsimp only
  omega

/-- Valid monotone mask invariant for `BitCascade-64` tuples. -/
def Peel3Valid (p : Bool × Bool × Bool × Nat) : Prop :=
  (p.2.2.1 = true → p.2.1 = true) ∧
  (p.2.1 = true → p.1 = true) ∧
  (p.2.2.1 = false → p.2.2.2 = 0)

theorem peel3_valid (q : Nat) : Peel3Valid (peel3 q) := by
  unfold Peel3Valid peel3
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro h; simp at h ⊢; omega
  · intro h; simp at h ⊢; omega
  · intro h; simp at h; omega

/-- Right inverse on all valid monotone `BitCascade-64` tuples. -/
theorem bitCascade3_right_inv (p : Bool × Bool × Bool × Nat) (hv : Peel3Valid p) :
    peel3 (unpeel3Tuple p) = p := by
  rcases p with ⟨m1, m2, m3, tail⟩
  rcases hv with ⟨h32, h21, h3t⟩
  unfold peel3 unpeel3Tuple unpeel3
  cases m1 <;> cases m2 <;> cases m3 <;> simp_all <;> omega

/-! ## 3. Exact Microcanonical L1-Ball Cardinalities -/

/-- Structurally recursive row step for the exact Delannoy / L1-ball recurrence. -/
def ballL1Row (prev : Nat → Nat) : Nat → Nat
  | 0 => 1
  | r + 1 => prev (r + 1) + ballL1Row prev r + prev r

/-- Exact Delannoy recurrence for `B(n, r) = |{v ∈ ℤ^n : ‖v‖₁ ≤ r}|`. -/
def ballL1 : Nat → Nat → Nat
  | 0 => fun _ => 1
  | n + 1 => ballL1Row (ballL1 n)

theorem ballL1_zero_right (n : Nat) : ballL1 n 0 = 1 := by
  cases n <;> rfl

theorem ballL1_recurrence (n r : Nat) :
    ballL1 (n + 1) (r + 1) = ballL1 n (r + 1) + ballL1 (n + 1) r + ballL1 n r :=
  rfl

/-- Direct coordinate-sum helper `∑_{j=0}^{r-1} B(n, j)`. -/
def sumBallL1 (n : Nat) : Nat → Nat
  | 0 => 0
  | r + 1 => ballL1 n r + sumBallL1 n r

/-- Formal proof that the Delannoy recurrence `ballL1 (n + 1) r` equals the exact
    microcanonical coordinate-sum `ballL1 n r + 2 * ∑_{j=0}^{r-1} ballL1 n j`. -/
theorem ballL1_eq_sum (n r : Nat) :
    ballL1 (n + 1) r = ballL1 n r + 2 * sumBallL1 n r := by
  induction r with
  | zero =>
    rw [ballL1_zero_right, ballL1_zero_right]
    rfl
  | succ r ih =>
    rw [ballL1_recurrence]
    simp only [sumBallL1]
    omega

/-- `QuadShell-2x2`: `|{v ∈ ℤ^4 : ‖v‖₁ ≤ 3}| = 129` (fits in 1 byte with 127 opcodes to spare). -/
theorem quadShellL1_card_129 : ballL1 4 3 = 129 := by
  decide

/-- `QuadShell-2x2` spare opcode budget in 1 byte (`256 - 129 = 127`). -/
theorem quadShellL1_byte_headroom : ballL1 4 3 + 127 = 256 := by
  decide

/-- `OctetShell-8`: `|{v ∈ ℤ^8 : ‖v‖₁ ≤ 2}| = 145` (encodes 8 pixels in 1 byte!). -/
theorem octetShellL1_card_145 : ballL1 8 2 = 145 := by
  decide

/-- `OctetShell-8` fits in 1 byte with 111 opcodes to spare. -/
theorem octetShellL1_fits_byte : ballL1 8 2 ≤ 256 ∧ ballL1 8 2 + 111 = 256 := by
  decide

/-- `OctaShell-3ch`: `|{v ∈ ℤ^3 : ‖v‖₁ ≤ 3}| = 63` (fits in 6 bits!). -/
theorem octaShellL1_card_63 : ballL1 3 3 = 63 := by
  decide

/-! ## 4. `C(8, M)` Combinadic Support Bijectivity & Bit-Width Savings -/

/-- Exact binomial coefficient `C(n, k)` via Pascal's recurrence. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_gt_zero {n k : Nat} (h : n < k) : binom n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k' => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k' =>
      simp only [binom]
      rw [ih (by omega), ih (by omega)]

/-- Exact 8-bit support partition: `∑_{k=0}^{8} C(8, k) = 256`. -/
theorem binom8_sum_256 :
    binom 8 0 + binom 8 1 + binom 8 2 + binom 8 3 + binom 8 4 +
    binom 8 5 + binom 8 6 + binom 8 7 + binom 8 8 = 256 := by
  decide

/-- Exact bit-width upper bounds for `C(8, M)` (`M = 1, 2, 3, 4`). -/
theorem comb8_bit_width_bounds :
    (binom 8 1 = 8 ∧ binom 8 1 ≤ 2 ^ 3) ∧
    (binom 8 2 = 28 ∧ binom 8 2 ≤ 2 ^ 5) ∧
    (binom 8 3 = 56 ∧ binom 8 3 ≤ 2 ^ 6) ∧
    (binom 8 4 = 70 ∧ binom 8 4 ≤ 2 ^ 7) := by
  decide

/-- Exact bit savings: `C(8, M) ≤ 2^6` for all `M ≤ 8` with `M ≠ 4`,
    and `C(8, 4) ≤ 2^7` (saving 1 bit even at the worst-case `M = 4`). -/
theorem comb8_saves_bits (M : Nat) (hM : M ≤ 8) :
    (M ≠ 4 → binom 8 M ≤ 2 ^ 6) ∧ binom 8 M ≤ 2 ^ 7 := by
  have hcases : M = 0 ∨ M = 1 ∨ M = 2 ∨ M = 3 ∨ M = 4 ∨ M = 5 ∨ M = 6 ∨ M = 7 ∨ M = 8 := by omega
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-- Number of set bits in the lowest `n` bits of `mask`. -/
def popcount : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, mask => (mask % 2) + popcount n (mask / 2)

/-- Combinadic ranking of an `n`-bit mask with `k` set bits into `[0, C(n, k))`. -/
def combRank : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, k, mask =>
    if mask % 2 == 0 then
      combRank n k (mask / 2)
    else
      binom n k + combRank n (k - 1) (mask / 2)

/-- Combinadic unranking of `r ∈ [0, C(n, k))` back into an `n`-bit mask with `k` set bits. -/
def combUnrank : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, k, r =>
    if r < binom n k then
      2 * combUnrank n k r
    else
      2 * combUnrank n (k - 1) (r - binom n k) + 1

theorem combRank_lt (n k mask : Nat)
    (hbound : mask < 2 ^ n) (hpop : popcount n mask = k) :
    combRank n k mask < binom n k := by
  induction n generalizing k mask with
  | zero =>
    simp only [popcount] at hpop
    subst hpop
    simp [combRank, binom]
  | succ n ih =>
    simp only [popcount] at hpop
    simp only [combRank]
    have hdiv : mask / 2 < 2 ^ n := by
      have : 2 ^ (n + 1) = 2 * 2 ^ n := by
        rw [Nat.pow_succ, Nat.mul_comm]
      omega
    by_cases hbit : mask % 2 = 0
    · simp only [hbit, beq_self_eq_true, ↓reduceIte]
      have hpop' : popcount n (mask / 2) = k := by omega
      have hlt := ih k (mask / 2) hdiv hpop'
      cases k with
      | zero =>
        simp [binom] at hlt ⊢
        omega
      | succ k' =>
        simp only [binom]
        omega
    · have hbit1 : mask % 2 = 1 := by omega
      have hbeq : (mask % 2 == 0) = false := by simp [hbit1]
      rw [hbeq]
      simp only [Bool.false_eq_true, ↓reduceIte]
      cases k with
      | zero => omega
      | succ k' =>
        have hpop' : popcount n (mask / 2) = k' := by omega
        have hlt := ih k' (mask / 2) hdiv hpop'
        simp only [Nat.add_sub_cancel, binom]
        omega

theorem combUnrank_bound_pop (n k r : Nat) (hr : r < binom n k) :
    combUnrank n k r < 2 ^ n ∧ popcount n (combUnrank n k r) = k := by
  induction n generalizing k r with
  | zero =>
    cases k with
    | zero => simp [combUnrank, popcount]
    | succ k' => simp [binom] at hr
  | succ n ih =>
    simp only [combUnrank]
    have hpow : 2 ^ (n + 1) = 2 * 2 ^ n := by
      rw [Nat.pow_succ, Nat.mul_comm]
    split
    · rename_i hlt
      rcases ih k r hlt with ⟨hb, hp⟩
      constructor
      · omega
      · simp only [popcount]
        have hmod : (2 * combUnrank n k r) % 2 = 0 := by omega
        have hdiv : (2 * combUnrank n k r) / 2 = combUnrank n k r := by omega
        rw [hmod, hdiv, hp]
        omega
    · rename_i hge
      cases k with
      | zero =>
        simp [binom] at hr hge
        omega
      | succ k' =>
        simp only [binom] at hr
        have hr' : r - binom n (k' + 1) < binom n k' := by omega
        rcases ih k' (r - binom n (k' + 1)) hr' with ⟨hb, hp⟩
        simp only [Nat.add_sub_cancel]
        constructor
        · omega
        · simp only [popcount]
          have hmod : (2 * combUnrank n k' (r - binom n (k' + 1)) + 1) % 2 = 1 := by omega
          have hdiv : (2 * combUnrank n k' (r - binom n (k' + 1)) + 1) / 2 =
              combUnrank n k' (r - binom n (k' + 1)) := by omega
          rw [hmod, hdiv, hp]
          omega

/-- General combinadic right-inverse: `combRank n k (combUnrank n k r) = r` for all `r < C(n, k)`. -/
theorem combRank_unrank (n k r : Nat) (hr : r < binom n k) :
    combRank n k (combUnrank n k r) = r := by
  induction n generalizing k r with
  | zero =>
    cases k with
    | zero =>
      simp [binom] at hr
      simp [combRank]
      omega
    | succ k' =>
      simp [binom] at hr
  | succ n ih =>
    simp only [combUnrank]
    split
    · rename_i hlt
      simp only [combRank]
      have hmod : (2 * combUnrank n k r) % 2 = 0 := by omega
      have hdiv : (2 * combUnrank n k r) / 2 = combUnrank n k r := by omega
      rw [hmod]
      simp only [beq_self_eq_true, ↓reduceIte, hdiv]
      exact ih k r hlt
    · rename_i hge
      cases k with
      | zero =>
        simp [binom] at hr hge
        omega
      | succ k' =>
        simp only [binom] at hr
        have hr' : r - binom n (k' + 1) < binom n k' := by omega
        simp only [combRank, Nat.add_sub_cancel]
        have hmod : (2 * combUnrank n k' (r - binom n (k' + 1)) + 1) % 2 = 1 := by omega
        have hdiv : (2 * combUnrank n k' (r - binom n (k' + 1)) + 1) / 2 =
            combUnrank n k' (r - binom n (k' + 1)) := by omega
        rw [hmod]
        simp only [beq_iff_eq, Nat.one_ne_zero, ↓reduceIte, hdiv]
        rw [ih k' (r - binom n (k' + 1)) hr']
        omega

/-- General combinadic left-inverse: `combUnrank n k (combRank n k mask) = mask`
    for every `n`-bit mask of popcount `k`. -/
theorem combUnrank_rank (n k mask : Nat)
    (hbound : mask < 2 ^ n) (hpop : popcount n mask = k) :
    combUnrank n k (combRank n k mask) = mask := by
  induction n generalizing k mask with
  | zero =>
    simp at hbound
    simp [combUnrank, hbound]
  | succ n ih =>
    have hpow : 2 ^ (n + 1) = 2 * 2 ^ n := by
      rw [Nat.pow_succ, Nat.mul_comm]
    have hdiv : mask / 2 < 2 ^ n := by omega
    simp only [popcount] at hpop
    simp only [combRank]
    by_cases hbit : mask % 2 = 0
    · simp only [hbit, beq_self_eq_true, ↓reduceIte]
      have hpop' : popcount n (mask / 2) = k := by omega
      have hlt : combRank n k (mask / 2) < binom n k := combRank_lt n k (mask / 2) hdiv hpop'
      simp only [combUnrank, hlt, ↓reduceIte]
      rw [ih k (mask / 2) hdiv hpop']
      omega
    · have hbit1 : mask % 2 = 1 := by omega
      have hbeq : (mask % 2 == 0) = false := by simp [hbit1]
      rw [hbeq]
      simp only [Bool.false_eq_true, ↓reduceIte]
      cases k with
      | zero => omega
      | succ k' =>
        have hpop' : popcount n (mask / 2) = k' := by omega
        simp only [combUnrank, Nat.add_sub_cancel]
        have hnotlt : ¬ (binom n (k' + 1) + combRank n k' (mask / 2) < binom n (k' + 1)) := by omega
        simp only [hnotlt, ↓reduceIte]
        have hsub : binom n (k' + 1) + combRank n k' (mask / 2) - binom n (k' + 1) =
            combRank n k' (mask / 2) := by omega
        rw [hsub, ih k' (mask / 2) hdiv hpop']
        omega

/-- `C(8, M)` Combinadic Support Bijectivity (unrank-after-rank & rank-after-unrank). -/
theorem comb8_rank_unrank (M : Nat) :
    (∀ r, r < binom 8 M → combRank 8 M (combUnrank 8 M r) = r) ∧
    (∀ mask, mask < 256 → popcount 8 mask = M → combUnrank 8 M (combRank 8 M mask) = mask) := by
  constructor
  · intro r hr
    exact combRank_unrank 8 M r hr
  · intro mask hbound hpop
    exact combUnrank_rank 8 M mask hbound hpop

/-! ### Ascending-Order (`quincet_init`) `C(8, M)` Ranking (MSB-first, Exact C Match) -/

/-- MSB-first (ascending integer order) combinadic rank of an `n`-bit mask with `k` set bits,
    matching `for (int m = 0; m < 256; m++) r = cnt[popcount(m)]++;` in `quincet_init`
    (`include/quincet.h`). -/
def combRankAsc : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, k, mask =>
    if mask < 2 ^ n then
      combRankAsc n k mask
    else
      binom n k + combRankAsc n (k - 1) (mask - 2 ^ n)

/-- Exact inverse of `combRankAsc`: unranks `r ∈ [0, C(n, k))` in ascending integer order. -/
def combUnrankAsc : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n + 1, k, r =>
    if r < binom n k then
      combUnrankAsc n k r
    else
      2 ^ n + combUnrankAsc n (k - 1) (r - binom n k)

/-- 1-pass ascending scan matching `quincet_init`: verifies for every `m ∈ [0, 256)` that
    `combRankAsc 8 p m` equals the running counter `cnt[p]`, `r < C(8, p)`, and `combUnrankAsc 8 p r = m`. -/
def checkComb8AscFrom (m : Nat) (cnt : Nat → Nat) : Nat → Bool
  | 0 => true
  | rem + 1 =>
    let p := popcount 8 m
    let r := combRankAsc 8 p m
    let ok := decide (r = cnt p) && decide (r < binom 8 p) && decide (combUnrankAsc 8 p r = m)
    ok && checkComb8AscFrom (m + 1) (fun q => if q == p then cnt q + 1 else cnt q) rem

/-- Exhaustive verification over all 256 bytes: `combRankAsc 8 p m` equals `cnt[p]++` in `quincet_init`,
    and `combUnrankAsc` is its exact two-sided inverse. -/
theorem comb8_asc_matches_quincet_init :
    checkComb8AscFrom 0 (fun _ => 0) 256 = true := by
  decide +kernel

/-! ## Axiom Audit -/

#print axioms comb8_asc_matches_quincet_init

#print axioms median4_annihilates_step
#print axioms median4_step_zero_residual
#print axioms median4_annihilates_ramp
#print axioms median4_ramp_zero_residual
#print axioms edgeGateHV_annihilates_ramp
#print axioms rbLift_left_inv
#print axioms rbLift_right_inv
#print axioms edgeMedian4_rbLift_bijective
#print axioms edgeGateHV_rbLift_bijective
#print axioms bitCascade3_inv
#print axioms bitCascade3_zero_tail
#print axioms peel3_valid
#print axioms bitCascade3_right_inv
#print axioms ballL1_recurrence
#print axioms ballL1_eq_sum
#print axioms quadShellL1_card_129
#print axioms quadShellL1_byte_headroom
#print axioms octetShellL1_card_145
#print axioms octetShellL1_fits_byte
#print axioms octaShellL1_card_63
#print axioms binom8_sum_256
#print axioms comb8_bit_width_bounds
#print axioms comb8_saves_bits
#print axioms combRank_lt
#print axioms combUnrank_bound_pop
#print axioms combRank_unrank
#print axioms combUnrank_rank
#print axioms comb8_rank_unrank

end Quincet.Proofs.Med4RedBlackLift
