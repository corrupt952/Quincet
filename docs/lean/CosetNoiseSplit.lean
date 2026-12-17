import Init

/-!
# Quincet Formal Verification: Centered Coset Noise-Floor Split & Red-Black Lifting

Formally verified in Lean 4.36.0 (zero `sorry`, `import Init` only):
1. Exact two-sided bijectivity and canonical residue bounds of block-adaptive
   centered coset splitting (`centeredDivMod` / `centeredReconstruct`) for
   the short exact sequence `0 → 2^k ℤ → ℤ → ℤ/2^kℤ → 0`.
2. Exact two-sided bijectivity of two-phase red-black (checkerboard) reversible
   denoising lifting as a conditional group action for *arbitrary* (possibly
   nonlinear, edge-preserving) denoiser `f` and update `g`.
-/

namespace Quincet.Proofs.CosetNoiseSplit

/-! ## 1. Centered Coset Split (`ℤ ≃ ℤ × [-2^(k-1), 2^(k-1))`) -/

def modPow2 (k : Nat) : Int := (2 ^ k : Nat)
def halfPow2 (k : Nat) : Int := (2 ^ (k - 1) : Nat)

theorem modPow2_pos (k : Nat) : 0 < modPow2 k := by
  unfold modPow2
  have h : 0 < 2 ^ k := Nat.pow_pos (by decide)
  omega

theorem modPow2_eq_two_mul_half {k : Nat} (hk : 1 ≤ k) :
    modPow2 k = 2 * halfPow2 k := by
  unfold modPow2 halfPow2
  have h1 : k = (k - 1) + 1 := (Nat.sub_add_cancel hk).symm
  have h2 : (2 : Nat) ^ k = 2 * 2 ^ (k - 1) := by
    conv => lhs; rw [h1]
    rw [Nat.pow_succ, Nat.mul_comm]
  exact_mod_cast h2

/-- Forward centered coset split: maps `x ∈ ℤ` to `(q, r)` with `x = q * 2^k + r`. -/
def centeredDivMod (k : Nat) (x : Int) : Int × Int :=
  if k = 0 then
    (x, 0)
  else
    let m := modPow2 k
    let half := halfPow2 k
    let shifted := x + half
    (shifted / m, shifted % m - half)

/-- Inverse centered coset reconstruction: maps `(q, r)` back to `q * 2^k + r`. -/
def centeredReconstruct (k : Nat) (qr : Int × Int) : Int :=
  if k = 0 then
    qr.1
  else
    qr.1 * modPow2 k + qr.2

/-- Exact lossless round-trip: `centeredReconstruct k (centeredDivMod k x) = x`. -/
theorem centered_reconstruct_divmod (k : Nat) (x : Int) :
    centeredReconstruct k (centeredDivMod k x) = x := by
  unfold centeredDivMod centeredReconstruct
  split
  · rfl
  · dsimp only
    have hdiv := Int.ediv_mul_add_emod (x + halfPow2 k) (modPow2 k)
    have hcomm : (x + halfPow2 k) / modPow2 k * modPow2 k =
                 modPow2 k * ((x + halfPow2 k) / modPow2 k) := Int.mul_comm _ _
    omega

/-- Canonical centered residue bounds: for `k ≥ 1`, `-2^(k-1) ≤ r < 2^(k-1)`. -/
theorem centered_residue_bounds {k : Nat} (hk : 1 ≤ k) (x : Int) :
    -(halfPow2 k) ≤ (centeredDivMod k x).2 ∧ (centeredDivMod k x).2 < halfPow2 k := by
  have hk0 : k ≠ 0 := by omega
  unfold centeredDivMod
  simp only [hk0, ↓reduceIte]
  have hm_pos : 0 < modPow2 k := modPow2_pos k
  have hm_ne : modPow2 k ≠ 0 := Int.ne_of_gt hm_pos
  have hlo : 0 ≤ (x + halfPow2 k) % (modPow2 k) := Int.emod_nonneg _ hm_ne
  have hhi : (x + halfPow2 k) % (modPow2 k) < modPow2 k := Int.emod_lt_of_pos _ hm_pos
  have h2 : modPow2 k = 2 * halfPow2 k := modPow2_eq_two_mul_half hk
  omega

/-- Reverse bijection: any `(q, r)` with canonical residue `r` round-trips identically. -/
theorem centered_divmod_reconstruct {k : Nat} (q r : Int)
    (hcanon : (k = 0 ∧ r = 0) ∨ (1 ≤ k ∧ -(halfPow2 k) ≤ r ∧ r < halfPow2 k)) :
    centeredDivMod k (centeredReconstruct k (q, r)) = (q, r) := by
  rcases hcanon with ⟨rfl, rfl⟩ | ⟨hk, hlo, hhi⟩
  · simp [centeredDivMod, centeredReconstruct]
  · have hk0 : k ≠ 0 := by omega
    unfold centeredDivMod centeredReconstruct
    simp only [hk0, ↓reduceIte]
    have hm_pos : 0 < modPow2 k := modPow2_pos k
    have h2 : modPow2 k = 2 * halfPow2 k := modPow2_eq_two_mul_half hk
    have hr0 : 0 ≤ r + halfPow2 k := by omega
    have hr1 : r + halfPow2 k < modPow2 k := by omega
    have hshift : q * modPow2 k + r + halfPow2 k = (r + halfPow2 k) + modPow2 k * q := by
      have hcomm : q * modPow2 k = modPow2 k * q := Int.mul_comm _ _
      omega
    rw [hshift]
    have hdiv : ((r + halfPow2 k) + modPow2 k * q) / (modPow2 k) = q := by
      rw [Int.add_mul_ediv_left _ _ (Int.ne_of_gt hm_pos)]
      rw [Int.ediv_eq_zero_of_lt hr0 hr1]
      omega
    have hmod : ((r + halfPow2 k) + modPow2 k * q) % (modPow2 k) = r + halfPow2 k := by
      rw [Int.add_mul_emod_self_left]
      exact Int.emod_eq_of_lt hr0 hr1
    rw [hdiv, hmod]
    ext <;> omega

/-! ## 2. Two-Phase Red-Black Reversible Denoising Lifting (Conditional Group Action) -/

/-- Forward bipartite lifting with arbitrary (possibly nonlinear) predictor `f` and update `g`. -/
def rbLiftFwd {α β : Type}
    (f : (α → Int) → (β → Int))
    (g : (β → Int) → (α → Int))
    (s : (α → Int) × (β → Int)) : (α → Int) × (β → Int) :=
  let b' := fun j => s.2 j - f s.1 j
  let a' := fun i => s.1 i + g b' i
  (a', b')

/-- Inverse bipartite lifting: undoes update then prediction in exact reverse order. -/
def rbLiftInv {α β : Type}
    (f : (α → Int) → (β → Int))
    (g : (β → Int) → (α → Int))
    (s : (α → Int) × (β → Int)) : (α → Int) × (β → Int) :=
  let a := fun i => s.1 i - g s.2 i
  let b := fun j => s.2 j + f a j
  (a, b)

/-- Left inverse: `rbLiftInv f g (rbLiftFwd f g s) = s` for all `f, g, s`. -/
theorem rbLift_inv_fwd {α β : Type}
    (f : (α → Int) → (β → Int))
    (g : (β → Int) → (α → Int))
    (s : (α → Int) × (β → Int)) :
    rbLiftInv f g (rbLiftFwd f g s) = s := by
  cases s with
  | mk a b =>
    unfold rbLiftFwd rbLiftInv
    dsimp only
    have ha : (fun i => a i + g (fun j => b j - f a j) i - g (fun j => b j - f a j) i) = a := by
      funext i; omega
    rw [ha]
    have hb : (fun j => b j - f a j + f a j) = b := by
      funext j; omega
    rw [hb]

/-- Right inverse: `rbLiftFwd f g (rbLiftInv f g s) = s` for all `f, g, s`. -/
theorem rbLift_fwd_inv {α β : Type}
    (f : (α → Int) → (β → Int))
    (g : (β → Int) → (α → Int))
    (s : (α → Int) × (β → Int)) :
    rbLiftFwd f g (rbLiftInv f g s) = s := by
  cases s with
  | mk a' b' =>
    unfold rbLiftFwd rbLiftInv
    dsimp only
    have hb : (fun j => b' j + f (fun i => a' i - g b' i) j - f (fun i => a' i - g b' i) j) = b' := by
      funext j; omega
    rw [hb]
    have ha : (fun i => a' i - g b' i + g b' i) = a' := by
      funext i; omega
    rw [ha]

end Quincet.Proofs.CosetNoiseSplit

/-! ## 3. Axiom Audit (`#print axioms`) -/

#print axioms Quincet.Proofs.CosetNoiseSplit.centered_reconstruct_divmod
#print axioms Quincet.Proofs.CosetNoiseSplit.centered_residue_bounds
#print axioms Quincet.Proofs.CosetNoiseSplit.centered_divmod_reconstruct
#print axioms Quincet.Proofs.CosetNoiseSplit.rbLift_inv_fwd
#print axioms Quincet.Proofs.CosetNoiseSplit.rbLift_fwd_inv
