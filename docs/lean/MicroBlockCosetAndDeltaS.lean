import Init

/-!
# Quincet Formal Verification: 4x4 Micro-Block Coset Split, Delta-s & Exact ediv3 Identity
Verified in pure Lean 4 (`import Init` only, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).

1. 16-Element (4×4) Micro-Block Coset Split + All-Zero Skip Bijectivity
   (`Block16`, `isAllZero16`, `Coset16Encoded`, `encode16`, `decode16`, `ValidCoset16`,
    `coset16_rem_bounds`, `coset16_left_inv`, `coset16_right_inv`, `coset16_bijective`,
    `coset16_adaptive_left_inv`)
2. Neighbor-Delta `Δs` Scale Predictor Bijectivity & Prefix-Free Kraft Inequality
   (`DeltaSSym`, `deltaSPrefixLens`, `deltaSCodeword`, `kraftNumerator`,
    `deltaS_kraft_sum`, `deltaS_kraft_le`, `deltaS_codeword_lengths`, `deltaS_prefix_free`,
    `deltaSEncodeSeq`, `deltaSDecodeSeq`, `deltaS_seq_left_inv`, `deltaS_seq_right_inv`,
    `deltaS_seq_bijective`)
3. Exact `YCoCg-3` `ediv3` Multiply-Shift Identity & Bijectivity (`include/quincet.h`)
   (`ediv3MulShift`, `ediv3MulShiftU16`, `ediv3_mul_shift_eq_wide`, `ediv3_mul_shift_eq`,
    `ediv3_mul_shift_u16_eq`, `ycocg3Fwd`, `ycocg3Inv`, `ycocg3Fdiv3Fwd`,
    `ycocg3_left_inv`, `ycocg3_right_inv`, `ycocg3_exact_bijective`,
    `ycocg3_matches_fdiv3`, `ycocg3_rgb8_matches_fdiv3`, `ycocg3_rgb10_matches_fdiv3`)
-/

namespace Quincet.Proofs.MicroBlockCosetAndDeltaS

def Bijective {α β : Type} (f : α → β) : Prop :=
  (∀ x₁ x₂, f x₁ = f x₂ → x₁ = x₂) ∧ (∀ y, ∃ x, f x = y)

/-! ## 1. 16-Element (4×4) Micro-Block Coset Split + All-Zero Skip Bijectivity -/

/-- A 16-element (4×4) integer micro-block. -/
abbrev Block16 := Fin 16 → Int

/-- All-zero skip predicate for a 4×4 micro-block. -/
def isAllZero16 (blk : Block16) : Bool :=
  (List.finRange 16).all (fun i => blk i == 0)

theorem isAllZero16_eq_true_iff (blk : Block16) :
    isAllZero16 blk = true ↔ ∀ i : Fin 16, blk i = 0 := by
  unfold isAllZero16
  rw [List.all_eq_true]
  constructor
  · intro h i
    have hi := h i (List.mem_finRange i)
    exact beq_iff_eq.mp hi
  · intro h i _
    exact beq_iff_eq.mpr (h i)

theorem isAllZero16_eq_false_iff (blk : Block16) :
    isAllZero16 blk = false ↔ ∃ i : Fin 16, blk i ≠ 0 := by
  constructor
  · intro h
    unfold isAllZero16 at h
    rw [List.all_eq_false] at h
    rcases h with ⟨i, _, hi⟩
    refine ⟨i, ?_⟩
    intro h0
    rw [h0] at hi
    simp at hi
  · intro ⟨i, hi⟩
    cases h : isAllZero16 blk
    · rfl
    · exfalso
      exact hi ((isAllZero16_eq_true_iff blk).mp h i)

/-- Encoded representation of a 16-element micro-block with all-zero skip flag,
    scale `s`, 16 coset quotients `q`, and 16 coset remainders `r`. -/
structure Coset16Encoded where
  isZero : Bool
  s : Nat
  q : Fin 16 → Int
  r : Fin 16 → Int

theorem pow2_pos_int (s : Nat) : (0 : Int) < ((2 ^ s : Nat) : Int) := by
  have h : 0 < 2 ^ s := Nat.pow_pos (by decide : 0 < 2)
  omega

theorem fdiv_eq_div_pos (x d : Int) (hd : 0 < d) : Int.fdiv x d = x / d :=
  Int.fdiv_eq_ediv_of_nonneg x (Int.le_of_lt hd)

theorem fmod_eq_mod_pos (x d : Int) (hd : 0 < d) : Int.fmod x d = x % d :=
  Int.fmod_eq_emod_of_nonneg x (Int.le_of_lt hd)

theorem fdiv_mul_add_fmod_pos (x d : Int) (hd : 0 < d) :
    Int.fdiv x d * d + Int.fmod x d = x := by
  rw [fdiv_eq_div_pos x d hd, fmod_eq_mod_pos x d hd, Int.mul_comm]
  exact Int.mul_ediv_add_emod x d

theorem fdiv_mul_add_eq (q r d : Int) (hr0 : 0 ≤ r) (hrd : r < d) :
    Int.fdiv (q * d + r) d = q := by
  have hd : 0 < d := Int.lt_of_le_of_lt hr0 hrd
  rw [fdiv_eq_div_pos _ d hd]
  have h1 : q * d + r = r + d * q := by rw [Int.add_comm, Int.mul_comm]
  rw [h1, Int.add_mul_ediv_left r q (Int.ne_of_gt hd), Int.ediv_eq_zero_of_lt hr0 hrd]
  omega

theorem fmod_mul_add_eq (q r d : Int) (hr0 : 0 ≤ r) (hrd : r < d) :
    Int.fmod (q * d + r) d = r := by
  have hd : 0 < d := Int.lt_of_le_of_lt hr0 hrd
  rw [fmod_eq_mod_pos _ d hd]
  have h1 : q * d + r = r + d * q := by rw [Int.add_comm, Int.mul_comm]
  rw [h1, Int.add_mul_emod_self_left, Int.emod_eq_of_lt hr0 hrd]

/-- Forward 16-element micro-block coset split with all-zero skip. -/
def encode16 (s : Nat) (blk : Block16) : Coset16Encoded :=
  if isAllZero16 blk then
    { isZero := true, s := 0, q := fun _ => 0, r := fun _ => 0 }
  else
    let d : Int := ((2 ^ s : Nat) : Int)
    { isZero := false
      s := s
      q := fun i => Int.fdiv (blk i) d
      r := fun i => Int.fmod (blk i) d }

/-- Inverse 16-element micro-block coset reconstruction. -/
def decode16 (c : Coset16Encoded) : Block16 :=
  if c.isZero then
    fun _ => 0
  else
    let d : Int := ((2 ^ c.s : Nat) : Int)
    fun i => c.q i * d + c.r i

/-- Canonical validity invariant for an encoded 16-element coset block at scale `s`. -/
def ValidCoset16 (s : Nat) (c : Coset16Encoded) : Prop :=
  if c.isZero then
    c.s = 0 ∧ (∀ i : Fin 16, c.q i = 0) ∧ (∀ i : Fin 16, c.r i = 0)
  else
    let d : Int := ((2 ^ s : Nat) : Int)
    c.s = s ∧
    (∀ i : Fin 16, 0 ≤ c.r i ∧ c.r i < d) ∧
    (∃ i : Fin 16, c.q i * d + c.r i ≠ 0)

theorem coset16_rem_bounds (s : Nat) (blk : Block16) (i : Fin 16) :
    0 ≤ (encode16 s blk).r i ∧ (encode16 s blk).r i < ((2 ^ (encode16 s blk).s : Nat) : Int) := by
  unfold encode16
  split
  · simp
  · dsimp only
    have hd : 0 < ((2 ^ s : Nat) : Int) := pow2_pos_int s
    rw [fmod_eq_mod_pos _ _ hd]
    exact ⟨Int.emod_nonneg _ (Int.ne_of_gt hd), Int.emod_lt_of_pos _ hd⟩

theorem coset16_encode_valid (s : Nat) (blk : Block16) :
    ValidCoset16 s (encode16 s blk) := by
  unfold encode16 ValidCoset16
  cases h : isAllZero16 blk
  · simp only [Bool.false_eq_true, ↓reduceIte]
    refine ⟨trivial, ?_, ?_⟩
    · intro i
      have hd : 0 < ((2 ^ s : Nat) : Int) := pow2_pos_int s
      rw [fmod_eq_mod_pos _ _ hd]
      exact ⟨Int.emod_nonneg _ (Int.ne_of_gt hd), Int.emod_lt_of_pos _ hd⟩
    · rcases (isAllZero16_eq_false_iff blk).mp h with ⟨i, hi⟩
      refine ⟨i, ?_⟩
      have hd : 0 < ((2 ^ s : Nat) : Int) := pow2_pos_int s
      rw [fdiv_mul_add_fmod_pos (blk i) _ hd]
      exact hi
  · simp only [↓reduceIte]
    exact ⟨trivial, fun _ => trivial, fun _ => trivial⟩

/-- Exact left inverse: decoding any encoded 4×4 micro-block recovers the original block. -/
theorem coset16_left_inv (s : Nat) (blk : Block16) :
    decode16 (encode16 s blk) = blk := by
  unfold encode16 decode16
  cases h : isAllZero16 blk
  · simp only [Bool.false_eq_true, ↓reduceIte]
    funext i
    exact fdiv_mul_add_fmod_pos (blk i) _ (pow2_pos_int s)
  · simp only [↓reduceIte]
    funext i
    exact ((isAllZero16_eq_true_iff blk).mp h i).symm

/-- Exact adaptive left inverse for any block-dependent scale selector `scaleOf`. -/
theorem coset16_adaptive_left_inv (scaleOf : Block16 → Nat) (blk : Block16) :
    decode16 (encode16 (scaleOf blk) blk) = blk :=
  coset16_left_inv (scaleOf blk) blk

/-- Exact right inverse on canonical valid coset encodings at scale `s`. -/
theorem coset16_right_inv (s : Nat) (c : Coset16Encoded) (h : ValidCoset16 s c) :
    encode16 s (decode16 c) = c := by
  cases c with
  | mk isZero cs q r =>
    unfold ValidCoset16 at h
    cases isZero
    · simp only [Bool.false_eq_true, ↓reduceIte] at h
      rcases h with ⟨hs, hr, hnz⟩
      subst hs
      unfold decode16
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hfalse : isAllZero16 (fun i => q i * ((2 ^ cs : Nat) : Int) + r i) = false :=
        (isAllZero16_eq_false_iff _).mpr hnz
      unfold encode16
      rw [hfalse]
      simp only [Bool.false_eq_true, ↓reduceIte]
      congr 1
      · funext i
        exact fdiv_mul_add_eq (q i) (r i) _ (hr i).1 (hr i).2
      · funext i
        exact fmod_mul_add_eq (q i) (r i) _ (hr i).1 (hr i).2
    · simp only [↓reduceIte] at h
      rcases h with ⟨hs, hq, hr⟩
      subst hs
      unfold decode16
      simp only [↓reduceIte]
      have htrue : isAllZero16 (fun _ => (0 : Int)) = true :=
        (isAllZero16_eq_true_iff _).mpr (fun _ => rfl)
      unfold encode16
      rw [htrue]
      simp only [↓reduceIte]
      congr 1
      · funext i; exact (hq i).symm
      · funext i; exact (hr i).symm

/-- Canonical subtype-valued encoder for two-sided bijectivity at scale `s`. -/
def encode16Sub (s : Nat) (blk : Block16) : { c : Coset16Encoded // ValidCoset16 s c } :=
  ⟨encode16 s blk, coset16_encode_valid s blk⟩

/-- Exact two-sided bijectivity of 16-element coset split with all-zero skip. -/
theorem coset16_bijective (s : Nat) : Bijective (encode16Sub s) := by
  constructor
  · intro b₁ b₂ hEq
    have hVal : encode16 s b₁ = encode16 s b₂ := congrArg Subtype.val hEq
    have hDec := congrArg decode16 hVal
    rw [coset16_left_inv, coset16_left_inv] at hDec
    exact hDec
  · intro ⟨c, hc⟩
    refine ⟨decode16 c, ?_⟩
    apply Subtype.ext
    exact coset16_right_inv s c hc

/-! ### Centered 16-Element Micro-Block Coset Split & 64-Element Superblock `active_mask` (Exact C Match) -/

/-- Centered unsigned-residue coset split for a 16-element micro-block matching `qnc_encode_plane_i16`/`i32`
    in `include/quincet.h`: for `s = 0`, `q = x, r_u = 0`; for `s ≥ 1`, `sh = x + 2^(s-1)`,
    `q = ⌊sh / 2^s⌋`, `r_u = sh mod 2^s ∈ [0, 2^s)`. -/
def encode16Centered (s : Nat) (blk : Block16) : (Fin 16 → Int) × (Fin 16 → Int) :=
  if s = 0 then
    (blk, fun _ => 0)
  else
    let d : Int := ((2 ^ s : Nat) : Int)
    let half : Int := ((2 ^ (s - 1) : Nat) : Int)
    (fun i => Int.fdiv (blk i + half) d, fun i => Int.fmod (blk i + half) d)

/-- Exact inverse matching `qnc_decode_plane_i16`/`i32`: `x = q * 2^s + r_u - 2^(s-1)`. -/
def decode16Centered (s : Nat) (qr : (Fin 16 → Int) × (Fin 16 → Int)) : Block16 :=
  if s = 0 then
    qr.1
  else
    let d : Int := ((2 ^ s : Nat) : Int)
    let half : Int := ((2 ^ (s - 1) : Nat) : Int)
    fun i => qr.1 i * d + qr.2 i - half

theorem encode16Centered_rem_bounds (s : Nat) (hs : 1 ≤ s) (blk : Block16) (i : Fin 16) :
    0 ≤ (encode16Centered s blk).2 i ∧ (encode16Centered s blk).2 i < ((2 ^ s : Nat) : Int) := by
  have hs0 : s ≠ 0 := by omega
  unfold encode16Centered
  simp only [hs0, ↓reduceIte]
  have hd : 0 < ((2 ^ s : Nat) : Int) := pow2_pos_int s
  rw [fmod_eq_mod_pos _ _ hd]
  exact ⟨Int.emod_nonneg _ (Int.ne_of_gt hd), Int.emod_lt_of_pos _ hd⟩

theorem coset16Centered_left_inv (s : Nat) (blk : Block16) :
    decode16Centered s (encode16Centered s blk) = blk := by
  unfold encode16Centered decode16Centered
  split
  · rfl
  · dsimp only
    funext i
    have h := fdiv_mul_add_fmod_pos (blk i + ((2 ^ (s - 1) : Nat) : Int)) ((2 ^ s : Nat) : Int) (pow2_pos_int s)
    omega

theorem coset16Centered_right_inv (s : Nat) (q r_u : Fin 16 → Int)
    (hr : (s = 0 ∧ ∀ i, r_u i = 0) ∨ (1 ≤ s ∧ ∀ i, 0 ≤ r_u i ∧ r_u i < ((2 ^ s : Nat) : Int))) :
    encode16Centered s (decode16Centered s (q, r_u)) = (q, r_u) := by
  rcases hr with ⟨rfl, hr0⟩ | ⟨hs, hrb⟩
  · unfold encode16Centered decode16Centered
    simp only [↓reduceIte]
    apply Prod.ext
    · rfl
    · funext i; exact (hr0 i).symm
  · have hs0 : s ≠ 0 := by omega
    unfold encode16Centered decode16Centered
    simp only [hs0, ↓reduceIte]
    apply Prod.ext
    · funext i
      dsimp only
      have hsimp : q i * ((2 ^ s : Nat) : Int) + r_u i - ((2 ^ (s - 1) : Nat) : Int) + ((2 ^ (s - 1) : Nat) : Int) =
          q i * ((2 ^ s : Nat) : Int) + r_u i := by omega
      rw [hsimp]
      exact fdiv_mul_add_eq (q i) (r_u i) _ (hrb i).1 (hrb i).2
    · funext i
      dsimp only
      have hsimp : q i * ((2 ^ s : Nat) : Int) + r_u i - ((2 ^ (s - 1) : Nat) : Int) + ((2 ^ (s - 1) : Nat) : Int) =
          q i * ((2 ^ s : Nat) : Int) + r_u i := by omega
      rw [hsimp]
      exact fmod_mul_add_eq (q i) (r_u i) _ (hrb i).1 (hrb i).2

/-- 64-element superblock (4 × 16 micro-blocks) with `active_mask` zero-skip matching
    `qnc_encode_plane_i16`/`i32` (`nz_tot == 0` skips the entire 64-element superblock). -/
abbrev SuperBlock64 := Fin 4 → Block16

def isAllZero64 (sb : SuperBlock64) : Bool :=
  (List.finRange 4).all (fun g => isAllZero16 (sb g))

def encode64Centered (effS : Fin 4 → Nat) (sb : SuperBlock64) :
    Option (Fin 4 → (Fin 16 → Int) × (Fin 16 → Int)) :=
  if isAllZero64 sb then none
  else some (fun g => encode16Centered (effS g) (sb g))

def decode64Centered (effS : Fin 4 → Nat)
    (enc : Option (Fin 4 → (Fin 16 → Int) × (Fin 16 → Int))) : SuperBlock64 :=
  match enc with
  | none => fun _ _ => 0
  | some gs => fun g => decode16Centered (effS g) (gs g)

theorem coset64Centered_left_inv (effS : Fin 4 → Nat) (sb : SuperBlock64) :
    decode64Centered effS (encode64Centered effS sb) = sb := by
  unfold encode64Centered decode64Centered
  cases hz : isAllZero64 sb with
  | true =>
    simp only [↓reduceIte]
    unfold isAllZero64 at hz
    rw [List.all_eq_true] at hz
    funext g i
    have hg := hz g (List.mem_finRange g)
    exact ((isAllZero16_eq_true_iff (sb g)).mp hg i).symm
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    funext g
    exact coset16Centered_left_inv (effS g) (sb g)

/-! ## 2. Neighbor-Delta `Δs` Scale Predictor Bijectivity & Prefix-Free Kraft Inequality -/

/-- Six symbols of the neighbor-delta `Δs` scale-predictor code. -/
inductive DeltaSSym where
  | zero
  | pos1
  | neg1
  | pos2
  | neg2
  | esc
  deriving DecidableEq, Repr

/-- Exhaustive ordered list of all 6 `Δs` symbols. -/
def allDeltaSSyms : List DeltaSSym :=
  [.zero, .pos1, .neg1, .pos2, .neg2, .esc]

/-- Target codeword lengths `[1, 3, 3, 4, 4, 3]` for `{0, +1, -1, +2, -2, esc}`
    matching `qnc_bw_put_delta_s` / `g_qnc_ds_lut` in `include/quincet.h`. -/
def deltaSPrefixLens : List Nat := [1, 3, 3, 4, 4, 3]

/-- Concrete LSB-first binary prefix-free codewords matching `include/quincet.h`
    (`qnc_bw_put_delta_s` / `g_qnc_ds_lut`, lengths `[1, 3, 3, 4, 4, 3]`):
    - `0`   ↦ `0x0` = `0`    (len 1)
    - `+1`  ↦ `0x1` = `100`  (len 3)
    - `-1`  ↦ `0x5` = `101`  (len 3)
    - `+2`  ↦ `0x7` = `1110` (len 4)
    - `-2`  ↦ `0xF` = `1111` (len 4)
    - `esc` ↦ `0x3` = `110`  (len 3; followed by 4-bit raw `s` in stream) -/
def deltaSCodeword : DeltaSSym → List Bool
  | .zero => [false]
  | .pos1 => [true, false, false]
  | .neg1 => [true, false, true]
  | .pos2 => [true, true, true, false]
  | .neg2 => [true, true, true, true]
  | .esc  => [true, true, false]

/-- Scaled Kraft sum numerator `∑ 2^(maxLen - l_i)` over a list of codeword lengths. -/
def kraftNumerator (maxLen : Nat) (lens : List Nat) : Nat :=
  (lens.map (fun l => 2 ^ (maxLen - l))).foldl (· + ·) 0

/-- Exact Kraft sum: `1/2 + 2/8 + 2/16 + 1/8 = 16/16 = 1` (complete prefix code). -/
theorem deltaS_kraft_sum : kraftNumerator 4 deltaSPrefixLens = 16 := by
  decide

/-- Kraft inequality holds tightly: `16 ≤ 16 = 2^4`. -/
theorem deltaS_kraft_le : kraftNumerator 4 deltaSPrefixLens ≤ 2 ^ 4 := by
  decide

/-- Every concrete codeword has its exact specified bit length `[1, 3, 3, 4, 4, 3]`. -/
theorem deltaS_codeword_lengths :
    allDeltaSSyms.map (fun s => (deltaSCodeword s).length) = deltaSPrefixLens := by
  decide

/-- Pairwise prefix-freeness: no distinct `Δs` codeword is a prefix of another. -/
theorem deltaS_prefix_free (a b : DeltaSSym) (hab : a ≠ b) :
    List.isPrefixOf (deltaSCodeword a) (deltaSCodeword b) = false := by
  cases a <;> cases b <;> first | exact absurd rfl hab | decide

/-- Neighbor-delta forward sequence encoder: `Δs_k = s_k - s_{k-1}` starting from `init`. -/
def deltaSEncodeSeq : Int → List Int → List Int
  | _, [] => []
  | prev, s :: rest => (s - prev) :: deltaSEncodeSeq s rest

/-- Neighbor-delta inverse sequence decoder: `s_k = s_{k-1} + Δs_k` starting from `init`. -/
def deltaSDecodeSeq : Int → List Int → List Int
  | _, [] => []
  | prev, d :: rest =>
    let s := prev + d
    s :: deltaSDecodeSeq s rest

theorem deltaS_seq_left_inv (init : Int) (xs : List Int) :
    deltaSDecodeSeq init (deltaSEncodeSeq init xs) = xs := by
  induction xs generalizing init with
  | nil => rfl
  | cons s rest ih =>
    unfold deltaSEncodeSeq deltaSDecodeSeq
    dsimp only
    have h : init + (s - init) = s := by omega
    rw [h, ih s]

theorem deltaS_seq_right_inv (init : Int) (ds : List Int) :
    deltaSEncodeSeq init (deltaSDecodeSeq init ds) = ds := by
  induction ds generalizing init with
  | nil => rfl
  | cons d rest ih =>
    unfold deltaSDecodeSeq deltaSEncodeSeq
    have h : init + d - init = d := by omega
    rw [h, ih (init + d)]

/-- Exact two-sided bijectivity of cumulative neighbor-delta prediction on any `List Int`. -/
theorem deltaS_seq_bijective (init : Int) : Bijective (deltaSEncodeSeq init) := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg (deltaSDecodeSeq init) hEq
    rw [deltaS_seq_left_inv, deltaS_seq_left_inv] at h
    exact h
  · intro ds
    exact ⟨deltaSDecodeSeq init ds, deltaS_seq_right_inv init ds⟩

/-! ## 3. Exact `YCoCg-3` `ediv3` Multiply-Shift Identity & Bijectivity (`include/quincet.h`) -/

/-- Branchless AVX2/NEON/scalar `ediv3` multiply-shift from `qnc_ediv3_i16_scalar` in `include/quincet.h`:
    `((cg + 1023) * 21846) >> 16 - 341`. -/
def ediv3MulShift (cg : Int) : Int :=
  Int.fdiv ((cg + 1023) * 21846) 65536 - 341

/-- Unsigned 16-bit `_mm256_mulhi_epu16` semantics for `cg ≥ -1023`. -/
def ediv3MulShiftU16 (cg : Int) : Int :=
  ((((cg + 1023).toNat * 21846) / 65536 : Nat) : Int) - 341

/-- Wide-range exact identity: `ediv3MulShift cg = Int.fdiv cg 3` for all `cg ∈ [-1024, 31744]`. -/
theorem ediv3_mul_shift_eq_wide (cg : Int) (hlo : -1024 ≤ cg) (hhi : cg ≤ 31744) :
    ediv3MulShift cg = Int.fdiv cg 3 := by
  unfold ediv3MulShift
  rw [fdiv_eq_div_pos _ 65536 (by decide), fdiv_eq_div_pos cg 3 (by decide)]
  omega

/-- Exact identity over the full verification range `cg ∈ [-1024, 1024]`. -/
theorem ediv3_mul_shift_eq (cg : Int) (hlo : -1024 ≤ cg) (hhi : cg ≤ 1024) :
    ediv3MulShift cg = Int.fdiv cg 3 :=
  ediv3_mul_shift_eq_wide cg hlo (by omega)

/-- Exact unsigned 16-bit `_mm256_mulhi_epu16` identity for all `cg ∈ [-1023, 1024]`
    (covering all 8-bit and 10-bit RGB inputs without uint16 wraparound). -/
theorem ediv3_mul_shift_u16_eq (cg : Int) (hlo : -1023 ≤ cg) (hhi : cg ≤ 1024) :
    ediv3MulShiftU16 cg = Int.fdiv cg 3 := by
  unfold ediv3MulShiftU16
  rw [fdiv_eq_div_pos cg 3 (by decide)]
  omega

/-- Forward `YCoCg-3` transform using the exact multiply-shift `ediv3MulShift`
    (`qnc_color_ycocg3_fwd` in `include/quincet.h`). -/
def ycocg3Fwd (rgb : Int × Int × Int) : Int × Int × Int :=
  let (r, g, b) := rgb
  let co := r - b
  let t  := b + Int.fdiv co 2
  let cg := g - t
  let y  := t + ediv3MulShift cg
  (y, co, cg)

/-- Inverse `YCoCg-3` transform using the exact multiply-shift `ediv3MulShift`
    (`qnc_color_inv_store_rgb8` in `include/quincet.h`). -/
def ycocg3Inv (ycocg : Int × Int × Int) : Int × Int × Int :=
  let (y, co, cg) := ycocg
  let t := y - ediv3MulShift cg
  let g := cg + t
  let b := t - Int.fdiv co 2
  let r := b + co
  (r, g, b)

/-- Reference mathematical `YCoCg-3` forward transform using `Int.fdiv cg 3`. -/
def ycocg3Fdiv3Fwd (rgb : Int × Int × Int) : Int × Int × Int :=
  let (r, g, b) := rgb
  let co := r - b
  let t  := b + Int.fdiv co 2
  let cg := g - t
  let y  := t + Int.fdiv cg 3
  (y, co, cg)

theorem ycocg3_left_inv (rgb : Int × Int × Int) :
    ycocg3Inv (ycocg3Fwd rgb) = rgb := by
  rcases rgb with ⟨r, g, b⟩
  unfold ycocg3Inv ycocg3Fwd
  simp only [Prod.mk.injEq]
  refine ⟨by omega, by omega, by omega⟩

theorem ycocg3_right_inv (ycocg : Int × Int × Int) :
    ycocg3Fwd (ycocg3Inv ycocg) = ycocg := by
  rcases ycocg with ⟨y, co, cg⟩
  unfold ycocg3Fwd ycocg3Inv
  dsimp only
  have hco : y - ediv3MulShift cg - Int.fdiv co 2 + co -
      (y - ediv3MulShift cg - Int.fdiv co 2) = co := by omega
  have ht : y - ediv3MulShift cg - Int.fdiv co 2 + Int.fdiv co 2 =
      y - ediv3MulShift cg := by omega
  rw [hco, ht]
  have hcg : cg + (y - ediv3MulShift cg) - (y - ediv3MulShift cg) = cg := by omega
  rw [hcg]
  simp only [Prod.mk.injEq, and_true]
  omega

/-- Full two-sided bijectivity of `YCoCg-3` using the exact `ediv3MulShift` integer formula. -/
theorem ycocg3_exact_bijective : Bijective ycocg3Fwd := by
  constructor
  · intro x₁ x₂ hEq
    have h := congrArg ycocg3Inv hEq
    rw [ycocg3_left_inv, ycocg3_left_inv] at h
    exact h
  · intro y
    exact ⟨ycocg3Inv y, ycocg3_right_inv y⟩

/-- Whenever `cg ∈ [-1024, 1024]`, the AVX2 multiply-shift `ycocg3Fwd` is mathematically
    identical to the exact `Int.fdiv cg 3` transform `ycocg3Fdiv3Fwd`. -/
theorem ycocg3_matches_fdiv3 (r g b : Int)
    (hlo : -1024 ≤ g - (b + Int.fdiv (r - b) 2))
    (hhi : g - (b + Int.fdiv (r - b) 2) ≤ 1024) :
    ycocg3Fwd (r, g, b) = ycocg3Fdiv3Fwd (r, g, b) := by
  unfold ycocg3Fwd ycocg3Fdiv3Fwd
  dsimp only
  rw [ediv3_mul_shift_eq (g - (b + Int.fdiv (r - b) 2)) hlo hhi]

/-- Corollary for all 8-bit RGB pixels `r, g, b ∈ [0, 255]`. -/
theorem ycocg3_rgb8_matches_fdiv3 (r g b : Int)
    (hr0 : 0 ≤ r) (hr1 : r ≤ 255)
    (hg0 : 0 ≤ g) (hg1 : g ≤ 255)
    (hb0 : 0 ≤ b) (hb1 : b ≤ 255) :
    ycocg3Fwd (r, g, b) = ycocg3Fdiv3Fwd (r, g, b) := by
  apply ycocg3_matches_fdiv3
  · rw [fdiv_eq_div_pos _ 2 (by decide)]; omega
  · rw [fdiv_eq_div_pos _ 2 (by decide)]; omega

/-- Corollary for all 10-bit RGB pixels `r, g, b ∈ [0, 1023]`. -/
theorem ycocg3_rgb10_matches_fdiv3 (r g b : Int)
    (hr0 : 0 ≤ r) (hr1 : r ≤ 1023)
    (hg0 : 0 ≤ g) (hg1 : g ≤ 1023)
    (hb0 : 0 ≤ b) (hb1 : b ≤ 1023) :
    ycocg3Fwd (r, g, b) = ycocg3Fdiv3Fwd (r, g, b) := by
  apply ycocg3_matches_fdiv3
  · rw [fdiv_eq_div_pos _ 2 (by decide)]; omega
  · rw [fdiv_eq_div_pos _ 2 (by decide)]; omega

#print axioms isAllZero16_eq_true_iff
#print axioms isAllZero16_eq_false_iff
#print axioms coset16_rem_bounds
#print axioms coset16_encode_valid
#print axioms coset16_left_inv
#print axioms coset16_adaptive_left_inv
#print axioms coset16_right_inv
#print axioms coset16_bijective
#print axioms encode16Centered_rem_bounds
#print axioms coset16Centered_left_inv
#print axioms coset16Centered_right_inv
#print axioms coset64Centered_left_inv
#print axioms deltaS_kraft_sum
#print axioms deltaS_kraft_le
#print axioms deltaS_codeword_lengths
#print axioms deltaS_prefix_free
#print axioms deltaS_seq_left_inv
#print axioms deltaS_seq_right_inv
#print axioms deltaS_seq_bijective
#print axioms ediv3_mul_shift_eq_wide
#print axioms ediv3_mul_shift_eq
#print axioms ediv3_mul_shift_u16_eq
#print axioms ycocg3_left_inv
#print axioms ycocg3_right_inv
#print axioms ycocg3_exact_bijective
#print axioms ycocg3_matches_fdiv3
#print axioms ycocg3_rgb8_matches_fdiv3
#print axioms ycocg3_rgb10_matches_fdiv3

end Quincet.Proofs.MicroBlockCosetAndDeltaS
