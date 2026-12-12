module

public import DirichletDivisor.ThreeTen.ReciprocalMomentTable

set_option linter.style.whitespace false

@[expose] public section

/-!
# Counting the occurring reciprocal quadratic keys

For a fixed shell X ≤ B < 2X and 1 ≤ h ≤ H, the quadratic coefficient is
h N K² / B³. We use nearest-integer rounding by floor(x + 1/2).
The key count is controlled by the range of coefficients that actually occur,
not by all K² possible residues.

The additive constant in the exact count is retained. It is absorbed only
after imposing the large-range hypothesis used in the asymptotic regime.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The positive quadratic coefficient in the reciprocal phase. -/
noncomputable def reciprocalQuadraticCoefficient
    (h N K B : ℕ) : ℝ :=
  ((h : ℝ) * (N : ℝ) * (K : ℝ) ^ 2) / (B : ℝ) ^ 3

/-- Nearest-integer key for the reciprocal quadratic coefficient.
Ties are rounded upward; the coefficient is nonnegative in our application. -/
noncomputable def reciprocalQuadraticRoundedKey
    (h N K B : ℕ) : ℕ :=
  Nat.floor (reciprocalQuadraticCoefficient h N K B + 1 / 2)

/-- The same rounded key, viewed as the integer coefficient used by
quadraticMoment. -/
noncomputable def reciprocalQuadraticRoundedIntKey
    (h N K B : ℕ) : ℤ :=
  (reciprocalQuadraticRoundedKey h N K B : ℤ)

/-- The rounded coefficient is within one half of the real coefficient. -/
theorem reciprocalQuadraticRoundedKey_error_le
    (h N K B : ℕ) :
    |(reciprocalQuadraticRoundedKey h N K B : ℝ) -
        reciprocalQuadraticCoefficient h N K B| ≤ 1 / 2 := by
  unfold reciprocalQuadraticRoundedKey
  rw [abs_le]
  constructor
  · have hlt := Nat.lt_floor_add_one
      (reciprocalQuadraticCoefficient h N K B + 1 / 2)
    linarith
  · have hfloor := Nat.floor_le
      (show 0 ≤ reciprocalQuadraticCoefficient h N K B + 1 / 2 by
        unfold reciprocalQuadraticCoefficient
        positivity)
    linarith

/-- Increasing the harmonic and decreasing the shell's lower endpoint can
only increase the quadratic coefficient. -/
theorem reciprocalQuadraticCoefficient_le
    (h H N K B X : ℕ)
    (hh : h ≤ H) (hXB : X ≤ B) (hX : 0 < X) :
    reciprocalQuadraticCoefficient h N K B ≤
      reciprocalQuadraticCoefficient H N K X := by
  unfold reciprocalQuadraticCoefficient
  have hhR : (h : ℝ) ≤ H := by exact_mod_cast hh
  have hXB_R : (X : ℝ) ≤ B := by exact_mod_cast hXB
  have hnum :
      (h : ℝ) * (N : ℝ) * (K : ℝ) ^ 2 ≤
        (H : ℝ) * (N : ℝ) * (K : ℝ) ^ 2 := by
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right hhR (by positivity)) (by positivity)
  have hXpos : (0 : ℝ) < X := by exact_mod_cast hX
  have hBpos : (0 : ℝ) < B := lt_of_lt_of_le hXpos hXB_R
  have hden : (X : ℝ) ^ 3 ≤ (B : ℝ) ^ 3 := by
    gcongr
  apply (div_le_div_iff₀
    (show 0 < (B : ℝ) ^ 3 by exact pow_pos hBpos 3)
    (show 0 < (X : ℝ) ^ 3 by exact pow_pos hXpos 3)).2
  calc
    ((h : ℝ) * (N : ℝ) * (K : ℝ) ^ 2) * (X : ℝ) ^ 3
        ≤ ((H : ℝ) * (N : ℝ) * (K : ℝ) ^ 2) * (X : ℝ) ^ 3 :=
          mul_le_mul_of_nonneg_right hnum (by positivity)
    _ ≤ ((H : ℝ) * (N : ℝ) * (K : ℝ) ^ 2) * (B : ℝ) ^ 3 :=
          mul_le_mul_of_nonneg_left hden (by positivity)

/-- The rounded key is bounded by the floor of the maximal coefficient
plus the half-unit rounding allowance. -/
theorem reciprocalQuadraticRoundedKey_le
    (h H N K B X : ℕ)
    (hh : h ≤ H) (hXB : X ≤ B) (hX : 0 < X) :
    reciprocalQuadraticRoundedKey h N K B ≤
      Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) := by
  apply Nat.le_floor
  have hfloor := Nat.floor_le
    (show 0 ≤ reciprocalQuadraticCoefficient h N K B + 1 / 2 by
      unfold reciprocalQuadraticCoefficient
      positivity)
  calc
    (reciprocalQuadraticRoundedKey h N K B : ℝ)
        ≤ reciprocalQuadraticCoefficient h N K B + 1 / 2 := hfloor
    _ ≤ reciprocalQuadraticCoefficient H N K X + 1 / 2 := by
      linarith [reciprocalQuadraticCoefficient_le h H N K B X hh hXB hX]

/-- The set of rounded quadratic coefficients actually occurring among a
finite family of (harmonic, block-start) pairs. -/
noncomputable def reciprocalQuadraticKeySet
    (pairs : Finset (ℕ × ℕ)) (N K : ℕ) : Finset ℕ :=
  pairs.image (fun p => reciprocalQuadraticRoundedKey p.1 N K p.2)

/-- Exact occurring-key count. The +1 is the endpoint count after
nearest-integer rounding; it must not be silently dropped for small ranges. -/
theorem reciprocalQuadraticKeySet_card_le
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ)
    (hX : 0 < X)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2) :
    (reciprocalQuadraticKeySet pairs N K).card ≤
      Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) + 1 := by
  classical
  let R := Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2)
  have hsubset : reciprocalQuadraticKeySet pairs N K ⊆ Finset.range (R + 1) := by
    intro q hq
    rcases Finset.mem_image.mp hq with ⟨p, hp, rfl⟩
    have hqle := reciprocalQuadraticRoundedKey_le
      p.1 H N K p.2 X (hRange p hp).1 (hRange p hp).2 hX
    simp only [Finset.mem_range]
    exact Nat.lt_succ_of_le hqle
  calc
    (reciprocalQuadraticKeySet pairs N K).card
        ≤ (Finset.range (R + 1)).card := Finset.card_le_card hsubset
    _ = R + 1 := Finset.card_range _

/-- Real-valued version of the occurring-key count, displaying the harmless
one-and-a-half endpoint allowance explicitly. -/
theorem reciprocalQuadraticKeySet_card_le_real
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ)
    (hX : 0 < X)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2) :
    ((reciprocalQuadraticKeySet pairs N K).card : ℝ) ≤
      reciprocalQuadraticCoefficient H N K X + 3 / 2 := by
  have hcard := reciprocalQuadraticKeySet_card_le pairs H N K X hX hRange
  have hcardR :
      ((reciprocalQuadraticKeySet pairs N K).card : ℝ) ≤
        (Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) : ℝ) + 1 := by
    exact_mod_cast hcard
  have hfloor := Nat.floor_le
    (show 0 ≤ reciprocalQuadraticCoefficient H N K X + 1 / 2 by
      unfold reciprocalQuadraticCoefficient
      positivity)
  linarith

/-- Reduce the occurring quadratic keys modulo the exact K² period. -/
noncomputable def reciprocalQuadraticResidueSet
    (pairs : Finset (ℕ × ℕ)) (N K : ℕ) : Finset ℕ :=
  (reciprocalQuadraticKeySet pairs N K).image (fun q => q % (K ^ 2))

/-- The occurring residue count is bounded both by the period K² and by
the number of unreduced rounded coefficients. -/
theorem reciprocalQuadraticResidueSet_card_le
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ)
    (hK : 0 < K) (hX : 0 < X)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2) :
    (reciprocalQuadraticResidueSet pairs N K).card ≤
      min (K ^ 2)
        (Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) + 1) := by
  classical
  have hsubset :
      reciprocalQuadraticResidueSet pairs N K ⊆ Finset.range (K ^ 2) := by
    intro q hq
    rcases Finset.mem_image.mp hq with ⟨q', hq', rfl⟩
    simp only [Finset.mem_range]
    exact Nat.mod_lt q' (pow_pos hK 2)
  have hperiod :
      (reciprocalQuadraticResidueSet pairs N K).card ≤ K ^ 2 := by
    calc
      (reciprocalQuadraticResidueSet pairs N K).card
          ≤ (Finset.range (K ^ 2)).card := Finset.card_le_card hsubset
      _ = K ^ 2 := Finset.card_range _
  have hraw :
      (reciprocalQuadraticResidueSet pairs N K).card ≤
        Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) + 1 := by
    calc
      (reciprocalQuadraticResidueSet pairs N K).card
          ≤ (reciprocalQuadraticKeySet pairs N K).card := Finset.card_image_le
      _ ≤ Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) + 1 :=
        reciprocalQuadraticKeySet_card_le pairs H N K X hX hRange
  exact le_min hperiod hraw

/-- The block-length inequality K²N ≤ X²√N converts the exact coefficient
range HNK²/X³ into the customary H√N/X range. -/
theorem reciprocalQuadraticCoefficient_le_sqrt_range
    (H N K X : ℕ) (hX : 0 < X)
    (hKsq :
      (N : ℝ) * (K : ℝ) ^ 2 ≤
        Real.sqrt (N : ℝ) * (X : ℝ) ^ 2) :
    reciprocalQuadraticCoefficient H N K X ≤
      (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) := by
  unfold reciprocalQuadraticCoefficient
  have hXpos : (0 : ℝ) < X := by exact_mod_cast hX
  apply (div_le_div_iff₀
    (show 0 < (X : ℝ) ^ 3 by positivity)
    hXpos).2
  calc
    ((H : ℝ) * (N : ℝ) * (K : ℝ) ^ 2) * (X : ℝ)
        = (H : ℝ) * ((N : ℝ) * (K : ℝ) ^ 2) * (X : ℝ) := by ring
    _ ≤ (H : ℝ) * (Real.sqrt (N : ℝ) * (X : ℝ) ^ 2) * (X : ℝ) :=
      mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left hKsq (by positivity)) hXpos.le
    _ = ((H : ℝ) * Real.sqrt (N : ℝ)) * (X : ℝ) ^ 3 := by ring

/-- The residue count with the square-root shell bound. -/
theorem reciprocalQuadraticResidueSet_card_le_sqrt_range
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ)
    (hK : 0 < K) (hX : 0 < X)
    (hKsq :
      (N : ℝ) * (K : ℝ) ^ 2 ≤
        Real.sqrt (N : ℝ) * (X : ℝ) ^ 2)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2) :
    (reciprocalQuadraticResidueSet pairs N K).card ≤
      min (K ^ 2)
        (Nat.floor ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2) + 1) := by
  have hcoeff := reciprocalQuadraticCoefficient_le_sqrt_range H N K X hX hKsq
  have hfloor :
      Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) ≤
        Nat.floor ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2) := by
    apply Nat.le_floor
    have hfloor' := Nat.floor_le
      (show 0 ≤ reciprocalQuadraticCoefficient H N K X + 1 / 2 by
        unfold reciprocalQuadraticCoefficient
        positivity)
    calc
      (Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) : ℝ)
          ≤ reciprocalQuadraticCoefficient H N K X + 1 / 2 := hfloor'
      _ ≤ (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2 := by
        linarith [hcoeff]
  have hcard := reciprocalQuadraticResidueSet_card_le
    pairs H N K X hK hX hRange
  rcases le_min_iff.mp hcard with ⟨hperiod, hraw⟩
  have hfloorAdd :
      Nat.floor (reciprocalQuadraticCoefficient H N K X + 1 / 2) + 1 ≤
        Nat.floor ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2) + 1 := by
    omega
  exact le_min hperiod (hraw.trans hfloorAdd)


/-- Once the square-root range is at least 3/2, the rounding endpoint
allowance is absorbed into a factor of two. -/
theorem reciprocalQuadraticResidueSet_card_le_two_sqrt_range
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ)
    (hK : 0 < K) (hX : 0 < X)
    (hKsq :
      (N : ℝ) * (K : ℝ) ^ 2 ≤
        Real.sqrt (N : ℝ) * (X : ℝ) ^ 2)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2)
    (hLarge : 3 / 2 ≤ (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ)) :
    ((reciprocalQuadraticResidueSet pairs N K).card : ℝ) ≤
      2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ)) := by
  have hcard := reciprocalQuadraticResidueSet_card_le_sqrt_range
    pairs H N K X hK hX hKsq hRange
  have hraw :
      (reciprocalQuadraticResidueSet pairs N K).card ≤
        Nat.floor ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2) + 1 :=
    (le_min_iff.mp hcard).2
  have hcardR :
      ((reciprocalQuadraticResidueSet pairs N K).card : ℝ) ≤
        (Nat.floor ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2) : ℝ) + 1 := by
    exact_mod_cast hraw
  have hfloor := Nat.floor_le
    (show 0 ≤ (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2 by
      positivity)
  calc
    ((reciprocalQuadraticResidueSet pairs N K).card : ℝ)
        ≤ (Nat.floor ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 1 / 2) : ℝ) + 1 :=
          hcardR
    _ ≤ (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ) + 3 / 2 := by
          linarith [hfloor]
    _ ≤ 2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ)) := by
          linarith [hLarge]

/-- The table has K possible linear residues and one column for each occurring
quadratic residue. Under the block-length bound K ≤ X/N^(1/4), its number
of cells is O(H N^(1/4)); the displayed form retains the exact square-root
identity for the final exponent simplification. -/
theorem reciprocalQuadraticTableCellCount_le
    (pairs : Finset (ℕ × ℕ)) (H N K X : ℕ)
    (hK : 0 < K) (hX : 0 < X) (hN : 0 < N)
    (hKsq :
      (N : ℝ) * (K : ℝ) ^ 2 ≤
        Real.sqrt (N : ℝ) * (X : ℝ) ^ 2)
    (hRange : ∀ p ∈ pairs, p.1 ≤ H ∧ X ≤ p.2)
    (hLarge : 3 / 2 ≤ (H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ))
    (hKbound : (K : ℝ) ≤ (X : ℝ) / (N : ℝ) ^ (1 / 4 : ℝ)) :
    (K : ℝ) * (reciprocalQuadraticResidueSet pairs N K).card ≤
      2 * (H : ℝ) * Real.sqrt (N : ℝ) / (N : ℝ) ^ (1 / 4 : ℝ) := by
  have hcount := reciprocalQuadraticResidueSet_card_le_two_sqrt_range
    pairs H N K X hK hX hKsq hRange hLarge
  have hXpos : (0 : ℝ) < X := by exact_mod_cast hX
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hquarter : (0 : ℝ) < (N : ℝ) ^ (1 / 4 : ℝ) :=
    Real.rpow_pos_of_pos hNpos _
  have hfactor :
      0 ≤ 2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ)) := by
    positivity
  calc
    (K : ℝ) * (reciprocalQuadraticResidueSet pairs N K).card
        ≤ (K : ℝ) *
            (2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ))) :=
          mul_le_mul_of_nonneg_left hcount (by positivity)
    _ ≤ ((X : ℝ) / (N : ℝ) ^ (1 / 4 : ℝ)) *
          (2 * ((H : ℝ) * Real.sqrt (N : ℝ) / (X : ℝ))) :=
          mul_le_mul_of_nonneg_right hKbound hfactor
    _ = 2 * (H : ℝ) * Real.sqrt (N : ℝ) / (N : ℝ) ^ (1 / 4 : ℝ) := by
          field_simp [hXpos.ne', hquarter.ne']
          <;> ring

end ThreeTen
end DirichletDivisor
