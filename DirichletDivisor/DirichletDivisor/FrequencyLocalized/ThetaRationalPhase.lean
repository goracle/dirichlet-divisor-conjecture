module

public import DirichletDivisor.FrequencyLocalized.ThetaTauRational
public import DirichletDivisor.FrequencyLocalized.ThetaZeroLeaf
public import DirichletDivisor.FrequencyLocalized.FixedPointUnitPhase

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rational phase words for the theta prefactor and boundary

The normalised theta recursion keeps both its linear and quadratic parameters rational.
This module extracts explicit integer numerator/positive-denominator representations for
the two phase arguments that occur in one shortening step:

* the prefactor phase 1/8 - z^2/(4τ), with denominator at most 8 S^2 D;
* the boundary phase m/2 + (n-1/2)(z + τ(n-1/2)), with denominator at most 8 S D.

The existing ratUnitPhaseFx program then evaluates each phase using exact modular reduction,
the fixed-point Machin π word, and the certified wide exponential.  The error theorem here
is therefore an evaluator theorem for the actual phase factors in thetaPrefactor and
thetaBoundary, rather than just a generic rational-phase interface.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A rational phase argument together with a positive, explicitly bounded denominator. -/
structure ThetaPhaseRep (B : ℕ) (x : ℝ) where
  numerator : ℤ
  denominator : ℤ
  denominator_pos : 0 < denominator
  denominator_le : denominator ≤ B
  value_eq : x = (numerator : ℝ) / (denominator : ℝ)

/-- The phase in thetaBoundaryR before applying unitPhase. -/
def thetaBoundaryPhaseArg (m n : ℕ) (z τ : ℝ) : ℝ :=
  (m : ℝ) / 2 + ((n : ℝ) - 1 / 2) *
    (z + τ * ((n : ℝ) - 1 / 2))

/-- The prefactor phase has an explicit rational representation. -/
theorem thetaPrefactorPhase_rep (S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) :
    ThetaPhaseRep (8 * S ^ 2 * D) (1 / 8 - z ^ 2 / (4 * τ)) := by
  obtain ⟨r, s, hs, hsS, hzEq⟩ := hz
  obtain ⟨u, v, hv, hvD, hτEq⟩ := hτ
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hvR : (0 : ℝ) < v := by exact_mod_cast hv
  have huR : (0 : ℝ) < u := by
    by_contra h
    have hu0 : (u : ℝ) ≤ 0 := le_of_not_gt h
    have hquot : (u : ℝ) / (2 * (v : ℝ)) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hu0 (by positivity)
    rw [← hτEq] at hτ0
    linarith
  have huInt : 0 < u := by exact_mod_cast huR
  have huCast : (u.toNat : ℤ) = u :=
    Int.toNat_of_nonneg huInt.le
  have huNat : 0 < u.toNat := by
    have hpos : (0 : ℤ) < (u.toNat : ℤ) := by rw [huCast]; exact huInt
    exact_mod_cast hpos
  have huLeReal : (u : ℝ) ≤ (v : ℝ) / 2 := by
    rw [hτEq] at hτ4
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (v : ℝ))] at hτ4
    nlinarith
  have hvLeReal : (v : ℝ) ≤ D := by exact_mod_cast hvD
  have huNatLeReal : (u.toNat : ℝ) ≤ D := by
    have huCastR : (u.toNat : ℝ) = (u : ℝ) := by exact_mod_cast huCast
    rw [huCastR]
    linarith
  have huNatLe : u.toNat ≤ D := by exact_mod_cast huNatLeReal
  let a : ℤ := (s : ℤ) ^ 2 * (u.toNat : ℤ) - 4 * r ^ 2 * (v : ℤ)
  let b : ℤ := ((8 * (s ^ 2 * u.toNat) : ℕ) : ℤ)
  have hbPos : 0 < b := by
    dsimp [b]
    exact_mod_cast (Nat.mul_pos (by norm_num : 0 < 8)
      (Nat.mul_pos (pow_pos hs 2) huNat))
  have hsPow : s ^ 2 ≤ S ^ 2 := Nat.pow_le_pow_left hsS 2
  have hprod : s ^ 2 * u.toNat ≤ S ^ 2 * D :=
    Nat.mul_le_mul hsPow huNatLe
  have hprod8 : 8 * (s ^ 2 * u.toNat) ≤ 8 * (S ^ 2 * D) :=
    Nat.mul_le_mul_left 8 hprod
  have hbLe : b ≤ (8 * S ^ 2 * D : ℤ) := by
    dsimp [b]
    exact_mod_cast (by simpa [Nat.mul_assoc] using hprod8)
  have huCastR : (u.toNat : ℝ) = (u : ℝ) := by exact_mod_cast huCast
  refine ⟨a, b, hbPos, hbLe, ?_⟩
  dsimp [a, b]
  rw [hzEq, hτEq, ← huCastR]
  push_cast
  field_simp [ne_of_gt hsR, ne_of_gt hvR, ne_of_gt huR] <;> ring

/-- Every natural-index boundary phase has an explicit rational representation. -/
theorem thetaBoundaryPhase_rep (S D m n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    ThetaPhaseRep (8 * S * D) (thetaBoundaryPhaseArg m n z τ) := by
  obtain ⟨r, s, hs, hsS, hzEq⟩ := hz
  obtain ⟨u, v, hv, hvD, hτEq⟩ := hτ
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hvR : (0 : ℝ) < v := by exact_mod_cast hv
  let a : ℤ :=
    4 * (m : ℤ) * (s : ℤ) * (v : ℤ) +
      (2 * (n : ℤ) - 1) *
        (4 * (v : ℤ) * r + (s : ℤ) * u * (2 * (n : ℤ) - 1))
  let b : ℤ := ((8 * (s * v) : ℕ) : ℤ)
  have hbPos : 0 < b := by
    dsimp [b]
    exact_mod_cast (Nat.mul_pos (by norm_num : 0 < 8) (Nat.mul_pos hs hv))
  have hprod : s * v ≤ S * D := Nat.mul_le_mul hsS hvD
  have hprod8 : 8 * (s * v) ≤ 8 * (S * D) :=
    Nat.mul_le_mul_left 8 hprod
  have hbLe : b ≤ (8 * S * D : ℤ) := by
    dsimp [b]
    exact_mod_cast (by simpa [Nat.mul_assoc] using hprod8)
  refine ⟨a, b, hbPos, hbLe, ?_⟩
  unfold thetaBoundaryPhaseArg
  dsimp [a, b]
  rw [hzEq, hτEq]
  push_cast
  field_simp [ne_of_gt hsR, ne_of_gt hvR] <;> ring

/-- The common numerical error supplied by the fixed-point rational phase evaluator. -/
def thetaRationalPhaseError (q P : ℕ) : ℝ :=
  (18 * (((q + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (q + 2) +
    (1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P) *
      Real.exp (1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P)

/-- Fixed-point word for the exact phase in thetaPrefactor. -/
noncomputable def thetaPrefactorPhaseFx (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) : GFx :=
  let R := thetaPrefactorPhase_rep S D z τ hz hτ hτ0 hτ4
  ratUnitPhaseFx q P R.numerator R.denominator

/-- Certified approximation to the actual prefactor unit phase. -/
theorem thetaPrefactorPhaseFx_error (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (thetaPrefactorPhaseFx q P S D z τ hz hτ hτ0 hτ4) -
        unitPhase (1 / 8 - z ^ 2 / (4 * τ))‖ ≤ thetaRationalPhaseError q P := by
  let R := thetaPrefactorPhase_rep S D z τ hz hτ hτ0 hτ4
  have h := ratUnitPhaseFx_error q P R.numerator R.denominator R.denominator_pos hq hP
  change ‖GFx.val (q + 2) (ratUnitPhaseFx q P R.numerator R.denominator) -
      unitPhase (1 / 8 - z ^ 2 / (4 * τ))‖ ≤ thetaRationalPhaseError q P
  rw [← R.value_eq] at h
  simpa [thetaRationalPhaseError] using h

/-- Fixed-point word for the exact phase in a natural-index boundary term. -/
noncomputable def thetaBoundaryPhaseFx (q P S D m n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) : GFx :=
  let R := thetaBoundaryPhase_rep S D m n z τ hz hτ
  ratUnitPhaseFx q P R.numerator R.denominator

/-- Certified approximation to the actual unit phase in thetaBoundary. -/
theorem thetaBoundaryPhaseFx_error (q P S D m n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (thetaBoundaryPhaseFx q P S D m n z τ hz hτ) -
        unitPhase (thetaBoundaryPhaseArg m n z τ)‖ ≤ thetaRationalPhaseError q P := by
  let R := thetaBoundaryPhase_rep S D m n z τ hz hτ
  have h := ratUnitPhaseFx_error q P R.numerator R.denominator R.denominator_pos hq hP
  change ‖GFx.val (q + 2) (ratUnitPhaseFx q P R.numerator R.denominator) -
      unitPhase (thetaBoundaryPhaseArg m n z τ)‖ ≤ thetaRationalPhaseError q P
  rw [← R.value_eq]
  simpa [thetaRationalPhaseError] using h

end ThreeTen
end DirichletDivisor
