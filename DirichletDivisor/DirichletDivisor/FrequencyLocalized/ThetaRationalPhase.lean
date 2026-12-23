module

public import DirichletDivisor.FrequencyLocalized.ThetaTauRational
public import DirichletDivisor.FrequencyLocalized.ThetaZeroLeaf
public import DirichletDivisor.FrequencyLocalized.FixedPointUnitPhase
public import DirichletDivisor.FrequencyLocalized.FixedPointEntireInputs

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
noncomputable def thetaBoundaryPhaseArg (m n : ℕ) (z τ : ℝ) : ℝ :=
  (m : ℝ) / 2 + ((n : ℝ) - 1 / 2) *
    (z + τ * ((n : ℝ) - 1 / 2))

/-- The prefactor phase has an explicit rational representation. -/
theorem thetaPrefactorPhase_nonempty (S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) :
    Nonempty (ThetaPhaseRep (8 * S ^ 2 * D) (1 / 8 - z ^ 2 / (4 * τ))) := by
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
  refine ⟨⟨a, b, hbPos, hbLe, ?_⟩⟩
  dsimp [a, b]
  rw [hzEq, hτEq, ← huCastR]
  push_cast
  field_simp [ne_of_gt hsR, ne_of_gt hvR, ne_of_gt huR] <;> ring

/-- The prefactor phase representation (chosen noncomputably). -/
noncomputable def thetaPrefactorPhase_rep (S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) :
    ThetaPhaseRep (8 * S ^ 2 * D) (1 / 8 - z ^ 2 / (4 * τ)) :=
  Classical.choice (thetaPrefactorPhase_nonempty S D z τ hz hτ hτ0 hτ4)

/-- Every natural-index boundary phase has an explicit rational representation. -/
theorem thetaBoundaryPhase_nonempty (S D m n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    Nonempty (ThetaPhaseRep (8 * S * D) (thetaBoundaryPhaseArg m n z τ)) := by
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
  refine ⟨⟨a, b, hbPos, hbLe, ?_⟩⟩
  unfold thetaBoundaryPhaseArg
  dsimp [a, b]
  rw [hzEq, hτEq]
  push_cast
  field_simp [ne_of_gt hsR, ne_of_gt hvR] <;> ring

/-- The boundary phase representation (chosen noncomputably). -/
noncomputable def thetaBoundaryPhase_rep (S D m n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) :
    ThetaPhaseRep (8 * S * D) (thetaBoundaryPhaseArg m n z τ) :=
  Classical.choice (thetaBoundaryPhase_nonempty S D m n z τ hz hτ)

/-- The common numerical error supplied by the fixed-point rational phase evaluator. -/
noncomputable def thetaRationalPhaseError (q P : ℕ) : ℝ :=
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
  rw [← R.value_eq] at h
  simpa [thetaRationalPhaseError] using h


/-- Natural numerator/denominator data extracted from a positive ThetaTauRat coefficient. -/
structure ThetaTauNatRep (D : ℕ) (τ : ℝ) where
  numerator : ℕ
  denominator : ℕ
  numerator_pos : 0 < numerator
  denominator_pos : 0 < denominator
  denominator_le : denominator ≤ D
  value_eq : τ = (numerator : ℝ) / (2 * (denominator : ℝ))

/-- A positive rational theta coefficient can be represented with natural numerator data. -/
theorem thetaTauRat_natRep_nonempty (D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ)
    (hτ0 : 0 < τ) : Nonempty (ThetaTauNatRep D τ) := by
  obtain ⟨u, v, hv, hvD, hτEq⟩ := hτ
  have hvR : (0 : ℝ) < v := by exact_mod_cast hv
  have huR : (0 : ℝ) < u := by
    by_contra h
    have hu0 : (u : ℝ) ≤ 0 := le_of_not_gt h
    have hquot : (u : ℝ) / (2 * (v : ℝ)) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hu0 (by positivity)
    rw [← hτEq] at hτ0
    linarith
  have huInt : 0 < u := by exact_mod_cast huR
  have huCast : (u.toNat : ℤ) = u := Int.toNat_of_nonneg huInt.le
  have huNat : 0 < u.toNat := by
    have hpos : (0 : ℤ) < (u.toNat : ℤ) := by rw [huCast]; exact huInt
    exact_mod_cast hpos
  have huCastR : (u.toNat : ℝ) = (u : ℝ) := by exact_mod_cast huCast
  refine ⟨⟨u.toNat, v, huNat, hv, hvD, ?_⟩⟩
  rw [hτEq, ← huCastR]

/-- Chosen natural representation. -/
noncomputable def thetaTauRat_natRep (D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ)
    (hτ0 : 0 < τ) : ThetaTauNatRep D τ :=
  Classical.choice (thetaTauRat_natRep_nonempty D τ hτ hτ0)

/-- Fixed-point amplitude 1/sqrt(2τ), using the integer square root of v/u. -/
noncomputable def thetaPrefactorAmplitudeFx (p D : ℕ) (τ : ℝ)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) : GFx :=
  let R := thetaTauRat_natRep D τ hτ hτ0
  ⟨(sqrtRatFx p R.denominator R.numerator : ℤ), 0⟩

/-- The integer-square-root word approximates the actual theta-prefactor amplitude. -/
theorem thetaPrefactorAmplitudeFx_error (p D : ℕ) (τ : ℝ)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) :
    ‖GFx.val p (thetaPrefactorAmplitudeFx p D τ hτ hτ0) -
        ((1 / Real.sqrt (2 * τ) : ℝ) : ℂ)‖ ≤ 1 / 2 ^ p := by
  let R := thetaTauRat_natRep D τ hτ hτ0
  let A : ℝ := 1 / Real.sqrt (2 * τ)
  have hA0 : 0 ≤ A := by positivity
  have hA2 : A ^ 2 = (R.denominator : ℝ) / (R.numerator : ℝ) := by
    dsimp [A]
    rw [div_pow, Real.sq_sqrt (by positivity : 0 ≤ 2 * τ)]
    norm_num
    have hd : (R.denominator : ℝ) ≠ 0 := by exact_mod_cast R.denominator_pos.ne'
    have h2 : (R.numerator : ℝ) = τ * (2 * (R.denominator : ℝ)) := by
      have h := R.value_eq
      rw [eq_div_iff (mul_ne_zero two_ne_zero hd)] at h
      linarith
    rw [h2]
    field_simp [hτ0.ne', hd]
    <;> ring
  have hsqrt := sqrtRatFx_error p R.denominator R.numerator R.numerator_pos A hA0 hA2
  change ‖GFx.val p ⟨(sqrtRatFx p R.denominator R.numerator : ℤ), 0⟩ -
      (A : ℂ)‖ ≤ 1 / 2 ^ p
  rw [val_real_sub]
  exact hsqrt

/-- One fixed-point word for the complete theta prefactor, including its amplitude. -/
noncomputable def thetaPrefactorFx (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) : GFx :=
  GFx.mulR (q + 2)
    (thetaPrefactorAmplitudeFx (q + 2) D τ hτ hτ0)
    (thetaPrefactorPhaseFx q P S D z τ hz hτ hτ0 hτ4)

/-- Error of the complete fixed-point theta prefactor.  The three terms are the rounded
multiplication, the amplitude error, and the phase error multiplied by the approximate
amplitude. -/
theorem thetaPrefactorFx_error (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (thetaPrefactorFx q P S D z τ hz hτ hτ0 hτ4) -
        thetaPrefactor z τ‖ ≤
      2 / 2 ^ (q + 2) +
        (1 / Real.sqrt (2 * τ) + 1 / 2 ^ (q + 2)) *
          thetaRationalPhaseError q P := by
  let A : ℝ := 1 / Real.sqrt (2 * τ)
  let δ : ℝ := 1 / 2 ^ (q + 2)
  let U : ℂ := unitPhase (1 / 8 - z ^ 2 / (4 * τ))
  let aHat : ℂ := GFx.val (q + 2)
    (thetaPrefactorAmplitudeFx (q + 2) D τ hτ hτ0)
  let pHat : ℂ := GFx.val (q + 2)
    (thetaPrefactorPhaseFx q P S D z τ hz hτ hτ0 hτ4)
  have hA0 : 0 ≤ A := by positivity
  have hAcast : ‖(A : ℂ)‖ = A := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hA0]
  have hU : ‖U‖ = 1 := by
    dsimp [U]
    exact unitPhase_norm _
  have hAmp0 := thetaPrefactorAmplitudeFx_error (q + 2) D τ hτ hτ0
  have hAmp : ‖aHat - (A : ℂ)‖ ≤ δ := by
    change ‖GFx.val (q + 2)
      (thetaPrefactorAmplitudeFx (q + 2) D τ hτ hτ0) -
        ((1 / Real.sqrt (2 * τ) : ℝ) : ℂ)‖ ≤ 1 / 2 ^ (q + 2)
    simpa [aHat, A, δ] using hAmp0
  have hPhase0 := thetaPrefactorPhaseFx_error q P S D z τ hz hτ hτ0 hτ4 hq hP
  have hPhase : ‖pHat - U‖ ≤ thetaRationalPhaseError q P := by
    change ‖GFx.val (q + 2)
      (thetaPrefactorPhaseFx q P S D z τ hz hτ hτ0 hτ4) -
        unitPhase (1 / 8 - z ^ 2 / (4 * τ))‖ ≤ thetaRationalPhaseError q P
    simpa [pHat, U] using hPhase0
  have hAhat : ‖aHat‖ ≤ A + δ := by
    calc
      ‖aHat‖ = ‖(aHat - (A : ℂ)) + (A : ℂ)‖ := by congr 1; ring
      _ ≤ ‖aHat - (A : ℂ)‖ + ‖(A : ℂ)‖ := norm_add_le _ _
      _ = ‖aHat - (A : ℂ)‖ + A := by rw [hAcast]
      _ ≤ δ + A := add_le_add hAmp le_rfl
      _ = A + δ := by ring
  have hproduct :
      ‖aHat * pHat - (A : ℂ) * U‖ ≤
        (A + δ) * thetaRationalPhaseError q P + δ := by
    have heq : aHat * pHat - (A : ℂ) * U =
        aHat * (pHat - U) + (aHat - (A : ℂ)) * U := by ring
    rw [heq]
    calc
      ‖aHat * (pHat - U) + (aHat - (A : ℂ)) * U‖
          ≤ ‖aHat * (pHat - U)‖ + ‖(aHat - (A : ℂ)) * U‖ :=
            norm_add_le _ _
      _ = ‖aHat‖ * ‖pHat - U‖ + ‖aHat - (A : ℂ)‖ * ‖U‖ := by
            rw [norm_mul, norm_mul]
      _ ≤ (A + δ) * thetaRationalPhaseError q P + δ := by
            have h1 := mul_le_mul hAhat hPhase (norm_nonneg _) (by positivity)
            have h2 : ‖aHat - (A : ℂ)‖ * ‖U‖ ≤ δ := by
              rw [hU, mul_one]
              exact hAmp
            exact add_le_add h1 h2
  have hfac : (A : ℂ) * U = thetaPrefactor z τ := by
    dsimp [A, U]
    unfold thetaPrefactor
    rw [Complex.ofReal_div, Complex.ofReal_one]
    ring
  have hround := GFx.mulR_error (q + 2)
    (thetaPrefactorAmplitudeFx (q + 2) D τ hτ hτ0)
    (thetaPrefactorPhaseFx q P S D z τ hz hτ hτ0 hτ4)
  have hround' :
      ‖GFx.val (q + 2) (thetaPrefactorFx q P S D z τ hz hτ hτ0 hτ4) -
        aHat * pHat‖ ≤ δ := by
    simpa [thetaPrefactorFx, aHat, pHat, δ] using hround
  calc
    ‖GFx.val (q + 2) (thetaPrefactorFx q P S D z τ hz hτ hτ0 hτ4) -
        thetaPrefactor z τ‖
        ≤ ‖GFx.val (q + 2)
            (thetaPrefactorFx q P S D z τ hz hτ hτ0 hτ4) - aHat * pHat‖ +
          ‖aHat * pHat - thetaPrefactor z τ‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ δ + ((A + δ) * thetaRationalPhaseError q P + δ) := by
          apply add_le_add hround'
          simpa [hfac] using hproduct
    _ = 2 / 2 ^ (q + 2) +
        (1 / Real.sqrt (2 * τ) + 1 / 2 ^ (q + 2)) *
          thetaRationalPhaseError q P := by
          dsimp [A, δ]
          ring



/-- The exact fixed-point word for the scalar factor I/2. -/
def thetaBoundaryHalfImagFx (p : ℕ) : GFx :=
  ⟨0, 2 ^ (p - 1)⟩

theorem thetaBoundaryHalfImagFx_val (p : ℕ) (hp : 1 ≤ p) :
    GFx.val p (thetaBoundaryHalfImagFx p) = Complex.I / 2 := by
  apply Complex.ext
  · simp [GFx.val, thetaBoundaryHalfImagFx]
  · have him : (Complex.I / 2).im = (1 : ℝ) / 2 := by norm_num
    rw [him]
    obtain ⟨k, rfl⟩ : ∃ k, p = k + 1 := ⟨p - 1, by omega⟩
    simp [GFx.val, thetaBoundaryHalfImagFx, pow_succ]
    <;> field_simp

/-- Fixed-point boundary term from a supplied fixed-point Mordell-kernel value.
The remaining kernel evaluator supplies kHat; this theorem isolates the phase/amplitude
multiplication and its numerical error. -/
noncomputable def thetaBoundaryTermFx (q P S D m n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (kHat : GFx) : GFx :=
  GFx.mulR (q + 2) (thetaBoundaryHalfImagFx (q + 2))
    (GFx.mulR (q + 2)
      (thetaBoundaryPhaseFx q P S D m n z τ hz hτ) kHat)

/-- Error of the fixed-point boundary multiplication, assuming a certified fixed-point
approximation kHat to the queried Mordell-kernel value. -/
theorem thetaBoundaryTermFx_error
    (q P S D m n : ℕ) (z τ : ℝ) (K : ℝ → ℂ) (kHat : GFx)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (δK B : ℝ)
    (hk : ‖GFx.val (q + 2) kHat -
      K (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2)‖ ≤ δK)
    (hK : ‖K (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2)‖ ≤ B) :
    ‖GFx.val (q + 2) (thetaBoundaryTermFx q P S D m n z τ hz hτ kHat) -
        thetaBoundary K z τ m n‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / 2) * (1 / 2 ^ (q + 2) +
          (1 + thetaRationalPhaseError q P) * δK +
            thetaRationalPhaseError q P * B) := by
  let p : ℕ := q + 2
  let δ : ℝ := 1 / 2 ^ p
  let ε : ℝ := thetaRationalPhaseError q P
  let u : ℝ := z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2
  let ph : ℂ := unitPhase (thetaBoundaryPhaseArg m n z τ)
  let phHat : ℂ := GFx.val p (thetaBoundaryPhaseFx q P S D m n z τ hz hτ)
  let kVal : ℂ := GFx.val p kHat
  let innerWord : GFx :=
    GFx.mulR p (thetaBoundaryPhaseFx q P S D m n z τ hz hτ) kHat
  let innerVal : ℂ := GFx.val p innerWord
  let halfWord : GFx := thetaBoundaryHalfImagFx p
  let halfVal : ℂ := GFx.val p halfWord
  have hp : 1 ≤ p := by dsimp [p]; omega
  have hε0 : 0 ≤ ε := by
    dsimp [ε, thetaRationalPhaseError]
    positivity
  have hphase0 := thetaBoundaryPhaseFx_error q P S D m n z τ hz hτ hq hP
  have hphase : ‖phHat - ph‖ ≤ ε := by
    change
      ‖GFx.val p (thetaBoundaryPhaseFx q P S D m n z τ hz hτ) -
        unitPhase (thetaBoundaryPhaseArg m n z τ)‖ ≤ ε
    simpa [phHat, ph, p, ε, thetaRationalPhaseError] using hphase0
  have hphNorm : ‖ph‖ = 1 := by
    dsimp [ph]
    exact unitPhase_norm _
  have hphHatNorm : ‖phHat‖ ≤ 1 + ε := by
    calc
      ‖phHat‖ = ‖(phHat - ph) + ph‖ := by congr 1; ring
      _ ≤ ‖phHat - ph‖ + ‖ph‖ := norm_add_le _ _
      _ ≤ ε + 1 := add_le_add hphase (le_of_eq hphNorm)
      _ = 1 + ε := by ring
  have hk' : ‖kVal - K u‖ ≤ δK := by
    simpa [kVal, u] using hk
  have hK' : ‖K u‖ ≤ B := by
    simpa [u] using hK
  have hsplit : phHat * kVal - ph * K u =
      phHat * (kVal - K u) + (phHat - ph) * K u := by ring
  have hproduct : ‖phHat * kVal - ph * K u‖ ≤
      (1 + ε) * δK + ε * B := by
    rw [hsplit]
    calc
      ‖phHat * (kVal - K u) + (phHat - ph) * K u‖
          ≤ ‖phHat * (kVal - K u)‖ + ‖(phHat - ph) * K u‖ :=
            norm_add_le _ _
      _ = ‖phHat‖ * ‖kVal - K u‖ + ‖phHat - ph‖ * ‖K u‖ := by
            rw [norm_mul, norm_mul]
      _ ≤ (1 + ε) * δK + ε * B := by
            have h1 := mul_le_mul hphHatNorm hk' (norm_nonneg _) (by positivity)
            have h2 := mul_le_mul hphase hK' (norm_nonneg _) hε0
            exact add_le_add h1 h2
  have hroundInner0 := GFx.mulR_error p
    (thetaBoundaryPhaseFx q P S D m n z τ hz hτ) kHat
  have hroundInner : ‖innerVal - phHat * kVal‖ ≤ δ := by
    simpa [innerVal, innerWord, phHat, kVal, p, δ] using hroundInner0
  have hinner : ‖innerVal - ph * K u‖ ≤
      δ + (1 + ε) * δK + ε * B := by
    calc
      ‖innerVal - ph * K u‖ ≤
          ‖innerVal - phHat * kVal‖ + ‖phHat * kVal - ph * K u‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ δ + ((1 + ε) * δK + ε * B) := add_le_add hroundInner hproduct
      _ = δ + (1 + ε) * δK + ε * B := by ring
  have hhalf : halfVal = Complex.I / 2 := by
    simpa [halfVal, halfWord, p] using thetaBoundaryHalfImagFx_val p hp
  have hhalfNorm : ‖halfVal‖ = 1 / 2 := by
    rw [hhalf]
    norm_num
  have hroundOuter0 := GFx.mulR_error p halfWord innerWord
  have hroundOuter : ‖GFx.val p (GFx.mulR p halfWord innerWord) -
      halfVal * innerVal‖ ≤ δ := by
    simpa [halfVal, innerVal, halfWord, innerWord, p, δ] using hroundOuter0
  have htarget :
      thetaBoundary K z τ m n = halfVal * (ph * K u) := by
    rw [hhalf]
    change thetaBoundaryR K z τ (m : ℝ) (n : ℝ) = _
    unfold thetaBoundaryR
    dsimp [ph, u, thetaBoundaryPhaseArg] <;> ring
  calc
    ‖GFx.val p (thetaBoundaryTermFx q P S D m n z τ hz hτ kHat) -
        thetaBoundary K z τ m n‖
        = ‖GFx.val p (GFx.mulR p halfWord innerWord) -
            halfVal * (ph * K u)‖ := by
              rw [show thetaBoundaryTermFx q P S D m n z τ hz hτ kHat =
                GFx.mulR p halfWord innerWord by rfl, htarget]
    _ ≤ ‖GFx.val p (GFx.mulR p halfWord innerWord) - halfVal * innerVal‖ +
        ‖halfVal * innerVal - halfVal * (ph * K u)‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ δ + (1 / 2) * (δ + (1 + ε) * δK + ε * B) := by
          refine add_le_add hroundOuter ?_
          rw [← mul_sub, norm_mul, hhalfNorm]
          exact mul_le_mul_of_nonneg_left hinner (by norm_num)
    _ = 1 / 2 ^ (q + 2) +
        (1 / 2) * (1 / 2 ^ (q + 2) +
          (1 + thetaRationalPhaseError q P) * δK +
            thetaRationalPhaseError q P * B) := by
          dsimp [δ, ε, p]

end ThreeTen
end DirichletDivisor
