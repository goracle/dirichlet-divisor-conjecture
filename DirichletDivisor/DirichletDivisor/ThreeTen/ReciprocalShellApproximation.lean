module

public import DirichletDivisor.ThreeTen.ReciprocalEnvelopeParameters
public import DirichletDivisor.ThreeTen.ReciprocalEnvelopeApproximation

set_option linter.style.whitespace false

@[expose] public section

/-!
# Instantiate the residual-envelope approximation on balanced shells

This module connects the exact rounded keys and the actual floor-defined
block length to the uniform weighted Taylor approximation.  The shell
geometry gives the stronger bound K/B ≤ 1/R_N, so the geometric truncation
error is displayed as an explicit power of 1/R_N.  The factorial Taylor
tail remains a separate term.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The actual signed linear key on the block beginning at X. -/
noncomputable def reciprocalShellLinearKey
    (h N X B : ℕ) : ℤ :=
  reciprocalLinearRoundedKey h N (reciprocalBlockLength N X) B

/-- The actual nonnegative quadratic key on the block beginning at X. -/
noncomputable def reciprocalShellQuadraticKey
    (h N X B : ℕ) : ℤ :=
  reciprocalQuadraticRoundedIntKey h N (reciprocalBlockLength N X) B

/-- The normalized linear rounding error on a balanced-shell block. -/
noncomputable def reciprocalShellDeltaOne
    (h N X B : ℕ) : ℝ :=
  -((h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) /
      (B : ℝ) ^ 2) -
    (reciprocalShellLinearKey h N X B : ℝ)

/-- The normalized quadratic rounding error on a balanced-shell block. -/
noncomputable def reciprocalShellDeltaTwo
    (h N X B : ℕ) : ℝ :=
  (h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 2 /
      (B : ℝ) ^ 3 -
    (reciprocalShellQuadraticKey h N X B : ℝ)

/-- The normalized reciprocal block length K/B. -/
noncomputable def reciprocalShellLambda
    (N X B : ℕ) : ℝ :=
  (reciprocalBlockLength N X : ℝ) / (B : ℝ)

/-- The normalized cubic residual coefficient h N K³/B⁴. -/
noncomputable def reciprocalShellBeta
    (h N X B : ℕ) : ℝ :=
  (h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 3 /
    (B : ℝ) ^ 4

/-- The exact normalized residual phase using the actual shell keys. -/
noncomputable def reciprocalShellResidualModel
    (h N X B : ℕ) (t : ℝ) : ℝ :=
  reciprocalResidualModel
    (reciprocalShellDeltaOne h N X B)
    (reciprocalShellDeltaTwo h N X B)
    (reciprocalShellLambda N X B)
    (reciprocalShellBeta h N X B) t

/-- The actual weighted Taylor polynomial for a balanced-shell block. -/
noncomputable def reciprocalShellWeightedTaylorPolynomial
    (J M N X h B : ℕ) : Polynomial ℂ :=
  reciprocalWeightedEnvelopeTaylorPolynomial J M
    (B : ℝ) (reciprocalBlockLength N X : ℝ)
    (reciprocalShellDeltaOne h N X B)
    (reciprocalShellDeltaTwo h N X B)
    (reciprocalShellLambda N X B)
    (reciprocalShellBeta h N X B)

/-- On the balanced shell, the actual floor block satisfies the sharp
scale bound K/B ≤ 1/R_N. -/
theorem reciprocalBalancedShell_lambda_le_inv_scale
    (N X B : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B) :
    reciprocalShellLambda N X B ≤
      1 / reciprocalQuarterScale N := by
  have hNpos : 0 < N := by omega
  have hN1 : 1 ≤ N := by omega
  have hHpos : 0 < reciprocalHarmonicCutoff N :=
    Nat.lt_of_lt_of_le (by norm_num)
      (reciprocalHarmonicCutoff_ge_two N hN1)
  have hRpos := reciprocalQuarterScale_pos N hNpos
  have hXpos : (0 : ℝ) < X := by
    have hscale :
        0 < (reciprocalHarmonicCutoff N : ℝ) *
          reciprocalQuarterScale N :=
      mul_pos (by exact_mod_cast hHpos) hRpos
    exact lt_of_lt_of_le hscale hXlower
  have hBpos : (0 : ℝ) < (B : ℝ) := by
    exact lt_of_lt_of_le hXpos (by exact_mod_cast hXB)
  have hXBreal : (X : ℝ) ≤ (B : ℝ) := by
    exact_mod_cast hXB
  have hKbound := reciprocalBlockLength_le N X hNpos
  have hKleBdiv :
      (reciprocalBlockLength N X : ℝ) ≤
        (B : ℝ) / reciprocalQuarterScale N :=
    hKbound.trans
      (div_le_div_of_nonneg_right hXBreal hRpos.le)
  change (reciprocalBlockLength N X : ℝ) / (B : ℝ) ≤
    1 / reciprocalQuarterScale N
  apply (div_le_iff₀ hBpos).2
  calc
    (reciprocalBlockLength N X : ℝ) ≤
        (B : ℝ) / reciprocalQuarterScale N := hKleBdiv
    _ = (1 / reciprocalQuarterScale N) * (B : ℝ) := by
      field_simp [hRpos.ne']
      <;> ring

/-- Uniform weighted Taylor approximation on an actual balanced-shell
block.  The phase-smallness condition is expressed using the geometric
scale 1/R_N; the resulting error keeps the geometric truncation and
factorial Taylor tail separate. -/
theorem reciprocalBalancedShell_weightedTaylor_error
    (J M N X h B : ℕ) (t : ℝ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ reciprocalHarmonicCutoff N)
    (ht₀ : 0 ≤ t) (ht₁ : t ≤ 1)
    (hphaseScale :
      2 * Real.pi *
        (1 / reciprocalQuarterScale N) ^ (J + 1) ≤ 1)
    (hTaylor :
      2 * Real.pi * ((J : ℝ) + 2) / ((M : ℝ) + 2) ≤ 1 / 2) :
    ‖(((B : ℝ) +
          (reciprocalBlockLength N X : ℝ) * t : ℝ) : ℂ) *
        unitPhase (reciprocalShellResidualModel h N X B t) -
      (reciprocalShellWeightedTaylorPolynomial J M N X h B).eval
        (t : ℂ)‖ ≤
      ((B : ℝ) + (reciprocalBlockLength N X : ℝ) * t) *
        (4 * Real.pi *
            (1 / reciprocalQuarterScale N) ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ)) := by
  have hparams :=
    reciprocalBalancedEnvelopeParameterBounds
      N X h B hN hXlower hXB hh
  dsimp at hparams
  rcases hparams with
    ⟨hlamNonneg, hlamLeOne, hbetaAbs, hdeltaOne, hdeltaTwo⟩
  have hlamNonneg' :
      0 ≤ reciprocalShellLambda N X B := by
    simpa [reciprocalShellLambda] using hlamNonneg
  have hlamLeOne' :
      reciprocalShellLambda N X B ≤ 1 := by
    simpa [reciprocalShellLambda] using hlamLeOne
  have hbetaAbs' :
      |reciprocalShellBeta h N X B| ≤ 1 := by
    simpa [reciprocalShellBeta] using hbetaAbs
  have hdeltaOne' :
      |reciprocalShellDeltaOne h N X B| ≤ 1 / 2 := by
    unfold reciprocalShellDeltaOne reciprocalShellLinearKey
    convert hdeltaOne using 1 <;> ring_nf
  have hdeltaTwo' :
      |reciprocalShellDeltaTwo h N X B| ≤ 1 / 2 := by
    simpa [reciprocalShellDeltaTwo, reciprocalShellQuadraticKey] using
      hdeltaTwo
  have hlamTight :
      reciprocalShellLambda N X B ≤
        1 / reciprocalQuarterScale N :=
    reciprocalBalancedShell_lambda_le_inv_scale
      N X B hN hXlower hXB
  have hNpos : 0 < N := by omega
  have hRpos := reciprocalQuarterScale_pos N hNpos
  have hInvRnonneg :
      0 ≤ 1 / reciprocalQuarterScale N := by
    positivity
  have hpow_all :
      ∀ n : ℕ,
        (reciprocalShellLambda N X B) ^ n ≤
          (1 / reciprocalQuarterScale N) ^ n := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
        rw [pow_succ, pow_succ]
        exact mul_le_mul ih hlamTight
          (pow_nonneg hlamNonneg' n)
          (pow_nonneg hInvRnonneg n)
  have hpow := hpow_all (J + 1)
  have hgeomFactor :
      |reciprocalShellBeta h N X B| *
          (reciprocalShellLambda N X B) ^ (J + 1) ≤
        (1 / reciprocalQuarterScale N) ^ (J + 1) := by
    calc
      |reciprocalShellBeta h N X B| *
          (reciprocalShellLambda N X B) ^ (J + 1)
        ≤ 1 * (reciprocalShellLambda N X B) ^ (J + 1) :=
          mul_le_mul_of_nonneg_right hbetaAbs'
            (pow_nonneg hlamNonneg' (J + 1))
      _ = (reciprocalShellLambda N X B) ^ (J + 1) := by ring
      _ ≤ (1 / reciprocalQuarterScale N) ^ (J + 1) := hpow
  have hphase :
      2 * Real.pi * |reciprocalShellBeta h N X B| *
          (reciprocalShellLambda N X B) ^ (J + 1) ≤ 1 := by
    calc
      2 * Real.pi * |reciprocalShellBeta h N X B| *
          (reciprocalShellLambda N X B) ^ (J + 1)
        = 2 * Real.pi *
            (|reciprocalShellBeta h N X B| *
              (reciprocalShellLambda N X B) ^ (J + 1)) := by ring
      _ ≤ 2 * Real.pi *
          (1 / reciprocalQuarterScale N) ^ (J + 1) :=
        mul_le_mul_of_nonneg_left hgeomFactor (by positivity)
      _ ≤ 1 := hphaseScale
  have hbase :=
    reciprocalResidualModel_weightedTaylor_error
      J M (B : ℝ) (reciprocalBlockLength N X : ℝ)
      (reciprocalShellDeltaOne h N X B)
      (reciprocalShellDeltaTwo h N X B)
      (reciprocalShellLambda N X B)
      (reciprocalShellBeta h N X B) t
      (by positivity) (by positivity)
      hdeltaOne' hdeltaTwo' hlamNonneg' hlamLeOne'
      hbetaAbs' ht₀ ht₁ hphase hTaylor
  have htail :
      4 * Real.pi * |reciprocalShellBeta h N X B| *
          (reciprocalShellLambda N X B) ^ (J + 1) +
        2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
          (Nat.factorial (M + 1) : ℝ) ≤
      4 * Real.pi * (1 / reciprocalQuarterScale N) ^ (J + 1) +
        2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
          (Nat.factorial (M + 1) : ℝ) := by
    have hmul := mul_le_mul_of_nonneg_left hgeomFactor
      (show 0 ≤ 4 * Real.pi by positivity)
    nlinarith
  have hweight :
      0 ≤ (B : ℝ) + (reciprocalBlockLength N X : ℝ) * t :=
    add_nonneg (by positivity) (mul_nonneg (by positivity) ht₀)
  calc
    ‖(((B : ℝ) +
          (reciprocalBlockLength N X : ℝ) * t : ℝ) : ℂ) *
        unitPhase (reciprocalShellResidualModel h N X B t) -
      (reciprocalShellWeightedTaylorPolynomial J M N X h B).eval
        (t : ℂ)‖
      ≤ ((B : ℝ) + (reciprocalBlockLength N X : ℝ) * t) *
        (4 * Real.pi * |reciprocalShellBeta h N X B| *
            (reciprocalShellLambda N X B) ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ)) := by
          simpa [reciprocalShellResidualModel,
            reciprocalShellWeightedTaylorPolynomial] using hbase
    _ ≤ ((B : ℝ) + (reciprocalBlockLength N X : ℝ) * t) *
        (4 * Real.pi * (1 / reciprocalQuarterScale N) ^ (J + 1) +
          2 * (2 * Real.pi * ((J : ℝ) + 2)) ^ (M + 1) /
            (Nat.factorial (M + 1) : ℝ)) :=
      mul_le_mul_of_nonneg_left htail hweight

end ThreeTen
end DirichletDivisor
