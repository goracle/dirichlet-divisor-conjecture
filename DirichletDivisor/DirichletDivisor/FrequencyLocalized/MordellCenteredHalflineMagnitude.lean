module

public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteRecursion
public import DirichletDivisor.FrequencyLocalized.ThetaGeometricPairFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit magnitude bound for centered paired Mordell half-lines

For a centered argument |u| ≤ 1/2, the linear exponential in the Mordell
integrand is dominated by the real growth of cosh(πθy). The remaining
integrand is bounded by 4 exp(-πσy²), uniformly in u. Integrating gives
‖mordellHalf σ u‖ ≤ 2/√σ and hence

  ‖mordellHalf σ u + mordellHalf σ (-u)‖ ≤ 4/√σ.

This closes the magnitude contract needed by the signed concrete theta
boundary evaluator with an explicit bound depending only on σ.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Norm of the Mordell numerator, with the real linear growth displayed. -/
theorem mordellNum_norm_eq (σ u y : ℝ) :
    ‖mordellNum σ u y‖ =
      Real.exp (-(Real.pi * σ) * y ^ 2 -
        (2 * Real.pi * u * mordellC) * y) := by
  rw [mordellNum, Complex.norm_exp]
  have hre :
      (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
        (-(((2 * Real.pi * u : ℝ) : ℂ) * mordellTheta)) *
          (y : ℂ) + 0).re =
        -(Real.pi * σ) * y ^ 2 -
          (2 * Real.pi * u * mordellC) * y := by
    have hy2 : ((y : ℂ) ^ 2).re = y ^ 2 := by
      rw [← Complex.ofReal_pow, Complex.ofReal_re]
    simp [Complex.add_re, Complex.mul_re, mordellTheta_re, hy2]
    <;> ring
  rw [hre]

/-- The full Gaussian majorant is integrable. -/
theorem mordellGaussianMajorant_integrable (σ : ℝ) (hσ : 0 < σ) :
    MeasureTheory.Integrable
      (fun y : ℝ => 4 * Real.exp (-(Real.pi * σ) * y ^ 2)) := by
  exact (integrable_exp_neg_mul_sq (mul_pos Real.pi_pos hσ)).const_mul 4

/-- Pointwise Gaussian majorant for the half-line Mordell integrand. The
lower bound u ≥ -1/2 is exactly what is needed for y ≥ 0. -/
theorem mordellG_norm_le_gaussian
    (σ u y : ℝ) (hσ : 0 < σ)
    (hu : -(1 / 2 : ℝ) ≤ u) (hy : 0 ≤ y) :
    ‖mordellG σ u y‖ ≤
      4 * Real.exp (-(Real.pi * σ) * y ^ 2) := by
  let a : ℝ := Real.pi * mordellC * y
  let den : ℝ :=
    ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖
  have hc : 0 ≤ a := by
    dsimp [a]
    exact mul_nonneg (mul_nonneg Real.pi_pos.le mordellC_pos.le) hy
  have hlin : -2 * u * a ≤ a := by
    dsimp [a]
    have hmul := mul_nonneg (by linarith : 0 ≤ 2 * u + 1)
      (mul_nonneg (mul_nonneg Real.pi_pos.le mordellC_pos.le) hy)
    nlinarith
  have hExp : Real.exp (-2 * u * a) ≤ Real.exp a :=
    Real.exp_le_exp.mpr hlin
  have hExpCosh : Real.exp a ≤ 2 * Real.cosh a := by
    rw [Real.cosh_eq]
    have hp := Real.exp_pos (-a)
    nlinarith
  have hden : Real.cosh a / 2 ≤ den := by
    dsimp [den, a]
    exact norm_cosh_real_ge_half y
  have hdenpos : 0 < den := by
    dsimp [den]
    exact lt_of_lt_of_le (by norm_num) (one_le_norm_cosh_mordell y)
  have hratio : Real.exp (-2 * u * a) / den ≤ 4 := by
    apply (div_le_iff₀ hdenpos).2
    calc
      Real.exp (-2 * u * a) ≤ Real.exp a := hExp
      _ ≤ 2 * Real.cosh a := hExpCosh
      _ ≤ 4 * den := by linarith
  have hnum :
      ‖mordellNum σ u y‖ =
        Real.exp (-(Real.pi * σ) * y ^ 2) *
          Real.exp (-2 * u * a) := by
    rw [mordellNum_norm_eq]
    dsimp [a]
    rw [← Real.exp_add]
    congr 1
    ring
  have hfactor :
      Real.exp (-(Real.pi * σ) * y ^ 2 - 2 * u * a) / den =
        Real.exp (-(Real.pi * σ) * y ^ 2) *
          (Real.exp (-2 * u * a) / den) := by
    have hsplit : -(Real.pi * σ) * y ^ 2 - 2 * u * a =
        -(Real.pi * σ) * y ^ 2 + (-2 * u * a) := by ring
    rw [hsplit, Real.exp_add]
    ring
  calc
    ‖mordellG σ u y‖ =
        Real.exp (-(Real.pi * σ) * y ^ 2 - 2 * u * a) / den := by
          rw [mordellG, norm_div, mordellNum_norm_eq]
          have hexp : -(Real.pi * σ) * y ^ 2 - (2 * Real.pi * u * mordellC) * y =
              -(Real.pi * σ) * y ^ 2 - 2 * u * a := by
            dsimp [a]
            ring
          rw [hexp]
    _ = Real.exp (-(Real.pi * σ) * y ^ 2) *
          (Real.exp (-2 * u * a) / den) := hfactor
    _ ≤ Real.exp (-(Real.pi * σ) * y ^ 2) * 4 :=
      mul_le_mul_of_nonneg_left hratio (Real.exp_pos _).le
    _ = 4 * Real.exp (-(Real.pi * σ) * y ^ 2) := by ring

/-- One centered half-line integral is bounded by the half-Gaussian mass. -/
theorem mordellHalf_norm_le_of_lower_bound
    (σ u : ℝ) (hσ : 0 < σ)
    (hu : -(1 / 2 : ℝ) ≤ u) :
    ‖mordellHalf σ u‖ ≤ 2 / Real.sqrt σ := by
  let g : ℝ → ℝ := fun y => 4 * Real.exp (-(Real.pi * σ) * y ^ 2)
  have hmajor : MeasureTheory.IntegrableOn g (Set.Ioi (0 : ℝ)) :=
    (mordellGaussianMajorant_integrable σ hσ).integrableOn
  have hpoint :
      ∀ᵐ y ∂(MeasureTheory.volume.restrict (Set.Ioi (0 : ℝ))),
        ‖mordellG σ u y‖ ≤ g y := by
    refine (MeasureTheory.ae_restrict_iff' measurableSet_Ioi).2
      (Filter.Eventually.of_forall (fun y hy => ?_))
    exact mordellG_norm_le_gaussian σ u y hσ hu hy.le
  have hnorm :=
    MeasureTheory.norm_integral_le_of_norm_le
      (μ := MeasureTheory.volume.restrict (Set.Ioi (0 : ℝ)))
      hmajor hpoint
  have hmass : (∫ y in Set.Ioi (0 : ℝ), g y) =
      4 * gaussMoment σ 0 := by
    rw [MeasureTheory.integral_const_mul]
    refine congrArg (fun x : ℝ => 4 * x) ?_
    unfold gaussMoment
    refine MeasureTheory.setIntegral_congr_fun measurableSet_Ioi (fun y hy => ?_)
    simp [g]
  have hmass' : 4 * gaussMoment σ 0 = 2 / Real.sqrt σ := by
    rw [gaussMoment_zero σ hσ]
    have hs : Real.sqrt σ ≠ 0 := (Real.sqrt_pos.2 hσ).ne'
    field_simp [hs] <;> norm_num
  unfold mordellHalf
  calc
    ‖∫ y in Set.Ioi (0 : ℝ), mordellG σ u y‖
        ≤ ∫ y in Set.Ioi (0 : ℝ), g y := hnorm
    _ = 4 * gaussMoment σ 0 := hmass
    _ = 2 / Real.sqrt σ := hmass'

/-- Explicit paired-half-line magnitude for every centered real argument. -/
theorem mordellHalf_pair_norm_le_centered
    (σ u : ℝ) (hσ : 0 < σ) (hu : |u| ≤ 1 / 2) :
    ‖mordellHalf σ u + mordellHalf σ (-u)‖ ≤
      4 / Real.sqrt σ := by
  have huLo : -(1 / 2 : ℝ) ≤ u := (abs_le.mp hu).1
  have huHi : -(1 / 2 : ℝ) ≤ -u := by
    have h := (abs_le.mp hu).2
    linarith
  have hplus := mordellHalf_norm_le_of_lower_bound σ u hσ huLo
  have hminus := mordellHalf_norm_le_of_lower_bound σ (-u) hσ huHi
  calc
    ‖mordellHalf σ u + mordellHalf σ (-u)‖
        ≤ ‖mordellHalf σ u‖ + ‖mordellHalf σ (-u)‖ :=
          norm_add_le _ _
    _ ≤ 2 / Real.sqrt σ + 2 / Real.sqrt σ :=
      add_le_add hplus hminus
    _ = 4 / Real.sqrt σ := by ring

/-- Fully instantiated centered half-line magnitude oracle. Its bound is
4/√(2τ), with no dependence on a caller-supplied analytic estimate. -/
noncomputable def thetaCenteredHalflineMagnitudeOracleConcrete :
    ThetaCenteredHalflineMagnitudeOracle where
  bound := fun S D boundaryM boundaryN z τ hz hτ hτpos hτ4 =>
    4 / Real.sqrt (2 * τ)
  bound_spec := by
    intro S D boundaryM boundaryN z τ hz hτ hτpos hτ4
    let R :=
      mordellKernelBoundaryCenteredRep
        S D boundaryM boundaryN z τ hz hτ
    have hcenter :
        |mordellCenteredRationalValue R| ≤ 1 / 2 := by
      unfold mordellCenteredRationalValue
      exact R.centered_abs_le
    simpa using
      mordellHalf_pair_norm_le_centered (2 * τ)
        (mordellCenteredRationalValue R) (by positivity) hcenter

/-- End-to-end fixed-point theta evaluation with both recursive leaves
instantiated: the geometric leaf is division-free and the centered
Mordell magnitude is the explicit Gaussian bound 4/√(2τ). -/
theorem thetaEvalFixedPointConcreteClosed_error
    (q P Q C N Jr K n S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτ0 : 0 ≤ τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2)) :
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointConcreteWithGeometricLeaf
          q P Q C N Jr K n S D z τ hz hτRat hτ4) -
      thetaSum n z τ‖ ≤
      thetaEvalFixedPointConcreteErrorAux
        thetaFixedPointGeometricLeafConcrete
        thetaCenteredHalflineMagnitudeOracleConcrete
        q P Q C N Jr K (Nat.log 2 n + 1) n S D z τ
        hz hτRat hτ4 := by
  exact thetaEvalFixedPointConcreteWithGeometricLeaf_error
    thetaCenteredHalflineMagnitudeOracleConcrete
    q P Q C N Jr K n S D z τ hz hτRat hτ0 hτ4
    hq hP hK hJr hNprecision

end ThreeTen
end DirichletDivisor
