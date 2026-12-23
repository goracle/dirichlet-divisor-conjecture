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


/-- A centered decomposition of a real number in [-2,2] has an integer
quotient of magnitude at most two. -/
theorem mordellCenteredShiftMagnitude_le_two
    {B : ℕ} {x : ℝ} (R : MordellCenteredRationalRep B x)
    (hx : |x| ≤ 2) :
    mordellCenteredShiftMagnitude R.shift ≤ 2 := by
  have hshiftReal : |(R.shift : ℝ)| ≤ 5 / 2 := by
    have h1 := abs_le.mp hx
    have h2 := abs_le.mp R.centered_abs_le
    have h3 := R.value_eq
    rw [abs_le]
    constructor <;> linarith
  have hshiftUpper : R.shift ≤ 2 := by
    by_contra h
    have h3 : (3 : ℤ) ≤ R.shift := by omega
    have h3R : (3 : ℝ) ≤ (R.shift : ℝ) := by exact_mod_cast h3
    have habs : |(R.shift : ℝ)| = (R.shift : ℝ) :=
      abs_of_nonneg (by linarith)
    rw [habs] at hshiftReal
    linarith
  have hshiftLower : -2 ≤ R.shift := by
    by_contra h
    have h3 : R.shift ≤ (-3 : ℤ) := by omega
    have h3R : (R.shift : ℝ) ≤ -3 := by exact_mod_cast h3
    have habs : |(R.shift : ℝ)| = -(R.shift : ℝ) :=
      abs_of_nonpos (by linarith)
    rw [habs] at hshiftReal
    linarith
  have habsInt : abs R.shift ≤ 2 := abs_le.2 ⟨hshiftLower, hshiftUpper⟩
  have hmag := mordellCenteredShiftMagnitude_cast R.shift
  have hmagInt :
      (mordellCenteredShiftMagnitude R.shift : ℤ) ≤ 2 := by
    rw [hmag]
    exact habsInt
  exact_mod_cast hmagInt

/-- The dual-boundary kernel argument remains in [-2,2] when the linear
parameter is normalized. The floor in thetaDualLen is essential here: it
leaves a remainder in [0,1). -/
theorem mordellKernelBoundaryArg_dual_abs_le
    (n : ℕ) (z τ : ℝ) (hz : |z| ≤ 1 / 2)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    |mordellKernelBoundaryArg (thetaDualLen n τ) n z τ| ≤ 2 := by
  let mDual := thetaDualLen n τ
  have hmlo : (mDual : ℝ) ≤ 2 * (n : ℝ) * τ := by
    exact Nat.floor_le (by positivity)
  have hmhi : 2 * (n : ℝ) * τ < (mDual : ℝ) + 1 := by
    exact Nat.lt_floor_add_one _
  have hremLo : 0 ≤ 2 * (n : ℝ) * τ - (mDual : ℝ) := by
    linarith
  have hremHi : 2 * (n : ℝ) * τ - (mDual : ℝ) ≤ 1 := by
    linarith
  have hz' := abs_le.mp hz
  have harg :
      mordellKernelBoundaryArg mDual n z τ =
        z + (2 * (n : ℝ) * τ - (mDual : ℝ)) - τ + 1 / 2 := by
    unfold mordellKernelBoundaryArg
    dsimp [mDual, thetaDualLen]
    push_cast
    ring
  rw [harg, abs_le]
  constructor <;> nlinarith

/-- The zero-index boundary kernel argument is also uniformly bounded in
[-2,2] for normalized linear parameters. -/
theorem mordellKernelBoundaryArg_zero_abs_le
    (z τ : ℝ) (hz : |z| ≤ 1 / 2)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    |mordellKernelBoundaryArg 0 0 z τ| ≤ 2 := by
  have hz' := abs_le.mp hz
  rw [show mordellKernelBoundaryArg 0 0 z τ = z - τ + 1 / 2 by
    unfold mordellKernelBoundaryArg
    push_cast
    ring, abs_le]
  constructor <;> nlinarith

/-- If the actual boundary argument is in [-2,2], the signed kernel
magnitude bound is at most 8/√(2τ), after inserting the explicit Gaussian
half-line oracle. -/
theorem mordellKernelBoundarySignedConcreteMagnitudeBound_le_of_arg_abs_le
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (hτpos : 0 < τ)
    (harg : |mordellKernelBoundaryArg boundaryM boundaryN z τ| ≤ 2) :
    mordellKernelBoundarySignedConcreteMagnitudeBound
        S D boundaryM boundaryN z τ hz hτ (4 / Real.sqrt (2 * τ)) ≤
      8 / Real.sqrt (2 * τ) := by
  let R := mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ
  have hshift := mordellCenteredShiftMagnitude_le_two R harg
  have hshiftR :
      (mordellCenteredShiftMagnitude R.shift : ℝ) ≤ 2 := by
    exact_mod_cast hshift
  change
    4 / Real.sqrt (2 * τ) +
      (mordellCenteredShiftMagnitude R.shift : ℝ) *
        (2 / Real.sqrt (2 * τ)) ≤
      8 / Real.sqrt (2 * τ)
  have hroot : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by linarith)
  calc
    4 / Real.sqrt (2 * τ) +
        (mordellCenteredShiftMagnitude R.shift : ℝ) *
          (2 / Real.sqrt (2 * τ))
        ≤ 4 / Real.sqrt (2 * τ) + 2 * (2 / Real.sqrt (2 * τ)) := by
          exact add_le_add le_rfl
            (mul_le_mul_of_nonneg_right hshiftR
              (show (0 : ℝ) ≤ 2 / Real.sqrt (2 * τ) from
                div_nonneg (by norm_num) hroot.le))
    _ = 8 / Real.sqrt (2 * τ) := by ring

/-- Rationality of τ turns the preceding magnitude bound into the simple
uniform envelope 8√D. -/
theorem mordellKernelBoundarySignedConcreteMagnitudeBound_le_sqrtD
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτpos : 0 < τ)
    (harg : |mordellKernelBoundaryArg boundaryM boundaryN z τ| ≤ 2) :
    mordellKernelBoundarySignedConcreteMagnitudeBound
        S D boundaryM boundaryN z τ hz hτ (4 / Real.sqrt (2 * τ)) ≤
      8 * Real.sqrt (D : ℝ) := by
  have hroot := Real.sqrt_pos.2 (show 0 < 2 * τ by positivity)
  have hD : (0 : ℝ) < D := by
    obtain ⟨u, m, hm, hmD, _⟩ := hτ
    exact_mod_cast (lt_of_lt_of_le hm hmD)
  have hτlower := hτ.lower_bound hτpos
  have hprod : 1 ≤ (D : ℝ) * (2 * τ) := by
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (D : ℝ))] at hτlower
    nlinarith
  have hprodRoot :
      1 ≤ Real.sqrt (D : ℝ) * Real.sqrt (2 * τ) := by
    have h := Real.sqrt_le_sqrt hprod
    simpa [Real.sqrt_mul (Nat.cast_nonneg D)] using h
  have hrecip :
      1 / Real.sqrt (2 * τ) ≤ Real.sqrt (D : ℝ) :=
    (div_le_iff₀ hroot).2 hprodRoot
  have hboundary :=
    mordellKernelBoundarySignedConcreteMagnitudeBound_le_of_arg_abs_le
      S D boundaryM boundaryN z τ hz hτ hτpos harg
  calc
    mordellKernelBoundarySignedConcreteMagnitudeBound
        S D boundaryM boundaryN z τ hz hτ (4 / Real.sqrt (2 * τ))
        ≤ 8 / Real.sqrt (2 * τ) := hboundary
    _ = 8 * (1 / Real.sqrt (2 * τ)) := by ring
    _ ≤ 8 * Real.sqrt (D : ℝ) :=
      mul_le_mul_of_nonneg_left hrecip (by norm_num)


/-- The nonzero theta-boundary kernel has the uniform 8√D magnitude bound
at every normalized recursion level. -/
theorem mordellKernelBoundarySignedConcreteMagnitudeBound_dual_le_sqrtD
    (S D n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hzHalf : |z| ≤ 1 / 2) (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    mordellKernelBoundarySignedConcreteMagnitudeBound
        S D (thetaDualLen n τ) n z τ hz hτ
        (4 / Real.sqrt (2 * τ)) ≤ 8 * Real.sqrt (D : ℝ) := by
  exact mordellKernelBoundarySignedConcreteMagnitudeBound_le_sqrtD
    S D (thetaDualLen n τ) n z τ hz hτ hτpos
    (mordellKernelBoundaryArg_dual_abs_le n z τ hzHalf hτpos hτ4)

/-- The zero-index theta-boundary kernel has the same uniform magnitude
bound as the recursive boundary. -/
theorem mordellKernelBoundarySignedConcreteMagnitudeBound_zero_le_sqrtD
    (S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hzHalf : |z| ≤ 1 / 2) (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    mordellKernelBoundarySignedConcreteMagnitudeBound
        S D 0 0 z τ hz hτ (4 / Real.sqrt (2 * τ)) ≤
      8 * Real.sqrt (D : ℝ) := by
  exact mordellKernelBoundarySignedConcreteMagnitudeBound_le_sqrtD
    S D 0 0 z τ hz hτ hτpos
    (mordellKernelBoundaryArg_zero_abs_le z τ hzHalf hτpos hτ4)


/-- Boundary-error envelope after replacing the signed integer-shift
magnitude by its normalized bound two and the exact kernel magnitude by
8√D. The centered arithmetic error remains explicit. -/
noncomputable def thetaEvalFixedPointConcreteBoundaryErrorBoundCap
    (q P Q C N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτpos : 0 < τ) : ℝ :=
  let R := mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ
  let εCenter := mordellKernelCenteredConcreteErrorBound
    q P Q C N Jr K (2 * S * D)
    (thetaTauRat_natRep D τ hτ hτpos).numerator
    (thetaTauRat_natRep D τ hτ hτpos).denominator τ R
    (4 / Real.sqrt (2 * τ))
  1 / 2 ^ (q + 2) +
    (1 / 2) *
      (1 / 2 ^ (q + 2) +
        (1 + thetaRationalPhaseError q P) *
          (εCenter + 2 * mordellKShiftGaussianFxErrorBound q P τ) +
        thetaRationalPhaseError q P * (8 / Real.sqrt (2 * τ)))

/-- The original signed-boundary error budget is dominated by the cap
whenever the actual boundary argument is in [-2,2]. -/
theorem thetaEvalFixedPointConcreteBoundaryErrorBound_le_cap
    (q P Q C N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτpos : 0 < τ)
    (harg : |mordellKernelBoundaryArg boundaryM boundaryN z τ| ≤ 2) :
    thetaEvalFixedPointConcreteBoundaryErrorBound
        q P Q C N Jr K S D boundaryM boundaryN
        z τ hz hτ hτpos (4 / Real.sqrt (2 * τ)) ≤
      thetaEvalFixedPointConcreteBoundaryErrorBoundCap
        q P Q C N Jr K S D boundaryM boundaryN
        z τ hz hτ hτpos := by
  let R := mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ
  let εCenter := mordellKernelCenteredConcreteErrorBound
    q P Q C N Jr K (2 * S * D)
    (thetaTauRat_natRep D τ hτ hτpos).numerator
    (thetaTauRat_natRep D τ hτ hτpos).denominator τ R
    (4 / Real.sqrt (2 * τ))
  let εPhase := thetaRationalPhaseError q P
  let εShift := mordellKShiftGaussianFxErrorBound q P τ
  have hshift := mordellCenteredShiftMagnitude_le_two R harg
  have hshiftR :
      (mordellCenteredShiftMagnitude R.shift : ℝ) ≤ 2 := by
    exact_mod_cast hshift
  have hshiftErr : 0 ≤ εShift := by
    dsimp [εShift, mordellKShiftGaussianFxErrorBound, thetaRationalPhaseError]
    positivity
  have hkernel :
      mordellKernelBoundarySignedConcreteErrorBound
          q P Q C N Jr K S D boundaryM boundaryN
          (thetaTauRat_natRep D τ hτ hτpos).numerator
          (thetaTauRat_natRep D τ hτ hτpos).denominator
          z τ hz hτ (4 / Real.sqrt (2 * τ)) ≤
        εCenter + 2 * εShift := by
    change
      εCenter + (mordellCenteredShiftMagnitude R.shift : ℝ) * εShift
        ≤ εCenter + 2 * εShift
    exact add_le_add le_rfl
      (mul_le_mul_of_nonneg_right hshiftR hshiftErr)
  have hmag :=
    mordellKernelBoundarySignedConcreteMagnitudeBound_le_of_arg_abs_le
      S D boundaryM boundaryN z τ hz hτ hτpos harg
  have hphase : 0 ≤ εPhase := by
    dsimp [εPhase, thetaRationalPhaseError]
    positivity
  have hfactor : 0 ≤ 1 + εPhase := by positivity
  have hkernel' := mul_le_mul_of_nonneg_left hkernel hfactor
  have hmag' := mul_le_mul_of_nonneg_left hmag hphase
  unfold thetaEvalFixedPointConcreteBoundaryErrorBound
  dsimp [thetaEvalFixedPointConcreteBoundaryErrorBoundCap, R, εCenter, εPhase]
  nlinarith

/-- Both boundary-error budgets at a normalized shortening step admit the
same explicit 8√D magnitude cap. -/
theorem thetaEvalFixedPointConcreteBoundaryErrorBound_dual_le_cap
    (q P Q C N Jr K S D n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hzHalf : |z| ≤ 1 / 2) (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    thetaEvalFixedPointConcreteBoundaryErrorBound
        q P Q C N Jr K S D (thetaDualLen n τ) n
        z τ hz hτ hτpos (4 / Real.sqrt (2 * τ)) ≤
      thetaEvalFixedPointConcreteBoundaryErrorBoundCap
        q P Q C N Jr K S D (thetaDualLen n τ) n
        z τ hz hτ hτpos ∧
    thetaEvalFixedPointConcreteBoundaryErrorBound
        q P Q C N Jr K S D 0 0
        z τ hz hτ hτpos (4 / Real.sqrt (2 * τ)) ≤
      thetaEvalFixedPointConcreteBoundaryErrorBoundCap
        q P Q C N Jr K S D 0 0
        z τ hz hτ hτpos := by
  constructor
  · exact thetaEvalFixedPointConcreteBoundaryErrorBound_le_cap
      q P Q C N Jr K S D (thetaDualLen n τ) n
      z τ hz hτ hτpos
      (mordellKernelBoundaryArg_dual_abs_le n z τ hzHalf hτpos hτ4)
  · exact thetaEvalFixedPointConcreteBoundaryErrorBound_le_cap
      q P Q C N Jr K S D 0 0 z τ hz hτ hτpos
      (mordellKernelBoundaryArg_zero_abs_le z τ hzHalf hτpos hτ4)


/-- The fixed-point theta prefactor error with the rational lower bound
for τ substituted for its analytic scale. -/
noncomputable def thetaPrefactorFxTotalErrorBoundSqrtD
    (q P D : ℕ) : ℝ :=
  2 / 2 ^ (q + 2) +
    (Real.sqrt (D : ℝ) + 1 / 2 ^ (q + 2)) *
      thetaRationalPhaseError q P

/-- Rationality of τ gives a uniform √D bound for the complete prefactor
error at every recursive level. -/
theorem thetaPrefactorFxTotalErrorBound_le_sqrtD
    (q P D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ) (hτpos : 0 < τ) :
    thetaPrefactorFxTotalErrorBound q P τ ≤
      thetaPrefactorFxTotalErrorBoundSqrtD q P D := by
  have hroot : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by linarith)
  have hD : (0 : ℝ) < D := by
    obtain ⟨u, m, hm, hmD, _⟩ := hτ
    exact_mod_cast (lt_of_lt_of_le hm hmD)
  have hτlower := hτ.lower_bound hτpos
  have hprod : 1 ≤ (D : ℝ) * (2 * τ) := by
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (D : ℝ))] at hτlower
    nlinarith
  have hprodRoot :
      1 ≤ Real.sqrt (D : ℝ) * Real.sqrt (2 * τ) := by
    have h := Real.sqrt_le_sqrt hprod
    simpa [Real.sqrt_mul (Nat.cast_nonneg D)] using h
  have hrecip :
      1 / Real.sqrt (2 * τ) ≤ Real.sqrt (D : ℝ) :=
    (div_le_iff₀ hroot).2 hprodRoot
  unfold thetaPrefactorFxTotalErrorBound
    thetaPrefactorFxTotalErrorBoundSqrtD
  have hphase : 0 ≤ thetaRationalPhaseError q P := by
    unfold thetaRationalPhaseError
    positivity
  have hfactor :
      0 ≤ thetaRationalPhaseError q P := hphase
  exact add_le_add le_rfl
    (mul_le_mul_of_nonneg_right
      (add_le_add hrecip le_rfl) hfactor)

/-- The Gaussian correction error is exactly twice the fixed-point
prefactor error bound. -/
theorem mordellKShiftGaussianFxErrorBound_eq_prefactor
    (q P : ℕ) (τ : ℝ) :
    mordellKShiftGaussianFxErrorBound q P τ =
      2 * thetaPrefactorFxTotalErrorBound q P τ := by
  unfold mordellKShiftGaussianFxErrorBound thetaPrefactorFxTotalErrorBound
  ring

/-- A Gaussian correction therefore has the uniform bound obtained by
replacing 1/√(2τ) with √D. -/
theorem mordellKShiftGaussianFxErrorBound_le_sqrtD
    (q P D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ) (hτpos : 0 < τ) :
    mordellKShiftGaussianFxErrorBound q P τ ≤
      2 * thetaPrefactorFxTotalErrorBoundSqrtD q P D := by
  rw [mordellKShiftGaussianFxErrorBound_eq_prefactor]
  exact mul_le_mul_of_nonneg_left
    (thetaPrefactorFxTotalErrorBound_le_sqrtD q P D τ hτ hτpos)
    (by norm_num)

/-- Boundary error cap entirely in terms of the rational denominator D.
The centered arithmetic error is preserved unchanged. -/
noncomputable def thetaEvalFixedPointConcreteBoundaryErrorBoundSqrtDCap
    (q P Q C N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτpos : 0 < τ) : ℝ :=
  let R := mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ
  let εCenter := mordellKernelCenteredConcreteErrorBound
    q P Q C N Jr K (2 * S * D)
    (thetaTauRat_natRep D τ hτ hτpos).numerator
    (thetaTauRat_natRep D τ hτ hτpos).denominator τ R
    (4 / Real.sqrt (2 * τ))
  let εPref := thetaPrefactorFxTotalErrorBoundSqrtD q P D
  1 / 2 ^ (q + 2) +
    (1 / 2) *
      (1 / 2 ^ (q + 2) +
        (1 + thetaRationalPhaseError q P) *
          (εCenter + 4 * εPref) +
        thetaRationalPhaseError q P * (8 * Real.sqrt (D : ℝ)))

/-- Real-arithmetic core of the cap comparison. -/
theorem boundaryCap_real_aux (A B εC φ sh pref prefCap mag magCap : ℝ)
    (hφ : 0 ≤ φ) (hsh : sh = 2 * pref) (hpref : pref ≤ prefCap)
    (hmag : mag ≤ magCap) :
    A + (1 / 2) * (B + (1 + φ) * (εC + 2 * sh) + φ * mag) ≤
      A + (1 / 2) * (B + (1 + φ) * (εC + 4 * prefCap) + φ * magCap) := by
  subst hsh
  nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ 1 + φ) (sub_nonneg.2 hpref),
    mul_nonneg hφ (sub_nonneg.2 hmag)]

/-- The previous error cap is dominated by its denominator-only form. -/
theorem thetaEvalFixedPointConcreteBoundaryErrorBoundCap_le_sqrtD
    (q P Q C N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτpos : 0 < τ) :
    thetaEvalFixedPointConcreteBoundaryErrorBoundCap
        q P Q C N Jr K S D boundaryM boundaryN
        z τ hz hτ hτpos ≤
      thetaEvalFixedPointConcreteBoundaryErrorBoundSqrtDCap
        q P Q C N Jr K S D boundaryM boundaryN z τ hz hτ hτpos := by
  have hPref := thetaPrefactorFxTotalErrorBound_le_sqrtD q P D τ hτ hτpos
  have hMag :
      8 / Real.sqrt (2 * τ) ≤ 8 * Real.sqrt (D : ℝ) := by
    have hroot : 0 < Real.sqrt (2 * τ) :=
      Real.sqrt_pos.2 (by linarith)
    have hD : (0 : ℝ) < D := by
      obtain ⟨u, m, hm, hmD, _⟩ := hτ
      exact_mod_cast (lt_of_lt_of_le hm hmD)
    have hτlower := hτ.lower_bound hτpos
    have hprod : 1 ≤ (D : ℝ) * (2 * τ) := by
      rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (D : ℝ))] at hτlower
      nlinarith
    have hprodRoot :
        1 ≤ Real.sqrt (D : ℝ) * Real.sqrt (2 * τ) := by
      have h := Real.sqrt_le_sqrt hprod
      simpa [Real.sqrt_mul (Nat.cast_nonneg D)] using h
    have hrecip :
        1 / Real.sqrt (2 * τ) ≤ Real.sqrt (D : ℝ) :=
      (div_le_iff₀ hroot).2 hprodRoot
    calc
      8 / Real.sqrt (2 * τ) = 8 * (1 / Real.sqrt (2 * τ)) := by ring
      _ ≤ 8 * Real.sqrt (D : ℝ) :=
        mul_le_mul_of_nonneg_left hrecip (by norm_num)
  have hPhase0 : 0 ≤ thetaRationalPhaseError q P := by
    unfold thetaRationalPhaseError
    positivity
  unfold thetaEvalFixedPointConcreteBoundaryErrorBoundCap
    thetaEvalFixedPointConcreteBoundaryErrorBoundSqrtDCap
  try dsimp only
  exact boundaryCap_real_aux _ _ _ _ _ _ _ _ _ hPhase0
    (mordellKShiftGaussianFxErrorBound_eq_prefactor q P τ) hPref hMag


/-- Recursive denominator-only error envelope. It preserves the original
theta-recursion amplification factor, but replaces both boundary errors by
the explicit √D cap. The prefactor and amplification coefficients are
separately bounded by √D in thetaPrefactorFxTotalErrorBound_le_sqrtD. -/
noncomputable def thetaEvalFixedPointConcreteErrorAuxBoundaryCap
    (leaf : ThetaFixedPointGeometricLeaf)
    (q P Q C N Jr K : ℕ) :
    (f : ℕ) → (n : ℕ) → (S D : ℕ) → (z τ : ℝ) →
      ThetaZRat S z → ThetaTauRat D τ → τ ≤ 1 / 4 → ℝ
  | 0, _, _, _, _, _, _, _, _ => 0
  | f + 1, n, S, D, z, τ, hz, hτRat, hτ4 =>
      if hn : n = 0 then 0
      else if hτzero : τ ≤ 0 then
        leaf.errorBound q P S n z hz
      else
        let hτpos : 0 < τ := lt_of_not_ge hτzero
        let mDual := thetaDualLen n τ
        1 / 2 ^ (q + 2) +
          (1 / Real.sqrt (2 * τ) +
            thetaPrefactorFxTotalErrorBound q P τ) *
              thetaEvalFixedPointConcreteErrorAuxBoundaryCap
                leaf q P Q C N Jr K
                f mDual (S * D) D (thetaNZ z τ).1 (thetaNZ z τ).2.1
                (thetaZRat_dual hz hτRat hτpos hτ4)
                (thetaTauRat_dual hτRat hτpos hτ4 z)
                (thetaNormalize_bounds
                  (z / (2 * τ)) (-1 / (4 * τ))).2.2 +
          thetaPrefactorFxTotalErrorBound q P τ * (mDual : ℝ) +
          thetaEvalFixedPointConcreteBoundaryErrorBoundSqrtDCap
            q P Q C N Jr K S D mDual n z τ hz hτRat hτpos +
          thetaEvalFixedPointConcreteBoundaryErrorBoundSqrtDCap
            q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos

/-- The concrete recursive error budget is bounded by the denominator-only
envelope at every normalized recursion level. -/
theorem thetaEvalFixedPointConcreteErrorAux_le_boundaryCap
    (leaf : ThetaFixedPointGeometricLeaf)
    (q P Q C N Jr K : ℕ) :
    ∀ (f n S D : ℕ) (z τ : ℝ)
      (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
      (hτ4 : τ ≤ 1 / 4) (hzHalf : |z| ≤ 1 / 2) (hτ0 : 0 ≤ τ),
      thetaEvalFixedPointConcreteErrorAux
          leaf thetaCenteredHalflineMagnitudeOracleConcrete
          q P Q C N Jr K f n S D z τ hz hτRat hτ4 ≤
        thetaEvalFixedPointConcreteErrorAuxBoundaryCap
          leaf q P Q C N Jr K f n S D z τ hz hτRat hτ4 := by
  intro f
  induction f with
  | zero =>
      intro n S D z τ hz hτRat hτ4 hzHalf hτ0
      simp [thetaEvalFixedPointConcreteErrorAux,
        thetaEvalFixedPointConcreteErrorAuxBoundaryCap]
  | succ f ih =>
      intro n S D z τ hz hτRat hτ4 hzHalf hτ0
      by_cases hn : n = 0
      · subst n
        simp [thetaEvalFixedPointConcreteErrorAux,
          thetaEvalFixedPointConcreteErrorAuxBoundaryCap]
      · by_cases hτzero : τ ≤ 0
        · have hτeq : τ = 0 := le_antisymm hτzero hτ0
          subst τ
          simp [thetaEvalFixedPointConcreteErrorAux,
            thetaEvalFixedPointConcreteErrorAuxBoundaryCap, hn]
        · have hτpos : 0 < τ := lt_of_not_ge hτzero
          let mDual := thetaDualLen n τ
          let zDual := (thetaNZ z τ).1
          let τDual := (thetaNZ z τ).2.1
          have hdualBounds :=
            thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))
          have hdualZ : ThetaZRat (S * D) zDual := by
            simpa [zDual, thetaNZ] using
              thetaZRat_dual hz hτRat hτpos hτ4
          have hdualTau : ThetaTauRat D τDual := by
            simpa [τDual, thetaNZ] using
              thetaTauRat_dual hτRat hτpos hτ4 z
          have hChild := ih mDual (S * D) D zDual τDual
            hdualZ hdualTau hdualBounds.2.2 hdualBounds.1 hdualBounds.2.1
          have hPrefNN : 0 ≤ thetaPrefactorFxTotalErrorBound q P τ := by
            unfold thetaPrefactorFxTotalErrorBound thetaRationalPhaseError
            positivity
          have hA0 :
              0 ≤ 1 / Real.sqrt (2 * τ) +
                thetaPrefactorFxTotalErrorBound q P τ :=
            add_nonneg (by positivity) hPrefNN
          have hChildMul := mul_le_mul_of_nonneg_left hChild hA0
          have hCore :
              1 / 2 ^ (q + 2) +
                  (1 / Real.sqrt (2 * τ) +
                    thetaPrefactorFxTotalErrorBound q P τ) *
                    thetaEvalFixedPointConcreteErrorAux
                      leaf thetaCenteredHalflineMagnitudeOracleConcrete
                      q P Q C N Jr K f mDual (S * D) D zDual τDual
                      hdualZ hdualTau hdualBounds.2.2 +
                  thetaPrefactorFxTotalErrorBound q P τ * (mDual : ℝ) ≤
                1 / 2 ^ (q + 2) +
                  (1 / Real.sqrt (2 * τ) +
                    thetaPrefactorFxTotalErrorBound q P τ) *
                    thetaEvalFixedPointConcreteErrorAuxBoundaryCap
                      leaf q P Q C N Jr K f mDual (S * D) D zDual τDual
                      hdualZ hdualTau hdualBounds.2.2 +
                  thetaPrefactorFxTotalErrorBound q P τ * (mDual : ℝ) := by
            linarith [hChildMul]
          have hMNArg :=
            mordellKernelBoundaryArg_dual_abs_le n z τ hzHalf hτpos hτ4
          have h00Arg :=
            mordellKernelBoundaryArg_zero_abs_le z τ hzHalf hτpos hτ4
          have hMN :=
            (thetaEvalFixedPointConcreteBoundaryErrorBound_le_cap
              q P Q C N Jr K S D mDual n z τ
              hz hτRat hτpos hMNArg).trans
            (thetaEvalFixedPointConcreteBoundaryErrorBoundCap_le_sqrtD
              q P Q C N Jr K S D mDual n z τ
              hz hτRat hτpos)
          have h00 :=
            (thetaEvalFixedPointConcreteBoundaryErrorBound_le_cap
              q P Q C N Jr K S D 0 0 z τ
              hz hτRat hτpos h00Arg).trans
            (thetaEvalFixedPointConcreteBoundaryErrorBoundCap_le_sqrtD
              q P Q C N Jr K S D 0 0 z τ
              hz hτRat hτpos)
          have hBoundaryPair := add_le_add hMN h00
          have hFinal := add_le_add hCore hBoundaryPair
          simp [thetaEvalFixedPointConcreteErrorAux,
            thetaEvalFixedPointConcreteErrorAuxBoundaryCap,
            thetaCenteredHalflineMagnitudeOracleConcrete,
            hn, hτzero, mDual, zDual, τDual] at hFinal ⊢
          linarith


/-- Top-level consequence for already-normalized rational parameters: the
closed fixed-point theta evaluator satisfies the denominator-only recursive
error envelope. The half-period bound is explicit in the hypothesis. -/
theorem thetaEvalFixedPointConcreteClosed_error_boundaryCap
    (q P Q C N Jr K n S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hzHalf : |z| ≤ 1 / 2)
    (hτ0 : 0 ≤ τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2)) :
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointConcreteWithGeometricLeaf
          q P Q C N Jr K n S D z τ hz hτRat hτ4) -
      thetaSum n z τ‖ ≤
      thetaEvalFixedPointConcreteErrorAuxBoundaryCap
        thetaFixedPointGeometricLeafConcrete
        q P Q C N Jr K (Nat.log 2 n + 1) n S D z τ hz hτRat hτ4 := by
  have hClosed := thetaEvalFixedPointConcreteClosed_error
    q P Q C N Jr K n S D z τ hz hτRat hτ0 hτ4
    hq hP hK hJr hNprecision
  have hCap := thetaEvalFixedPointConcreteErrorAux_le_boundaryCap
    thetaFixedPointGeometricLeafConcrete q P Q C N Jr K
    (Nat.log 2 n + 1) n S D z τ hz hτRat hτ4 hzHalf hτ0
  exact hClosed.trans hCap


/-- Rational quadratic denominator D controls the inverse square-root scale:
1/√(2τ) ≤ √D. -/
theorem thetaTauRat_invSqrt_le_sqrtD
    (D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ) (hτpos : 0 < τ) :
    1 / Real.sqrt (2 * τ) ≤ Real.sqrt (D : ℝ) := by
  have hroot : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by linarith)
  have hD : (0 : ℝ) < D := by
    obtain ⟨u, m, hm, hmD, _⟩ := hτ
    exact_mod_cast (lt_of_lt_of_le hm hmD)
  have hτlower := hτ.lower_bound hτpos
  have hprod : 1 ≤ (D : ℝ) * (2 * τ) := by
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (D : ℝ))] at hτlower
    nlinarith
  have hprodRoot :
      1 ≤ Real.sqrt (D : ℝ) * Real.sqrt (2 * τ) := by
    have h := Real.sqrt_le_sqrt hprod
    simpa [Real.sqrt_mul (Nat.cast_nonneg D)] using h
  exact (div_le_iff₀ hroot).2 hprodRoot

/-- Both multiplicative coefficients in the positive-τ theta error
recurrence are bounded using only the denominator D. -/
theorem thetaEvalFixedPointConcreteErrorAuxBoundaryCap_stepCoefficients_le_sqrtD
    (q P D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ) (hτpos : 0 < τ) :
    (1 / Real.sqrt (2 * τ) +
        thetaPrefactorFxTotalErrorBound q P τ ≤
      Real.sqrt (D : ℝ) + thetaPrefactorFxTotalErrorBoundSqrtD q P D) ∧
    thetaPrefactorFxTotalErrorBound q P τ ≤
      thetaPrefactorFxTotalErrorBoundSqrtD q P D := by
  have hroot := thetaTauRat_invSqrt_le_sqrtD D τ hτ hτpos
  have hPref := thetaPrefactorFxTotalErrorBound_le_sqrtD q P D τ hτ hτpos
  exact ⟨add_le_add hroot hPref, hPref⟩

end ThreeTen
end DirichletDivisor
