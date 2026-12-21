module

public import DirichletDivisor.FrequencyLocalized.FixedPointBumpMass
public import DirichletDivisor.FrequencyLocalized.HighBandEtaFourierCoefficients
public import DirichletDivisor.FrequencyLocalized.HighBandKernelTrapezoid
public import DirichletDivisor.FrequencyLocalized.HighBandKernelFixedPointSamples
public import DirichletDivisor.FrequencyLocalized.FixedPointPi
public import DirichletDivisor.FrequencyLocalized.FixedPointExpWide
public import DirichletDivisor.FrequencyLocalized.FixedPointRealExp

@[expose] public section

open MeasureTheory
open scoped Real

/-!
# Fourier alias formula for the dyadic bump-mass grid

The fixed-point normalization grid is a uniform grid on the period-two circle.
After translating the periodized eta function by one, its samples are exactly
the eta values at the left endpoints used by `bumpMassGridPoint`.  This file
proves the exact finite-grid Fourier filter and its alias-series formula.
The remaining numerical step is to bound the noncentral aliases explicitly.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-! ## An explicit derivative bound for the normalized bump -/

/-- Interior derivative of the unnormalized Gevrey bump, obtained directly
from the derivative formula for `expNegInvGlue`. -/
theorem bump_hasDerivAt_of_sq_lt_one
    (u : ℝ) (hu : u ^ 2 < 1) :
    HasDerivAt bump
      ((((1 - u ^ 2 : ℝ)⁻¹) ^ 2 * bump u) * (-2 * u)) u := by
  have hz : 0 < 1 - u ^ 2 := by linarith
  have hglue :
      HasDerivAt expNegInvGlue
        (((1 - u ^ 2 : ℝ)⁻¹) ^ 2 *
          expNegInvGlue (1 - u ^ 2))
        (1 - u ^ 2) := by
    simpa using
      (expNegInvGlue.hasDerivAt_polynomial_eval_inv_mul
        (1 : Polynomial ℝ) (1 - u ^ 2))
  have harg :
      HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-2 * u) u := by
    have h := (hasDerivAt_const u (1 : ℝ)).sub (hasDerivAt_pow 2 u)
    exact h.congr_deriv (by norm_num <;> ring)
  have hcomp := hglue.comp u harg
  first | exact hcomp | simpa [bump, Function.comp_def] using hcomp

/-- On the open support interval, the derivative of normalized eta is
bounded by eight. This coarse constant is enough for a polylogarithmic
left-grid primitive evaluator. -/
theorem eta_deriv_abs_le_eight
    (u : ℝ) (hu : u ^ 2 < 1) :
    |deriv eta u| ≤ 8 := by
  let x : ℝ := (1 - u ^ 2)⁻¹
  have hxpos : 0 < x := by
    dsimp [x]
    positivity
  have hbumpeq : bump u = Real.exp (-x) := by
    rw [bump_eq_exp u hu]
    simp only [x, one_div]
  have hpow := pow_mul_exp_neg_le x hxpos.le 2 (by norm_num)
  have hexp1 : 2 ≤ Real.exp 1 := by
    have h := Real.add_one_le_exp (1 : ℝ)
    linarith
  have hratio : (2 / Real.exp 1) ^ 2 ≤ 1 := by
    have hfrac : 2 / Real.exp 1 ≤ 1 :=
      (div_le_iff₀ (Real.exp_pos 1)).2 (by linarith)
    have hfrac0 : 0 ≤ 2 / Real.exp 1 := by positivity
    nlinarith
  have hpow' : x ^ 2 * Real.exp (-x) ≤ 1 := by
    calc
      x ^ 2 * Real.exp (-x) ≤ (2 / Real.exp 1) ^ 2 := hpow
      _ ≤ 1 := hratio
  have huabs : |u| ≤ 1 := by
    rw [abs_le]
    constructor <;> nlinarith
  have hetaDeriv :
      deriv eta u =
        ((((1 - u ^ 2 : ℝ)⁻¹) ^ 2 * bump u) * (-2 * u)) /
          bumpMass := by
    have h := (bump_hasDerivAt_of_sq_lt_one u hu).div_const bumpMass
    first | exact h.deriv | simpa [eta] using h.deriv
  rw [hetaDeriv, hbumpeq, show (1 - u ^ 2 : ℝ)⁻¹ = x by rfl]
  have hnum :
      |(x ^ 2 * Real.exp (-x)) * (-2 * u)| =
        (x ^ 2 * Real.exp (-x)) * (2 * |u|) := by
    have ha : 0 ≤ x ^ 2 * Real.exp (-x) := by positivity
    calc
      |(x ^ 2 * Real.exp (-x)) * (-2 * u)|
        = |x ^ 2 * Real.exp (-x)| * |-2 * u| := abs_mul _ _
      _ = (x ^ 2 * Real.exp (-x)) * (2 * |u|) := by
        rw [abs_of_nonneg ha, abs_mul, abs_neg,
          abs_of_nonneg (by norm_num : (0 : ℝ) ≤ (2 : ℝ))]
        try ring
  have hnumerator :
      |(x ^ 2 * Real.exp (-x)) * (-2 * u)| ≤ 2 := by
    rw [hnum]
    calc
      (x ^ 2 * Real.exp (-x)) * (2 * |u|)
          ≤ (x ^ 2 * Real.exp (-x)) * 2 :=
            mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ ≤ 1 * 2 :=
            mul_le_mul_of_nonneg_right hpow' (by norm_num)
      _ = 2 := by ring
  have hinv : bumpMass⁻¹ ≤ 4 :=
    highBandFixedPoint_bumpMass_inv_bounds.2
  rw [abs_div, abs_of_pos bumpMass_pos]
  calc
    |(x ^ 2 * Real.exp (-x)) * (-2 * u)| / bumpMass
        ≤ 2 / bumpMass :=
          div_le_div_of_nonneg_right hnumerator bumpMass_pos.le
    _ = 2 * bumpMass⁻¹ := by rw [div_eq_mul_inv]
    _ ≤ 8 := by nlinarith

/-- The normalized bump is eight-Lipschitz on its closed support interval.
The mean-value point is interior, so no endpoint derivative estimate is
needed. -/
theorem eta_abs_sub_le_eight_lt
    (a b : ℝ)
    (ha : -1 ≤ a) (hb' : b ≤ 1) (hab : a < b) :
    |eta b - eta a| ≤ 8 * |b - a| := by
  obtain ⟨c, hc, hcslope⟩ :=
    exists_deriv_eq_slope eta hab
      eta_continuous.continuousOn
      ((eta_contDiff.differentiable (by norm_num)).differentiableOn)
  have hcabs : |c| < 1 :=
    abs_lt.mpr ⟨lt_of_le_of_lt ha hc.1, lt_of_lt_of_le hc.2 hb'⟩
  have hderiv := eta_deriv_abs_le_eight c (by
    have := abs_lt.mp hcabs
    nlinarith)
  have hdiff : eta b - eta a = deriv eta c * (b - a) := by
    rw [hcslope]
    field_simp [ne_of_gt (sub_pos.mpr hab)]
  calc
    |eta b - eta a| = |deriv eta c| * |b - a| := by
      rw [hdiff, abs_mul]
    _ ≤ 8 * |b - a| :=
      mul_le_mul_of_nonneg_right hderiv (abs_nonneg _)

theorem eta_abs_sub_le_eight
    (a b : ℝ)
    (ha : -1 ≤ a) (ha' : a ≤ 1)
    (hb : -1 ≤ b) (hb' : b ≤ 1) :
    |eta b - eta a| ≤ 8 * |b - a| := by
  rcases lt_trichotomy a b with hab | hab | hba
  · exact eta_abs_sub_le_eight_lt a b ha hb' hab
  · simp [hab]
  · have h := eta_abs_sub_le_eight_lt b a hb ha' hba
    simpa [abs_sub_comm] using h

/-! ## Identification with the fixed-point dyadic grid -/

/-- The exact dyadic coordinate represented by `bumpMassGridPoint`. -/
theorem bumpMassGridPoint_eq_uniform
    (r pArg j : ℕ) (hrArg : r ≤ pArg) :
    bumpMassGridPoint r pArg j =
      -1 + (j : ℝ) / (2 : ℝ) ^ r := by
  unfold bumpMassGridPoint bumpMassGridNumerator
  have hpow :
      (2 : ℝ) ^ r * (2 : ℝ) ^ (pArg - r) =
        (2 : ℝ) ^ pArg := by
    rw [← pow_add, Nat.add_sub_of_le hrArg]
  push_cast
  rw [← hpow]
  field_simp
  try ring

/-! ## Dyadic primitive quadrature from the explicit Lipschitz bound -/

/-- Exact normalized-eta left sum up to the k-th dyadic grid point. -/
noncomputable def highBandEtaPrimitiveDyadicLeftSum
    (r pArg k : ℕ) : ℝ :=
  (1 / (2 : ℝ) ^ r) *
    ∑ j ∈ Finset.range k,
      eta (bumpMassGridPoint r pArg j)

/-- The primitive at a dyadic grid point is the sum of the integrals over
the preceding dyadic cells. -/
theorem highBandEtaPrimitive_eq_sum_cell_integrals
    (r pArg k : ℕ) (hrArg : r ≤ pArg) :
    highBandEtaPrimitive (bumpMassGridPoint r pArg k) =
      ∑ j ∈ Finset.range k,
        ∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u := by
  induction k with
  | zero =>
      have hzero :
          bumpMassGridPoint r pArg 0 = -1 := by
        rw [bumpMassGridPoint_eq_uniform r pArg 0 hrArg]
        norm_num
      simp [highBandEtaPrimitive, hzero]
  | succ k ih =>
      let a : ℝ := bumpMassGridPoint r pArg k
      let b : ℝ := bumpMassGridPoint r pArg (k + 1)
      have hsplit := intervalIntegral.integral_add_adjacent_intervals
        (eta_intervalIntegrable (-1) a)
        (eta_intervalIntegrable a b)
      have ih' : (∫ u in (-1 : ℝ)..a, eta u) =
          ∑ j ∈ Finset.range k,
            ∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u := ih
      change (∫ u in (-1 : ℝ)..b, eta u) = _
      rw [← hsplit, ih', Finset.sum_range_succ]
      try rfl

/-- The error on a single dyadic cell is at most eight times the square of
its width. -/
theorem eta_dyadic_left_cell_error
    (r pArg j : ℕ) (hrArg : r ≤ pArg)
    (hj : j + 1 ≤ 2 ^ (r + 1)) :
    |(∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u) -
      (1 / (2 : ℝ) ^ r) * eta (bumpMassGridPoint r pArg j)| ≤
      8 * (1 / (2 : ℝ) ^ r) ^ 2 := by
  let a : ℝ := bumpMassGridPoint r pArg j
  let b : ℝ := bumpMassGridPoint r pArg (j + 1)
  let h : ℝ := 1 / (2 : ℝ) ^ r
  have haCoord := bumpMassGridPoint_eq_uniform r pArg j hrArg
  have hbCoord := bumpMassGridPoint_eq_uniform r pArg (j + 1) hrArg
  have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
    rw [pow_succ]
    ring
  have hden : (0 : ℝ) < (2 : ℝ) ^ r := by positivity
  have hha : a = -1 + (j : ℝ) / (2 : ℝ) ^ r := haCoord
  have hhb : b = -1 + ((j + 1 : ℕ) : ℝ) / (2 : ℝ) ^ r := hbCoord
  have hj0 : (0 : ℝ) ≤ (j : ℝ) / (2 : ℝ) ^ r := by positivity
  have hj1 : (0 : ℝ) ≤ ((j + 1 : ℕ) : ℝ) / (2 : ℝ) ^ r := by positivity
  have hjR : (j : ℝ) ≤ (2 : ℝ) ^ (r + 1) := by
    exact_mod_cast (Nat.le_trans (Nat.le_succ j) hj)
  have hj1R : ((j + 1 : ℕ) : ℝ) ≤ (2 : ℝ) ^ (r + 1) := by
    exact_mod_cast hj
  have hjD : (j : ℝ) / (2 : ℝ) ^ r ≤ 2 := by
    rw [div_le_iff₀ hden]
    rw [hpow] at hjR
    linarith
  have hj1D : ((j + 1 : ℕ) : ℝ) / (2 : ℝ) ^ r ≤ 2 := by
    rw [div_le_iff₀ hden]
    rw [hpow] at hj1R
    linarith
  have ha : -1 ≤ a ∧ a ≤ 1 := ⟨by linarith, by linarith⟩
  have hb : -1 ≤ b ∧ b ≤ 1 := ⟨by linarith, by linarith⟩
  have hhpos : 0 < h := by
    show (0 : ℝ) < 1 / (2 : ℝ) ^ r
    positivity
  have hdiff : b - a = h := by
    rw [hha, hhb]
    show (-1 + ((j + 1 : ℕ) : ℝ) / (2 : ℝ) ^ r) -
      (-1 + (j : ℝ) / (2 : ℝ) ^ r) = 1 / (2 : ℝ) ^ r
    push_cast
    ring
  have hab : a ≤ b := by linarith
  have hpoint :
      ∀ t ∈ Set.Icc a b,
        -8 * h ≤ eta t - eta a ∧ eta t - eta a ≤ 8 * h := by
    intro t ht
    have hlip := eta_abs_sub_le_eight a t
      ha.1 ha.2
      (le_trans ha.1 ht.1)
      (le_trans ht.2 hb.2)
    have hdist : |t - a| ≤ h := by
      rw [abs_of_nonneg (sub_nonneg.mpr ht.1)]
      linarith [ht.2, hdiff]
    have hbound :
        |eta t - eta a| ≤ 8 * h :=
      hlip.trans (mul_le_mul_of_nonneg_left hdist (by norm_num))
    have hb2 := abs_le.mp hbound
    exact ⟨by linarith [hb2.1], by linarith [hb2.2]⟩
  have hsubInt :
      IntervalIntegrable (fun t : ℝ => eta t - eta a) volume a b :=
    (eta_continuous.sub continuous_const).intervalIntegrable _ _
  have hconstInt :
      IntervalIntegrable (fun _ : ℝ => 8 * h) volume a b :=
    continuous_const.intervalIntegrable _ _
  have hconstNegInt :
      IntervalIntegrable (fun _ : ℝ => -8 * h) volume a b :=
    continuous_const.intervalIntegrable _ _
  have hupper :=
    intervalIntegral.integral_mono_on hab hsubInt hconstInt
      (fun t ht => (hpoint t ht).2)
  have hlower :=
    intervalIntegral.integral_mono_on hab hconstNegInt hsubInt
      (fun t ht => (hpoint t ht).1)
  have hupperConst :
      (∫ t in a..b, (8 * h : ℝ)) = 8 * h ^ 2 := by
    rw [intervalIntegral.integral_const, smul_eq_mul, hdiff]
    ring
  have hlowerConst :
      (∫ t in a..b, (-8 * h : ℝ)) = -8 * h ^ 2 := by
    rw [intervalIntegral.integral_const, smul_eq_mul, hdiff]
    ring
  have hdiffIntegral :
      (∫ t in a..b, eta t) - h * eta a =
        ∫ t in a..b, (eta t - eta a) := by
    symm
    rw [intervalIntegral.integral_sub
      (eta_continuous.intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _)]
    rw [intervalIntegral.integral_const, smul_eq_mul, hdiff]
    try ring
  have hbounds :
      -8 * h ^ 2 ≤ (∫ t in a..b, (eta t - eta a)) ∧
        (∫ t in a..b, (eta t - eta a)) ≤ 8 * h ^ 2 := by
    exact ⟨by linarith [hlower, hlowerConst],
      by linarith [hupper, hupperConst]⟩
  rw [hdiffIntegral]
  have hfin : |∫ t in a..b, (eta t - eta a)| ≤ 8 * h ^ 2 :=
    abs_le.mpr ⟨by linarith [hbounds.1], by linarith [hbounds.2]⟩
  exact hfin

/-- The analytic error of the dyadic left sum for the eta primitive at
every grid point is at most sixteen grid widths. -/
theorem highBandEtaPrimitiveDyadicLeftSum_error
    (r pArg k : ℕ) (hrArg : r ≤ pArg)
    (hk : k ≤ 2 ^ (r + 1)) :
    |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
      highBandEtaPrimitiveDyadicLeftSum r pArg k| ≤
      16 / (2 : ℝ) ^ r := by
  let h : ℝ := 1 / (2 : ℝ) ^ r
  let M : ℕ := 2 ^ (r + 1)
  have hsum := highBandEtaPrimitive_eq_sum_cell_integrals r pArg k hrArg
  have hdiff :
      highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
        highBandEtaPrimitiveDyadicLeftSum r pArg k =
      ∑ j ∈ Finset.range k,
        ((∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u) -
          h * eta (bumpMassGridPoint r pArg j)) := by
    rw [hsum, highBandEtaPrimitiveDyadicLeftSum]
    dsimp [h]
    rw [Finset.sum_sub_distrib, Finset.mul_sum]
  have hMwidth : (M : ℝ) * h = 2 := by
    dsimp [M, h]
    push_cast
    rw [pow_succ]
    field_simp
    try ring
  have hkR : (k : ℝ) ≤ (M : ℝ) := by
    exact_mod_cast hk
  have hsumBound :
      |∑ j ∈ Finset.range k,
        ((∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u) -
          h * eta (bumpMassGridPoint r pArg j))| ≤
        (k : ℝ) * (8 * h ^ 2) := by
    calc
      _ ≤ ∑ j ∈ Finset.range k,
          |(∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u) -
            h * eta (bumpMassGridPoint r pArg j)| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _j ∈ Finset.range k, 8 * h ^ 2 := by
        apply Finset.sum_le_sum
        intro j hj
        exact eta_dyadic_left_cell_error r pArg j hrArg (by
          have h1 : j < k := Finset.mem_range.mp hj
          omega)
      _ = (k : ℝ) * (8 * h ^ 2) := by
        simp [Finset.sum_const, nsmul_eq_mul]
  have hwidthBound :
      (k : ℝ) * (8 * h ^ 2) ≤ 16 * h := by
    calc
      (k : ℝ) * (8 * h ^ 2)
          ≤ (M : ℝ) * (8 * h ^ 2) :=
            mul_le_mul_of_nonneg_right hkR (by positivity)
      _ = 8 * h * ((M : ℝ) * h) := by ring
      _ = 16 * h := by rw [hMwidth]; ring
  calc
    |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
        highBandEtaPrimitiveDyadicLeftSum r pArg k|
      = |∑ j ∈ Finset.range k,
          ((∫ u in (bumpMassGridPoint r pArg j)..(bumpMassGridPoint r pArg (j + 1)), eta u) -
            h * eta (bumpMassGridPoint r pArg j))| := by rw [hdiff]
    _ ≤ (k : ℝ) * (8 * h ^ 2) := hsumBound
    _ ≤ 16 * h := hwidthBound
    _ = 16 / (2 : ℝ) ^ r := by
        dsimp only [h]
        ring

/-! ## Propagation of fixed-point eta sample errors into the primitive -/

/-- Fixed-point left sum built from an arbitrary table of eta approximants. -/
noncomputable def highBandEtaPrimitiveDyadicSampleApprox
    (r q k : ℕ) (samples : ℕ → GFx) : ℝ :=
  (1 / (2 : ℝ) ^ r) *
    ∑ j ∈ Finset.range k, (GFx.val q (samples j)).re

/-- The primitive error is the analytic grid error plus twice the uniform
entrywise eta-sample error. The factor two is the total interval length. -/
theorem highBandEtaPrimitiveDyadicSampleApprox_error
    (r pArg q k : ℕ) (hrArg : r ≤ pArg)
    (hk : k ≤ 2 ^ (r + 1))
    (samples : ℕ → GFx) (ε : ℝ) (hε : 0 ≤ ε)
    (hsample : ∀ j ∈ Finset.range k,
      ‖GFx.val q (samples j) -
        (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤ ε) :
    |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
      highBandEtaPrimitiveDyadicSampleApprox r q k samples| ≤
      16 / (2 : ℝ) ^ r + 2 * ε := by
  let h : ℝ := 1 / (2 : ℝ) ^ r
  have hanalytic :=
    highBandEtaPrimitiveDyadicLeftSum_error r pArg k hrArg hk
  have hrealSample :
      ∀ j ∈ Finset.range k,
        |(GFx.val q (samples j)).re -
          eta (bumpMassGridPoint r pArg j)| ≤ ε := by
    intro j hj
    have h := Complex.abs_re_le_norm
      (GFx.val q (samples j) -
        (eta (bumpMassGridPoint r pArg j) : ℂ))
    have h' :
        |(GFx.val q (samples j) -
          (eta (bumpMassGridPoint r pArg j) : ℂ)).re| ≤ ε :=
      h.trans (hsample j hj)
    simpa [Complex.sub_re] using h'
  have hsumError :
      |(∑ j ∈ Finset.range k,
          eta (bumpMassGridPoint r pArg j)) -
        (∑ j ∈ Finset.range k,
          (GFx.val q (samples j)).re)| ≤
        (k : ℝ) * ε := by
    have hsum :
        (∑ j ∈ Finset.range k,
            eta (bumpMassGridPoint r pArg j)) -
          (∑ j ∈ Finset.range k,
            (GFx.val q (samples j)).re) =
          ∑ j ∈ Finset.range k,
            (eta (bumpMassGridPoint r pArg j) -
              (GFx.val q (samples j)).re) := by
      rw [Finset.sum_sub_distrib]
    rw [hsum]
    calc
      |∑ j ∈ Finset.range k,
          (eta (bumpMassGridPoint r pArg j) -
            (GFx.val q (samples j)).re)|
        ≤ ∑ j ∈ Finset.range k,
            |eta (bumpMassGridPoint r pArg j) -
              (GFx.val q (samples j)).re| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _j ∈ Finset.range k, ε := by
        apply Finset.sum_le_sum
        intro j hj
        simpa [abs_sub_comm] using hrealSample j hj
      _ = (k : ℝ) * ε := by simp
  have hMwidth : ((2 ^ (r + 1) : ℕ) : ℝ) * h = 2 := by
    dsimp [h]
    rw [pow_succ]
    push_cast
    field_simp
    try ring
  have hkWidth : h * (k : ℝ) ≤ 2 := by
    have hkR : (k : ℝ) ≤ ((2 ^ (r + 1) : ℕ) : ℝ) := by exact_mod_cast hk
    calc
      h * (k : ℝ) ≤ h * ((2 ^ (r + 1) : ℕ) : ℝ) :=
        mul_le_mul_of_nonneg_left hkR (by positivity)
      _ = 2 := by rw [mul_comm, hMwidth]
  have hsampleError :
      |highBandEtaPrimitiveDyadicLeftSum r pArg k -
        highBandEtaPrimitiveDyadicSampleApprox r q k samples| ≤
        2 * ε := by
    unfold highBandEtaPrimitiveDyadicLeftSum
      highBandEtaPrimitiveDyadicSampleApprox
    rw [show (1 / (2 : ℝ) ^ r : ℝ) = h by rfl]
    rw [← mul_sub]
    calc
      |h *
          ((∑ j ∈ Finset.range k,
              eta (bumpMassGridPoint r pArg j)) -
            ∑ j ∈ Finset.range k,
              (GFx.val q (samples j)).re)|
        = h * |(∑ j ∈ Finset.range k,
              eta (bumpMassGridPoint r pArg j)) -
            ∑ j ∈ Finset.range k,
              (GFx.val q (samples j)).re| := by
              rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ h)]
      _ ≤ h * ((k : ℝ) * ε) :=
        mul_le_mul_of_nonneg_left hsumError (by positivity)
      _ ≤ 2 * ε := by
        have := mul_le_mul_of_nonneg_right hkWidth hε
        linarith
  calc
    |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
        highBandEtaPrimitiveDyadicSampleApprox r q k samples|
      ≤ |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
            highBandEtaPrimitiveDyadicLeftSum r pArg k| +
          |highBandEtaPrimitiveDyadicLeftSum r pArg k -
            highBandEtaPrimitiveDyadicSampleApprox r q k samples| :=
        abs_sub_le _ _ _
    _ ≤ 16 / (2 : ℝ) ^ r + 2 * ε :=
      add_le_add hanalytic hsampleError

/-- The j-th point of the uniform M-point grid on the period-two circle. -/
noncomputable def bumpMassEtaGridPoint (M j : ℕ) :
    AddCircle highBandEtaPeriod :=
  (((j : ℝ) * highBandEtaPeriod / (M : ℝ)) :
    AddCircle highBandEtaPeriod)

/-- The translated eta value sampled at the j-th normalization-grid point.
The translation by one converts the circle grid into the interval grid
`-1 + 2j/M`. -/
noncomputable def bumpMassEtaGridSample (M j : ℕ) : ℂ :=
  highBandEtaPeriodicFunction
    (bumpMassEtaGridPoint M j - ((1 : ℝ) : AddCircle highBandEtaPeriod))

/-- The normalized finite mean of the translated eta samples. -/
noncomputable def bumpMassEtaGridMean (M : ℕ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M, bumpMassEtaGridSample M j

/-- The shifted circle grid point is exactly the dyadic sample point used by
the fixed-point bump-mass sum. -/
theorem bumpMassEtaGridPoint_sub_one_eq_gridPoint
    (r pArg j : ℕ) (hrArg : r ≤ pArg) :
    bumpMassEtaGridPoint (2 ^ (r + 1)) j -
        ((1 : ℝ) : AddCircle highBandEtaPeriod) =
      (bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod) := by
  rw [bumpMassEtaGridPoint, ← AddCircle.coe_sub]
  have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
    rw [pow_succ]
    ring
  have hreal :
      (j : ℝ) * highBandEtaPeriod / ((2 ^ (r + 1) : ℕ) : ℝ) - 1 =
        bumpMassGridPoint r pArg j := by
    push_cast
    rw [highBandEtaPeriod, hpow,
      bumpMassGridPoint_eq_uniform r pArg j hrArg]
    field_simp
    ring
  rw [hreal]

/-- The translated eta grid samples agree pointwise with eta at the exact
rational points used by the fixed-point bump-mass sum. The left endpoint is
handled using the identified endpoints of the period-two circle. -/
theorem bumpMassEtaGridSample_eq_eta
    (r pArg j : ℕ) (hrArg : r ≤ pArg)
    (hj : j < 2 ^ (r + 1)) :
    bumpMassEtaGridSample (2 ^ (r + 1)) j =
      (eta (bumpMassGridPoint r pArg j) : ℂ) := by
  rw [bumpMassEtaGridSample,
    bumpMassEtaGridPoint_sub_one_eq_gridPoint r pArg j hrArg]
  change AddCircle.liftIoc highBandEtaPeriod (-1 : ℝ)
      highBandEtaPeriodicIntegrand
      (bumpMassGridPoint r pArg j : AddCircle highBandEtaPeriod) =
    (eta (bumpMassGridPoint r pArg j) : ℂ)
  by_cases hj0 : j = 0
  · subst j
    have hpoint :
        bumpMassGridPoint r pArg 0 = -1 := by
      rw [bumpMassGridPoint_eq_uniform r pArg 0 hrArg]
      norm_num
    rw [hpoint]
    have hperiod :
        ((1 : ℝ) : AddCircle highBandEtaPeriod) =
          ((-1 : ℝ) : AddCircle highBandEtaPeriod) := by
      have h := AddCircle.coe_add_period highBandEtaPeriod (-1 : ℝ)
      have e : (-1 : ℝ) + highBandEtaPeriod = 1 := by
        unfold highBandEtaPeriod
        norm_num
      rw [e] at h
      exact h
    rw [← hperiod]
    have hmem :
        (1 : ℝ) ∈ Set.Ioc (-1 : ℝ)
          ((-1 : ℝ) + highBandEtaPeriod) := by
      unfold highBandEtaPeriod
      constructor <;> norm_num
    rw [AddCircle.liftIoc_coe_apply hmem]
    simp [highBandEtaPeriodicIntegrand, eta_eq_zero]
  · have hjpos : 0 < (j : ℝ) := by
      exact_mod_cast (Nat.pos_of_ne_zero hj0)
    have hjR : (j : ℝ) < (2 : ℝ) ^ (r + 1) := by
      exact_mod_cast hj
    have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
      rw [pow_succ]
      ring
    have hden : 0 < (2 : ℝ) ^ r := by positivity
    have hfrac : (j : ℝ) / (2 : ℝ) ^ r < 2 := by
      apply (div_lt_iff₀ hden).2
      rw [hpow] at hjR
      exact hjR
    have hmem :
        bumpMassGridPoint r pArg j ∈
          Set.Ioc (-1 : ℝ) ((-1 : ℝ) + highBandEtaPeriod) := by
      rw [bumpMassGridPoint_eq_uniform r pArg j hrArg]
      simp only [highBandEtaPeriod]
      have hfpos : 0 < (j : ℝ) / (2 : ℝ) ^ r := div_pos hjpos hden
      constructor
      · linarith
      · linarith
    rw [AddCircle.liftIoc_coe_apply hmem]
    rfl

/-- The finite mean used by the Fourier alias formula is precisely the mean
of eta on the fixed-point bump-mass grid. -/
theorem bumpMassEtaGridMean_eq_dyadic_eta_mean
    (r pArg : ℕ) (hrArg : r ≤ pArg) :
    bumpMassEtaGridMean (2 ^ (r + 1)) =
      ((2 ^ (r + 1) : ℕ) : ℂ)⁻¹ *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (eta (bumpMassGridPoint r pArg j) : ℂ) := by
  unfold bumpMassEtaGridMean
  congr 1
  apply Finset.sum_congr rfl
  intro j hj
  exact bumpMassEtaGridSample_eq_eta r pArg j hrArg
    (Finset.mem_range.mp hj)

/-- A Fourier coefficient after translating the periodized eta function
by one unit. -/
noncomputable def bumpMassEtaShiftedFourierCoeff (n : ℤ) : ℂ :=
  highBandEtaPeriodicFourierCoeff n *
    AddCircle.fourier n ((-1 : ℝ) : AddCircle highBandEtaPeriod)

/-- The finite average of the n-th Fourier character on the period-two
M-point grid. -/
noncomputable def bumpMassEtaCharacterAverage (M : ℕ) (n : ℤ) : ℂ :=
  (M : ℂ)⁻¹ *
    ∑ j ∈ Finset.range M,
      AddCircle.fourier n (bumpMassEtaGridPoint M j)

/-- Fourier characters are multiplicative in their circle argument. -/
theorem bumpMassEtaFourier_add_argument
    (n : ℤ) (x y : AddCircle highBandEtaPeriod) :
    AddCircle.fourier n (x + y) =
      AddCircle.fourier n x * AddCircle.fourier n y := by
  rw [AddCircle.fourier_apply, zsmul_add, AddCircle.toCircle_add,
    AddCircle.fourier_apply, AddCircle.fourier_apply]
  first | exact Circle.coe_mul _ _ | simp

/-- The character at the j-th circle-grid point is the j-th power of the
same root of unity used by the high-band trapezoidal rule. -/
theorem bumpMassEtaGridPoint_character
    (M : ℕ) (hM : 0 < M) (n : ℤ) (j : ℕ) :
    AddCircle.fourier n (bumpMassEtaGridPoint M j) =
      highBandKernelGridRoot M n ^ j := by
  rw [bumpMassEtaGridPoint, AddCircle.fourier_coe_apply]
  have hMne : (M : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hDne : (highBandEtaPeriod : ℂ) ≠ 0 := by
    norm_num [highBandEtaPeriod]
  have hphase :
      2 * Real.pi * Complex.I * (n : ℂ) *
          (((j : ℝ) * highBandEtaPeriod / (M : ℝ) : ℝ) : ℂ) /
          (highBandEtaPeriod : ℂ) =
        (j : ℂ) *
          (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) := by
    push_cast
    field_simp [hMne, hDne]
    try ring
  rw [hphase, Complex.exp_natCast_mul]
  rfl

/-- The average of a Fourier character on the M-point grid is the exact
divisibility filter. -/
theorem bumpMassEtaCharacterAverage_eq
    (M : ℕ) (hM : 0 < M) (n : ℤ) :
    bumpMassEtaCharacterAverage M n =
      if (M : ℤ) ∣ n then 1 else 0 := by
  let z : ℂ := highBandKernelGridRoot M n
  have hchar : ∀ j ∈ Finset.range M,
      AddCircle.fourier n (bumpMassEtaGridPoint M j) = z ^ j := by
    intro j hj
    exact bumpMassEtaGridPoint_character M hM n j
  have hzM : z ^ M = 1 := by
    dsimp [z]
    exact highBandKernelGridRoot_pow M hM n
  rw [bumpMassEtaCharacterAverage]
  have hMne : (M : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  by_cases hd : (M : ℤ) ∣ n
  · obtain ⟨k, hk⟩ := id hd
    have hz : z = 1 := by
      show Complex.exp
        (2 * Real.pi * Complex.I * (n : ℂ) / (M : ℂ)) = 1
      rw [hk]
      push_cast
      have hphase :
          2 * Real.pi * Complex.I * ((M : ℂ) * (k : ℂ)) /
              (M : ℂ) =
            (k : ℂ) * (2 * Real.pi * Complex.I) := by
        field_simp [hMne]
      rw [hphase]
      exact (Complex.exp_eq_one_iff).2 ⟨k, by ring⟩
    have hsum :
        (∑ j ∈ Finset.range M,
          AddCircle.fourier n (bumpMassEtaGridPoint M j)) = (M : ℂ) := by
      calc
        _ = ∑ j ∈ Finset.range M, z ^ j := by
          apply Finset.sum_congr rfl
          intro j hj
          exact hchar j hj
        _ = (M : ℂ) := by simp [hz]
    rw [hsum, if_pos hd, inv_mul_cancel₀ hMne]
  · have hz1 : z ≠ 1 :=
      highBandKernelGridRoot_ne_one M hM n hd
    have hgeom :
        (∑ j ∈ Finset.range M, z ^ j) * (z - 1) = z ^ M - 1 :=
      geom_sum_mul z M
    have hsumRangeZero :
        (∑ j ∈ Finset.range M, z ^ j) = 0 := by
      have hzero :
          (∑ j ∈ Finset.range M, z ^ j) * (z - 1) = 0 := by
        rw [hgeom, hzM]
        ring
      exact (mul_eq_zero.mp hzero).resolve_right
        (sub_ne_zero.mpr hz1)
    have hsum :
        (∑ j ∈ Finset.range M,
          AddCircle.fourier n (bumpMassEtaGridPoint M j)) = 0 := by
      calc
        _ = ∑ j ∈ Finset.range M, z ^ j := by
          apply Finset.sum_congr rfl
          intro j hj
          exact hchar j hj
        _ = 0 := hsumRangeZero
    rw [hsum, if_neg hd, mul_zero]

/-- Fourier expansion of the translated eta function at every point. -/
theorem bumpMassEtaShiftedFourier_hasSum
    (x : AddCircle highBandEtaPeriod) :
    HasSum
      (fun n : ℤ =>
        bumpMassEtaShiftedFourierCoeff n • AddCircle.fourier n x)
      (highBandEtaPeriodicFunction
        (x - ((1 : ℝ) : AddCircle highBandEtaPeriod))) := by
  have h :=
    highBandEtaPeriodicFunction_fourier_hasSum
      (x - ((1 : ℝ) : AddCircle highBandEtaPeriod))
      highBandEtaPeriodicFourierCoeff_summable
  have hterms : ∀ n : ℤ,
      highBandEtaPeriodicFourierCoeff n *
          AddCircle.fourier n
            (x - ((1 : ℝ) : AddCircle highBandEtaPeriod)) =
        bumpMassEtaShiftedFourierCoeff n *
          AddCircle.fourier n x := by
    intro n
    have hneg : -((1 : ℝ) : AddCircle highBandEtaPeriod) =
        ((-1 : ℝ) : AddCircle highBandEtaPeriod) :=
      by rw [← AddCircle.coe_neg]
    rw [sub_eq_add_neg, hneg, bumpMassEtaFourier_add_argument]
    simp only [bumpMassEtaShiftedFourierCoeff]
    ring
  simpa only [smul_eq_mul, hterms] using h

/-- Finite-grid mean as the Fourier-coefficient series weighted by the
finite character averages. -/
theorem bumpMassEtaGridMean_eq_tsum
    (M : ℕ) :
    bumpMassEtaGridMean M =
      ∑' n : ℤ,
        bumpMassEtaShiftedFourierCoeff n *
          bumpMassEtaCharacterAverage M n := by
  let hcoeff := highBandEtaPeriodicFourierCoeff_summable
  have hsample :
      ∀ j ∈ Finset.range M,
        HasSum
          (fun n : ℤ =>
            bumpMassEtaShiftedFourierCoeff n *
              AddCircle.fourier n (bumpMassEtaGridPoint M j))
          (bumpMassEtaGridSample M j) := by
    intro j hj
    simpa only [bumpMassEtaGridSample, smul_eq_mul] using
      bumpMassEtaShiftedFourier_hasSum (bumpMassEtaGridPoint M j)
  have hsum :
      HasSum
        (fun n : ℤ =>
          ∑ j ∈ Finset.range M,
            bumpMassEtaShiftedFourierCoeff n *
              AddCircle.fourier n (bumpMassEtaGridPoint M j))
        (∑ j ∈ Finset.range M, bumpMassEtaGridSample M j) :=
    hasSum_sum hsample
  have htsum := hsum.tsum_eq
  unfold bumpMassEtaGridMean
  calc
    (M : ℂ)⁻¹ *
        (∑ j ∈ Finset.range M, bumpMassEtaGridSample M j)
      = (M : ℂ)⁻¹ *
          ∑' n : ℤ,
            ∑ j ∈ Finset.range M,
              bumpMassEtaShiftedFourierCoeff n *
                AddCircle.fourier n (bumpMassEtaGridPoint M j) := by
          rw [htsum]
    _ = ∑' n : ℤ,
          (M : ℂ)⁻¹ *
            (∑ j ∈ Finset.range M,
              bumpMassEtaShiftedFourierCoeff n *
                AddCircle.fourier n (bumpMassEtaGridPoint M j)) := by
          rw [← tsum_mul_left]
    _ = ∑' n : ℤ,
          bumpMassEtaShiftedFourierCoeff n *
            ((M : ℂ)⁻¹ *
              ∑ j ∈ Finset.range M,
                AddCircle.fourier n (bumpMassEtaGridPoint M j)) := by
          congr 1
          funext n
          rw [← Finset.mul_sum]
          ring
    _ = ∑' n : ℤ,
          bumpMassEtaShiftedFourierCoeff n *
            bumpMassEtaCharacterAverage M n := rfl

/-- Exact finite-grid alias filter for the translated eta samples. -/
theorem bumpMassEtaGridMean_eq_filtered_tsum
    (M : ℕ) (hM : 0 < M) :
    bumpMassEtaGridMean M =
      ∑' n : ℤ,
        if (M : ℤ) ∣ n then
          bumpMassEtaShiftedFourierCoeff n
        else 0 := by
  rw [bumpMassEtaGridMean_eq_tsum]
  apply tsum_congr
  intro n
  rw [bumpMassEtaCharacterAverage_eq M hM n]
  split_ifs <;> simp

/-- Reindex a Fourier series supported on M-divisible integers by the
integer quotient. -/
theorem bumpMassEtaFilteredTsum_eq_integer_alias_tsum
    (M : ℕ) (hM : 0 < M) (f : ℤ → ℂ) :
    (∑' n : ℤ, if (M : ℤ) ∣ n then f n else 0) =
      ∑' k : ℤ, f ((M : ℤ) * k) := by
  classical
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) :=
    fun a b h => mul_left_cancel₀ hMne h
  have hsupp :
      Function.support (fun n : ℤ =>
        if (M : ℤ) ∣ n then f n else 0) ⊆
          Set.range (fun k : ℤ => (M : ℤ) * k) := by
    intro n hn
    by_cases hd : (M : ℤ) ∣ n
    · obtain ⟨k, hk⟩ := hd
      exact ⟨k, hk.symm⟩
    · exact (hn (if_neg hd)).elim
  exact (hmul.tsum_eq hsupp).symm.trans
    (tsum_congr fun k => by
      show (if (M : ℤ) ∣ (M : ℤ) * k then
          f ((M : ℤ) * k) else 0) = f ((M : ℤ) * k)
      exact if_pos ⟨k, rfl⟩)

/-- Exact integer-alias formula for the period-two eta grid. -/
theorem bumpMassEtaGridMean_eq_integer_alias_tsum
    (M : ℕ) (hM : 0 < M) :
    bumpMassEtaGridMean M =
      ∑' k : ℤ,
        bumpMassEtaShiftedFourierCoeff ((M : ℤ) * k) := by
  rw [bumpMassEtaGridMean_eq_filtered_tsum M hM]
  exact bumpMassEtaFilteredTsum_eq_integer_alias_tsum
    M hM bumpMassEtaShiftedFourierCoeff

/-- The translation phase vanishes on every M-divisible Fourier mode when
M is even. -/
theorem bumpMassEtaShiftPhase_eq_one
    (M : ℕ) (hMeven : Even M) (k : ℤ) :
    AddCircle.fourier ((M : ℤ) * k)
        ((-1 : ℝ) : AddCircle highBandEtaPeriod) = 1 := by
  rcases hMeven with ⟨m, hm⟩
  have hM : M = 2 * m := by omega
  subst hM
  rw [AddCircle.fourier_coe_apply, Complex.exp_eq_one_iff]
  refine ⟨-(m : ℤ) * k, ?_⟩
  simp only [highBandEtaPeriod]
  push_cast
  ring

/-- For an even grid, the translated eta grid mean is the ordinary Fourier
alias sum, with no residual translation phase. -/
theorem bumpMassEtaGridMean_eq_eta_alias_tsum
    (M : ℕ) (hM : 0 < M) (hMeven : Even M) :
    bumpMassEtaGridMean M =
      ∑' k : ℤ,
        highBandEtaPeriodicFourierCoeff ((M : ℤ) * k) := by
  rw [bumpMassEtaGridMean_eq_integer_alias_tsum M hM]
  apply tsum_congr
  intro k
  simp only [bumpMassEtaShiftedFourierCoeff,
    bumpMassEtaShiftPhase_eq_one M hMeven k, mul_one]



/-! ## Explicit stretched-exponential alias tail -/

/-- A positive/negative pair of noncentral eta Fourier aliases, with the
natural index n corresponding to the positive integer n+1. -/
noncomputable def bumpMassEtaAliasPair (M n : ℕ) : ℝ :=
  ‖highBandEtaPeriodicFourierCoeff
      ((M : ℤ) * ((n + 1 : ℕ) : ℤ))‖ +
    ‖highBandEtaPeriodicFourierCoeff
      (-((M : ℤ) * ((n + 1 : ℕ) : ℤ)))‖

/-- The complete two-sided noncentral alias majorant. -/
noncomputable def bumpMassEtaAliasPairSeries (M : ℕ) : ℝ :=
  ∑' n : ℕ, bumpMassEtaAliasPair M n

theorem bumpMassEtaAliasPairSeries_nonneg (M : ℕ) :
    0 ≤ bumpMassEtaAliasPairSeries M :=
  tsum_nonneg (fun n => by unfold bumpMassEtaAliasPair; positivity)

theorem bumpMass_reciprocal_sq_series_nonneg :
    0 ≤ ∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) :=
  tsum_nonneg (fun n => by positivity)

/-- Each noncentral alias pair has a reciprocal-square majorant with an
explicit stretched-exponential prefactor. -/
theorem bumpMassEtaAliasPair_le
    (M n : ℕ) (_hM : 0 < M)
    (hA : 8 ≤ Real.sqrt (2 * (M : ℝ))) :
    bumpMassEtaAliasPair M n ≤
      (2 : ℝ) ^ 16 *
        Real.exp (-Real.sqrt (2 * (M : ℝ)) / 2) *
          ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := by
  let A : ℝ := Real.sqrt (2 * (M : ℝ))
  let x : ℝ := (n + 1 : ℕ)
  have hx1 : 1 ≤ x := by
    dsimp [x]
    exact_mod_cast (show 1 ≤ n + 1 by omega)
  have hxeq : x = (n : ℝ) + 1 := by simp [x]
  have hcastPos :
      |(((M : ℤ) * ((n + 1 : ℕ) : ℤ) : ℤ) : ℝ)| =
        (M : ℝ) * x := by
    rw [hxeq]
    push_cast
    rw [abs_of_nonneg (by positivity)]
  have hcastNeg :
      |(-((M : ℤ) * ((n + 1 : ℕ) : ℤ) : ℤ) : ℝ)| =
        (M : ℝ) * x := by
    rw [abs_neg]
    exact hcastPos
  have hrootPos :
      Real.sqrt
        (2 * |(((M : ℤ) * ((n + 1 : ℕ) : ℤ) : ℤ) : ℝ)|) =
        A * Real.sqrt x := by
    rw [hcastPos]
    have hfactor : 2 * ((M : ℝ) * x) = (2 * (M : ℝ)) * x := by ring
    rw [hfactor, Real.sqrt_mul (by positivity)]
  have hrootNeg :
      Real.sqrt
        (2 * |(-((M : ℤ) * ((n + 1 : ℕ) : ℤ) : ℤ) : ℝ)|) =
        A * Real.sqrt x := by
    rw [hcastNeg]
    have hfactor : 2 * ((M : ℝ) * x) = (2 * (M : ℝ)) * x := by ring
    rw [hfactor, Real.sqrt_mul (by positivity)]
  have hcoeffPos :
      ‖highBandEtaPeriodicFourierCoeff
          ((M : ℤ) * ((n + 1 : ℕ) : ℤ))‖ ≤
        2 ^ 15 * Real.exp (-(A * Real.sqrt x)) := by
    have h :=
      highBandEtaPeriodicFourierCoeff_norm_le
        ((M : ℤ) * ((n + 1 : ℕ) : ℤ))
    rw [hrootPos] at h
    simpa [A] using h
  have hcoeffNeg :
      ‖highBandEtaPeriodicFourierCoeff
          (-((M : ℤ) * ((n + 1 : ℕ) : ℤ)))‖ ≤
        2 ^ 15 * Real.exp (-(A * Real.sqrt x)) := by
    have h :=
      highBandEtaPeriodicFourierCoeff_norm_le
        (-((M : ℤ) * ((n + 1 : ℕ) : ℤ)))
    rw [Int.cast_neg, hrootNeg] at h
    simpa [A] using h
  have hexp :=
    highBand_alias_exp_sqrt_le_inv_sq A x hA hx1
  have hpos :
      ‖highBandEtaPeriodicFourierCoeff
          ((M : ℤ) * ((n + 1 : ℕ) : ℤ))‖ ≤
        2 ^ 15 * (Real.exp (-A / 2) * (x ^ 2)⁻¹) := by
    calc
      _ ≤ 2 ^ 15 * Real.exp (-(A * Real.sqrt x)) :=
        hcoeffPos
      _ ≤ 2 ^ 15 * (Real.exp (-A / 2) * (x ^ 2)⁻¹) :=
        mul_le_mul_of_nonneg_left (by rwa [neg_mul] at hexp) (by positivity)
  have hneg :
      ‖highBandEtaPeriodicFourierCoeff
          (-((M : ℤ) * ((n + 1 : ℕ) : ℤ)))‖ ≤
        2 ^ 15 * (Real.exp (-A / 2) * (x ^ 2)⁻¹) := by
    calc
      _ ≤ 2 ^ 15 * Real.exp (-(A * Real.sqrt x)) :=
        hcoeffNeg
      _ ≤ 2 ^ 15 * (Real.exp (-A / 2) * (x ^ 2)⁻¹) :=
        mul_le_mul_of_nonneg_left (by rwa [neg_mul] at hexp) (by positivity)
  unfold bumpMassEtaAliasPair
  calc
    _ ≤ 2 ^ 15 * (Real.exp (-A / 2) * (x ^ 2)⁻¹) +
        2 ^ 15 * (Real.exp (-A / 2) * (x ^ 2)⁻¹) :=
      add_le_add hpos hneg
    _ = (2 : ℝ) ^ 16 * Real.exp (-A / 2) * (x ^ 2)⁻¹ := by
      norm_num [A]
      ring

/-- The two-sided eta alias majorant is summable. -/
theorem bumpMassEtaAliasPair_summable
    (M : ℕ) (hM : 0 < M)
    (hA : 8 ≤ Real.sqrt (2 * (M : ℝ))) :
    Summable (bumpMassEtaAliasPair M) := by
  let C : ℝ :=
    (2 : ℝ) ^ 16 * Real.exp (-Real.sqrt (2 * (M : ℝ)) / 2)
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  have hdom :=
    (highBand_alias_reciprocal_sq_summable).mul_left C
  apply Summable.of_norm_bounded hdom
  intro n
  have hpair := bumpMassEtaAliasPair_le M n hM hA
  have hnonneg : 0 ≤ bumpMassEtaAliasPair M n := by
    unfold bumpMassEtaAliasPair
    positivity
  rw [Real.norm_eq_abs, abs_of_nonneg hnonneg]
  simpa [C, mul_assoc] using hpair

/-- Explicit upper bound for the complete two-sided eta alias tail. -/
theorem bumpMassEtaAliasPairSeries_le
    (M : ℕ) (hM : 0 < M)
    (hA : 8 ≤ Real.sqrt (2 * (M : ℝ))) :
    bumpMassEtaAliasPairSeries M ≤
      (2 : ℝ) ^ 16 *
        Real.exp (-Real.sqrt (2 * (M : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  let C : ℝ :=
    (2 : ℝ) ^ 16 * Real.exp (-Real.sqrt (2 * (M : ℝ)) / 2)
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  have hterm :
      ∀ n : ℕ, bumpMassEtaAliasPair M n ≤
        C * ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := by
    intro n
    have h := bumpMassEtaAliasPair_le M n hM hA
    simpa [C, mul_assoc] using h
  have hdom :=
    (highBand_alias_reciprocal_sq_summable).mul_left C
  have hsum := bumpMassEtaAliasPair_summable M hM hA
  have hle := hsum.tsum_le_tsum hterm hdom
  dsimp [bumpMassEtaAliasPairSeries]
  calc
    (∑' n : ℕ, bumpMassEtaAliasPair M n)
        ≤ ∑' n : ℕ, C * ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := hle
    _ = C * (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
      rw [← tsum_mul_left]
    _ = (2 : ℝ) ^ 16 *
        Real.exp (-Real.sqrt (2 * (M : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := rfl

/-- Zeroth Fourier coefficient of normalized eta is one half. -/
theorem highBandEtaPeriodicFourierCoeff_zero :
    highBandEtaPeriodicFourierCoeff 0 = (1 / 2 : ℂ) := by
  have hFs : Fs 0 0 0 = 1 := by
    rw [highBandEtaIntegralTransform_eq_Fs 0]
    simp [highBandEtaPeriodicIntegrand, intervalIntegral.integral_ofReal,
      eta_integral]
  rw [highBandEtaPeriodicFourierCoeff_eq]
  simp only [Int.cast_zero, neg_zero, zero_div, hFs, mul_one]

/-- Split the integer alias series into its central coefficient and the
positive and negative noncentral aliases. -/
theorem bumpMassEtaIntegerAliasSplit
    (M : ℕ) (hM : 0 < M) :
    (∑' k : ℤ,
      highBandEtaPeriodicFourierCoeff ((M : ℤ) * k)) =
      highBandEtaPeriodicFourierCoeff 0 +
        (∑' n : ℕ+,
          highBandEtaPeriodicFourierCoeff ((M : ℤ) * (n : ℤ))) +
        ∑' n : ℕ+,
          highBandEtaPeriodicFourierCoeff (-((M : ℤ) * (n : ℤ))) := by
  let g : ℤ → ℂ := fun k =>
    highBandEtaPeriodicFourierCoeff ((M : ℤ) * k)
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) := by
    intro a b hab
    exact mul_left_cancel₀ hMne hab
  have hsum : Summable g := by
    exact (highBandEtaPeriodicFourierCoeff_summable).comp_injective hmul
  simpa [g, mul_neg, mul_assoc] using
    (tsum_int_eq_zero_add_tsum_pnat hsum)

/-- The error of the period-two eta grid mean from its central Fourier
coefficient is bounded by the complete noncentral alias majorant. -/
theorem bumpMassEtaGridMean_error_le_aliasPairSeries
    (M : ℕ) (hM : 0 < M) (hMeven : Even M) :
    ‖bumpMassEtaGridMean M - (1 / 2 : ℂ)‖ ≤
      bumpMassEtaAliasPairSeries M := by
  let g : ℤ → ℂ := fun k =>
    highBandEtaPeriodicFourierCoeff ((M : ℤ) * k)
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hM)
  have hmul : Function.Injective (fun k : ℤ => (M : ℤ) * k) := by
    intro a b hab
    exact mul_left_cancel₀ hMne hab
  have hsum : Summable g := by
    exact (highBandEtaPeriodicFourierCoeff_summable).comp_injective hmul
  have hpnat := (summable_int_iff_summable_nat_and_neg.mp hsum)
  have hposPNat :
      Summable (fun n : ℕ+ => g (n : ℤ)) :=
    (summable_pnat_iff_summable_nat
      (f := fun n : ℕ => g (n : ℤ))).mpr hpnat.1
  have hnegPNat :
      Summable (fun n : ℕ+ => g (-(n : ℤ))) :=
    (summable_pnat_iff_summable_nat
      (f := fun n : ℕ => g (-(n : ℤ)))).mpr hpnat.2
  have hposNorm := hposPNat.norm
  have hnegNorm := hnegPNat.norm
  have hposNatShift :
      Summable (fun n : ℕ => g ((n + 1 : ℕ) : ℤ)) :=
    (summable_nat_add_iff 1).mpr hpnat.1
  have hnegNatShift :
      Summable (fun n : ℕ => g (-((n + 1 : ℕ) : ℤ))) :=
    (summable_nat_add_iff 1).mpr hpnat.2
  have hsplit := bumpMassEtaIntegerAliasSplit M hM
  have hdiff :
      bumpMassEtaGridMean M - (1 / 2 : ℂ) =
        (∑' n : ℕ+, g (n : ℤ)) +
          ∑' n : ℕ+, g (-(n : ℤ)) := by
    rw [bumpMassEtaGridMean_eq_eta_alias_tsum M hM hMeven, hsplit]
    simp [g, highBandEtaPeriodicFourierCoeff_zero]
    ring
  have hposEq :
      (∑' n : ℕ+, ‖g (n : ℤ)‖) =
        (∑' n : ℕ, ‖g ((n + 1 : ℕ) : ℤ)‖) :=
    tsum_pnat_eq_tsum_succ (f := fun n : ℕ => ‖g (n : ℤ)‖)
  have hnegEq :
      (∑' n : ℕ+, ‖g (-(n : ℤ))‖) =
        (∑' n : ℕ, ‖g (-((n + 1 : ℕ) : ℤ))‖) :=
    tsum_pnat_eq_tsum_succ (f := fun n : ℕ => ‖g (-(n : ℤ))‖)
  have hpair :
      (∑' n : ℕ+, ‖g (n : ℤ)‖) +
        ∑' n : ℕ+, ‖g (-(n : ℤ))‖ =
      bumpMassEtaAliasPairSeries M := by
    rw [hposEq, hnegEq]
    rw [← Summable.tsum_add hposNatShift.norm hnegNatShift.norm]
    unfold bumpMassEtaAliasPairSeries
    apply tsum_congr
    intro n
    simp only [g, bumpMassEtaAliasPair, mul_neg]
  calc
    ‖bumpMassEtaGridMean M - (1 / 2 : ℂ)‖
        = ‖(∑' n : ℕ+, g (n : ℤ)) +
            ∑' n : ℕ+, g (-(n : ℤ))‖ := by rw [hdiff]
    _ ≤ ‖∑' n : ℕ+, g (n : ℤ)‖ +
          ‖∑' n : ℕ+, g (-(n : ℤ))‖ := norm_add_le _ _
    _ ≤ (∑' n : ℕ+, ‖g (n : ℤ)‖) +
          ∑' n : ℕ+, ‖g (-(n : ℤ))‖ :=
        add_le_add (norm_tsum_le_tsum_norm hposNorm)
          (norm_tsum_le_tsum_norm hnegNorm)
    _ = bumpMassEtaAliasPairSeries M := hpair

/-! ## Transfer of the Fourier alias bound to the bump-mass Riemann sum -/

/-- Exact relationship between the real bump samples and normalized eta. -/
theorem bump_eq_mass_mul_eta (u : ℝ) :
    bump u = bumpMass * eta u := by
  unfold eta
  field_simp [bumpMass_pos.ne']

/-- The complex sum of bump samples is the bump mass times the corresponding
complex sum of eta samples. -/
theorem bumpMassGridComplexSum_eq
    (r pArg : ℕ) (hrArg : r ≤ pArg) :
    (∑ j ∈ Finset.range (2 ^ (r + 1)),
        (bump (bumpMassGridPoint r pArg j) : ℂ)) =
      (bumpMass : ℂ) *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (eta (bumpMassGridPoint r pArg j) : ℂ) := by
  calc
    _ = ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (bumpMass : ℂ) *
            (eta (bumpMassGridPoint r pArg j) : ℂ) := by
          apply Finset.sum_congr rfl
          intro j hj
          rw [← Complex.ofReal_mul]
          exact congrArg Complex.ofReal
            (bump_eq_mass_mul_eta (bumpMassGridPoint r pArg j))
    _ = _ := by
          rw [← Finset.mul_sum]

/-- Multiplying the normalized eta grid mean by its number of nodes
recovers the unnormalized eta sample sum. -/
theorem bumpMassEtaGridMean_mul_card_eq_sum
    (r pArg : ℕ) (hrArg : r ≤ pArg) :
    ((2 ^ (r + 1) : ℕ) : ℂ) *
        bumpMassEtaGridMean (2 ^ (r + 1)) =
      ∑ j ∈ Finset.range (2 ^ (r + 1)),
        (eta (bumpMassGridPoint r pArg j) : ℂ) := by
  rw [bumpMassEtaGridMean_eq_dyadic_eta_mean r pArg hrArg]
  have hMne : ((2 ^ (r + 1) : ℕ) : ℂ) ≠ 0 := by
    exact Nat.cast_ne_zero.mpr (by positivity)
  calc
    _ = (((2 ^ (r + 1) : ℕ) : ℂ) *
          (((2 ^ (r + 1) : ℕ) : ℂ)⁻¹)) *
          ∑ j ∈ Finset.range (2 ^ (r + 1)),
            (eta (bumpMassGridPoint r pArg j) : ℂ) := by
          ring
    _ = _ := by
          rw [mul_inv_cancel₀ hMne, one_mul]

/-- The dyadic Riemann sum is exactly twice the bump mass times the
translated period-two eta grid mean. -/
theorem bumpMassGridRiemannSum_eq_mean
    (r pArg : ℕ) (hrArg : r ≤ pArg) :
    (((1 / (2 : ℝ) ^ r) *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          bump (bumpMassGridPoint r pArg j)) : ℂ) =
      (bumpMass : ℂ) * (2 : ℂ) *
        bumpMassEtaGridMean (2 ^ (r + 1)) := by
  have hwidthR :
      (1 / (2 : ℝ) ^ r) *
        ((2 ^ (r + 1) : ℕ) : ℝ) = 2 := by
    push_cast
    rw [pow_succ]
    field_simp
    try ring
  have hwidth :
      ((1 / (2 : ℝ) ^ r : ℝ) : ℂ) *
        ((2 ^ (r + 1) : ℕ) : ℂ) = 2 := by
    exact_mod_cast hwidthR
  have hsum := bumpMassGridComplexSum_eq r pArg hrArg
  have hmean := bumpMassEtaGridMean_mul_card_eq_sum r pArg hrArg
  calc
    _ = ((1 / (2 : ℝ) ^ r : ℝ) : ℂ) *
          ∑ j ∈ Finset.range (2 ^ (r + 1)),
            (bump (bumpMassGridPoint r pArg j) : ℂ) := by
          push_cast
          try rfl
    _ = ((1 / (2 : ℝ) ^ r : ℝ) : ℂ) *
          ((bumpMass : ℂ) *
            ∑ j ∈ Finset.range (2 ^ (r + 1)),
              (eta (bumpMassGridPoint r pArg j) : ℂ)) := by
          rw [hsum]
    _ = (bumpMass : ℂ) *
          (((1 / (2 : ℝ) ^ r : ℝ) : ℂ) *
            ((2 ^ (r + 1) : ℕ) : ℂ)) *
            bumpMassEtaGridMean (2 ^ (r + 1)) := by
          rw [← hmean]
          ring
    _ = (bumpMass : ℂ) * (2 : ℂ) *
          bumpMassEtaGridMean (2 ^ (r + 1)) := by
          rw [hwidth]
          try ring

/-- The analytic Riemann error of the dyadic bump-mass grid is bounded by
the Fourier alias tail. No independent Riemann-sum hypothesis is needed. -/
theorem bumpMassGridRiemann_error_le_aliasPairSeries
    (r pArg : ℕ) (hrArg : r ≤ pArg) :
    |(1 / (2 : ℝ) ^ r) *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          bump (bumpMassGridPoint r pArg j) -
      bumpMass| ≤
      2 * bumpMass * bumpMassEtaAliasPairSeries (2 ^ (r + 1)) := by
  let M : ℕ := 2 ^ (r + 1)
  have hM : 0 < M := by
    dsimp [M]
    positivity
  have hMeven : Even M := by
    refine ⟨2 ^ r, ?_⟩
    dsimp [M]
    rw [pow_succ]
    ring
  have hmeanIm :
      (bumpMassEtaGridMean M).im = 0 := by
    have hreal : bumpMassEtaGridMean M =
        ((((2 ^ (r + 1) : ℕ) : ℝ)⁻¹ *
          ∑ j ∈ Finset.range (2 ^ (r + 1)),
            eta (bumpMassGridPoint r pArg j) : ℝ) : ℂ) := by
      rw [bumpMassEtaGridMean_eq_dyadic_eta_mean r pArg hrArg]
      push_cast
      try rfl
    rw [hreal, Complex.ofReal_im]
  have hmeanReal :
      bumpMassEtaGridMean M =
        ((bumpMassEtaGridMean M).re : ℂ) := by
    apply Complex.ext <;> simp [hmeanIm]
  have hcomplex :
      ((((1 / (2 : ℝ) ^ r) *
          ∑ j ∈ Finset.range (2 ^ (r + 1)),
            bump (bumpMassGridPoint r pArg j) -
        bumpMass : ℝ)) : ℂ) =
        (bumpMass : ℂ) * (2 : ℂ) *
          bumpMassEtaGridMean M - (bumpMass : ℂ) := by
    have h := bumpMassGridRiemannSum_eq_mean r pArg hrArg
    push_cast at h ⊢
    rw [h]
  have hreal :
      (1 / (2 : ℝ) ^ r) *
          ∑ j ∈ Finset.range (2 ^ (r + 1)),
            bump (bumpMassGridPoint r pArg j) -
        bumpMass =
        bumpMass *
          (2 * (bumpMassEtaGridMean M).re - 1) := by
    apply Complex.ofReal_injective
    push_cast at hcomplex ⊢
    linear_combination hcomplex + ((bumpMass : ℂ) * 2) * hmeanReal
  have hmeanNorm :
      ‖bumpMassEtaGridMean M - (1 / 2 : ℂ)‖ =
        |(bumpMassEtaGridMean M).re - 1 / 2| := by
    have e : bumpMassEtaGridMean M - (1 / 2 : ℂ) =
        (((bumpMassEtaGridMean M).re - 1 / 2 : ℝ) : ℂ) := by
      push_cast
      linear_combination hmeanReal
    rw [e, Complex.norm_real, Real.norm_eq_abs]
  have habs :
      |2 * (bumpMassEtaGridMean M).re - 1| =
        2 * |(bumpMassEtaGridMean M).re - 1 / 2| := by
    rw [show 2 * (bumpMassEtaGridMean M).re - 1 =
      2 * ((bumpMassEtaGridMean M).re - 1 / 2) by ring]
    rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  have hmeanError :=
    bumpMassEtaGridMean_error_le_aliasPairSeries M hM hMeven
  calc
    |(1 / (2 : ℝ) ^ r) *
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          bump (bumpMassGridPoint r pArg j) -
        bumpMass|
      = |bumpMass *
          (2 * (bumpMassEtaGridMean M).re - 1)| := by rw [hreal]
    _ = 2 * bumpMass *
          ‖bumpMassEtaGridMean M - (1 / 2 : ℂ)‖ := by
          rw [abs_mul, abs_of_nonneg bumpMass_pos.le, habs, hmeanNorm]
          ring
    _ ≤ 2 * bumpMass * bumpMassEtaAliasPairSeries M :=
      mul_le_mul_of_nonneg_left hmeanError
        (by have := bumpMass_pos; positivity)


/-- The fixed-point bump-mass evaluator now has a complete error theorem:
its analytic Riemann-sum contribution is supplied by the eta Fourier alias
tail, while the remaining terms are the existing dyadic argument and
fixed-point arithmetic errors. -/
theorem bumpMassFixed_error_of_fourier_alias
    (r pArg q : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg) :
    ‖val q (bumpMassFixed r pArg q) - (bumpMass : ℂ)‖ ≤
      2 * bumpMass * bumpMassEtaAliasPairSeries (2 ^ (r + 1)) +
        1 / 2 ^ q +
          2 * (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
  exact bumpMassFixed_error_of_riemann
    r pArg q hr hrArg hrq hqp hbudget
    (2 * bumpMass * bumpMassEtaAliasPairSeries (2 ^ (r + 1)))
    (mul_nonneg (by have := bumpMass_pos; linarith)
      (bumpMassEtaAliasPairSeries_nonneg _))
    (bumpMassGridRiemann_error_le_aliasPairSeries r pArg hrArg)

/-- Fully explicit Fourier-tail version of the fixed-point normalization
error. The only analytic tail factor is stretched-exponentially small in
the square root of the grid size; the remaining terms are fixed-point
rounding and argument discretization. -/
theorem bumpMassFixed_error_of_fourier_alias_explicit
    (r pArg q : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ))) :
    ‖val q (bumpMassFixed r pArg q) - (bumpMass : ℂ)‖ ≤
      2 * bumpMass *
          ((2 : ℝ) ^ 16 *
            Real.exp
              (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
        1 / 2 ^ q +
          2 * (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
  have hfinite := bumpMassFixed_error_of_fourier_alias
    r pArg q hr hrArg hrq hqp hbudget
  have halias := bumpMassEtaAliasPairSeries_le
    (2 ^ (r + 1)) (by positivity) hA
  calc
    ‖val q (bumpMassFixed r pArg q) - (bumpMass : ℂ)‖
        ≤ 2 * bumpMass *
              bumpMassEtaAliasPairSeries (2 ^ (r + 1)) +
            1 / 2 ^ q +
              2 * (1 / 2 ^ pArg +
                (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := hfinite
    _ ≤ 2 * bumpMass *
          ((2 : ℝ) ^ 16 *
            Real.exp
              (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
        1 / 2 ^ q +
          2 * (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
          have hmul := mul_le_mul_of_nonneg_left halias
            (show (0 : ℝ) ≤ 2 * bumpMass by
              have := bumpMass_pos
              positivity)
          linarith


/-- The reciprocal normalization is also certified by the Fourier-built
mass evaluator. This theorem is the complete mass-and-reciprocal bridge
needed before turning unnormalized fixed-point bump samples into normalized
eta samples. -/
theorem bumpMassInvFixed_error_of_fourier_alias_explicit
    (r pArg q : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      2 * bumpMass *
          ((2 : ℝ) ^ 16 *
            Real.exp
              (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
        1 / 2 ^ q +
          2 * (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) ≤
          1 / 8) :
    ‖val q
        (bumpMassInvFixed q (bumpMassFixed r pArg q)) -
        (bumpMass⁻¹ : ℂ)‖ ≤
      1 / (2 * (2 : ℝ) ^ q) +
        32 *
          (2 * bumpMass *
              ((2 : ℝ) ^ 16 *
                Real.exp
                  (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
                (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
            1 / 2 ^ q +
              2 * (1 / 2 ^ pArg +
                (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q))) := by
  let εM : ℝ :=
    2 * bumpMass *
        ((2 : ℝ) ^ 16 *
          Real.exp
            (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
      1 / 2 ^ q +
        2 * (1 / 2 ^ pArg +
          (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q))
  have hεM : 0 ≤ εM := by
    dsimp [εM]
    have := bumpMass_pos
    have := bumpMass_reciprocal_sq_series_nonneg
    positivity
  have hmass := bumpMassFixed_error_of_fourier_alias_explicit
    r pArg q hr hrArg hrq hqp hbudget hA
  have hmass' :
      ‖val q (bumpMassFixed r pArg q) - (bumpMass : ℂ)‖ ≤ εM := by
    simpa [εM] using hmass
  have hinv := bumpMassInvFixed_error
    q (bumpMassFixed r pArg q) εM hεM (by simpa [εM] using hsmall)
    hmass'
  simpa [εM] using hinv


/-- A normalized dyadic eta sample can now use the Fourier-certified
reciprocal mass directly: the mass approximation is no longer an external
certificate. The two argument precisions are kept separate because the
one-time mass grid and the per-node bump sample have independent budgets. -/
theorem highBandKernelFixedPointEtaDyadic_error_of_fourier_alias_explicit
    (p pArg q r : ℕ) (U : ℤ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q) (hSampleQP : 2 * p ≤ q)
    (hbudgetMass :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hbudgetSample :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      2 * bumpMass *
          ((2 : ℝ) ^ 16 *
            Real.exp
              (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
        1 / 2 ^ q +
          2 * (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) ≤
          1 / 8)
    (hU : U * U < (2 : ℤ) ^ (2 * p)) :
    ‖GFx.val q
        (highBandKernelFixedPointEtaDyadic p q U
          (bumpMassInvFixed q (bumpMassFixed r pArg q))) -
        (eta ((U : ℝ) / 2 ^ p) : ℂ)‖ ≤
      1 / 2 ^ q +
        (1 / 2 ^ p +
          (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
            (4 +
              (1 / (2 * (2 : ℝ) ^ q) +
                32 *
                  (2 * bumpMass *
                      ((2 : ℝ) ^ 16 *
                        Real.exp
                          (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
                        (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
                    1 / 2 ^ q +
                      2 * (1 / 2 ^ pArg +
                        (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q))))) +
          (1 / (2 * (2 : ℝ) ^ q) +
            32 *
              (2 * bumpMass *
                  ((2 : ℝ) ^ 16 *
                    Real.exp
                      (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
                    (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
                1 / 2 ^ q +
                  2 * (1 / 2 ^ pArg +
                    (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)))) := by
  let εM : ℝ :=
    2 * bumpMass *
        ((2 : ℝ) ^ 16 *
          Real.exp
            (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
      1 / 2 ^ q +
        2 * (1 / 2 ^ pArg +
          (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q))
  let εm : ℝ := 1 / (2 * (2 : ℝ) ^ q) + 32 * εM
  have hεM : 0 ≤ εM := by
    dsimp [εM]
    have := bumpMass_pos
    have := bumpMass_reciprocal_sq_series_nonneg
    positivity
  have hεm : 0 ≤ εm := by
    dsimp [εm]
    positivity
  have hinv :=
    bumpMassInvFixed_error_of_fourier_alias_explicit
      r pArg q hr hrArg hrq hqp hbudgetMass hA
      (by simpa [εM] using hsmall)
  have hmassInv :
      ‖GFx.val q
          (bumpMassInvFixed q (bumpMassFixed r pArg q)) -
        (bumpMass⁻¹ : ℂ)‖ ≤ εm := by
    simpa [εm, εM] using hinv
  have hsample :=
    highBandKernelFixedPointEtaDyadic_error
      p q U (bumpMassInvFixed q (bumpMassFixed r pArg q))
      hSampleQP hU hbudgetSample εm hεm hmassInv
  simpa [εm, εM] using hsample


/-- Explicit total error of the Fourier-certified fixed-point bump-mass
grid, including the eta Fourier alias tail and all arithmetic terms. -/
noncomputable def bumpMassFourierGridError
    (r pArg q : ℕ) : ℝ :=
  2 * bumpMass *
      ((2 : ℝ) ^ 16 *
        Real.exp
          (-Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)) / 2) *
        (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹))) +
    1 / 2 ^ q +
      2 * (1 / 2 ^ pArg +
        (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q))

/-- Explicit reciprocal error propagated from the Fourier-certified mass. -/
noncomputable def bumpMassInverseFourierError
    (r pArg q : ℕ) : ℝ :=
  1 / (2 * (2 : ℝ) ^ q) +
    32 * bumpMassFourierGridError r pArg q

/-- Explicit error of one normalized dyadic eta sample when its normalizing
mass is computed by the Fourier-certified fixed-point grid. -/
noncomputable def highBandEtaDyadicFourierError
    (p pArg q r : ℕ) : ℝ :=
  1 / 2 ^ q +
    (1 / 2 ^ p +
      (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q)) *
        (4 + bumpMassInverseFourierError r pArg q) +
    bumpMassInverseFourierError r pArg q

/-- A concise bound interface for the fully expanded normalized eta-sample
certificate. -/
theorem highBandKernelFixedPointEtaDyadic_error_of_fourier_alias_bound
    (p pArg q r : ℕ) (U : ℤ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q) (hSampleQP : 2 * p ≤ q)
    (hbudgetMass :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hbudgetSample :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (hU : U * U < (2 : ℤ) ^ (2 * p)) :
    ‖GFx.val q
        (highBandKernelFixedPointEtaDyadic p q U
          (bumpMassInvFixed q (bumpMassFixed r pArg q))) -
        (eta ((U : ℝ) / 2 ^ p) : ℂ)‖ ≤
      highBandEtaDyadicFourierError p pArg q r := by
  simpa [highBandEtaDyadicFourierError,
    bumpMassInverseFourierError, bumpMassFourierGridError] using
    (highBandKernelFixedPointEtaDyadic_error_of_fourier_alias_explicit
      p pArg q r U hr hrArg hrq hqp hSampleQP hbudgetMass
      hbudgetSample hA (by simpa [bumpMassFourierGridError] using hsmall) hU)


/-- Every non-left-endpoint mass-grid coordinate lies strictly inside the
support interval, so its integer dyadic numerator satisfies the strict
denominator condition required by the bump evaluator. -/
theorem bumpMassGridNumerator_sq_lt
    (r pArg j : ℕ) (hrArg : r ≤ pArg)
    (hj0 : 0 < j) (hj : j < 2 ^ (r + 1)) :
    bumpMassGridNumerator r pArg j *
        bumpMassGridNumerator r pArg j <
      (2 : ℤ) ^ (2 * pArg) := by
  let U : ℤ := bumpMassGridNumerator r pArg j
  let B : ℝ := (2 : ℝ) ^ (pArg - r)
  have hB : 0 < B := by dsimp [B]; positivity
  have hscale : (2 : ℝ) ^ r * B = (2 : ℝ) ^ pArg := by
    dsimp [B]
    rw [← pow_add, Nat.add_sub_of_le hrArg]
  have hUeq :
      (U : ℝ) = (-(2 : ℝ) ^ r + (j : ℝ)) * B := by
    dsimp [U, B, bumpMassGridNumerator]
    push_cast
    ring
  have hjRpos : 0 < (j : ℝ) := by exact_mod_cast hj0
  have hjR : (j : ℝ) < (2 : ℝ) ^ (r + 1) := by
    exact_mod_cast hj
  have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
    rw [pow_succ]
    ring
  have hcoeflo :
      -(2 : ℝ) ^ r < -(2 : ℝ) ^ r + (j : ℝ) := by
    linarith
  have hcoefhi :
      -(2 : ℝ) ^ r + (j : ℝ) < (2 : ℝ) ^ r := by
    rw [hpow] at hjR
    linarith
  have hUlo : -(2 : ℝ) ^ pArg < (U : ℝ) := by
    calc
      -(2 : ℝ) ^ pArg = -((2 : ℝ) ^ r * B) := by rw [hscale]
      _ < (-(2 : ℝ) ^ r + (j : ℝ)) * B := by
        have := mul_lt_mul_of_pos_right hcoeflo hB
        linarith
      _ = (U : ℝ) := hUeq.symm
  have hUhi : (U : ℝ) < (2 : ℝ) ^ pArg := by
    calc
      (U : ℝ) = (-(2 : ℝ) ^ r + (j : ℝ)) * B := hUeq
      _ < (2 : ℝ) ^ r * B :=
        mul_lt_mul_of_pos_right hcoefhi hB
      _ = (2 : ℝ) ^ pArg := hscale
  have hUabs : |(U : ℝ)| < (2 : ℝ) ^ pArg :=
    abs_lt.mpr ⟨hUlo, hUhi⟩
  have hsq :
      (U : ℝ) ^ 2 < ((2 : ℝ) ^ pArg) ^ 2 :=
    by
      have h := (sq_lt_sq₀ (abs_nonneg (U : ℝ))
        (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ pArg)).2 hUabs
      rwa [sq_abs] at h
  have hpow2 : ((2 : ℝ) ^ pArg) ^ 2 =
      (2 : ℝ) ^ (2 * pArg) := by
    rw [show 2 * pArg = pArg * 2 by omega, pow_mul]
  have hreal : (U : ℝ) ^ 2 < (2 : ℝ) ^ (2 * pArg) := by
    rw [hpow2] at hsq
    exact hsq
  have hint : U * U < (2 : ℤ) ^ (2 * pArg) := by
    have h2 : (((U * U : ℤ) : ℝ)) <
        ((((2 : ℤ) ^ (2 * pArg) : ℤ)) : ℝ) := by
      push_cast
      nlinarith [hreal]
    exact Int.cast_lt.mp h2
  simpa [U] using hint

/-- Endpoint-aware fixed-point eta sample on the bump-mass dyadic grid.
The left endpoint is inserted as exact zero because the exponential
argument has a zero denominator there. -/
def highBandKernelFixedPointEtaGridSample
    (r pArg q j : ℕ) : GFx :=
  if j = 0 then gzero else
    highBandKernelFixedPointEtaDyadic pArg q
      (bumpMassGridNumerator r pArg j)
      (bumpMassInvFixed q (bumpMassFixed r pArg q))

/-- Every dyadic eta-grid sample is certified, with the same explicit
Fourier-derived precision error. -/
theorem highBandKernelFixedPointEtaGridSample_error_of_fourier_alias
    (r pArg q j : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (hj : j < 2 ^ (r + 1)) :
    ‖GFx.val q (highBandKernelFixedPointEtaGridSample r pArg q j) -
      (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤
      highBandEtaDyadicFourierError pArg pArg q r := by
  by_cases hj0 : j = 0
  · subst j
    have hpoint :
        bumpMassGridPoint r pArg 0 = -1 := by
      rw [bumpMassGridPoint_eq_uniform r pArg 0 hrArg]
      norm_num
    have heta : eta (bumpMassGridPoint r pArg 0) = 0 := by
      rw [hpoint]
      exact eta_eq_zero (-1) (by norm_num)
    have hz : highBandKernelFixedPointEtaGridSample r pArg q 0 = gzero := by
      simp [highBandKernelFixedPointEtaGridSample]
    have hE : 0 ≤ highBandEtaDyadicFourierError pArg pArg q r := by
      have hseries : 0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
        tsum_nonneg (fun n => by positivity)
      have hbm := bumpMass_pos
      unfold highBandEtaDyadicFourierError
        bumpMassInverseFourierError bumpMassFourierGridError
      positivity
    rw [hz, val_gzero, heta]
    simpa using hE
  · have hjpos : 0 < j := Nat.pos_of_ne_zero hj0
    have hU := bumpMassGridNumerator_sq_lt r pArg j hrArg hjpos hj
    have hpoint :
        bumpMassGridPoint r pArg j =
          (bumpMassGridNumerator r pArg j : ℝ) / (2 : ℝ) ^ pArg := by
      simp [bumpMassGridPoint]
    have hsample :=
      highBandKernelFixedPointEtaDyadic_error_of_fourier_alias_bound
        pArg pArg q r (bumpMassGridNumerator r pArg j)
        hr hrArg hrq hqp hqp hbudget hbudget hA hsmall hU
    simpa [highBandKernelFixedPointEtaGridSample, hj0, hpoint] using hsample

/-- A concrete Fourier-certified dyadic primitive table, formed from the
endpoint-aware eta samples above. -/
noncomputable def highBandEtaPrimitiveFourierDyadicApprox
    (r pArg q k : ℕ) : ℝ :=
  highBandEtaPrimitiveDyadicSampleApprox r q k
    (highBandKernelFixedPointEtaGridSample r pArg q)

/-- Uniform primitive error at every dyadic endpoint. This composes the
analytic left-grid error with the fully certified eta sample error,
including the normalizing reciprocal computed by the Fourier alias method. -/
theorem highBandEtaPrimitiveFourierDyadicApprox_error
    (r pArg q k : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (hk : k ≤ 2 ^ (r + 1)) :
    |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
      highBandEtaPrimitiveFourierDyadicApprox r pArg q k| ≤
      16 / (2 : ℝ) ^ r +
        2 * highBandEtaDyadicFourierError pArg pArg q r := by
  have hseries :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun n => by positivity)
  have hεeta :
      0 ≤ highBandEtaDyadicFourierError pArg pArg q r := by
    unfold highBandEtaDyadicFourierError
      bumpMassInverseFourierError bumpMassFourierGridError
    have hbm := bumpMass_pos
    positivity
  apply highBandEtaPrimitiveDyadicSampleApprox_error
    r pArg q k hrArg hk
    (highBandKernelFixedPointEtaGridSample r pArg q)
    (highBandEtaDyadicFourierError pArg pArg q r)
    hεeta
  intro j hj
  exact highBandKernelFixedPointEtaGridSample_error_of_fourier_alias
    r pArg q j hr hrArg hrq hqp hbudget hA hsmall
    (lt_of_lt_of_le (Finset.mem_range.mp hj) hk)


/-! ## Extension of the dyadic primitive table to arbitrary real inputs -/

/-- Clamp a real primitive argument to the support interval of eta. -/
def highBandEtaPrimitiveClamp (x : ℝ) : ℝ :=
  min 1 (max (-1) x)

theorem highBandEtaPrimitiveClamp_mem (x : ℝ) :
    -1 ≤ highBandEtaPrimitiveClamp x ∧
      highBandEtaPrimitiveClamp x ≤ 1 := by
  constructor
  · exact le_min (by norm_num) (le_max_left _ _)
  · exact min_le_left _ _

theorem highBandEtaPrimitiveClamp_eq_self
    (x : ℝ) (hlo : -1 ≤ x) (hhi : x ≤ 1) :
    highBandEtaPrimitiveClamp x = x := by
  simp [highBandEtaPrimitiveClamp, max_eq_right hlo, min_eq_right hhi]

theorem highBandEtaPrimitiveClamp_eq_left
    (x : ℝ) (h : x ≤ -1) :
    highBandEtaPrimitiveClamp x = -1 := by
  simp [highBandEtaPrimitiveClamp, max_eq_left h]

theorem highBandEtaPrimitiveClamp_eq_right
    (x : ℝ) (h : 1 ≤ x) :
    highBandEtaPrimitiveClamp x = 1 := by
  simp [highBandEtaPrimitiveClamp, max_eq_right (by linarith : -1 ≤ x),
    min_eq_left h]

/-- The primitive vanishes to the left of the eta support. -/
theorem highBandEtaPrimitive_eq_zero_of_le
    (x : ℝ) (h : x ≤ -1) :
    highBandEtaPrimitive x = 0 := by
  have hzero : (∫ u in x..(-1 : ℝ), eta u) = 0 := by
    have hpoint : ∀ u ∈ Set.uIcc x (-1 : ℝ), eta u = 0 := by
      intro u hu
      rw [Set.uIcc_of_le h] at hu
      apply eta_eq_zero
      rw [abs_of_nonpos (le_trans hu.2 (by norm_num))]
      linarith [hu.2]
    calc
      (∫ u in x..(-1 : ℝ), eta u)
          = ∫ u in x..(-1 : ℝ), (0 : ℝ) :=
            intervalIntegral.integral_congr hpoint
      _ = 0 := by simp
  unfold highBandEtaPrimitive
  rw [intervalIntegral.integral_symm, hzero]
  simp

/-- The primitive has reached total mass one to the right of the eta
support. -/
theorem highBandEtaPrimitive_eq_one_of_ge
    (x : ℝ) (h : 1 ≤ x) :
    highBandEtaPrimitive x = 1 := by
  have hzero : (∫ u in (1 : ℝ)..x, eta u) = 0 := by
    have hpoint : ∀ u ∈ Set.uIcc (1 : ℝ) x, eta u = 0 := by
      intro u hu
      rw [Set.uIcc_of_le h] at hu
      apply eta_eq_zero
      rw [abs_of_nonneg (by linarith [hu.1])]
      linarith [hu.1]
    calc
      (∫ u in (1 : ℝ)..x, eta u)
          = ∫ u in (1 : ℝ)..x, (0 : ℝ) :=
            intervalIntegral.integral_congr hpoint
      _ = 0 := by simp
  have hjoin := intervalIntegral.integral_add_adjacent_intervals
    (eta_intervalIntegrable (-1) 1)
    (eta_intervalIntegrable 1 x)
  unfold highBandEtaPrimitive
  rw [← hjoin, eta_integral, hzero]
  ring

/-- Clamping the argument does not change the normalized eta primitive,
because eta vanishes outside [-1,1]. -/
theorem highBandEtaPrimitive_eq_clamp (x : ℝ) :
    highBandEtaPrimitive x =
      highBandEtaPrimitive (highBandEtaPrimitiveClamp x) := by
  by_cases hleft : x ≤ -1
  · rw [highBandEtaPrimitiveClamp_eq_left x hleft,
      highBandEtaPrimitive_eq_zero_of_le x hleft,
      highBandEtaPrimitive_eq_zero_of_le (-1) (by norm_num)]
  · by_cases hright : 1 ≤ x
    · rw [highBandEtaPrimitiveClamp_eq_right x hright,
        highBandEtaPrimitive_eq_one_of_ge x hright,
        highBandEtaPrimitive_eq_one_of_ge 1 (by norm_num)]
    · have hlo : -1 ≤ x := le_of_not_ge hleft
      have hhi : x ≤ 1 := le_of_not_ge hright
      rw [highBandEtaPrimitiveClamp_eq_self x hlo hhi]

/-! ## Range control for the eta primitive and active cutoff -/

/-- The normalized eta primitive increases from zero to one and remains in
[0,1] on the whole real line. -/
theorem highBandEtaPrimitive_mem_unit_interval (x : ℝ) :
    0 ≤ highBandEtaPrimitive x ∧ highBandEtaPrimitive x ≤ 1 := by
  by_cases hleft : x ≤ -1
  · rw [highBandEtaPrimitive_eq_zero_of_le x hleft]
    norm_num
  · by_cases hright : 1 ≤ x
    · rw [highBandEtaPrimitive_eq_one_of_ge x hright]
      norm_num
    · have hlo : -1 ≤ x := le_of_not_ge hleft
      have hhi : x ≤ 1 := le_of_not_ge hright
      have hleftNonneg :
          0 ≤ ∫ u in (-1 : ℝ)..x, eta u :=
        intervalIntegral.integral_nonneg hlo
          (fun u hu => eta_nonneg u)
      have htailNonneg :
          0 ≤ ∫ u in x..(1 : ℝ), eta u :=
        intervalIntegral.integral_nonneg hhi
          (fun u hu => eta_nonneg u)
      have hjoin := intervalIntegral.integral_add_adjacent_intervals
        (eta_intervalIntegrable (-1) x)
        (eta_intervalIntegrable x 1)
      have hsum :
          1 = highBandEtaPrimitive x +
            ∫ u in x..(1 : ℝ), eta u := by
        unfold highBandEtaPrimitive
        linarith [hjoin, eta_integral]
      constructor
      · simpa [highBandEtaPrimitive] using hleftNonneg
      · linarith

/-- The active cutoff is a difference of two primitive values in [0,1],
hence itself lies in [0,1] for nonnegative v. -/
theorem highThetaBand_mem_unit_interval
    (v : ℝ) (hv : 0 ≤ v) :
    0 ≤ highThetaBand v ∧ highThetaBand v ≤ 1 := by
  rw [highThetaBand_eq_etaPrimitive]
  have hupper := highBandEtaPrimitive_mem_unit_interval (6 * v - 5)
  have hlower := highBandEtaPrimitive_mem_unit_interval (3 * v - 5)
  have horder : 3 * v - 5 ≤ 6 * v - 5 := by nlinarith
  have hdiff0 :
      0 ≤ highBandEtaPrimitive (6 * v - 5) -
        highBandEtaPrimitive (3 * v - 5) := by
    rw [highBandEtaPrimitive_sub]
    exact intervalIntegral.integral_nonneg horder
      (fun u hu => eta_nonneg u)
  constructor
  · exact hdiff0
  · linarith [hupper.2, hlower.1]

/-- The normalized eta weight is bounded by four, using the elementary
mass lower bound. -/
theorem highBandEta_le_four (u : ℝ) :
    0 ≤ eta u ∧ eta u ≤ 4 := by
  have hbump := highBandFixedPoint_bump_nonneg_le_one u
  have hinv := highBandFixedPoint_bumpMass_inv_bounds
  constructor
  · exact eta_nonneg u
  · rw [show eta u = bump u * bumpMass⁻¹ by
      simp [eta, div_eq_mul_inv]]
    calc
      bump u * bumpMass⁻¹ ≤ 1 * 4 :=
        mul_le_mul hbump.2 hinv.2 (inv_nonneg.mpr bumpMass_pos.le) (by norm_num)
      _ = 4 := by ring

/-- Ordered-argument form of the four-Lipschitz bound. -/
theorem highBandEtaPrimitive_abs_sub_le_four_aux
    (a b : ℝ) (hab : a ≤ b) :
    |highBandEtaPrimitive b - highBandEtaPrimitive a| ≤
      4 * |b - a| := by
  have hnonneg : 0 ≤ ∫ u in a..b, eta u :=
    intervalIntegral.integral_nonneg hab
      (fun u hu => (highBandEta_le_four u).1)
  have hupper :
      ∫ u in a..b, eta u ≤
        ∫ u in a..b, (4 : ℝ) := by
    apply intervalIntegral.integral_mono_on hab
      (eta_continuous.intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _)
    intro u hu
    exact (highBandEta_le_four u).2
  have hconst :
      (∫ u in a..b, (4 : ℝ)) = 4 * (b - a) := by
    rw [intervalIntegral.integral_const, smul_eq_mul]
    ring
  rw [highBandEtaPrimitive_sub a b, abs_of_nonneg hnonneg,
    abs_of_nonneg (sub_nonneg.mpr hab)]
  exact hupper.trans hconst.le

/-- The normalized eta primitive is four-Lipschitz on [-1,1]. -/
theorem highBandEtaPrimitive_abs_sub_le_four
    (a b : ℝ) (_ha : -1 ≤ a) (_ha' : a ≤ 1)
    (_hb : -1 ≤ b) (_hb' : b ≤ 1) :
    |highBandEtaPrimitive b - highBandEtaPrimitive a| ≤
      4 * |b - a| := by
  rcases le_total a b with hab | hba
  · exact highBandEtaPrimitive_abs_sub_le_four_aux a b hab
  · have h := highBandEtaPrimitive_abs_sub_le_four_aux b a hba
    simpa [abs_sub_comm] using h

/-- Left-grid coordinate selected by the natural floor of a clamped
normalized primitive argument. -/
noncomputable def highBandEtaPrimitiveFourierGridIndex
    (r : ℕ) (x : ℝ) : ℕ :=
  Nat.floor
    ((highBandEtaPrimitiveClamp x + 1) * (2 : ℝ) ^ r)

/-- Concrete real primitive approximation for every real argument. Values
outside [-1,1] are clamped to the exact primitive endpoints; interior values
use the preceding dyadic endpoint from the Fourier-certified table. -/
noncomputable def highBandEtaPrimitiveFourierDyadicApproxAt
    (r pArg q : ℕ) (x : ℝ) : ℝ :=
  highBandEtaPrimitiveFourierDyadicApprox r pArg q
    (highBandEtaPrimitiveFourierGridIndex r x)

/-- The selected floor index never exceeds the final dyadic grid index. -/
theorem highBandEtaPrimitiveFourierGridIndex_le
    (r : ℕ) (x : ℝ) :
    highBandEtaPrimitiveFourierGridIndex r x ≤ 2 ^ (r + 1) := by
  apply Nat.floor_le_of_le
  have hc := highBandEtaPrimitiveClamp_mem x
  push_cast
  have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
    rw [pow_succ]
    ring
  calc
    (highBandEtaPrimitiveClamp x + 1) * (2 : ℝ) ^ r
        ≤ 2 * (2 : ℝ) ^ r := by
          apply mul_le_mul_of_nonneg_right
          · linarith [hc.2]
          · positivity
    _ = (2 : ℝ) ^ (r + 1) := by rw [hpow]

/-- The chosen grid point lies no more than one grid width to the left of
the clamped argument. -/
theorem highBandEtaPrimitiveFourierGridIndex_gap
    (r pArg : ℕ) (x : ℝ) (hrArg : r ≤ pArg) :
    0 ≤ highBandEtaPrimitiveClamp x -
        bumpMassGridPoint r pArg
          (highBandEtaPrimitiveFourierGridIndex r x) ∧
      highBandEtaPrimitiveClamp x -
        bumpMassGridPoint r pArg
          (highBandEtaPrimitiveFourierGridIndex r x) ≤
        1 / (2 : ℝ) ^ r := by
  let c : ℝ := highBandEtaPrimitiveClamp x
  let t : ℝ := (c + 1) * (2 : ℝ) ^ r
  let k : ℕ := highBandEtaPrimitiveFourierGridIndex r x
  have hc := highBandEtaPrimitiveClamp_mem x
  have hc1 : -1 ≤ c := hc.1
  have ht0 : 0 ≤ t := by
    have h1 : 0 ≤ c + 1 := by linarith
    exact mul_nonneg h1 (by positivity)
  have hfloorlo : (k : ℝ) ≤ t := by
    simpa [k, t, c, highBandEtaPrimitiveFourierGridIndex] using
      (Nat.floor_le ht0)
  have hfloorhi : t < (k : ℝ) + 1 := by
    simpa [k, t, c, highBandEtaPrimitiveFourierGridIndex] using
      (Nat.lt_floor_add_one t)
  have hcoord :=
    bumpMassGridPoint_eq_uniform r pArg k hrArg
  have hden : 0 < (2 : ℝ) ^ r := by positivity
  have hgap :
      c - bumpMassGridPoint r pArg k =
        (t - (k : ℝ)) / (2 : ℝ) ^ r := by
    rw [hcoord]
    dsimp [c, t]
    field_simp
    ring
  rw [hgap]
  constructor
  · exact div_nonneg (by linarith) hden.le
  · apply (div_le_iff₀ hden).2
    have h1 : (1 : ℝ) / (2 : ℝ) ^ r * (2 : ℝ) ^ r = 1 := by field_simp
    linarith

/-- Explicit uniform primitive approximation error on all real arguments.
The analytic left-grid discretization costs at most twenty grid widths:
sixteen from the cell quadrature estimate and four from moving from an
arbitrary argument to its preceding grid point. -/
theorem highBandEtaPrimitiveFourierDyadicApproxAt_error
    (r pArg q : ℕ) (x : ℝ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8) :
    |highBandEtaPrimitive x -
      highBandEtaPrimitiveFourierDyadicApproxAt r pArg q x| ≤
      20 / (2 : ℝ) ^ r +
        2 * highBandEtaDyadicFourierError pArg pArg q r := by
  let c : ℝ := highBandEtaPrimitiveClamp x
  let k : ℕ := highBandEtaPrimitiveFourierGridIndex r x
  have hc := highBandEtaPrimitiveClamp_mem x
  have hk := highBandEtaPrimitiveFourierGridIndex_le r x
  have hgap := highBandEtaPrimitiveFourierGridIndex_gap r pArg x hrArg
  have hgridlo :
      -1 ≤ bumpMassGridPoint r pArg k := by
    rw [bumpMassGridPoint_eq_uniform r pArg k hrArg]
    have hk0 : 0 ≤ (k : ℝ) / (2 : ℝ) ^ r := by positivity
    linarith
  have hgridhi :
      bumpMassGridPoint r pArg k ≤ 1 := by
    rw [bumpMassGridPoint_eq_uniform r pArg k hrArg]
    have hkR : (k : ℝ) ≤ (2 : ℝ) ^ (r + 1) := by exact_mod_cast hk
    have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
      rw [pow_succ]
      ring
    have hden : 0 < (2 : ℝ) ^ r := by positivity
    rw [hpow] at hkR
    have h1 : (k : ℝ) / (2 : ℝ) ^ r ≤ 2 := by
      rw [div_le_iff₀ hden]
      linarith
    linarith
  have hprimApprox :=
    highBandEtaPrimitiveFourierDyadicApprox_error
      r pArg q k hr hrArg hrq hqp hbudget hA hsmall hk
  have hclamp := highBandEtaPrimitive_eq_clamp x
  have hmove0 :
      |highBandEtaPrimitive x - highBandEtaPrimitive c| = 0 := by
    have h0 : highBandEtaPrimitive x = highBandEtaPrimitive c := hclamp
    rw [h0, sub_self, abs_zero]
  have hprimMove :
      |highBandEtaPrimitive c -
        highBandEtaPrimitive (bumpMassGridPoint r pArg k)| ≤
        4 / (2 : ℝ) ^ r := by
    have hlip := highBandEtaPrimitive_abs_sub_le_four
      (bumpMassGridPoint r pArg k) c
      hgridlo hgridhi hc.1 hc.2
    have habs :
        |c - bumpMassGridPoint r pArg k| ≤ 1 / (2 : ℝ) ^ r :=
      (abs_of_nonneg hgap.1).le.trans hgap.2
    calc
      |highBandEtaPrimitive c -
          highBandEtaPrimitive (bumpMassGridPoint r pArg k)|
        ≤ 4 * |c - bumpMassGridPoint r pArg k| := by
          simpa [abs_sub_comm] using hlip
      _ ≤ 4 / (2 : ℝ) ^ r := by
          calc
            4 * |c - bumpMassGridPoint r pArg k|
                ≤ 4 * (1 / (2 : ℝ) ^ r) :=
              mul_le_mul_of_nonneg_left habs (by norm_num)
            _ = 4 / (2 : ℝ) ^ r := by ring
  have htri1 :
      |highBandEtaPrimitive x -
          highBandEtaPrimitiveFourierDyadicApproxAt r pArg q x| ≤
        |highBandEtaPrimitive x - highBandEtaPrimitive c| +
          |highBandEtaPrimitive c -
            highBandEtaPrimitiveFourierDyadicApprox r pArg q k| := by
    simpa [highBandEtaPrimitiveFourierDyadicApproxAt, k] using
      (abs_sub_le (highBandEtaPrimitive x)
        (highBandEtaPrimitive c)
        (highBandEtaPrimitiveFourierDyadicApprox r pArg q k))
  have htri2 :
      |highBandEtaPrimitive c -
          highBandEtaPrimitiveFourierDyadicApprox r pArg q k| ≤
        |highBandEtaPrimitive c -
            highBandEtaPrimitive (bumpMassGridPoint r pArg k)| +
          |highBandEtaPrimitive (bumpMassGridPoint r pArg k) -
            highBandEtaPrimitiveFourierDyadicApprox r pArg q k| :=
    abs_sub_le _ _ _
  calc
    |highBandEtaPrimitive x -
        highBandEtaPrimitiveFourierDyadicApproxAt r pArg q x|
      ≤ |highBandEtaPrimitive x - highBandEtaPrimitive c| +
          |highBandEtaPrimitive c -
            highBandEtaPrimitiveFourierDyadicApprox r pArg q k| := htri1
    _ ≤ 0 + (4 / (2 : ℝ) ^ r +
          (16 / (2 : ℝ) ^ r +
            2 * highBandEtaDyadicFourierError pArg pArg q r)) := by
          rw [hmove0]
          have hh := htri2.trans (add_le_add hprimMove hprimApprox)
          linarith
    _ = 20 / (2 : ℝ) ^ r +
        2 * highBandEtaDyadicFourierError pArg pArg q r := by ring


/-- Nonnegativity of the explicit Fourier-derived eta-sample error. -/
theorem highBandEtaDyadicFourierError_nonneg
    (p pArg q r : ℕ) :
    0 ≤ highBandEtaDyadicFourierError p pArg q r := by
  have hseries :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun n => by positivity)
  unfold highBandEtaDyadicFourierError
    bumpMassInverseFourierError bumpMassFourierGridError
  have hbm := bumpMass_pos
  positivity

/-- High-band trapezoidal error with the primitive approximation now
constructed from the Fourier-certified bump-mass grid. Only the finite
weight and phase arithmetic tables remain as entrywise certificates. -/
theorem highBandKernelFixedPointTrapezoid_total_error_of_fourier_primitive
    (p M r pArg q : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hAlias : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (hr : 1 ≤ r) (hrArg : r ≤ pArg) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (weights phases : ℕ → GFx)
    (εarith εz : ℝ) (hεarith : 0 ≤ εarith) (hεz : 0 ≤ εz)
    (harith : ∀ j ∈ Finset.range M,
      ‖GFx.val p (weights j) -
        (highBandKernelWeightFromPrimitive
          (highBandEtaPrimitiveFourierDyadicApproxAt r pArg q)
          (highBandKernelGridNodeCoordinate M j) : ℂ)‖ ≤ εarith)
    (hphase : ∀ j ∈ Finset.range M,
      ‖GFx.val p (phases j) -
        highBandKernelGridNodePhase M j ξ‖ ≤ εz) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue p M
          (fun j => highBandKernelFixedPointSample p
            (weights j) (phases j))| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) *
          (1 / 2 ^ p +
            (εarith +
              (9 / 2 : ℝ) *
                (20 / (2 : ℝ) ^ r +
                  2 * highBandEtaDyadicFourierError pArg pArg q r)) *
                (1 + εz) +
            (9 / 4) * εz) := by
  have hEtaError :
      0 ≤ highBandEtaDyadicFourierError pArg pArg q r :=
    highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hεF :
      0 ≤ 20 / (2 : ℝ) ^ r +
        2 * highBandEtaDyadicFourierError pArg pArg q r :=
    add_nonneg (by positivity) (mul_nonneg (by norm_num) hEtaError)
  have hprimitive :
      ∀ x : ℝ,
        |highBandEtaPrimitiveFourierDyadicApproxAt r pArg q x -
          highBandEtaPrimitive x| ≤
          20 / (2 : ℝ) ^ r +
            2 * highBandEtaDyadicFourierError pArg pArg q r := by
    intro x
    have h :=
      highBandEtaPrimitiveFourierDyadicApproxAt_error
        r pArg q x hr hrArg hrq hqp hbudget hA hsmall
    simpa [abs_sub_comm] using h
  exact highBandKernelFixedPointTrapezoid_total_error_of_grid_nodes
    p M hM U ξ hU hξ hMU hAlias
    (highBandEtaPrimitiveFourierDyadicApproxAt r pArg q)
    weights phases
    (20 / (2 : ℝ) ^ r + 2 * highBandEtaDyadicFourierError pArg pArg q r)
    εarith εz hεF hεarith hεz
    hprimitive harith hphase



/-! ## Exact rational coordinates for the actual trapezoid nodes -/

/-- Numerator of the real representative of a trapezoidal circle node.
For the first half of the grid the representative is shifted by one period. -/
def highBandKernelGridNodeNumerator (M j : ℕ) : ℕ :=
  if 2 * j ≤ M then 4 * j + 4 * M else 4 * j

/-- Common denominator of the real representatives of trapezoid nodes. -/
def highBandKernelGridNodeDenominator (M : ℕ) : ℕ :=
  3 * M

/-- The real representative selected by `toIocMod` is exactly the stated
rational number. This makes the node's reciprocal square an integer-ratio
fixed-point computation. -/
theorem highBandKernelGridNodeCoordinate_eq_rational
    (M j : ℕ) (hM : 0 < M) (hj : j < M) :
    highBandKernelGridNodeCoordinate M j =
      (highBandKernelGridNodeNumerator M j : ℝ) /
        (highBandKernelGridNodeDenominator M : ℝ) := by
  let raw : ℝ := (j : ℝ) * highBandKernelPeriod / (M : ℝ)
  let c : ℝ :=
    (highBandKernelGridNodeNumerator M j : ℝ) /
      (highBandKernelGridNodeDenominator M : ℝ)
  have hMpos : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
  have hjR : (j : ℝ) < (M : ℝ) := by exact_mod_cast hj
  have hperiod : highBandKernelPeriod = 4 / 3 := by
    rfl
  change toIocMod highBandKernelPeriod_pos' (2 / 3 : ℝ) raw = c
  have hMne : (M : ℝ) ≠ 0 := hMpos.ne'
  have hden : (highBandKernelGridNodeDenominator M : ℝ) = 3 * (M : ℝ) := by
    unfold highBandKernelGridNodeDenominator
    push_cast
    ring
  have hM3 : (0 : ℝ) < 3 * (M : ℝ) := by linarith
  have hj0 : (0 : ℝ) ≤ (j : ℝ) := by positivity
  by_cases hhalf : 2 * j ≤ M
  · have hhalfR : 2 * (j : ℝ) ≤ (M : ℝ) := by exact_mod_cast hhalf
    have hnum : (highBandKernelGridNodeNumerator M j : ℝ) =
        4 * (j : ℝ) + 4 * (M : ℝ) := by
      unfold highBandKernelGridNodeNumerator
      rw [if_pos hhalf]
      push_cast
      ring
    have hc : c = (4 * (j : ℝ) + 4 * (M : ℝ)) / (3 * (M : ℝ)) := by
      show (highBandKernelGridNodeNumerator M j : ℝ) /
        (highBandKernelGridNodeDenominator M : ℝ) = _
      rw [hnum, hden]
    have hmem : c ∈ Set.Ioc (2 / 3 : ℝ)
        ((2 / 3 : ℝ) + highBandKernelPeriod) := by
      change (2 / 3 : ℝ) < c ∧ c ≤
        (2 / 3 : ℝ) + highBandKernelPeriod
      rw [hperiod, hc]
      constructor
      · rw [lt_div_iff₀ hM3]
        linarith
      · rw [div_le_iff₀ hM3]
        linarith
    have hshift :
        raw = c + (-1 : ℤ) • highBandKernelPeriod := by
      show (j : ℝ) * highBandKernelPeriod / (M : ℝ) =
        c + (-1 : ℤ) • highBandKernelPeriod
      rw [hc, hperiod]
      simp only [zsmul_eq_mul, Int.cast_neg, Int.cast_one]
      field_simp
      try ring
    exact (toIocMod_eq_iff highBandKernelPeriod_pos').2
      ⟨hmem, -1, hshift⟩
  · have hhalfR : (M : ℝ) < 2 * (j : ℝ) := by
      exact_mod_cast (Nat.lt_of_not_ge hhalf)
    have hnum : (highBandKernelGridNodeNumerator M j : ℝ) =
        4 * (j : ℝ) := by
      unfold highBandKernelGridNodeNumerator
      rw [if_neg hhalf]
      push_cast
      ring
    have hc : c = (4 * (j : ℝ)) / (3 * (M : ℝ)) := by
      show (highBandKernelGridNodeNumerator M j : ℝ) /
        (highBandKernelGridNodeDenominator M : ℝ) = _
      rw [hnum, hden]
    have hmem : c ∈ Set.Ioc (2 / 3 : ℝ)
        ((2 / 3 : ℝ) + highBandKernelPeriod) := by
      change (2 / 3 : ℝ) < c ∧ c ≤
        (2 / 3 : ℝ) + highBandKernelPeriod
      rw [hperiod, hc]
      constructor
      · rw [lt_div_iff₀ hM3]
        linarith
      · rw [div_le_iff₀ hM3]
        linarith
    have hshift : raw = c + (0 : ℤ) • highBandKernelPeriod := by
      show (j : ℝ) * highBandKernelPeriod / (M : ℝ) =
        c + (0 : ℤ) • highBandKernelPeriod
      rw [hc, hperiod]
      simp only [zsmul_eq_mul, Int.cast_zero, zero_mul, add_zero]
      field_simp
      try ring
    exact (toIocMod_eq_iff highBandKernelPeriod_pos').2
      ⟨hmem, 0, hshift⟩

/-- The numerator of every active trapezoid node is positive. -/
theorem highBandKernelGridNodeNumerator_pos
    (M j : ℕ) (hM : 0 < M) (hj : j < M) :
    0 < highBandKernelGridNodeNumerator M j := by
  unfold highBandKernelGridNodeNumerator
  split_ifs with h
  · omega
  · omega

/-- The rational node's denominator is positive. -/
theorem highBandKernelGridNodeDenominator_pos
    (M : ℕ) (hM : 0 < M) :
    0 < highBandKernelGridNodeDenominator M := by
  unfold highBandKernelGridNodeDenominator
  omega

/-- Rounded fixed-point reciprocal square of an actual high-band node. -/
def highBandKernelGridInvSquare (q M j : ℕ) : GFx :=
  ⟨rdivG
      ((2 : ℤ) ^ q *
        (highBandKernelGridNodeDenominator M : ℤ) ^ 2)
      ((highBandKernelGridNodeNumerator M j : ℤ) ^ 2), 0⟩

/-- The reciprocal-square node factor is certified to half an output ulp.
All input data are exact integers from the trapezoid grid index. -/
theorem highBandKernelGridInvSquare_error
    (q M j : ℕ) (hM : 0 < M) (hj : j < M) :
    ‖GFx.val q (highBandKernelGridInvSquare q M j) -
      (((highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) : ℝ) : ℂ)‖ ≤
        1 / (2 * (2 : ℝ) ^ q) := by
  let D : ℝ := (highBandKernelGridNodeDenominator M : ℝ)
  let A : ℝ := (highBandKernelGridNodeNumerator M j : ℝ)
  let R : ℤ :=
    rdivG
      ((2 : ℤ) ^ q *
        (highBandKernelGridNodeDenominator M : ℤ) ^ 2)
      ((highBandKernelGridNodeNumerator M j : ℤ) ^ 2)
  have hDpos : 0 < D := by
    dsimp [D]
    exact_mod_cast highBandKernelGridNodeDenominator_pos M hM
  have hApos : 0 < A := by
    dsimp [A]
    exact_mod_cast highBandKernelGridNodeNumerator_pos M j hM hj
  have hdenInt :
      0 < (highBandKernelGridNodeNumerator M j : ℤ) ^ 2 := by
    have hAint : 0 < (highBandKernelGridNodeNumerator M j : ℤ) := by
      exact_mod_cast highBandKernelGridNodeNumerator_pos M j hM hj
    positivity
  have hround :=
    rdivG_error
      ((2 : ℤ) ^ q *
        (highBandKernelGridNodeDenominator M : ℤ) ^ 2)
      ((highBandKernelGridNodeNumerator M j : ℤ) ^ 2)
      hdenInt
  have hroundCast :
      |(R : ℝ) - (2 : ℝ) ^ q * D ^ 2 / A ^ 2| ≤ 1 / 2 := by
    simpa [R, D, A, div_eq_mul_inv, mul_assoc] using hround
  have hqpos : 0 < (2 : ℝ) ^ q := by positivity
  have hscaled :
      |(R : ℝ) / (2 : ℝ) ^ q - (D / A) ^ 2| ≤
        1 / (2 * (2 : ℝ) ^ q) := by
    have hA0 : A ≠ 0 := hApos.ne'
    have hq0 : (2 : ℝ) ^ q ≠ 0 := hqpos.ne'
    have e : (R : ℝ) / (2 : ℝ) ^ q - (D / A) ^ 2 =
        ((R : ℝ) - (2 : ℝ) ^ q * D ^ 2 / A ^ 2) / (2 : ℝ) ^ q := by
      field_simp
    rw [e, abs_div, abs_of_pos hqpos]
    have hsub :
        |(R : ℝ) - (2 : ℝ) ^ q * D ^ 2 / A ^ 2| ≤ 1 / 2 :=
      hroundCast
    calc
      |(R : ℝ) - (2 : ℝ) ^ q * D ^ 2 / A ^ 2| /
          (2 : ℝ) ^ q ≤ (1 / 2) / (2 : ℝ) ^ q := by
            exact div_le_div_of_nonneg_right hsub hqpos.le
      _ = 1 / (2 * (2 : ℝ) ^ q) := by ring
  have hcoord :=
    highBandKernelGridNodeCoordinate_eq_rational M j hM hj
  have hnode :
      (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) =
        (D / A) ^ 2 := by
    rw [hcoord]
    have hpos : 0 <
        ((highBandKernelGridNodeNumerator M j : ℝ) /
          (highBandKernelGridNodeDenominator M : ℝ)) :=
      div_pos hApos hDpos
    rw [Real.rpow_neg hpos.le,
      show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num,
      Real.rpow_natCast, ← inv_pow, inv_div]
  have hval :
      GFx.val q (highBandKernelGridInvSquare q M j) =
        (((R : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ) := by
    apply Complex.ext
    · simp only [GFx.val, highBandKernelGridInvSquare, R, Complex.ofReal_re]
    · simp only [GFx.val, highBandKernelGridInvSquare,
        Complex.ofReal_im, Int.cast_zero, zero_div]
  rw [hval, hnode, ← Complex.ofReal_sub, Complex.norm_real,
    Real.norm_eq_abs]
  exact hscaled



/-! ## A fixed-point (integer) accumulator for the primitive table -/

/-- Sum the real and imaginary integer coordinates of a finite GFx table. -/
def highBandEtaPrimitiveDyadicGFxSum
    (r pArg q k : ℕ) : GFx :=
  ⟨(Finset.range k).sum fun j =>
      (highBandKernelFixedPointEtaGridSample r pArg q j).re,
    (Finset.range k).sum fun j =>
      (highBandKernelFixedPointEtaGridSample r pArg q j).im⟩

/-- The fixed-point left primitive table, including the rounded final
multiplication by the dyadic cell width. -/
def highBandEtaPrimitiveDyadicGFxApprox
    (r pArg q k : ℕ) : GFx :=
  mulR q (bumpMassGridWidth r q)
    (highBandEtaPrimitiveDyadicGFxSum r pArg q k)

/-- The value of the integer accumulator is the exact sum of the represented
complex eta samples. -/
theorem val_highBandEtaPrimitiveDyadicGFxSum
    (r pArg q k : ℕ) :
    val q (highBandEtaPrimitiveDyadicGFxSum r pArg q k) =
      ∑ j ∈ Finset.range k,
        val q (highBandKernelFixedPointEtaGridSample r pArg q j) := by
  apply Complex.ext <;>
    simp [val, highBandEtaPrimitiveDyadicGFxSum, Finset.sum_div]

/-- The fixed-point primitive at a dyadic endpoint has an explicit error:
the analytic cell quadrature, the Fourier-certified eta sample errors, and
the one final rounded width multiplication. -/
theorem highBandEtaPrimitiveDyadicGFxApprox_error
    (r pArg q k : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (hk : k ≤ 2 ^ (r + 1)) :
    ‖val q (highBandEtaPrimitiveDyadicGFxApprox r pArg q k) -
      (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖ ≤
        16 / (2 : ℝ) ^ r +
          1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r := by
  let w : ℝ := 1 / (2 : ℝ) ^ r
  let M : ℕ := 2 ^ (r + 1)
  let Sη : ℂ :=
    ∑ j ∈ Finset.range k,
      (eta (bumpMassGridPoint r pArg j) : ℂ)
  let samples : GFx := highBandEtaPrimitiveDyadicGFxSum r pArg q k
  have hEη :
      0 ≤ highBandEtaDyadicFourierError pArg pArg q r :=
    highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hsample :
      ∀ j ∈ Finset.range k,
        ‖val q (highBandKernelFixedPointEtaGridSample r pArg q j) -
          (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤
            highBandEtaDyadicFourierError pArg pArg q r := by
    intro j hj
    exact highBandKernelFixedPointEtaGridSample_error_of_fourier_alias
      r pArg q j hr hrArg hrq hqp hbudget hA hsmall
      (lt_of_lt_of_le (Finset.mem_range.mp hj) hk)
  have hsumEq :
      val q samples - Sη =
        ∑ j ∈ Finset.range k,
          (val q (highBandKernelFixedPointEtaGridSample r pArg q j) -
            (eta (bumpMassGridPoint r pArg j) : ℂ)) := by
    rw [show val q samples =
      ∑ j ∈ Finset.range k,
        val q (highBandKernelFixedPointEtaGridSample r pArg q j) by
          exact val_highBandEtaPrimitiveDyadicGFxSum r pArg q k]
    exact (Finset.sum_sub_distrib _ _).symm
  have hsumError :
      ‖val q samples - Sη‖ ≤
        (k : ℝ) * highBandEtaDyadicFourierError pArg pArg q r := by
    rw [hsumEq]
    calc
      ‖∑ j ∈ Finset.range k,
          (val q (highBandKernelFixedPointEtaGridSample r pArg q j) -
            (eta (bumpMassGridPoint r pArg j) : ℂ))‖
        ≤ ∑ j ∈ Finset.range k,
            ‖val q (highBandKernelFixedPointEtaGridSample r pArg q j) -
              (eta (bumpMassGridPoint r pArg j) : ℂ)‖ :=
          norm_sum_le _ _
      _ ≤ ∑ _j ∈ Finset.range k,
            highBandEtaDyadicFourierError pArg pArg q r := by
          apply Finset.sum_le_sum
          intro j hj
          exact hsample j hj
      _ = (k : ℝ) * highBandEtaDyadicFourierError pArg pArg q r := by simp
  have hwidth :
      val q (bumpMassGridWidth r q) = (w : ℂ) := by
    simpa [w] using val_bumpMassGridWidth r q hrq
  have hw0 : 0 ≤ w := by dsimp [w]; positivity
  have hMwidth : (M : ℝ) * w = 2 := by
    dsimp [M, w]
    push_cast
    rw [pow_succ]
    field_simp
    try ring
  have hkR : (k : ℝ) ≤ (M : ℝ) := by
    exact_mod_cast hk
  have hwk : w * (k : ℝ) ≤ 2 := by
    calc
      w * (k : ℝ) ≤ w * (M : ℝ) :=
        mul_le_mul_of_nonneg_left hkR hw0
      _ = 2 := by rw [mul_comm, hMwidth]
  have hround :=
    mulR_error q (bumpMassGridWidth r q) samples
  have hproduct :
      ‖val q (mulR q (bumpMassGridWidth r q) samples) -
        (w : ℂ) * Sη‖ ≤
        1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r := by
    calc
      ‖val q (mulR q (bumpMassGridWidth r q) samples) -
          (w : ℂ) * Sη‖
        ≤ ‖val q (mulR q (bumpMassGridWidth r q) samples) -
              val q (bumpMassGridWidth r q) * val q samples‖ +
            ‖val q (bumpMassGridWidth r q) * val q samples -
              (w : ℂ) * Sη‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ q +
            ‖(w : ℂ) * (val q samples - Sη)‖ := by
          apply add_le_add hround
          rw [hwidth, ← mul_sub]
      _ = 1 / 2 ^ q + w * ‖val q samples - Sη‖ := by
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
            abs_of_nonneg hw0]
      _ ≤ 1 / 2 ^ q +
            w * ((k : ℝ) *
              highBandEtaDyadicFourierError pArg pArg q r) := by
          exact add_le_add le_rfl
            (mul_le_mul_of_nonneg_left hsumError hw0)
      _ ≤ 1 / 2 ^ q +
            2 * highBandEtaDyadicFourierError pArg pArg q r := by
          have := mul_le_mul_of_nonneg_right hwk hEη
          nlinarith
  have hleft :
      (highBandEtaPrimitiveDyadicLeftSum r pArg k : ℂ) =
        (w : ℂ) * Sη := by
    apply Complex.ext <;>
      simp [highBandEtaPrimitiveDyadicLeftSum, Sη, w,
        Complex.ofReal_mul, Finset.mul_sum]
  have hanalytic :
      ‖(w : ℂ) * Sη -
        (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖ ≤
        16 / (2 : ℝ) ^ r := by
    rw [← hleft, ← Complex.ofReal_sub, Complex.norm_real,
      Real.norm_eq_abs]
    have h :=
      highBandEtaPrimitiveDyadicLeftSum_error r pArg k hrArg hk
    rw [abs_sub_comm]
    exact h
  calc
    ‖val q (highBandEtaPrimitiveDyadicGFxApprox r pArg q k) -
        (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖
      ≤ ‖val q (mulR q (bumpMassGridWidth r q) samples) -
            (w : ℂ) * Sη‖ +
          ‖(w : ℂ) * Sη -
            (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r +
          16 / (2 : ℝ) ^ r :=
        add_le_add hproduct hanalytic
    _ = 16 / (2 : ℝ) ^ r +
          1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r := by ring



/-- Concrete fixed-point primitive approximation at an arbitrary real
argument. The returned GFx value is built solely from the certified eta
samples and integer fixed-point accumulation. -/
noncomputable def highBandEtaPrimitiveFourierDyadicApproxAtGFx
    (r pArg q : ℕ) (x : ℝ) : GFx :=
  highBandEtaPrimitiveDyadicGFxApprox r pArg q
    (highBandEtaPrimitiveFourierGridIndex r x)

/-- Uniform complex error of the actual integer fixed-point primitive
evaluator. In addition to the analytic cell error and eta-sample error, the
last fixed-point multiplication contributes one half-ulp. -/
theorem highBandEtaPrimitiveFourierDyadicApproxAtGFx_error
    (r pArg q : ℕ) (x : ℝ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8) :
    ‖val q (highBandEtaPrimitiveFourierDyadicApproxAtGFx r pArg q x) -
      (highBandEtaPrimitive x : ℂ)‖ ≤
      20 / (2 : ℝ) ^ r +
        1 / 2 ^ q +
        2 * highBandEtaDyadicFourierError pArg pArg q r := by
  let c : ℝ := highBandEtaPrimitiveClamp x
  let k : ℕ := highBandEtaPrimitiveFourierGridIndex r x
  have hc := highBandEtaPrimitiveClamp_mem x
  have hk := highBandEtaPrimitiveFourierGridIndex_le r x
  have hgap := highBandEtaPrimitiveFourierGridIndex_gap r pArg x hrArg
  have hgridlo :
      -1 ≤ bumpMassGridPoint r pArg k := by
    rw [bumpMassGridPoint_eq_uniform r pArg k hrArg]
    have hk0 : 0 ≤ (k : ℝ) / (2 : ℝ) ^ r := by positivity
    linarith
  have hgridhi :
      bumpMassGridPoint r pArg k ≤ 1 := by
    rw [bumpMassGridPoint_eq_uniform r pArg k hrArg]
    have hkR : (k : ℝ) ≤ (2 : ℝ) ^ (r + 1) := by exact_mod_cast hk
    have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
      rw [pow_succ]
      ring
    have hden : 0 < (2 : ℝ) ^ r := by positivity
    have h2 : (k : ℝ) / (2 : ℝ) ^ r ≤ 2 := by
      rw [div_le_iff₀ hden]
      rw [hpow] at hkR
      linarith
    linarith
  have hgridApprox :
      ‖val q (highBandEtaPrimitiveDyadicGFxApprox r pArg q k) -
        (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖ ≤
        16 / (2 : ℝ) ^ r +
          1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r :=
    highBandEtaPrimitiveDyadicGFxApprox_error
      r pArg q k hr hrArg hrq hqp hbudget hA hsmall hk
  have hmoveAbs :
      |highBandEtaPrimitive c -
        highBandEtaPrimitive (bumpMassGridPoint r pArg k)| ≤
        4 / (2 : ℝ) ^ r := by
    have hlip := highBandEtaPrimitive_abs_sub_le_four
      (bumpMassGridPoint r pArg k) c
      hgridlo hgridhi hc.1 hc.2
    calc
      |highBandEtaPrimitive c -
          highBandEtaPrimitive (bumpMassGridPoint r pArg k)|
        ≤ 4 * |c - bumpMassGridPoint r pArg k| := by
          simpa [abs_sub_comm] using hlip
      _ = 4 * (c - bumpMassGridPoint r pArg k) := by
          rw [abs_of_nonneg hgap.1]
      _ ≤ 4 * (1 / (2 : ℝ) ^ r) :=
        mul_le_mul_of_nonneg_left hgap.2 (by norm_num)
      _ = 4 / (2 : ℝ) ^ r := by ring
  have hmove :
      ‖(highBandEtaPrimitive c : ℂ) -
        (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖ ≤
        4 / (2 : ℝ) ^ r := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hmoveAbs
  have hclamp := highBandEtaPrimitive_eq_clamp x
  have hclampC :
      (highBandEtaPrimitive x : ℂ) =
        (highBandEtaPrimitive c : ℂ) := by
    exact congrArg Complex.ofReal hclamp
  change ‖val q
      (highBandEtaPrimitiveDyadicGFxApprox r pArg q
        (highBandEtaPrimitiveFourierGridIndex r x)) -
      (highBandEtaPrimitive x : ℂ)‖ ≤ _
  rw [show highBandEtaPrimitiveFourierGridIndex r x = k by rfl,
    hclampC]
  calc
    ‖val q (highBandEtaPrimitiveDyadicGFxApprox r pArg q k) -
        (highBandEtaPrimitive c : ℂ)‖
      ≤ ‖val q (highBandEtaPrimitiveDyadicGFxApprox r pArg q k) -
            (highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ)‖ +
          ‖(highBandEtaPrimitive (bumpMassGridPoint r pArg k) : ℂ) -
            (highBandEtaPrimitive c : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 16 / (2 : ℝ) ^ r +
          1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r +
          4 / (2 : ℝ) ^ r :=
        add_le_add hgridApprox (by
          simpa only [norm_sub_rev] using hmove)
    _ = 20 / (2 : ℝ) ^ r +
        1 / 2 ^ q +
        2 * highBandEtaDyadicFourierError pArg pArg q r := by ring



/-- Fixed-point high-band weight built from two Fourier-certified eta
primitive accumulators and the exact rational node reciprocal square. -/
noncomputable def highBandKernelFixedPointWeightFromFourier
    (r pArg q M j : ℕ) : GFx :=
  mulR q
    (sub
      (highBandEtaPrimitiveFourierDyadicApproxAtGFx r pArg q
        (6 * highBandKernelGridNodeCoordinate M j - 5))
      (highBandEtaPrimitiveFourierDyadicApproxAtGFx r pArg q
        (3 * highBandKernelGridNodeCoordinate M j - 5)))
    (highBandKernelGridInvSquare q M j)

/-- The generated fixed-point high-band weight has an explicit error
certificate. No primitive table, reciprocal-square value, or per-node
weight is supplied externally; only the global dyadic precision parameters
and the grid index are inputs. -/
theorem highBandKernelFixedPointWeightFromFourier_error
    (r pArg q M j : ℕ) (hM : 0 < M) (hj : j < M)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8) :
    ‖val q (highBandKernelFixedPointWeightFromFourier
        r pArg q M j) -
      ((highThetaBand (highBandKernelGridNodeCoordinate M j) *
        (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) : ℝ) : ℂ)‖ ≤
      1 / 2 ^ q +
        2 * (20 / (2 : ℝ) ^ r +
          1 / 2 ^ q +
          2 * highBandEtaDyadicFourierError pArg pArg q r) *
            (9 / 4 + 1 / (2 * (2 : ℝ) ^ q)) +
        1 / (2 * (2 : ℝ) ^ q) := by
  let v : ℝ := highBandKernelGridNodeCoordinate M j
  let εP : ℝ :=
    20 / (2 : ℝ) ^ r +
      1 / 2 ^ q +
      2 * highBandEtaDyadicFourierError pArg pArg q r
  let εV : ℝ := 1 / (2 * (2 : ℝ) ^ q)
  let upper : GFx :=
    highBandEtaPrimitiveFourierDyadicApproxAtGFx r pArg q (6 * v - 5)
  let lower : GFx :=
    highBandEtaPrimitiveFourierDyadicApproxAtGFx r pArg q (3 * v - 5)
  let invSquare : GFx := highBandKernelGridInvSquare q M j
  have hEtaError :
      0 ≤ highBandEtaDyadicFourierError pArg pArg q r :=
    highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hεP : 0 ≤ εP := by
    dsimp [εP]
    positivity
  have hεV : 0 ≤ εV := by
    dsimp [εV]
    positivity
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvpos : 0 < v := by dsimp [v]; linarith [hvMem.1]
  have hcut := highThetaBand_mem_unit_interval v (le_of_lt hvpos)
  have hpow0 : 0 ≤ v ^ (-2 : ℝ) :=
    Real.rpow_nonneg hvpos.le _
  have hpow1 : v ^ (-2 : ℝ) ≤ 9 / 4 := by
    calc
      v ^ (-2 : ℝ) ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
        Real.rpow_le_rpow_of_nonpos (by norm_num) hvMem.1 (by norm_num)
      _ = 9 / 4 := by norm_num
  have hupper :
      ‖val q upper -
        (highBandEtaPrimitive (6 * v - 5) : ℂ)‖ ≤ εP := by
    exact highBandEtaPrimitiveFourierDyadicApproxAtGFx_error
      r pArg q (6 * v - 5) hr hrArg hrq hqp hbudget hA hsmall
  have hlower :
      ‖val q lower -
        (highBandEtaPrimitive (3 * v - 5) : ℂ)‖ ≤ εP := by
    exact highBandEtaPrimitiveFourierDyadicApproxAtGFx_error
      r pArg q (3 * v - 5) hr hrArg hrq hqp hbudget hA hsmall
  have hdiff :
      ‖val q (sub upper lower) -
        (highThetaBand v : ℂ)‖ ≤ 2 * εP := by
    rw [val_sub, highThetaBand_eq_etaPrimitive]
    have heq :
        val q upper - val q lower -
          ((highBandEtaPrimitive (6 * v - 5) -
            highBandEtaPrimitive (3 * v - 5) : ℝ) : ℂ) =
        (val q upper -
            (highBandEtaPrimitive (6 * v - 5) : ℂ)) -
          (val q lower -
            (highBandEtaPrimitive (3 * v - 5) : ℂ)) := by
      push_cast
      ring
    rw [heq]
    calc
      ‖(val q upper -
          (highBandEtaPrimitive (6 * v - 5) : ℂ)) -
        (val q lower -
          (highBandEtaPrimitive (3 * v - 5) : ℂ))‖
        ≤ ‖val q upper -
              (highBandEtaPrimitive (6 * v - 5) : ℂ)‖ +
            ‖val q lower -
              (highBandEtaPrimitive (3 * v - 5) : ℂ)‖ :=
          norm_sub_le _ _
      _ ≤ εP + εP := add_le_add hupper hlower
      _ = 2 * εP := by ring
  have hinvSquare :
      ‖val q invSquare -
        ((v ^ (-2 : ℝ) : ℝ) : ℂ)‖ ≤ εV := by
    simpa [invSquare, v, εV] using
      highBandKernelGridInvSquare_error q M j hM hj
  have hinvSquareNorm :
      ‖val q invSquare‖ ≤ 9 / 4 + εV := by
    calc
      ‖val q invSquare‖ =
          ‖((v ^ (-2 : ℝ) : ℝ) : ℂ) +
            (val q invSquare -
              ((v ^ (-2 : ℝ) : ℝ) : ℂ))‖ := by
                congr 1
                ring
      _ ≤ ‖((v ^ (-2 : ℝ) : ℝ) : ℂ)‖ +
            ‖val q invSquare -
              ((v ^ (-2 : ℝ) : ℝ) : ℂ)‖ := norm_add_le _ _
      _ ≤ v ^ (-2 : ℝ) + εV := by
          rw [Complex.norm_real, Real.norm_eq_abs,
            abs_of_nonneg hpow0]
          exact add_le_add le_rfl hinvSquare
      _ ≤ 9 / 4 + εV := add_le_add hpow1 le_rfl
  have hprod :
      ‖val q (sub upper lower) * val q invSquare -
        ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ)‖ ≤
        2 * εP * (9 / 4 + εV) + εV := by
    have hfactor :
        val q (sub upper lower) * val q invSquare -
            (highThetaBand v : ℂ) *
              ((v ^ (-2 : ℝ) : ℝ) : ℂ) =
          (val q (sub upper lower) - (highThetaBand v : ℂ)) *
              val q invSquare +
            (highThetaBand v : ℂ) *
              (val q invSquare -
                ((v ^ (-2 : ℝ) : ℝ) : ℂ)) := by ring
    have hcutNorm :
        ‖(highThetaBand v : ℂ)‖ = highThetaBand v := by
      rw [Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg hcut.1]
    calc
      ‖val q (sub upper lower) * val q invSquare -
          ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ)‖
        = ‖(val q (sub upper lower) - (highThetaBand v : ℂ)) *
              val q invSquare +
            (highThetaBand v : ℂ) *
              (val q invSquare -
                ((v ^ (-2 : ℝ) : ℝ) : ℂ))‖ := by
              rw [Complex.ofReal_mul, ← hfactor]
      _ ≤ ‖(val q (sub upper lower) - (highThetaBand v : ℂ)) *
              val q invSquare‖ +
            ‖(highThetaBand v : ℂ) *
              (val q invSquare -
                ((v ^ (-2 : ℝ) : ℝ) : ℂ))‖ := norm_add_le _ _
      _ = ‖val q (sub upper lower) - (highThetaBand v : ℂ)‖ *
            ‖val q invSquare‖ +
          highThetaBand v *
            ‖val q invSquare -
              ((v ^ (-2 : ℝ) : ℝ) : ℂ)‖ := by
              rw [norm_mul, norm_mul, hcutNorm]
      _ ≤ (2 * εP) * (9 / 4 + εV) + 1 * εV := by
            apply add_le_add
            · exact mul_le_mul hdiff hinvSquareNorm
                (norm_nonneg _) (by positivity)
            · exact mul_le_mul hcut.2 hinvSquare
                (norm_nonneg _) (by positivity)
      _ = 2 * εP * (9 / 4 + εV) + εV := by ring
  have hround := mulR_error q (sub upper lower) invSquare
  calc
    ‖val q (highBandKernelFixedPointWeightFromFourier
        r pArg q M j) -
      ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ)‖
      ≤ ‖val q (mulR q (sub upper lower) invSquare) -
            val q (sub upper lower) * val q invSquare‖ +
          ‖val q (sub upper lower) * val q invSquare -
            ((highThetaBand v * v ^ (-2 : ℝ) : ℝ) : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (2 * εP * (9 / 4 + εV) + εV) := by
        apply add_le_add hround hprod
    _ = _ := by
        simp [highBandKernelFixedPointWeightFromFourier,
          upper, lower, invSquare, εP, εV]
        try ring


/-- The generated Fourier high-band weight table, including its exact
periodized-integrand factorization, now discharges the weight side of the
trapezoidal certificate. The phase table remains an explicit input. -/
theorem highBandKernelFixedPointTrapezoid_total_error_of_fourier_weights
    (q M r pArg : ℕ) (hM : 0 < M) (U ξ : ℝ)
    (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hAlias : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (hr : 1 ≤ r) (hrArg : r ≤ pArg) (hrq : r ≤ q)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall : bumpMassFourierGridError r pArg q ≤ 1 / 8)
    (phases : ℕ → GFx) (εz : ℝ) (hεz : 0 ≤ εz)
    (hphase : ∀ j ∈ Finset.range M,
      ‖val q (phases j) -
        highBandKernelGridNodePhase M j ξ‖ ≤ εz) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue q M
          (fun j => highBandKernelFixedPointSample q
            (highBandKernelFixedPointWeightFromFourier r pArg q M j)
            (phases j))| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) *
          (1 / 2 ^ q +
            (1 / 2 ^ q +
              2 * (20 / (2 : ℝ) ^ r +
                1 / 2 ^ q +
                2 * highBandEtaDyadicFourierError pArg pArg q r) *
                  (9 / 4 + 1 / (2 * (2 : ℝ) ^ q)) +
              1 / (2 * (2 : ℝ) ^ q)) *
              (1 + εz) +
            (9 / 4) * εz) := by
  let weights : ℕ → GFx :=
    fun j => highBandKernelFixedPointWeightFromFourier r pArg q M j
  let nodeWeight : ℕ → ℝ :=
    fun j =>
      highThetaBand (highBandKernelGridNodeCoordinate M j) *
        (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ)
  let phase : ℕ → ℂ :=
    fun j => highBandKernelGridNodePhase M j ξ
  let εw : ℝ :=
    1 / (2 : ℝ) ^ q +
      2 * (20 / (2 : ℝ) ^ r +
        1 / (2 : ℝ) ^ q +
        2 * highBandEtaDyadicFourierError pArg pArg q r) *
          (9 / 4 + 1 / (2 * (2 : ℝ) ^ q)) +
      1 / (2 * (2 : ℝ) ^ q)
  have hEtaError :
      0 ≤ highBandEtaDyadicFourierError pArg pArg q r :=
    highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hεw : 0 ≤ εw := by
    dsimp [εw]
    positivity
  have hweight :
      ∀ j ∈ Finset.range M,
        ‖val q (weights j) - (nodeWeight j : ℂ)‖ ≤ εw := by
    intro j hj
    simpa [weights, nodeWeight, εw] using
      highBandKernelFixedPointWeightFromFourier_error
        r pArg q M j hM (Finset.mem_range.mp hj)
        hr hrArg hrq hqp hbudget hA hsmall
  have hw0 :
      ∀ j ∈ Finset.range M, 0 ≤ nodeWeight j := by
    intro j hj
    dsimp [nodeWeight]
    have hv := highBandKernelGridNodeCoordinate_mem M j
    have hvpos : 0 < highBandKernelGridNodeCoordinate M j := by
      linarith [hv.1]
    exact mul_nonneg
      (highThetaBand_mem_unit_interval
        (highBandKernelGridNodeCoordinate M j) (le_of_lt hvpos)).1
      (Real.rpow_nonneg hvpos.le _)
  have hwBound :
      ∀ j ∈ Finset.range M, nodeWeight j ≤ 9 / 4 := by
    intro j hj
    dsimp [nodeWeight]
    have hv := highBandKernelGridNodeCoordinate_mem M j
    have hvpos : 0 < highBandKernelGridNodeCoordinate M j := by
      linarith [hv.1]
    have hcut :=
      highThetaBand_mem_unit_interval
        (highBandKernelGridNodeCoordinate M j) (le_of_lt hvpos)
    have hpow :
        (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) ≤ 9 / 4 := by
      calc
        (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ)
            ≤ (2 / 3 : ℝ) ^ (-2 : ℝ) :=
              Real.rpow_le_rpow_of_nonpos (by norm_num) hv.1 (by norm_num)
        _ = 9 / 4 := by norm_num
    have hpow0 :
        0 ≤ (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) :=
      Real.rpow_nonneg hvpos.le _
    calc
      highThetaBand (highBandKernelGridNodeCoordinate M j) *
          (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ)
        ≤ 1 * (highBandKernelGridNodeCoordinate M j) ^ (-2 : ℝ) :=
          mul_le_mul_of_nonneg_right hcut.2 hpow0
      _ ≤ 9 / 4 := by nlinarith
  have hz :
      ∀ j ∈ Finset.range M, ‖phase j‖ ≤ 1 := by
    intro j hj
    dsimp [phase]
    rw [highBandKernelGridNodePhase_norm]
  have hfactor :
      ∀ j ∈ Finset.range M,
        highBandKernelPeriodicFunction ξ (highBandKernelGridPoint M j) =
          (nodeWeight j : ℂ) * phase j := by
    intro j hj
    simpa [nodeWeight, phase] using
      highBandKernelPeriodicFunction_gridPoint_factor' M j ξ
  exact highBandKernelFixedPointTrapezoid_total_error_of_factors
    q M hM U ξ hU hξ hMU hAlias
    weights phases nodeWeight phase εw εz
    hεw hεz hw0 hwBound hz hweight hphase hfactor



/-! ## Rational-frequency phase table with repeated fixed-point squaring -/

/-- Integer numerator for the phase angle
`2*pi*(X/2^s)*(nodeNumerator/nodeDenominator)`, scaled by
`2^p0` and rounded to nearest. -/
def highBandKernelGridPhaseNumerator
    (p0 s M j : ℕ) (X : ℤ) : ℤ :=
  rdivG
    (2 * piFx p0 * X *
      (highBandKernelGridNodeNumerator M j : ℤ))
    ((2 : ℤ) ^ s *
      (highBandKernelGridNodeDenominator M : ℤ))

/-- A long-angle fixed-point phase. The initial exponential is evaluated
after k dyadic range-reduction bits; k rounded squarings recover the target
angle while preserving the output precision. -/
def highBandKernelFixedPointPhaseFromDyadicFrequency
    (p0 k s M j : ℕ) (X : ℤ) : GFx :=
  squareN (p0 + k + 2) k
    (expIwide (p0 + k)
      (highBandKernelGridPhaseNumerator p0 s M j X))

/-- The unit-circle exponential is Lipschitz in its real angle, with the
coarse constant two. The small-angle hypothesis is exactly what the
fixed-point exponential remainder theorem requires. -/
theorem complexExp_I_angle_sub_le
    (a b : ℝ) (hab : |a - b| ≤ 1) :
    ‖Complex.exp (Complex.I * (a : ℂ)) -
      Complex.exp (Complex.I * (b : ℂ))‖ ≤
      2 * |a - b| := by
  have hfactor :
      Complex.exp (Complex.I * (a : ℂ)) -
          Complex.exp (Complex.I * (b : ℂ)) =
        Complex.exp (Complex.I * (b : ℂ)) *
          (Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) - 1) := by
    calc
      Complex.exp (Complex.I * (a : ℂ)) -
          Complex.exp (Complex.I * (b : ℂ))
        = Complex.exp (Complex.I * (b : ℂ)) *
            Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) -
          Complex.exp (Complex.I * (b : ℂ)) * 1 := by
            have e : Complex.I * (a : ℂ) =
                Complex.I * (b : ℂ) +
                  Complex.I * ((a - b : ℝ) : ℂ) := by
              push_cast
              ring
            rw [mul_one, ← Complex.exp_add, ← e]
      _ = Complex.exp (Complex.I * (b : ℂ)) *
            (Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) - 1) := by ring
  have hnorm :
      ‖Complex.I * ((a - b : ℝ) : ℂ)‖ ≤ 1 := by
    rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
      Real.norm_eq_abs]
    exact hab
  calc
    ‖Complex.exp (Complex.I * (a : ℂ)) -
        Complex.exp (Complex.I * (b : ℂ))‖
      = ‖Complex.exp (Complex.I * (b : ℂ)) *
          (Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) - 1)‖ := by
            rw [hfactor]
    _ = ‖Complex.exp (Complex.I * (b : ℂ))‖ *
          ‖Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) - 1‖ := norm_mul _ _
    _ = ‖Complex.exp (Complex.I * ((a - b : ℝ) : ℂ)) - 1‖ := by
          rw [norm_exp_I_mul, one_mul]
    _ ≤ 2 * ‖Complex.I * ((a - b : ℝ) : ℂ)‖ :=
      Complex.norm_exp_sub_one_le hnorm
    _ = 2 * |a - b| := by
          rw [norm_mul, Complex.norm_I, Complex.norm_real,
            Real.norm_eq_abs]
          ring

/-- The rational phase numerator approximates the exact high-band phase
angle. The error is a dyadic pi-series term plus one rounded-division ulp. -/
theorem highBandKernelGridPhaseNumerator_angle_error
    (p0 s M j : ℕ) (X : ℤ) (ξ U : ℝ)
    (hM : 0 < M) (hj : j < M)
    (hXi : ξ = (X : ℝ) / 2 ^ s)
    (hU : 0 ≤ U) (hXiBound : |ξ| ≤ U) :
    |((highBandKernelGridPhaseNumerator p0 s M j X : ℤ) : ℝ) /
          2 ^ p0 -
        2 * Real.pi * ξ * highBandKernelGridNodeCoordinate M j| ≤
      80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) := by
  let A : ℝ := highBandKernelGridNodeNumerator M j
  let D : ℝ := highBandKernelGridNodeDenominator M
  let T : ℝ := highBandKernelGridPhaseNumerator p0 s M j X
  have hApos : 0 < A := by
    dsimp [A]
    exact_mod_cast highBandKernelGridNodeNumerator_pos M j hM hj
  have hDpos : 0 < D := by
    dsimp [D]
    exact_mod_cast highBandKernelGridNodeDenominator_pos M hM
  have hcoord :=
    highBandKernelGridNodeCoordinate_eq_rational M j hM hj
  have hTden :
      0 < ((2 : ℤ) ^ s *
        (highBandKernelGridNodeDenominator M : ℤ)) := by
    have hDint : (0 : ℤ) < (highBandKernelGridNodeDenominator M : ℤ) := by
      exact_mod_cast highBandKernelGridNodeDenominator_pos M hM
    exact mul_pos (by positivity) hDint
  have hround :=
    rdivG_error
      (2 * piFx p0 * X *
        (highBandKernelGridNodeNumerator M j : ℤ))
      ((2 : ℤ) ^ s *
        (highBandKernelGridNodeDenominator M : ℤ))
      hTden
  have hroundCast :
      |T -
        (2 * (piFx p0 : ℝ) * (X : ℝ) * A /
          ((2 : ℝ) ^ s * D))| ≤ 1 / 2 := by
    simpa [T, highBandKernelGridPhaseNumerator, A, D,
      div_eq_mul_inv, mul_assoc] using hround
  have hscale :
      ((2 * (piFx p0 : ℝ) * (X : ℝ) * A /
          ((2 : ℝ) ^ s * D)) / 2 ^ p0) =
        2 * ((piFx p0 : ℝ) / 2 ^ p0) *
          ((X : ℝ) / 2 ^ s) * (A / D) := by
    field_simp
    try ring
  have hroundScaled :
      |T / 2 ^ p0 -
        2 * ((piFx p0 : ℝ) / 2 ^ p0) *
          ((X : ℝ) / 2 ^ s) * (A / D)| ≤
        1 / (2 * 2 ^ p0) := by
    rw [← hscale]
    rw [← sub_div, abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ p0)]
    calc
      |T - (2 * (piFx p0 : ℝ) * (X : ℝ) * A /
          ((2 : ℝ) ^ s * D))| / 2 ^ p0
        ≤ (1 / 2) / 2 ^ p0 :=
          div_le_div_of_nonneg_right hroundCast (by positivity)
      _ = 1 / (2 * 2 ^ p0) := by ring
  have hpi := piFx_error p0
  have hvMem := highBandKernelGridNodeCoordinate_mem M j
  have hvpos : 0 < highBandKernelGridNodeCoordinate M j := by
    linarith [hvMem.1]
  have hvabs :
      |highBandKernelGridNodeCoordinate M j| ≤ 2 := by
    rw [abs_of_nonneg hvpos.le]
    exact hvMem.2
  have hXi' : ξ = (X : ℝ) / 2 ^ s := hXi
  have hpiScaled :
      |2 * ((piFx p0 : ℝ) / 2 ^ p0) * ξ *
          highBandKernelGridNodeCoordinate M j -
        2 * Real.pi * ξ *
          highBandKernelGridNodeCoordinate M j| ≤
        80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 := by
    rw [hcoord, hXi']
    have hfactor :
        |2 * ((piFx p0 : ℝ) / 2 ^ p0) * ((X : ℝ) / 2 ^ s) *
            (A / D) -
          2 * Real.pi * ((X : ℝ) / 2 ^ s) * (A / D)| =
          (2 * |(X : ℝ) / 2 ^ s| * |A / D|) *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| := by
      rw [show
        2 * ((piFx p0 : ℝ) / 2 ^ p0) * ((X : ℝ) / 2 ^ s) *
              (A / D) -
            2 * Real.pi * ((X : ℝ) / 2 ^ s) * (A / D) =
          (2 * ((X : ℝ) / 2 ^ s) * (A / D)) *
            ((piFx p0 : ℝ) / 2 ^ p0 - Real.pi) by ring]
      rw [abs_mul, abs_mul, abs_mul,
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      try ring
    have hXiAbs : |(X : ℝ) / 2 ^ s| ≤ U := by
      simpa [hXi] using hXiBound
    have hAoverD : |A / D| ≤ 2 := by
      rw [abs_div, abs_of_pos hDpos]
      have hAupper :
          A / D ≤ 2 := by
        rw [← hcoord]
        exact hvMem.2
      rw [abs_of_pos hApos]
      exact hAupper
    rw [hfactor]
    calc
      (2 * |(X : ℝ) / 2 ^ s| * |A / D|) *
          |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi|
        ≤ (2 * U * 2) *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| :=
          mul_le_mul_of_nonneg_right
            (by
              have := mul_le_mul hXiAbs hAoverD (abs_nonneg _) hU
              linarith) (abs_nonneg _)
      _ ≤ (2 * U * 2) *
            (20 * ((p0 : ℝ) + 1) / 2 ^ p0) :=
          mul_le_mul_of_nonneg_left hpi
            (by positivity)
      _ = 80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 := by ring
  have hroundFinal :
      |T / 2 ^ p0 -
        2 * Real.pi * ξ *
          highBandKernelGridNodeCoordinate M j| ≤
        |T / 2 ^ p0 -
          2 * ((piFx p0 : ℝ) / 2 ^ p0) * ξ *
            highBandKernelGridNodeCoordinate M j| +
        |2 * ((piFx p0 : ℝ) / 2 ^ p0) * ξ *
            highBandKernelGridNodeCoordinate M j -
          2 * Real.pi * ξ *
            highBandKernelGridNodeCoordinate M j| :=
    abs_sub_le _ _ _
  calc
    |T / 2 ^ p0 -
        2 * Real.pi * ξ *
          highBandKernelGridNodeCoordinate M j|
      ≤ 1 / (2 * 2 ^ p0) +
          80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 := by
            have hroundScaled' :
                |T / 2 ^ p0 -
                  2 * ((piFx p0 : ℝ) / 2 ^ p0) * ξ *
                    highBandKernelGridNodeCoordinate M j| ≤
                  1 / (2 * 2 ^ p0) := by
              rw [hcoord, hXi']
              exact hroundScaled
            exact le_trans hroundFinal
              (add_le_add hroundScaled' hpiScaled)
    _ = 80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) := by ring

/-- Long-angle fixed-point phase error from the rational node table. -/
theorem highBandKernelFixedPointPhaseFromDyadicFrequency_error
    (p0 k s M j : ℕ) (X : ℤ) (ξ U : ℝ)
    (hM : 0 < M) (hj : j < M)
    (hXi : ξ = (X : ℝ) / 2 ^ s)
    (hU : 0 ≤ U) (hXiBound : |ξ| ≤ U)
    (hRange : 16 * U ≤ 2 ^ (k + 1))
    (hAngleSmall :
      80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandKernelFixedPointPhaseFromDyadicFrequency
          p0 k s M j X) -
      Complex.exp
        (Complex.I *
          ((2 * Real.pi * ξ *
            highBandKernelGridNodeCoordinate M j : ℝ) : ℂ))‖ ≤
      realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
        2 * (80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
  let q : ℕ := p0 + k + 2
  let T : ℤ := highBandKernelGridPhaseNumerator p0 s M j X
  let e0 : ℝ :=
    (18 * ((q : ℝ) + 4) + 4) / 2 ^ q
  let θ : ℝ :=
    2 * Real.pi * ξ * highBandKernelGridNodeCoordinate M j
  have hAngle :=
    highBandKernelGridPhaseNumerator_angle_error
      p0 s M j X ξ U hM hj hXi hU hXiBound
  have hTbound : |(T : ℝ)| ≤ 4 * 2 ^ (p0 + k) := by
    have htheta : |θ| ≤ 2 ^ (k + 1) := by
      dsimp [θ]
      rw [abs_mul, abs_mul, abs_mul,
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2),
        abs_of_pos Real.pi_pos]
      have hv := highBandKernelGridNodeCoordinate_mem M j
      have hvpos : 0 < highBandKernelGridNodeCoordinate M j := by
        linarith [hv.1]
      have hvabs : |highBandKernelGridNodeCoordinate M j| ≤ 2 := by
        rw [abs_of_nonneg hvpos.le]
        exact hv.2
      have hpi4 : Real.pi ≤ 4 := Real.pi_lt_four.le
      have hpiXi : Real.pi * |ξ| ≤ 4 * U :=
        mul_le_mul hpi4 hXiBound (abs_nonneg ξ) (by norm_num)
      have hpiXiV :
          Real.pi * |ξ| *
              |highBandKernelGridNodeCoordinate M j| ≤
            (4 * U) * 2 :=
        mul_le_mul hpiXi hvabs (abs_nonneg _) (by linarith)
      calc
        2 * Real.pi * |ξ| *
            |highBandKernelGridNodeCoordinate M j|
          = 2 * (Real.pi * |ξ| *
              |highBandKernelGridNodeCoordinate M j|) := by ring
        _ ≤ 2 * ((4 * U) * 2) :=
          mul_le_mul_of_nonneg_left hpiXiV (by norm_num)
        _ = 16 * U := by ring
        _ ≤ (2 : ℝ) ^ (k + 1) := hRange
    have hsmall : 80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 := hAngleSmall
    have hTscaled :
        |(T : ℝ) / 2 ^ p0| ≤
          (2 : ℝ) ^ (k + 1) + 1 := by
      have := hAngle
      have h := abs_add
        ((T : ℝ) / 2 ^ p0 - θ) θ
      calc
        |(T : ℝ) / 2 ^ p0|
          ≤ |(T : ℝ) / 2 ^ p0 - θ| + |θ| :=
            by
              have := abs_sub_abs_le_abs_sub ((T : ℝ) / 2 ^ p0) θ
              linarith
        _ ≤ (80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
              1 / (2 * 2 ^ p0)) + (2 : ℝ) ^ (k + 1) :=
            add_le_add hAngle htheta
        _ ≤ (2 : ℝ) ^ (k + 1) + 1 := by linarith
    have hpow : (2 : ℝ) ^ (k + 1) + 1 ≤ 4 * (2 : ℝ) ^ k := by
      have hk : 1 ≤ (2 : ℝ) ^ k := one_le_pow₀ (by norm_num)
      rw [pow_succ]
      linarith
    have hfinal :
        |(T : ℝ) / 2 ^ p0| ≤ 4 * (2 : ℝ) ^ k :=
      le_trans hTscaled (by linarith)
    have hscalePos : 0 < (2 : ℝ) ^ p0 := by positivity
    have hfinal' :
        |(T : ℝ)| ≤ (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := by
      have := hfinal
      rw [abs_div, abs_of_pos hscalePos] at this
      exact (div_le_iff₀ hscalePos).mp this
    calc
      |(T : ℝ)| ≤ (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := hfinal'
      _ = 4 * 2 ^ (p0 + k) := by
        rw [pow_add]
        ring
  have hbase :=
    expIwide_error (p0 + k) hp0 T hTbound
  have hbase' :
      ‖val q (expIwide (p0 + k) T) -
        Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ))‖ ≤ e0 := by
    simpa [q, e0] using hbase
  have he0 : 0 ≤ e0 := by
    dsimp [e0]
    positivity
  have htargetNorm :
      ‖Complex.exp
        (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ))‖ = 1 :=
    norm_exp_I_mul _
  have hsquare :=
    squareN_error q k (expIwide (p0 + k) T)
      (Complex.exp
        (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ)))
      e0 (by rw [htargetNorm]) he0 hbase'
  have htarget :
      Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ)) ^
          (2 ^ k) =
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ)) := by
    rw [← Complex.exp_natCast_mul]
    congr 1
    push_cast
    field_simp [pow_add]
    ring
  have hangleSmall' :
      |(T : ℝ) / 2 ^ p0 - θ| ≤ 1 := by
    exact hAngle.trans hAngleSmall
  have hexpAngle := complexExp_I_angle_sub_le
    ((T : ℝ) / 2 ^ p0) θ hangleSmall'
  have hsquare' :
      ‖val q (squareN q k (expIwide (p0 + k) T)) -
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ))‖ ≤
        realExpSquareError q e0 k := by
    rw [htarget] at hsquare
    exact hsquare
  have hqdef : q = p0 + k + 2 := by rfl
  have hdef : highBandKernelFixedPointPhaseFromDyadicFrequency
      p0 k s M j X =
        squareN q k (expIwide (p0 + k) T) := by
    simp [highBandKernelFixedPointPhaseFromDyadicFrequency, q, T]
  rw [hdef]
  calc
    ‖val q (squareN q k (expIwide (p0 + k) T)) -
        Complex.exp (Complex.I * (θ : ℂ))‖
      ≤ ‖val q (squareN q k (expIwide (p0 + k) T)) -
            Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ))‖ +
          ‖Complex.exp
            (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ)) -
              Complex.exp (Complex.I * (θ : ℂ))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ realExpSquareError q e0 k +
        2 * (80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
          apply add_le_add hsquare'
          have hang : |(T : ℝ) / 2 ^ p0 - θ| ≤
              80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0) := hAngle
          have h2 : 2 * |(T : ℝ) / 2 ^ p0 - θ| ≤
              2 * (80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0)) := by linarith
          first
            | exact le_trans hexpAngle h2
            | simpa [θ] using le_trans hexpAngle h2


/-- Fully generated phase table for a dyadic rational frequency. The
large angle is handled by k fixed-point squarings after dyadic range
reduction; the only precision conditions are the explicit pi-tail and
small-angle bounds. -/
theorem highBandKernelFixedPointTrapezoid_total_error_of_fourier_weights_and_dyadic_frequency
    (p0 k s M r pArg : ℕ) (X : ℤ) (ξ U : ℝ)
    (hM : 0 < M) (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hXi : ξ = (X : ℝ) / 2 ^ s)
    (hRange : 16 * U ≤ 2 ^ (k + 1))
    (hAngleSmall :
      80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hP0 : 5 ≤ p0 + k)
    (hMU : 2 * U ≤ (3 / 4 : ℝ) * (M : ℝ))
    (hAlias : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hQArg : r ≤ p0 + k + 2)
    (hQP : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8) :
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue (p0 + k + 2) M
          (fun j =>
            highBandKernelFixedPointSample (p0 + k + 2)
              (highBandKernelFixedPointWeightFromFourier
                r pArg (p0 + k + 2) M j)
              (highBandKernelFixedPointPhaseFromDyadicFrequency
                p0 k s M j X))| ≤
      highBandKernelAliasPairSeries ((3 / 4 : ℝ) * (M : ℝ)) ξ +
        (4 / 3 : ℝ) *
          (1 / 2 ^ (p0 + k + 2) +
            (1 / (2 : ℝ) ^ (p0 + k + 2) +
              2 * (20 / (2 : ℝ) ^ r +
                1 / (2 : ℝ) ^ (p0 + k + 2) +
                2 * highBandEtaDyadicFourierError pArg pArg
                  (p0 + k + 2) r) *
                  (9 / 4 + 1 /
                    (2 * (2 : ℝ) ^ (p0 + k + 2))) +
              1 / (2 * (2 : ℝ) ^ (p0 + k + 2))) *
                (1 +
                  realExpSquareError (p0 + k + 2)
                    ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                      2 ^ (p0 + k + 2)) k +
                  2 * (80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
                    1 / (2 * 2 ^ p0))) +
            (9 / 4) *
              (realExpSquareError (p0 + k + 2)
                  ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                    2 ^ (p0 + k + 2)) k +
                2 * (80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
                  1 / (2 * 2 ^ p0)))) := by
  let q : ℕ := p0 + k + 2
  let e0 : ℝ :=
    (18 * ((q : ℝ) + 4) + 4) / 2 ^ q
  let eAngle : ℝ :=
    80 * U * ((p0 : ℝ) + 1) / 2 ^ p0 +
      1 / (2 * 2 ^ p0)
  let εz : ℝ := realExpSquareError q e0 k + 2 * eAngle
  have he0 : 0 ≤ e0 := by
    dsimp [e0]
    positivity
  have heAngle : 0 ≤ eAngle := by
    dsimp [eAngle]
    positivity
  have hεz : 0 ≤ εz := by
    dsimp [εz]
    exact add_nonneg
      (realExpSquareError_nonneg q e0 he0 k)
      (mul_nonneg (by norm_num) heAngle)
  have hphase :
      ∀ j ∈ Finset.range M,
        ‖val q
            (highBandKernelFixedPointPhaseFromDyadicFrequency
              p0 k s M j X) -
          highBandKernelGridNodePhase M j ξ‖ ≤ εz := by
    intro j hj
    have h :=
      highBandKernelFixedPointPhaseFromDyadicFrequency_error
        p0 k s M j X ξ U hM
        (Finset.mem_range.mp hj) hXi hU hξ hRange hAngleSmall hP0
    simpa [q, e0, eAngle, εz, highBandKernelGridNodePhase] using h
  have hsmallQ :
      bumpMassFourierGridError r pArg q ≤ 1 / 8 := by
    simpa [q] using hsmall
  have key := highBandKernelFixedPointTrapezoid_total_error_of_fourier_weights
    q M r pArg hM U ξ hU hξ
    (by simpa [q] using hMU) hAlias
    hr hrArg (by simpa [q] using hQArg)
    (by simpa [q] using hQP)
    (by simpa [q] using hbudget) hA hsmallQ
    (fun j =>
      highBandKernelFixedPointPhaseFromDyadicFrequency p0 k s M j X)
    εz hεz hphase
  refine le_trans key (le_of_eq ?_)
  simp only [εz, eAngle, e0, q]
  push_cast
  ring



/-! ## Arbitrary real frequency interface via the canonical dyadic floor grid -/

/-- Actual fixed-point trapezoid output after replacing an arbitrary real
frequency by its preceding dyadic rational with mesh 2^-s. -/
noncomputable def highBandKernelFixedPointDyadicFloorGridValue
    (p0 k s M r pArg : ℕ) (ξ : ℝ) : ℝ :=
  highBandKernelFixedPointTrapezoidValue (p0 + k + 2) M
    (fun j =>
      highBandKernelFixedPointSample (p0 + k + 2)
        (highBandKernelFixedPointWeightFromFourier
          r pArg (p0 + k + 2) M j)
        (highBandKernelFixedPointPhaseFromDyadicFrequency
          p0 k s M j
          (highBandKernelFloorGridIndex (2 ^ s) ξ)))

/-- Arbitrary real frequencies in [-U,U] are handled by first flooring to
the dyadic rational grid and then using the generated fixed-point weight
and phase tables. The sole extra cost is the already-proved Lipschitz
grid error 12*pi*2^-s. -/
theorem highBandKernelFixedPointDyadicFloorGridValue_error
    (p0 k s M r pArg : ℕ) (ξ U : ℝ)
    (hM : 0 < M) (hU : 0 ≤ U) (hξ : |ξ| ≤ U)
    (hRange : 16 * (U + 1 / (2 : ℝ) ^ s) ≤
      2 ^ (k + 1))
    (hAngleSmall :
      80 * (U + 1 / (2 : ℝ) ^ s) * ((p0 : ℝ) + 1) /
          2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hP0 : 5 ≤ p0 + k)
    (hMU : 2 * (U + 1 / (2 : ℝ) ^ s) ≤
      (3 / 4 : ℝ) * (M : ℝ))
    (hAlias : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hQArg : r ≤ p0 + k + 2)
    (hQP : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8) :
    |highBandKernel ξ -
        highBandKernelFixedPointDyadicFloorGridValue
          p0 k s M r pArg ξ| ≤
      12 * Real.pi / (2 : ℝ) ^ s +
        highBandKernelAliasPairSeries
          ((3 / 4 : ℝ) * (M : ℝ))
          (highBandKernelFloorGrid (2 ^ s) ξ) +
        (4 / 3 : ℝ) *
          (1 / 2 ^ (p0 + k + 2) +
            (1 / (2 : ℝ) ^ (p0 + k + 2) +
              2 * (20 / (2 : ℝ) ^ r +
                1 / (2 : ℝ) ^ (p0 + k + 2) +
                2 * highBandEtaDyadicFourierError pArg pArg
                  (p0 + k + 2) r) *
                  (9 / 4 + 1 /
                    (2 * (2 : ℝ) ^ (p0 + k + 2))) +
              1 / (2 * (2 : ℝ) ^ (p0 + k + 2))) *
                (1 +
                  realExpSquareError (p0 + k + 2)
                    ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                      2 ^ (p0 + k + 2)) k +
                  2 * (80 * (U + 1 / (2 : ℝ) ^ s) *
                        ((p0 : ℝ) + 1) / 2 ^ p0 +
                    1 / (2 * 2 ^ p0))) +
            (9 / 4) *
              (realExpSquareError (p0 + k + 2)
                  ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                    2 ^ (p0 + k + 2)) k +
                2 * (80 * (U + 1 / (2 : ℝ) ^ s) *
                      ((p0 : ℝ) + 1) / 2 ^ p0 +
                  1 / (2 * 2 ^ p0)))) := by
  let qfreq : ℕ := 2 ^ s
  let X : ℤ := highBandKernelFloorGridIndex qfreq ξ
  let ξgrid : ℝ := highBandKernelFloorGrid qfreq ξ
  let Ugrid : ℝ := U + 1 / (2 : ℝ) ^ s
  have hqfreq : 0 < qfreq := by
    dsimp [qfreq]
    positivity
  have hXi : ξgrid = (X : ℝ) / 2 ^ s := by
    dsimp [ξgrid, X, qfreq, highBandKernelFloorGrid,
      highBandKernelFloorGridIndex]
    congr 1
    norm_cast
  have hbracket :=
    highBandKernelFloorGrid_bracket qfreq hqfreq ξ
  have hqR : ((qfreq : ℕ) : ℝ) = (2 : ℝ) ^ s := by simp [qfreq]
  have hUg : Ugrid = U + 1 / (2 : ℝ) ^ s := rfl
  have hpos0 : 0 ≤ 1 / (2 : ℝ) ^ s := by positivity
  have hb1 : ξgrid ≤ ξ := hbracket.1
  have hb2 : ξ ≤ ξgrid + 1 / (2 : ℝ) ^ s := by
    have h := hbracket.2
    rw [hqR] at h
    exact h
  have hgridBound : |ξgrid| ≤ Ugrid := by
    rw [abs_le]
    constructor
    · linarith [abs_le.mp hξ, hb2, hUg]
    · linarith [abs_le.mp hξ, hb1, hUg, hpos0]
  have hUgrid : 0 ≤ Ugrid := by
    dsimp [Ugrid]
    positivity
  have hdyadic :=
    highBandKernelFixedPointTrapezoid_total_error_of_fourier_weights_and_dyadic_frequency
      p0 k s M r pArg X ξgrid Ugrid
      hM hUgrid hgridBound hXi
      (by simpa [Ugrid] using hRange)
      (by simpa [Ugrid] using hAngleSmall)
      hP0
      (by simpa [Ugrid] using hMU)
      hAlias hr hrArg hQArg hQP hbudget hA hsmall
  have hfloor :
      highBandKernelFloorGridValue qfreq ξ =
        highBandKernel ξgrid := by
    rfl
  have hkernelGrid :
      |highBandKernel ξ - highBandKernel ξgrid| ≤
        12 * Real.pi / (2 : ℝ) ^ s := by
    have h := highBandKernelFloorGridValue_error qfreq hqfreq ξ
    simpa [hfloor, qfreq] using h
  have happrox :
      highBandKernelFixedPointDyadicFloorGridValue
          p0 k s M r pArg ξ =
        highBandKernelFixedPointTrapezoidValue (p0 + k + 2) M
          (fun j =>
            highBandKernelFixedPointSample (p0 + k + 2)
              (highBandKernelFixedPointWeightFromFourier
                r pArg (p0 + k + 2) M j)
              (highBandKernelFixedPointPhaseFromDyadicFrequency
                p0 k s M j X)) := by
    simp [highBandKernelFixedPointDyadicFloorGridValue,
      highBandKernelFixedPointTrapezoidValue,
      ξgrid, X, qfreq]
  rw [happrox]
  calc
    |highBandKernel ξ -
        highBandKernelFixedPointTrapezoidValue (p0 + k + 2) M
          (fun j =>
            highBandKernelFixedPointSample (p0 + k + 2)
              (highBandKernelFixedPointWeightFromFourier
                r pArg (p0 + k + 2) M j)
              (highBandKernelFixedPointPhaseFromDyadicFrequency
                p0 k s M j X))|
      ≤ |highBandKernel ξ - highBandKernel ξgrid| +
          |highBandKernel ξgrid -
            highBandKernelFixedPointTrapezoidValue (p0 + k + 2) M
              (fun j =>
                highBandKernelFixedPointSample (p0 + k + 2)
                  (highBandKernelFixedPointWeightFromFourier
                    r pArg (p0 + k + 2) M j)
                  (highBandKernelFixedPointPhaseFromDyadicFrequency
                    p0 k s M j X))| :=
        abs_sub_le _ _ _
    _ ≤ 12 * Real.pi / (2 : ℝ) ^ s +
          highBandKernelAliasPairSeries
            ((3 / 4 : ℝ) * (M : ℝ)) ξgrid +
          (4 / 3 : ℝ) *
            (1 / 2 ^ (p0 + k + 2) +
              (1 / (2 : ℝ) ^ (p0 + k + 2) +
                2 * (20 / (2 : ℝ) ^ r +
                  1 / (2 : ℝ) ^ (p0 + k + 2) +
                  2 * highBandEtaDyadicFourierError pArg pArg
                    (p0 + k + 2) r) *
                    (9 / 4 + 1 /
                      (2 * (2 : ℝ) ^ (p0 + k + 2))) +
                1 / (2 * (2 : ℝ) ^ (p0 + k + 2))) *
                  (1 +
                    realExpSquareError (p0 + k + 2)
                      ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                        2 ^ (p0 + k + 2)) k +
                    2 * (80 * Ugrid * ((p0 : ℝ) + 1) /
                          2 ^ p0 +
                      1 / (2 * 2 ^ p0))) +
              (9 / 4) *
                (realExpSquareError (p0 + k + 2)
                    ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                      2 ^ (p0 + k + 2)) k +
                  2 * (80 * Ugrid * ((p0 : ℝ) + 1) /
                        2 ^ p0 +
                    1 / (2 * 2 ^ p0)))) :=
      by
        have := add_le_add hkernelGrid hdyadic
        first
          | linarith
          | (rw [← add_assoc] at this; exact this)


/-! ## Uniform kernel and divisor-pair error ledger -/

/-- Explicit error of the generated fixed-point high-band kernel table on
the dyadic floor grid. The three analytic/numerical components are separated:
frequency-grid Lipschitz error, Fourier alias tail, and fixed-point sample
and phase errors. -/
noncomputable def highBandKernelFourierFloorGridError
    (p0 k s M r pArg : ℕ) (U : ℝ) : ℝ :=
  let q : ℕ := p0 + k + 2
  let Ugrid : ℝ := U + 1 / (2 : ℝ) ^ s
  let eEta : ℝ := highBandEtaDyadicFourierError pArg pArg q r
  let ePrimitive : ℝ := 20 / (2 : ℝ) ^ r + 1 / 2 ^ q + 2 * eEta
  let eWeight : ℝ :=
    1 / 2 ^ q +
      2 * ePrimitive * (9 / 4 + 1 / (2 * (2 : ℝ) ^ q)) +
      1 / (2 * (2 : ℝ) ^ q)
  let ePhase : ℝ :=
    realExpSquareError q
      ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k +
      2 * (80 * Ugrid * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0))
  12 * Real.pi / (2 : ℝ) ^ s +
    2 * highBandAliasFourierConstant *
      Real.exp (-highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) / 2) *
      (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) +
    (4 / 3 : ℝ) *
      (1 / 2 ^ q + eWeight * (1 + ePhase) + (9 / 4) * ePhase)

/-- Every real frequency in the certified band is approximated by the
fully generated fixed-point trapezoid table, with one error independent of
the particular frequency and depending only on the global parameters. -/
theorem highBandKernelFixedPointDyadicFloorGrid_uniform_error
    (p0 k s M r pArg : ℕ) (U : ℝ)
    (hM : 0 < M) (hU : 0 ≤ U)
    (hRange : 16 * (U + 1 / (2 : ℝ) ^ s) ≤
      2 ^ (k + 1))
    (hAngleSmall :
      80 * (U + 1 / (2 : ℝ) ^ s) * ((p0 : ℝ) + 1) /
          2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hP0 : 5 ≤ p0 + k)
    (hMU : 2 * (U + 1 / (2 : ℝ) ^ s) ≤
      (3 / 4 : ℝ) * (M : ℝ))
    (hAlias : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hQArg : r ≤ p0 + k + 2)
    (hQP : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8) :
    ∀ ξ : ℝ, |ξ| ≤ U →
      |highBandKernel ξ -
        highBandKernelFixedPointDyadicFloorGridValue
          p0 k s M r pArg ξ| ≤
        highBandKernelFourierFloorGridError
          p0 k s M r pArg U := by
  intro ξ hξ
  let Ugrid : ℝ := U + 1 / (2 : ℝ) ^ s
  let ξgrid : ℝ := highBandKernelFloorGrid (2 ^ s) ξ
  have hqfreq : 0 < 2 ^ s := by positivity
  have hqR : (((2 ^ s : ℕ)) : ℝ) = (2 : ℝ) ^ s := by norm_num
  have hbracket := highBandKernelFloorGrid_bracket (2 ^ s) hqfreq ξ
  have hUg : Ugrid = U + 1 / (2 : ℝ) ^ s := rfl
  have hpos : 0 ≤ 1 / (2 : ℝ) ^ s := by positivity
  have hb1 : ξgrid ≤ ξ := hbracket.1
  have hb2 : ξ ≤ ξgrid + 1 / (2 : ℝ) ^ s := by
    have h := hbracket.2
    rw [hqR] at h
    exact h
  have hgridBound : |ξgrid| ≤ Ugrid := by
    rw [abs_le]
    constructor
    · linarith [abs_le.mp hξ, hb2, hUg]
    · linarith [abs_le.mp hξ, hb1, hUg, hpos]
  have hkernel :=
    highBandKernelFixedPointDyadicFloorGridValue_error
      p0 k s M r pArg ξ U hM hU hξ
      hRange hAngleSmall hP0 hMU hAlias hr hrArg hQArg hQP
      hbudget hA hsmall
  have hMUalias : 2 * Ugrid ≤ (3 / 4 : ℝ) * (M : ℝ) := hMU
  have hUgrid : 0 ≤ Ugrid := by
    linarith [hUg, hpos]
  have hMpos : 0 < (3 / 4 : ℝ) * (M : ℝ) := by
    have : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hM
    linarith
  have halias :
      highBandKernelAliasPairSeries
          ((3 / 4 : ℝ) * (M : ℝ))
          (highBandKernelFloorGrid (2 ^ s) ξ) ≤
        2 * highBandAliasFourierConstant *
          Real.exp (-highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)) / 2) *
            (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    highBandKernelAliasPairSeries_le_explicit
      ((3 / 4 : ℝ) * (M : ℝ)) Ugrid ξgrid
      hMpos hUgrid hMUalias hgridBound hAlias
  refine le_trans hkernel ?_
  unfold highBandKernelFourierFloorGridError
  dsimp only
  linarith [halias]

/-- The generated Fourier evaluator propagates through the actual
once-per-product dyadic interior pair sets, with their existing common
pair budget charged only once. -/
theorem highBandDyadicInteriorPairSet_fourierFixedPoint_sum_error
    (N Y : ℕ) (U H : ℝ) (J p0 k s M r pArg : ℕ)
    (hH : 0 < H) (hU : 0 ≤ U)
    (hM : 0 < M)
    (hRange : 16 * (U + 1 / (2 : ℝ) ^ s) ≤
      2 ^ (k + 1))
    (hAngleSmall :
      80 * (U + 1 / (2 : ℝ) ^ s) * ((p0 : ℝ) + 1) /
          2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hP0 : 5 ≤ p0 + k)
    (hMU : 2 * (U + 1 / (2 : ℝ) ^ s) ≤
      (3 / 4 : ℝ) * (M : ℝ))
    (hAlias : 8 ≤ highBandAliasScale ((3 / 4 : ℝ) * (M : ℝ)))
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hQArg : r ≤ p0 + k + 2)
    (hQP : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandKernelFixedPointDyadicFloorGridValue
              p0 k s M r pArg))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) *
            highBandKernelFourierFloorGridError
              p0 k s M r pArg U := by
  have hZeta :
      0 ≤ (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun n => by positivity)
  have hEta :
      0 ≤ highBandEtaDyadicFourierError
        pArg pArg (p0 + k + 2) r :=
    highBandEtaDyadicFourierError_nonneg
      pArg pArg (p0 + k + 2) r
  have hKernelError :
      0 ≤ highBandKernelFourierFloorGridError
        p0 k s M r pArg U := by
    have hC := highBandAliasFourierConstant_pos
    have he0 :
        0 ≤ (18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2) := by positivity
    have hexp :=
      realExpSquareError_nonneg (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) he0 k
    unfold highBandKernelFourierFloorGridError
    dsimp only
    positivity
  apply highBandDyadicInteriorPairSet_fixedPointKernel_sum_error
    N Y U H
    (highBandKernelFourierFloorGridError p0 k s M r pArg U)
    J (highBandKernelFixedPointDyadicFloorGridValue
      p0 k s M r pArg)
    hH hU hKernelError
  intro ξ hξ
  exact highBandKernelFixedPointDyadicFloorGrid_uniform_error
    p0 k s M r pArg U hM hU
    hRange hAngleSmall hP0 hMU hAlias hr hrArg hQArg hQP
    hbudget hA hsmall ξ hξ



/-- Feasibility audit for the current first-order primitive table: an
analytic quadrature error at most N^-2 forces at least 40*N^2 grid samples.
Thus this construction is a correctness bridge, not yet the desired
polylogarithmic-time primitive evaluator. -/
theorem highBandEtaPrimitiveGridSamples_lower_bound
    (N r : ℕ) (hN : 1 ≤ N)
    (herr : 20 / (2 : ℝ) ^ r ≤ (N : ℝ) ^ (-2 : ℝ)) :
    40 * (N : ℝ) ^ 2 ≤ (2 : ℝ) ^ (r + 1) := by
  have hNpos : 0 < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le (by norm_num) hN)
  have hpowpos : 0 < (2 : ℝ) ^ r := by positivity
  have hNpow :
      (N : ℝ) ^ (-2 : ℝ) * (N : ℝ) ^ 2 = 1 := by
    rw [← Real.rpow_natCast, ← Real.rpow_add hNpos]
    norm_num
  have hscaled :
      (20 / (2 : ℝ) ^ r) * (N : ℝ) ^ 2 ≤ 1 := by
    calc
      (20 / (2 : ℝ) ^ r) * (N : ℝ) ^ 2
          ≤ ((N : ℝ) ^ (-2 : ℝ)) * (N : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right herr (sq_nonneg _)
      _ = 1 := hNpow
  have hratio :
      (20 * (N : ℝ) ^ 2) / (2 : ℝ) ^ r ≤ 1 := by
    simpa [div_mul_eq_mul_div] using hscaled
  have hbase :
      20 * (N : ℝ) ^ 2 ≤ (2 : ℝ) ^ r :=
    by
      have h := (div_le_iff₀ hpowpos).mp hratio
      linarith
  calc
    40 * (N : ℝ) ^ 2
        = 2 * (20 * (N : ℝ) ^ 2) := by ring
    _ ≤ 2 * (2 : ℝ) ^ r :=
      mul_le_mul_of_nonneg_left hbase (by norm_num)
    _ = (2 : ℝ) ^ (r + 1) := by rw [pow_succ]; ring



end GFx
end ThreeTen
end DirichletDivisor
