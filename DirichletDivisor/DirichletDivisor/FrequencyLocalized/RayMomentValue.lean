module

public import DirichletDivisor.FrequencyLocalized.QuadRayTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit evaluator for the ray moments `∫_{(0,∞)} t^k e^{-2π m t} e^{2πiβt²} dt`
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- `∫_0^T t^n e^{-a t} dt` by the integration-by-parts recursion. -/
noncomputable def gInc (a T : ℝ) : ℕ → ℝ
  | 0 => (1 - Real.exp (-(a * T))) / a
  | n + 1 => (((n : ℝ) + 1) * gInc a T n - T ^ (n + 1) * Real.exp (-(a * T))) / a

theorem hasDeriv_negexp (a : ℝ) (ha : 0 < a) (t : ℝ) :
    HasDerivAt (fun t : ℝ => -Real.exp (-(a * t)) / a) (Real.exp (-(a * t))) t := by
  have h1 : HasDerivAt (fun t : ℝ => -(a * t)) (-a) t := by
    have h0 : HasDerivAt (fun t : ℝ => a * t) a t := by
      simpa using (hasDerivAt_id t).const_mul a
    exact h0.neg
  have h2 := (h1.exp).neg.div_const a
  convert h2 using 1
  field_simp

theorem gInc_eq (a T : ℝ) (ha : 0 < a) (n : ℕ) :
    ∫ t in (0 : ℝ)..T, t ^ n * Real.exp (-(a * t)) = gInc a T n := by
  induction n with
  | zero =>
    simp only [gInc, pow_zero, one_mul]
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hasDeriv_negexp a ha t)
      (by apply Continuous.intervalIntegrable; fun_prop)]
    simp
    ring
  | succ n ih =>
    have hu : ∀ t ∈ Set.uIcc (0 : ℝ) T, HasDerivAt (fun t : ℝ => t ^ (n + 1))
        (((n + 1 : ℕ) : ℝ) * t ^ n) t := by
      intro t _
      simpa using hasDerivAt_pow (n + 1) t
    have hbp := intervalIntegral.integral_mul_deriv_eq_deriv_mul hu
      (fun t _ => hasDeriv_negexp a ha t)
      (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; fun_prop)
    rw [hbp]
    simp only [gInc, ← ih]
    have : ∫ x in (0 : ℝ)..T, ((n + 1 : ℕ) : ℝ) * x ^ n * (-Real.exp (-(a * x)) / a) =
        -(((n : ℝ) + 1) / a) * ∫ t in (0 : ℝ)..T, t ^ n * Real.exp (-(a * t)) := by
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_congr (fun x _ => ?_)
      show _ = _
      push_cast; ring
    rw [this]
    simp
    field_simp
    ring

/-- The truncated Taylor value of the ray moment. -/
noncomputable def rayVal (β m : ℝ) (k : ℕ) (T : ℝ) (P : ℕ) : ℂ :=
  ∑ p ∈ range P, ((2 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) ^ p / (p.factorial : ℂ)) *
    ((gInc (2 * Real.pi * m) T (k + 2 * p) : ℝ) : ℂ)

theorem ray_finite (β m T : ℝ) (k P : ℕ) (hm : 0 < m) (hT : 0 ≤ T)
    (hP : 2 * Real.pi * |β| * T ^ 2 / ((P : ℝ) + 1) ≤ 1 / 2) :
    ‖(∫ t in (0 : ℝ)..T, ((t ^ k : ℝ) : ℂ) * rayInt β m t) - rayVal β m k T P‖ ≤
      2 * (2 * Real.pi * |β| * T ^ 2) ^ P / (P.factorial : ℝ) * gInc (2 * Real.pi * m) T k := by
  set a := 2 * Real.pi * m with ha
  have hapos : 0 < a := by positivity
  have hrv : rayVal β m k T P = ∫ t in (0 : ℝ)..T, ((t ^ k * Real.exp (-(a * t)) : ℝ) : ℂ) *
      unitPhaseTaylor P (β * t ^ 2) := by
    unfold rayVal unitPhaseTaylor
    simp_rw [Finset.mul_sum]
    rw [intervalIntegral.integral_finsetSum]
    · refine Finset.sum_congr rfl (fun p _ => ?_)
      have : ∀ t : ℝ, ((t ^ k * Real.exp (-(a * t)) : ℝ) : ℂ) *
          ((2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ)) ^ p / (p.factorial : ℂ)) =
          ((2 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) ^ p / (p.factorial : ℂ)) *
            ((t ^ (k + 2 * p) * Real.exp (-(a * t)) : ℝ) : ℂ) := by
        intro t; push_cast; ring
      simp_rw [this]
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_ofReal, gInc_eq a T hapos]
    · intro p _
      apply Continuous.intervalIntegrable
      fun_prop
  rw [hrv, ← intervalIntegral.integral_sub]
  · have hpt : ∀ t ∈ Set.uIcc (0 : ℝ) T, ‖((t ^ k : ℝ) : ℂ) * rayInt β m t -
        ((t ^ k * Real.exp (-(a * t)) : ℝ) : ℂ) * unitPhaseTaylor P (β * t ^ 2)‖ ≤
        2 * (2 * Real.pi * |β| * T ^ 2) ^ P / (P.factorial : ℝ) *
          (t ^ k * Real.exp (-(a * t))) := by
      intro t ht
      rw [Set.uIcc_of_le hT] at ht
      have ht0 := ht.1
      have htT := ht.2
      have hr : rayInt β m t = ((Real.exp (-(a * t)) : ℝ) : ℂ) * unitPhase (β * t ^ 2) := by
        unfold rayInt unitPhase; rw [ha]
      have hnorm : ‖2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ)‖ =
          2 * Real.pi * |β| * t ^ 2 := by
        simp [abs_mul, abs_of_pos Real.pi_pos, abs_of_nonneg (sq_nonneg t)]
        ring
      have hratio : ‖2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ)‖ / ((P.succ : ℕ) : ℝ) ≤ 1 / 2 := by
        rw [hnorm]
        refine le_trans ?_ hP
        push_cast
        refine div_le_div_of_nonneg_right ?_ (by positivity)
        have : t ^ 2 ≤ T ^ 2 := pow_le_pow_left₀ ht0 htT 2
        have h2 : 0 ≤ 2 * Real.pi * |β| := by positivity
        nlinarith
      have hT' := norm_unitPhase_sub_taylor_le P (β * t ^ 2) hratio
      have hkey : ((t ^ k : ℝ) : ℂ) * rayInt β m t -
          ((t ^ k * Real.exp (-(a * t)) : ℝ) : ℂ) * unitPhaseTaylor P (β * t ^ 2) =
          ((t ^ k * Real.exp (-(a * t)) : ℝ) : ℂ) *
            (unitPhase (β * t ^ 2) - unitPhaseTaylor P (β * t ^ 2)) := by
        rw [hr]; push_cast; ring
      rw [hkey, norm_mul, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg (by positivity : 0 ≤ t ^ k * Real.exp (-(a * t)))]
      rw [hnorm] at hT'
      have hfac : (0 : ℝ) < (P.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos P
      have hpw : (2 * Real.pi * |β| * t ^ 2) ^ P ≤ (2 * Real.pi * |β| * T ^ 2) ^ P := by
        refine pow_le_pow_left₀ (by positivity) ?_ P
        have : t ^ 2 ≤ T ^ 2 := pow_le_pow_left₀ ht0 htT 2
        have h2 : 0 ≤ 2 * Real.pi * |β| := by positivity
        nlinarith
      have hE : 0 ≤ t ^ k * Real.exp (-(a * t)) := by positivity
      calc t ^ k * Real.exp (-(a * t)) * ‖unitPhase (β * t ^ 2) - unitPhaseTaylor P (β * t ^ 2)‖
          ≤ t ^ k * Real.exp (-(a * t)) * ((2 * Real.pi * |β| * t ^ 2) ^ P / (P.factorial : ℝ) * 2) :=
            mul_le_mul_of_nonneg_left hT' hE
        _ ≤ t ^ k * Real.exp (-(a * t)) * ((2 * Real.pi * |β| * T ^ 2) ^ P / (P.factorial : ℝ) * 2) := by
            refine mul_le_mul_of_nonneg_left ?_ hE
            exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hpw hfac.le) (by norm_num)
        _ = _ := by ring
    have hbd := intervalIntegral.norm_integral_le_of_norm_le hT
      (Filter.Eventually.of_forall (fun t ht => hpt t (by rw [Set.uIcc_of_le hT]; exact ⟨ht.1.le, ht.2⟩)))
      (by apply Continuous.intervalIntegrable; fun_prop : IntervalIntegrable
        (fun t : ℝ => 2 * (2 * Real.pi * |β| * T ^ 2) ^ P / (P.factorial : ℝ) *
          (t ^ k * Real.exp (-(a * t)))) MeasureTheory.volume 0 T)
    refine hbd.trans (le_of_eq ?_)
    rw [intervalIntegral.integral_const_mul, gInc_eq a T hapos]
  · apply Continuous.intervalIntegrable; unfold rayInt; fun_prop
  · apply Continuous.intervalIntegrable; unfold unitPhaseTaylor; fun_prop

theorem rayMoment_value (β m T : ℝ) (k P : ℕ) (hm : 0 < m) (hT : 0 ≤ T)
    (hP : 2 * Real.pi * |β| * T ^ 2 / ((P : ℝ) + 1) ≤ 1 / 2) :
    ‖rayMoment β m k - rayVal β m k T P‖ ≤
      2 * (2 * Real.pi * |β| * T ^ 2) ^ P / (P.factorial : ℝ) * gInc (2 * Real.pi * m) T k +
        ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) - gInc (2 * Real.pi * m) T k) := by
  set a := 2 * Real.pi * m with ha
  have hapos : 0 < a := by positivity
  have hint := rayMoment_integrable β m hm k
  have hsplit : rayMoment β m k = (∫ t in (0 : ℝ)..T, ((t ^ k : ℝ) : ℂ) * rayInt β m t) +
      ∫ t in Set.Ioi T, ((t ^ k : ℝ) : ℂ) * rayInt β m t := by
    unfold rayMoment
    rw [intervalIntegral.integral_of_le hT, ← Set.Ioc_union_Ioi_eq_Ioi hT,
      MeasureTheory.setIntegral_union (Set.disjoint_left.2 (fun t (h1 : t ∈ Set.Ioc (0:ℝ) T) (h2 : t ∈ Set.Ioi T) => absurd h1.2 (not_le.2 h2)))
        measurableSet_Ioi (hint.mono_set Set.Ioc_subset_Ioi_self)
        (hint.mono_set (Set.Ioi_subset_Ioi hT))]
  have hfin := ray_finite β m T k P hm hT hP
  have hbig : IntegrableOn (fun t : ℝ => t ^ k * Real.exp (-(a * t))) (Set.Ioi 0) :=
    integrableOn_pow_mul_exp k a hapos
  have htail : ‖∫ t in Set.Ioi T, ((t ^ k : ℝ) : ℂ) * rayInt β m t‖ ≤
      ∫ t in Set.Ioi T, t ^ k * Real.exp (-(a * t)) := by
    refine MeasureTheory.norm_integral_le_of_norm_le
      (hbig.mono_set (Set.Ioi_subset_Ioi hT)) ?_
    refine (MeasureTheory.ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun t ht => ?_))
    have ht0 : 0 ≤ t := (hT.trans ht.le)
    unfold rayInt
    rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg (pow_nonneg ht0 k), abs_of_nonneg (Real.exp_pos _).le]
    have : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((β * t ^ 2 : ℝ) : ℂ))‖ = 1 := by
      have := unitPhase_norm (β * t ^ 2)
      simpa [unitPhase] using this
    rw [this, mul_one]
  have htot : ∫ t in Set.Ioi T, t ^ k * Real.exp (-(a * t)) =
      (k.factorial : ℝ) / a ^ (k + 1) - gInc a T k := by
    have h1 := integral_pow_exp_neg_Ioi k a hapos
    have h2 : ∫ t in Set.Ioi (0 : ℝ), t ^ k * Real.exp (-(a * t)) =
        (∫ t in (0 : ℝ)..T, t ^ k * Real.exp (-(a * t))) +
          ∫ t in Set.Ioi T, t ^ k * Real.exp (-(a * t)) := by
      rw [intervalIntegral.integral_of_le hT, ← Set.Ioc_union_Ioi_eq_Ioi hT,
        MeasureTheory.setIntegral_union (Set.disjoint_left.2 (fun t (h1 : t ∈ Set.Ioc (0:ℝ) T) (h2 : t ∈ Set.Ioi T) => absurd h1.2 (not_le.2 h2)))
          measurableSet_Ioi (hbig.mono_set Set.Ioc_subset_Ioi_self)
          (hbig.mono_set (Set.Ioi_subset_Ioi hT))]
    rw [gInc_eq a T hapos] at h2
    linarith
  rw [hsplit]
  calc ‖(∫ t in (0 : ℝ)..T, ((t ^ k : ℝ) : ℂ) * rayInt β m t) +
        (∫ t in Set.Ioi T, ((t ^ k : ℝ) : ℂ) * rayInt β m t) - rayVal β m k T P‖
      = ‖((∫ t in (0 : ℝ)..T, ((t ^ k : ℝ) : ℂ) * rayInt β m t) - rayVal β m k T P) +
        ∫ t in Set.Ioi T, ((t ^ k : ℝ) : ℂ) * rayInt β m t‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add hfin (htail.trans (le_of_eq htot)))

end ThreeTen
end DirichletDivisor
