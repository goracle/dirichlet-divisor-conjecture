module

public import DirichletDivisor.FrequencyLocalized.QuadRayInfty
public import DirichletDivisor.FrequencyLocalized.MordellWatson

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor expansion of the ray value in `m` (route (B), brick 3b)

`R(m) = V(-m)`.  For `m0 > 0`, `u ≥ 0`:
`‖R(m0+u) - (-i) Σ_{k<N} (-2πu)^k/k! ∫_{(0,∞)} t^k rayInt β m0 t dt‖ ≤ u^N / (2π m0^{N+1})`,
uniformly in `β`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem integral_pow_exp_neg_Ioi (N : ℕ) (b : ℝ) (hb : 0 < b) :
    ∫ t in Set.Ioi (0 : ℝ), t ^ N * Real.exp (-(b * t)) = (N.factorial : ℝ) / b ^ (N + 1) := by
  have := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := (N : ℝ) + 1) (r := b) (by positivity) hb
  simp only [add_sub_cancel_right, Real.rpow_natCast] at this
  have e : ((N : ℝ) + 1) = ((N + 1 : ℕ) : ℝ) := by push_cast; ring
  rw [e] at this
  rw [this, Real.rpow_natCast, one_div, inv_pow]
  have hg : Real.Gamma (((N + 1 : ℕ) : ℝ)) = (N.factorial : ℝ) := by
    rw [Nat.cast_succ, Real.Gamma_nat_eq_factorial]
  rw [hg]
  simp [div_eq_mul_inv, mul_comm]

theorem integrableOn_pow_mul_exp (N : ℕ) (b : ℝ) (hb : 0 < b) :
    IntegrableOn (fun t : ℝ => t ^ N * Real.exp (-(b * t))) (Set.Ioi 0) := by
  have := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := (N : ℝ)) (b := b)
    (by linarith [(Nat.cast_nonneg N : (0:ℝ) ≤ N)]) (by norm_num) hb
  refine this.congr_fun (fun t ht => ?_) measurableSet_Ioi
  simp only [Real.rpow_natCast, Real.rpow_one]
  rw [neg_mul]

theorem rayInt_add (β m0 u t : ℝ) :
    rayInt β (m0 + u) t = rayInt β m0 t * ((Real.exp (-(2 * Real.pi * u * t)) : ℝ) : ℂ) := by
  unfold rayInt
  have : Real.exp (-(2 * Real.pi * (m0 + u) * t)) =
      Real.exp (-(2 * Real.pi * m0 * t)) * Real.exp (-(2 * Real.pi * u * t)) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [this]; push_cast; ring

theorem rayMoment_integrable (β m0 : ℝ) (hm : 0 < m0) (k : ℕ) :
    IntegrableOn (fun t : ℝ => ((t ^ k : ℝ) : ℂ) * rayInt β m0 t) (Set.Ioi 0) := by
  have h := integrableOn_pow_mul_exp k (2 * Real.pi * m0) (by positivity)
  refine h.mono' ?_ ?_
  · exact (by fun_prop : Continuous fun t : ℝ => ((t ^ k : ℝ) : ℂ)).mul
      (rayInt_continuous β |>.comp (by fun_prop : Continuous fun t : ℝ => (m0, t)))
      |>.aestronglyMeasurable
  · refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun t ht => ?_))
    rw [norm_mul, rayInt_norm, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (pow_pos (Set.mem_Ioi.1 ht) k)]

/-- Moment of the ray integrand. -/
noncomputable def rayMoment (β m0 : ℝ) (k : ℕ) : ℂ :=
  ∫ t in Set.Ioi (0 : ℝ), ((t ^ k : ℝ) : ℂ) * rayInt β m0 t

/-- **Taylor expansion of the ray value** `V(-(m0+u))` in `u ≥ 0`, uniformly in `β`. -/
theorem quadHalfLineValue_ray_taylor (m0 u β : ℝ) (N : ℕ) (hm : 0 < m0) (hu : 0 ≤ u)
    (hβ : 0 < β) :
    ‖quadHalfLineValue (-(m0 + u)) β -
        (-Complex.I) * ∑ k ∈ Finset.range N,
          (((-(2 * Real.pi * u)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k‖ ≤
      u ^ N / (2 * Real.pi * m0 ^ (N + 1)) := by
  have hmu : 0 < m0 + u := by linarith
  rw [quadHalfLineValue_neg_eq_ray (m0 + u) β hmu hβ]
  have hsum : (∑ k ∈ Finset.range N,
      (((-(2 * Real.pi * u)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k) =
      ∫ t in Set.Ioi (0 : ℝ), rayInt β m0 t *
        ((∑ k ∈ Finset.range N, (-(2 * Real.pi * u * t)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) := by
    simp only [rayMoment]
    simp_rw [← MeasureTheory.integral_const_mul]
    rw [← MeasureTheory.integral_finsetSum _ (fun k _ => ?_)]
    · refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall (fun t => ?_))
      simp only [Complex.ofReal_sum]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      push_cast
      ring
    · exact ((rayMoment_integrable β m0 hm k).const_mul _)
  rw [hsum, ← mul_sub, norm_mul, norm_neg, Complex.norm_I, one_mul]
  have hI0 := rayInt_integrableOn β m0 hm
  have hIs : IntegrableOn (fun t : ℝ => rayInt β m0 t *
      ((∑ k ∈ Finset.range N, (-(2 * Real.pi * u * t)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ))
      (Set.Ioi 0) := by
    have : (fun t : ℝ => rayInt β m0 t *
      ((∑ k ∈ Finset.range N, (-(2 * Real.pi * u * t)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ)) =
      fun t => ∑ k ∈ Finset.range N,
        (((-(2 * Real.pi * u)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * (((t ^ k : ℝ) : ℂ) * rayInt β m0 t) := by
      ext t
      simp only [Complex.ofReal_sum]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      push_cast
      ring
    rw [this]
    exact MeasureTheory.integrable_finsetSum _ (fun k _ => (rayMoment_integrable β m0 hm k).const_mul _)
  rw [← MeasureTheory.integral_sub (rayInt_integrableOn β (m0 + u) hmu) hIs]
  have hbound : ∀ t ∈ Set.Ioi (0 : ℝ),
      ‖rayInt β (m0 + u) t - rayInt β m0 t *
        ((∑ k ∈ Finset.range N, (-(2 * Real.pi * u * t)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ)‖ ≤
      (2 * Real.pi * u) ^ N / (N.factorial : ℝ) * (t ^ N * Real.exp (-(2 * Real.pi * m0 * t))) := by
    intro t ht
    have ht0 : 0 ≤ t := le_of_lt ht
    have e : rayInt β (m0 + u) t - rayInt β m0 t *
        ((∑ k ∈ Finset.range N, (-(2 * Real.pi * u * t)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) =
        rayInt β m0 t * ((expNegRem N (2 * Real.pi * u * t) : ℝ) : ℂ) := by
      rw [rayInt_add]; unfold expNegRem; push_cast; ring
    rw [e, norm_mul, rayInt_norm, Complex.norm_real, Real.norm_eq_abs]
    have hr := abs_expNegRem_le N (2 * Real.pi * u * t) (by positivity)
    calc Real.exp (-(2 * Real.pi * m0 * t)) * |expNegRem N (2 * Real.pi * u * t)|
        ≤ Real.exp (-(2 * Real.pi * m0 * t)) * ((2 * Real.pi * u * t) ^ N / (N.factorial : ℝ)) :=
          mul_le_mul_of_nonneg_left hr (Real.exp_pos _).le
      _ = _ := by rw [mul_pow]; ring
  have hint : IntegrableOn (fun t : ℝ => (2 * Real.pi * u) ^ N / (N.factorial : ℝ) *
      (t ^ N * Real.exp (-(2 * Real.pi * m0 * t)))) (Set.Ioi 0) :=
    (integrableOn_pow_mul_exp N (2 * Real.pi * m0) (by positivity)).const_mul _
  refine (MeasureTheory.norm_integral_le_of_norm_le hint
    ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall hbound))).trans ?_
  rw [MeasureTheory.integral_const_mul, integral_pow_exp_neg_Ioi N (2 * Real.pi * m0) (by positivity)]
  have hf : (N.factorial : ℝ) ≠ 0 := by positivity
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have hm0 : m0 ≠ 0 := hm.ne'
  apply le_of_eq
  field_simp
  rw [mul_pow, mul_pow, mul_pow]
  ring

end ThreeTen
end DirichletDivisor
