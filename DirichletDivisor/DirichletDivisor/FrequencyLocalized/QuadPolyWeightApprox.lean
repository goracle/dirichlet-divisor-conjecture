module

public import DirichletDivisor.FrequencyLocalized.QuadRayTaylor

@[expose] public section

set_option linter.style.whitespace false

/-!
# Weighted integral against a pointwise polynomial approximation (route (B), brick 4)

If `F` is pointwise within `ρ` of `∑_k c_k P(y)^k` on `[a,b]` and each `∫ Φ P^k` is approximated by `v_k`
within `ε_k`, then `∫ Φ F` is approximated by `∑ c_k v_k`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem integral_poly_weighted_approx (Φ F P : ℝ → ℂ) (a b : ℝ) (hab : a ≤ b) (N : ℕ)
    (c v : ℕ → ℂ) (ε : ℕ → ℝ) (B ρ : ℝ)
    (hΦ : Continuous Φ) (hF : Continuous F) (hP : Continuous P)
    (hΦB : ∀ y ∈ Set.Icc a b, ‖Φ y‖ ≤ B)
    (hρ : ∀ y ∈ Set.Icc a b, ‖F y - ∑ k ∈ Finset.range N, c k * P y ^ k‖ ≤ ρ)
    (hv : ∀ k ∈ Finset.range N, ‖(∫ y in a..b, Φ y * P y ^ k) - v k‖ ≤ ε k) :
    ‖(∫ y in a..b, Φ y * F y) - ∑ k ∈ Finset.range N, c k * v k‖ ≤
      B * (b - a) * ρ + ∑ k ∈ Finset.range N, ‖c k‖ * ε k := by
  have hint : ∀ k : ℕ, IntervalIntegrable (fun y => Φ y * P y ^ k) volume a b :=
    fun k => (hΦ.mul (hP.pow k)).intervalIntegrable _ _
  have hS : Continuous fun y => ∑ k ∈ Finset.range N, c k * P y ^ k :=
    continuous_finsetSum _ (fun k _ => continuous_const.mul (hP.pow k))
  have hsum : (∫ y in a..b, Φ y * ∑ k ∈ Finset.range N, c k * P y ^ k) =
      ∑ k ∈ Finset.range N, c k * ∫ y in a..b, Φ y * P y ^ k := by
    have h1 : ∀ y, Φ y * ∑ k ∈ Finset.range N, c k * P y ^ k =
        ∑ k ∈ Finset.range N, c k * (Φ y * P y ^ k) := by
      intro y; rw [Finset.mul_sum]
      exact Finset.sum_congr rfl (fun k _ => by ring)
    simp_rw [h1]
    rw [intervalIntegral.integral_finsetSum (fun k _ => (hint k).const_mul (c k))]
    exact Finset.sum_congr rfl (fun k _ => intervalIntegral.integral_const_mul _ _)
  have hsplit : (∫ y in a..b, Φ y * F y) - ∑ k ∈ Finset.range N, c k * v k =
      (∫ y in a..b, Φ y * (F y - ∑ k ∈ Finset.range N, c k * P y ^ k)) +
        ∑ k ∈ Finset.range N, c k * ((∫ y in a..b, Φ y * P y ^ k) - v k) := by
    have h2 : (∫ y in a..b, Φ y * (F y - ∑ k ∈ Finset.range N, c k * P y ^ k)) =
        (∫ y in a..b, Φ y * F y) - ∫ y in a..b, Φ y * ∑ k ∈ Finset.range N, c k * P y ^ k := by
      rw [← intervalIntegral.integral_sub
        (f := fun y => Φ y * F y) (g := fun y => Φ y * ∑ k ∈ Finset.range N, c k * P y ^ k)
        ((hΦ.mul hF).intervalIntegrable _ _) ((hΦ.mul hS).intervalIntegrable _ _)]
      refine intervalIntegral.integral_congr (fun y _ => ?_)
      ring
    rw [h2, hsum]
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib]
    ring
  rw [hsplit]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
      (f := fun y => Φ y * (F y - ∑ k ∈ Finset.range N, c k * P y ^ k)) (C := B * ρ) (fun y hy => ?_)
    · rw [abs_of_nonneg (sub_nonneg.2 hab)] at this
      linarith [this]
    · rw [Set.uIoc_of_le hab] at hy
      have hyc : y ∈ Set.Icc a b := ⟨hy.1.le, hy.2⟩
      rw [norm_mul]
      exact mul_le_mul (hΦB y hyc) (hρ y hyc) (norm_nonneg _) ((norm_nonneg _).trans (hΦB y hyc))
  · refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k hk => ?_))
    rw [norm_mul]
    exact mul_le_mul_of_nonneg_left (hv k hk) (norm_nonneg _)

/-- **Finite window versus the ray Taylor polynomial.**  For `m0 > 0`, `u ≥ 0`, `w ≥ 0`, `β > 0`,
`∫₀^w e(-(m0+u)x - βx²)dx` is within `(1/(√2 π) + 1/(2π))/(2βw+m0+u) + u^N/(2π m0^{N+1})`
of the polynomial `(-i) Σ_{k<N} ((-2πu)^k/k!) rayMoment β m0 k`. -/
theorem window_ray_taylor (m0 u β w : ℝ) (N : ℕ) (hm : 0 < m0) (hu : 0 ≤ u) (hβ : 0 < β)
    (hw : 0 ≤ w) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase (-(m0 + u)) β (x : ℂ)) -
        (-Complex.I) * ∑ k ∈ Finset.range N,
          (((-(2 * Real.pi * u)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k‖ ≤
      (1 / (Real.sqrt 2 * Real.pi * (2 * β * w + (m0 + u))) +
        1 / (2 * Real.pi * (2 * β * w + (m0 + u)))) + u ^ N / (2 * Real.pi * m0 ^ (N + 1)) := by
  have hmu : 0 < m0 + u := by linarith
  have h1 := quad_finite_interval_error (-(m0 + u)) β w hβ (by nlinarith)
  have h2 := quadHalfLineValue_ray_taylor m0 u β N hm hu hβ
  have e : 2 * β * w - -(m0 + u) = 2 * β * w + (m0 + u) := by ring
  rw [e] at h1
  calc _ = ‖((∫ x in (0 : ℝ)..w, quadPhase (-(m0 + u)) β (x : ℂ)) -
          quadHalfLineValue (-(m0 + u)) β) + (quadHalfLineValue (-(m0 + u)) β -
        (-Complex.I) * ∑ k ∈ Finset.range N,
          (((-(2 * Real.pi * u)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k)‖ := by
        congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 h2)

theorem rayMoment_norm_le (β m0 : ℝ) (hm : 0 < m0) (k : ℕ) :
    ‖rayMoment β m0 k‖ ≤ (k.factorial : ℝ) / (2 * Real.pi * m0) ^ (k + 1) := by
  unfold rayMoment
  have hint := integrableOn_pow_mul_exp k (2 * Real.pi * m0) (by positivity)
  have h := MeasureTheory.norm_integral_le_of_norm_le (μ := MeasureTheory.volume.restrict (Set.Ioi (0 : ℝ)))
    (f := fun t : ℝ => ((t ^ k : ℝ) : ℂ) * rayInt β m0 t) hint
    ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun t ht => by
      rw [norm_mul, rayInt_norm, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (pow_pos (Set.mem_Ioi.1 ht) k)])))
  rw [integral_pow_exp_neg_Ioi k (2 * Real.pi * m0) (by positivity)] at h
  exact h

theorem ray_coeff_norm_le (β m0 : ℝ) (hm : 0 < m0) (k : ℕ) :
    ‖(-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k‖ ≤
      1 / (2 * Real.pi * m0 ^ (k + 1)) := by
  rw [norm_mul, norm_mul, norm_neg, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
  have h := rayMoment_norm_le β m0 hm k
  have hf : (0 : ℝ) < k.factorial := by positivity
  calc |(-(2 * Real.pi)) ^ k / (k.factorial : ℝ)| * ‖rayMoment β m0 k‖
      ≤ (2 * Real.pi) ^ k / (k.factorial : ℝ) * ((k.factorial : ℝ) / (2 * Real.pi * m0) ^ (k + 1)) := by
        gcongr
        rw [abs_div, abs_pow, abs_neg, abs_of_pos (by positivity), abs_of_pos hf]
    _ = 1 / (2 * Real.pi * m0 ^ (k + 1)) := by
        have : (2 * Real.pi * m0) ^ (k + 1) = (2 * Real.pi) ^ k * (2 * Real.pi * m0 ^ (k + 1)) := by
          rw [mul_pow, pow_succ (2 * Real.pi) k]; ring
        rw [this]; field_simp

/-- **Far-region approximation.**  On a `y`-interval where `m(y) = m0 + s(y-y1) ≥ m0 > 0`, the weighted
integral of the finite window integral `∫₀^w e(-m(y)x - βx²)dx` is approximated by a combination of
the polynomial moments `∫ Φ (s(y-y1))^k`, with error exponentially small in `N` when `L < m0`. -/
theorem far_window_approx (Φ : ℝ → ℂ) (B : ℝ) (a b β w m0 y1 s L : ℝ) (N : ℕ) (ε : ℕ → ℝ)
    (hΦ : Continuous Φ) (hΦB : ∀ y ∈ Set.Icc a b, ‖Φ y‖ ≤ B) (hab : a ≤ b)
    (hβ : 0 < β) (hw : 0 ≤ w) (hm : 0 < m0)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L)
    (hv : ∀ k ∈ Finset.range N, ∃ v : ℂ, ‖(∫ y in a..b, Φ y * ((s * (y - y1) : ℝ) : ℂ) ^ k) - v‖ ≤ ε k) :
    ∃ V : ℂ, ‖(∫ y in a..b, Φ y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(m0 + s * (y - y1))) β (x : ℂ)) - V‖ ≤
      B * (b - a) * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1))) +
        ∑ k ∈ Finset.range N, ε k / (2 * Real.pi * m0 ^ (k + 1)) := by
  choose! v hv' using hv
  set c : ℕ → ℂ := fun k => (-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
    rayMoment β m0 k with hc
  refine ⟨∑ k ∈ Finset.range N, c k * v k, ?_⟩
  have hFc : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w,
      quadPhase (-(m0 + s * (y - y1))) β (x : ℂ) := by
    refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' ?_ 0 w
    have : Continuous fun p : ℝ × ℝ => quadPhase (-(m0 + s * (p.1 - y1))) β (p.2 : ℂ) :=
      (by unfold quadPhase; fun_prop)
    exact this
  have hmain := integral_poly_weighted_approx Φ
    (fun y => ∫ x in (0 : ℝ)..w, quadPhase (-(m0 + s * (y - y1))) β (x : ℂ))
    (fun y => ((s * (y - y1) : ℝ) : ℂ)) a b hab N c v ε B
    ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1)))
    hΦ hFc (by fun_prop) hΦB ?_ hv'
  · refine hmain.trans (add_le_add le_rfl (Finset.sum_le_sum (fun k hk => ?_)))
    have hεk : 0 ≤ ε k := (norm_nonneg _).trans (hv' k hk)
    calc ‖c k‖ * ε k ≤ 1 / (2 * Real.pi * m0 ^ (k + 1)) * ε k :=
          mul_le_mul_of_nonneg_right (ray_coeff_norm_le β m0 hm k) hεk
      _ = ε k / (2 * Real.pi * m0 ^ (k + 1)) := by ring
  · intro y hy
    have hu := hP y hy
    have hT := window_ray_taylor m0 (s * (y - y1)) β w N hm hu hβ hw
    have hpoly : (∑ k ∈ Finset.range N, c k * (((s * (y - y1) : ℝ) : ℂ)) ^ k) =
        (-Complex.I) * ∑ k ∈ Finset.range N,
          (((-(2 * Real.pi * (s * (y - y1)))) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      simp only [hc]
      have e : (-(2 * Real.pi * (s * (y - y1)))) ^ k = (-(2 * Real.pi)) ^ k * (s * (y - y1)) ^ k := by
        rw [← mul_pow]; ring_nf
      rw [e]
      push_cast
      ring
    rw [hpoly]
    refine hT.trans (add_le_add ?_ ?_)
    · have hge : 2 * β * w + m0 ≤ 2 * β * w + (m0 + s * (y - y1)) := by linarith
      have hpos : 0 < 2 * β * w + m0 := by positivity
      gcongr
    · exact div_le_div_of_nonneg_right
        (pow_le_pow_left₀ hu (hL y hy) N) (by positivity)

end ThreeTen
end DirichletDivisor
