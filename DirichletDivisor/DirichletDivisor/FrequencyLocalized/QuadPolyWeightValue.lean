module

public import DirichletDivisor.FrequencyLocalized.QuadPolyWeightApprox

@[expose] public section

set_option linter.style.whitespace false

/-!
# Far-window approximation with an explicit value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem far_window_value (Φ : ℝ → ℂ) (B : ℝ) (a b β w m0 y1 s L : ℝ) (N : ℕ) (ε : ℕ → ℝ) (v : ℕ → ℂ)
    (hΦ : Continuous Φ) (hΦB : ∀ y ∈ Set.Icc a b, ‖Φ y‖ ≤ B) (hab : a ≤ b)
    (hβ : 0 < β) (hw : 0 ≤ w) (hm : 0 < m0)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L)
    (hv' : ∀ k ∈ Finset.range N, ‖(∫ y in a..b, Φ y * ((s * (y - y1) : ℝ) : ℂ) ^ k) - v k‖ ≤ ε k) :
    ‖(∫ y in a..b, Φ y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(m0 + s * (y - y1))) β (x : ℂ)) -
      ∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        rayMoment β m0 k) * v k‖ ≤
      B * (b - a) * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1))) +
        ∑ k ∈ Finset.range N, ε k / (2 * Real.pi * m0 ^ (k + 1)) := by
  set c : ℕ → ℂ := fun k => (-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
    rayMoment β m0 k with hc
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


theorem far_window_value2 (Φ : ℝ → ℂ) (B : ℝ) (a b β w m0 y1 s L : ℝ) (N : ℕ) (ε : ℕ → ℝ)
    (v rm : ℕ → ℂ) (ρ Vb : ℕ → ℝ)
    (hΦ : Continuous Φ) (hΦB : ∀ y ∈ Set.Icc a b, ‖Φ y‖ ≤ B) (hab : a ≤ b)
    (hβ : 0 < β) (hw : 0 ≤ w) (hm : 0 < m0)
    (hP : ∀ y ∈ Set.Icc a b, 0 ≤ s * (y - y1)) (hL : ∀ y ∈ Set.Icc a b, s * (y - y1) ≤ L)
    (hv' : ∀ k ∈ Finset.range N,
      ‖(∫ y in a..b, Φ y * ((s * (y - y1) : ℝ) : ℂ) ^ k) - v k‖ ≤ ε k)
    (hrm : ∀ k ∈ Finset.range N, ‖rayMoment β m0 k - rm k‖ ≤ ρ k)
    (hvb : ∀ k ∈ Finset.range N, ‖v k‖ ≤ Vb k) :
    ‖(∫ y in a..b, Φ y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(m0 + s * (y - y1))) β (x : ℂ)) -
      ∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        rm k) * v k‖ ≤
      B * (b - a) * ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + m0)) +
          1 / (2 * Real.pi * (2 * β * w + m0))) + L ^ N / (2 * Real.pi * m0 ^ (N + 1))) +
        ∑ k ∈ Finset.range N, ε k / (2 * Real.pi * m0 ^ (k + 1)) +
      ∑ k ∈ Finset.range N, (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρ k * Vb k := by
  have h1 := far_window_value Φ B a b β w m0 y1 s L N ε v hΦ hΦB hab hβ hw hm hP hL hv'
  have hdiff : (∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        rayMoment β m0 k) * v k) -
      (∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        rm k) * v k) =
      (∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        (rayMoment β m0 k - rm k)) * v k) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  have h2 : ‖∑ k ∈ Finset.range N, ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        (rayMoment β m0 k - rm k)) * v k‖ ≤
      ∑ k ∈ Finset.range N, (2 * Real.pi) ^ k / (k.factorial : ℝ) * ρ k * Vb k := by
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k hk => ?_))
    have hn : ‖(-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) *
        (rayMoment β m0 k - rm k)‖ = (2 * Real.pi) ^ k / (k.factorial : ℝ) *
          ‖rayMoment β m0 k - rm k‖ := by
      rw [norm_mul, norm_mul, norm_neg, Complex.norm_I, one_mul, Complex.norm_real,
        Real.norm_eq_abs, abs_div, abs_pow, abs_neg, abs_of_pos (by positivity : 0 < 2 * Real.pi),
        Nat.abs_cast]
    rw [norm_mul, hn]
    have hr := hrm k hk
    have hv2 := hvb k hk
    have hf : (0 : ℝ) ≤ (2 * Real.pi) ^ k / (k.factorial : ℝ) := by positivity
    exact mul_le_mul (mul_le_mul_of_nonneg_left hr hf) hv2 (norm_nonneg _)
      (mul_nonneg hf ((norm_nonneg _).trans hr))
  obtain ⟨X, hX⟩ : ∃ X : ℂ, X = ∫ y in a..b, Φ y * ∫ x in (0 : ℝ)..w,
      quadPhase (-(m0 + s * (y - y1))) β (x : ℂ) := ⟨_, rfl⟩
  obtain ⟨S, hS⟩ : ∃ S : ℂ, S = ∑ k ∈ Finset.range N,
      ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rayMoment β m0 k) * v k :=
    ⟨_, rfl⟩
  obtain ⟨S', hS'⟩ : ∃ S' : ℂ, S' = ∑ k ∈ Finset.range N,
      ((-Complex.I) * (((-(2 * Real.pi)) ^ k / (k.factorial : ℝ) : ℝ) : ℂ) * rm k) * v k :=
    ⟨_, rfl⟩
  rw [← hX, ← hS] at h1
  rw [← hS, ← hS'] at hdiff
  rw [← hX, ← hS']
  have h4 : ‖X - S'‖ ≤ ‖X - S‖ + ‖S - S'‖ := norm_sub_le_norm_sub_add_norm_sub X S S'
  rw [hdiff] at h4
  linarith

end ThreeTen
end DirichletDivisor
