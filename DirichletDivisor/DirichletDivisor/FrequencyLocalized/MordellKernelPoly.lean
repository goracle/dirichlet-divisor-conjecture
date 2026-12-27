module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeMoment
public import DirichletDivisor.FrequencyLocalized.MordellKernelTaylorX

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell moment and kernel are uniformly polynomial along affine arguments (WP2/WP4 assembly)

For `u(x) = u0 + βx` staying in `[-1/2, 1/2]` for `x ∈ [0,w]` with `|β| w ≤ 1/20`, the moment `M₀(σ,u(x))`
and the kernel `K(τ,u(x))` are within any `δ` of a polynomial in `x` with constant coefficients.
Cases: centre `|u0| ≤ 1/4` (Riemann-sum Taylor), left edge `u0 < -1/4`, right edge `u0 > 1/4` (evenness).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem sqrt_two_div_two_gt : (0.7 : ℝ) < Real.sqrt 2 / 2 := by
  have : (1.4 : ℝ) < Real.sqrt 2 := by
    rw [Real.lt_sqrt (by norm_num)]; norm_num
  linarith

theorem mordellMoment_central_poly (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hu0 : |u0| ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) :
    ∃ (N : ℕ) (c : ℕ → ℂ), ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) - ∑ k ∈ range N, c k * (x : ℂ) ^ k‖ ≤ δ := by
  have hg : 0 < Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16) := by
    have := sqrt_two_div_two_gt
    rw [mul_zero, add_zero]; linarith
  set g : ℝ := Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16) with hgdef
  set C : ℝ := 8 / (Real.pi * g) with hC
  have hC0 : 0 < C := by positivity
  set q : ℝ := |β| * w / (1 / 16) with hq
  have hq0 : 0 ≤ q := by positivity
  have hq4 : q ≤ 4 / 5 := by
    rw [hq, div_le_iff₀ (by norm_num)]; linarith
  have hq1 : q < 1 := by linarith
  have h1q : 1 / 5 ≤ 1 - q := by linarith
  set ε : ℝ := δ / 15 with hε
  have hε0 : 0 < ε := by positivity
  -- Taylor degree
  have hP : ∀ᶠ n : ℕ in Filter.atTop, C * (4 / 5 : ℝ) ^ n < ε := by
    have hT := tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 4 / 5) (by norm_num)
    have := (tendsto_order.1 hT).2 (ε / C) (by positivity)
    filter_upwards [this] with n hn
    rw [lt_div_iff₀ hC0] at hn; linarith
  -- Gaussian cut
  have hY : ∀ᶠ Y : ℝ in Filter.atTop, 8 * Real.exp (-(Real.pi * g) * Y) / (Real.pi * g) < ε := by
    have hT : Filter.Tendsto (fun Y : ℝ => Real.exp (-(Real.pi * g) * Y)) Filter.atTop (nhds 0) := by
      have := Real.tendsto_exp_neg_atTop_nhds_zero.comp
        (Filter.tendsto_id.const_mul_atTop (by positivity : 0 < Real.pi * g))
      simpa [Function.comp_def, neg_mul] using this
    have := (tendsto_order.1 hT).2 (ε * (Real.pi * g) / 8) (by positivity)
    filter_upwards [this] with Y hY
    rw [div_lt_iff₀ (by positivity)]
    rw [lt_div_iff₀ (by norm_num)] at hY
    linarith
  obtain ⟨Y, hYY, hY0⟩ := (hY.and (Filter.eventually_ge_atTop 0)).exists
  -- Riemann degree
  set A : ℝ := (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
    Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 with hA
  obtain ⟨Nr, hNr⟩ := exists_nat_gt (A / (2 * ε))
  have hNr0 : 0 < Nr := by
    have : 0 ≤ A / (2 * ε) := by
      rw [hA]; positivity
    exact_mod_cast this.trans_lt hNr
  have hNr' : A / (2 * Nr) < ε := by
    have hNp : (0 : ℝ) < Nr := by exact_mod_cast hNr0
    rw [div_lt_iff₀ (by positivity)]
    rw [div_lt_iff₀ (by positivity)] at hNr
    linarith
  obtain ⟨n, hn, -⟩ := (hP.and (Filter.eventually_ge_atTop 0)).exists
  refine ⟨n, fun k => (k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
    iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ)), fun x hx0 hxw => ?_⟩
  have hU : 2 * (|u0 + β * 0| + 1 / 16) < Real.sqrt 2 / 2 := by
    have := sqrt_two_div_two_gt
    rw [mul_zero, add_zero]; linarith [abs_le.mp hu0]
  have hT := mordellMoment_taylor_x σ Y u0 β 0 w (1 / 16) Nr n hσ hY0 (by norm_num) hU hw
    (by linarith [mul_nonneg (abs_nonneg β) hw]) hNr0 x (by rw [sub_zero, abs_of_nonneg hx0]; exact hxw)
  have hsum : ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - 0) : ℝ)) : ℂ) ^ k •
        iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ) =
      ∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ))) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [smul_eq_mul, sub_zero]
    push_cast
    ring
  rw [hsum] at hT
  refine hT.trans ?_
  rw [div_le_iff₀ (by linarith)]
  have hpow : (|β| * w / (1 / 16)) ^ n ≤ (4 / 5) ^ n := pow_le_pow_left₀ hq0 hq4 n
  have : C * q ^ n ≤ C * (4 / 5) ^ n := mul_le_mul_of_nonneg_left hpow hC0.le
  have hsub : (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
      Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * Nr) < ε := by
    rw [← hA]; exact hNr'
  have hh : C * q ^ n + (8 * Real.exp (-(Real.pi * g) * Y) / (Real.pi * g) +
      A / (2 * Nr)) ≤ 3 * ε := by
    have := hn.le
    linarith [hYY]
  nlinarith [hh, h1q]

theorem mordellMoment_poly_all (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20) (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |u0 + β * x| ≤ 1 / 2) (hδ : 0 < δ) :
    ∃ (N : ℕ) (c : ℕ → ℂ), ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) - ∑ k ∈ range N, c k * (x : ℂ) ^ k‖ ≤ δ := by
  have h0 := abs_le.mp (hseg 0 le_rfl hw)
  simp only [mul_zero, add_zero] at h0
  have hs' : |β| * w < 1 / 16 := by linarith
  rcases le_or_gt (|u0|) (1 / 4) with hc | hc
  · exact mordellMoment_central_poly σ u0 β w δ hσ hw hc hs hδ
  rcases lt_or_gt_of_ne (show u0 ≠ 0 by rintro rfl; simp at hc; linarith) with hn | hp
  · have hlt : u0 < -1 / 4 := by
      rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
    refine mordellMoment_edge_poly σ u0 β w (1 / 16) (5 / 16) δ hσ hw (by norm_num)
      (by have := sqrt_two_div_two_gt; linarith) (by linarith) ?_ ?_ hs' hδ
    · intro x hx0 hxw; have := abs_le.mp (hseg x hx0 hxw); linarith
    · rw [abs_of_nonneg (by linarith)]; linarith
  · have hgt : 1 / 4 < u0 := by
      rcases abs_cases u0 with ⟨h, _⟩ | ⟨h, _⟩ <;> linarith
    have hux : ∀ x : ℝ, 0 ≤ x → x ≤ w → 0 ≤ 2 * (-u0 + -β * x) + 1 := by
      intro x hx0 hxw; have := abs_le.mp (hseg x hx0 hxw); linarith
    have ha : |-u0 + 1 / 2| + 1 / 16 ≤ 5 / 16 := by
      rw [abs_of_nonneg (by linarith)]; linarith
    obtain ⟨N, c, hc'⟩ := mordellMoment_edge_poly σ (-u0) (-β) w (1 / 16) (5 / 16) δ hσ hw
      (by norm_num) (by have := sqrt_two_div_two_gt; linarith) (by linarith) hux ha
      (by rwa [abs_neg]) hδ
    refine ⟨N, c, fun x hx0 hxw => ?_⟩
    have := hc' x hx0 hxw
    rwa [show (((-u0 + -β * x : ℝ)) : ℂ) = -(((u0 + β * x : ℝ)) : ℂ) by push_cast; ring,
      mordellMomentC_neg] at this

theorem mordellK_poly_exists (τ u0 β w δ : ℝ) (hτ : 0 < τ) (hw : 0 ≤ w)
    (hs : |β| * w ≤ 1 / 20) (hseg : ∀ x : ℝ, 0 ≤ x → x ≤ w → |u0 + β * x| ≤ 1 / 2) (hδ : 0 < δ) :
    ∃ (N : ℕ) (c : ℕ → ℂ), ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellK τ (u0 + β * x) - ∑ k ∈ range N, c k * (x : ℂ) ^ k‖ ≤ δ := by
  obtain ⟨N, c, hc⟩ := mordellMoment_poly_all (2 * τ) u0 β w δ (by linarith) hw hs hseg hδ
  refine ⟨N, fun k => (starRingEnd ℂ) (mordellTheta * c k), fun x hx0 hxw => ?_⟩
  have h1 := hc x hx0 hxw
  have hM := mordellMomentC_eq_conj_K τ (u0 + β * x)
  have hK : mordellK τ (u0 + β * x) = (starRingEnd ℂ) (mordellTheta *
      mordellMomentC (2 * τ) (((u0 + β * x : ℝ)) : ℂ)) := by
    have h2 : mordellTheta * mordellMomentC (2 * τ) (((u0 + β * x : ℝ)) : ℂ) =
        (starRingEnd ℂ) (mordellK τ (u0 + β * x)) := by
      have : mordellTheta * (starRingEnd ℂ) mordellTheta = 1 := by
        rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, norm_mordellTheta_one]; simp
      rw [hM, ← mul_assoc, this, one_mul]
    rw [h2, Complex.conj_conj]
  rw [hK]
  have hsum : ∑ k ∈ range N, (starRingEnd ℂ) (mordellTheta * c k) * (x : ℂ) ^ k =
      (starRingEnd ℂ) (mordellTheta * ∑ k ∈ range N, c k * (x : ℂ) ^ k) := by
    rw [Finset.mul_sum, map_sum]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [map_mul, map_pow, Complex.conj_ofReal]
    ring
  rw [hsum, ← map_sub, Complex.norm_conj, ← mul_sub, norm_mul, norm_mordellTheta_one, one_mul]
  exact h1

end ThreeTen
end DirichletDivisor
