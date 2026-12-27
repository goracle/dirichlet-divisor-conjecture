module

public import DirichletDivisor.FrequencyLocalized.MordellHalfEPoly

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell moment near `u = -1/2` is uniformly polynomial in `x` (WP2 edge band)

For `u = u0 + βx` with `x ∈ [0,w]`, `β ≥ 0`, `u0 ≥ -1/2`, `βw < ρ`, `|u0+1/2| + ρ ≤ r < √2/4`:
`M₀(σ,u) = peeled + 2E` with `peeled` Taylor-expandable (`mordellPeeled_taylor_x`) and `E` uniformly
polynomial (`mordellHalfE_poly_exists`); hence `M₀(σ, u0+βx)` is within any `δ` of a polynomial in `x`.
-/

open Complex MeasureTheory Finset

namespace DirichletDivisor
namespace ThreeTen

theorem expTail_anti {n N : ℕ} (hnN : n ≤ N) (t : ℝ) (ht : 0 ≤ t) :
    Real.exp t - ∑ m ∈ range N, t ^ m / m.factorial ≤
      Real.exp t - ∑ m ∈ range n, t ^ m / m.factorial := by
  have : ∑ m ∈ range n, t ^ m / m.factorial ≤ ∑ m ∈ range N, t ^ m / m.factorial :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hnN)
      (fun i _ _ => by positivity)
  linarith

theorem mordellMoment_edge_poly (σ u0 β w ρ r δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hρ : 0 < ρ) (hr : 2 * r < Real.sqrt 2 / 2) (hu0 : 0 ≤ 2 * u0 + 1)
    (hux : ∀ x : ℝ, 0 ≤ x → x ≤ w → 0 ≤ 2 * (u0 + β * x) + 1)
    (ha : |u0 + 1 / 2| + ρ ≤ r) (hs : |β| * w < ρ) (hδ : 0 < δ) :
    ∃ (N : ℕ) (c : ℕ → ℂ), ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) - ∑ k ∈ range N, c k * (x : ℂ) ^ k‖ ≤ δ := by
  set C : ℝ := 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) with hC
  have hC0 : 0 < C := by
    have : 0 < Real.sqrt 2 / 2 - 2 * r := by linarith
    positivity
  set q : ℝ := |β| * w / ρ with hq
  have hq0 : 0 ≤ q := by positivity
  have hq1 : q < 1 := by rw [hq, div_lt_one hρ]; exact hs
  -- Taylor degree for the peeled part
  have hP : ∀ᶠ n : ℕ in Filter.atTop, C * q ^ n / (1 - q) < δ / 2 := by
    have hT := tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1
    have h1 : ∀ᶠ n : ℕ in Filter.atTop, q ^ n < δ / 2 * (1 - q) / C := by
      refine (tendsto_order.1 hT).2 _ (by have := sub_pos.2 hq1; positivity)
    filter_upwards [h1] with n hn
    rw [div_lt_iff₀ (sub_pos.2 hq1)]
    have := (lt_div_iff₀ hC0).1 hn
    nlinarith
  -- Gaussian cut and exponential degree for E
  obtain ⟨Y, hY0, hY⟩ := gaussTail_small σ (δ / 8) hσ (by positivity)
  have hYY := hY Y le_rfl
  have hE : ∀ᶠ n : ℕ in Filter.atTop, Real.exp (2 * Real.pi * |β| * w * Y) -
      ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial < δ / (8 * (Y + 1)) :=
    (tendsto_order.1 (expTail_tendsto (2 * Real.pi * |β| * w * Y))).2 _ (by positivity)
  obtain ⟨N, hN⟩ := (hP.and hE).exists_forall_of_atTop
  refine ⟨N, fun k => (k.factorial : ℂ)⁻¹ • ((β : ℂ) ^ k •
      iteratedDeriv k (mordellPeeledC σ) (((u0 : ℝ)) : ℂ)) +
      2 * edgeCoef σ u0 β Y k, fun x hx0 hxw => ?_⟩
  obtain ⟨hNP, hNE⟩ := hN N le_rfl
  have hmem : ‖(((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ)‖ ≤ r := by
    have : (((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ) = (((u0 + 1 / 2 + β * x : ℝ)) : ℂ) := by
      push_cast; ring
    rw [this, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    have : |β * x| ≤ |β| * w := by
      rw [abs_mul, abs_of_nonneg hx0]; exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)
    linarith
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr _ hmem
  have hTay := mordellPeeled_taylor_x σ u0 β 0 w ρ r N hσ hρ hr (by simpa using ha) hw
    hs x (by rw [sub_zero, abs_of_nonneg hx0]; exact hxw)
  have hEp := mordellHalfE_poly_approx σ u0 β w Y N hσ hw hY0 hu0 x hx0 hxw (hux x hx0 hxw)
  have hE2 : gaussTail σ Y + Y * (Real.exp (2 * Real.pi * |β| * w * Y) -
      ∑ m ∈ range N, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) ≤ δ / 4 := by
    have h2 : Y * (Real.exp (2 * Real.pi * |β| * w * Y) -
        ∑ m ∈ range N, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) ≤ δ / 8 := by
      calc _ ≤ Y * (δ / (8 * (Y + 1))) := mul_le_mul_of_nonneg_left hNE.le hY0
        _ ≤ (Y + 1) * (δ / (8 * (Y + 1))) :=
            mul_le_mul_of_nonneg_right (by linarith) (by positivity)
        _ = δ / 8 := by field_simp
    linarith
  have hpolyP : ∑ k ∈ range N, ((k.factorial : ℂ))⁻¹ • (((β * (x - 0) : ℝ)) : ℂ) ^ k •
        iteratedDeriv k (mordellPeeledC σ) (((u0 + β * 0 : ℝ)) : ℂ) =
      ∑ k ∈ range N, (k.factorial : ℂ)⁻¹ • ((β : ℂ) ^ k •
        iteratedDeriv k (mordellPeeledC σ) (((u0 : ℝ)) : ℂ)) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [mul_zero, add_zero, sub_zero, Complex.ofReal_mul, mul_pow, smul_eq_mul]
    ring
  rw [hpolyP] at hTay
  rw [hsplit]
  have hdist : (∑ k ∈ range N, ((k.factorial : ℂ)⁻¹ • ((β : ℂ) ^ k •
        iteratedDeriv k (mordellPeeledC σ) (((u0 : ℝ)) : ℂ)) + 2 * edgeCoef σ u0 β Y k) * (x : ℂ) ^ k) =
      (∑ k ∈ range N, (k.factorial : ℂ)⁻¹ • ((β : ℂ) ^ k •
        iteratedDeriv k (mordellPeeledC σ) (((u0 : ℝ)) : ℂ)) * (x : ℂ) ^ k) +
      2 * ∑ k ∈ range N, edgeCoef σ u0 β Y k * (x : ℂ) ^ k := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  rw [hdist]
  calc _ = ‖((mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range N, (k.factorial : ℂ)⁻¹ • ((β : ℂ) ^ k •
          iteratedDeriv k (mordellPeeledC σ) (((u0 : ℝ)) : ℂ)) * (x : ℂ) ^ k)) +
        2 * (mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
          ∑ k ∈ range N, edgeCoef σ u0 β Y k * (x : ℂ) ^ k)‖ := by congr 1; ring
    _ ≤ ‖mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range N, (k.factorial : ℂ)⁻¹ • ((β : ℂ) ^ k •
          iteratedDeriv k (mordellPeeledC σ) (((u0 : ℝ)) : ℂ)) * (x : ℂ) ^ k‖ +
        2 * ‖mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
          ∑ k ∈ range N, edgeCoef σ u0 β Y k * (x : ℂ) ^ k‖ := by
        refine (norm_add_le _ _).trans ?_
        rw [norm_mul]; simp
    _ ≤ δ / 2 + 2 * (δ / 4) := by
        have hb : (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (|β| * w / ρ) ^ N /
            (1 - |β| * w / ρ) = C * q ^ N / (1 - q) := rfl
        refine add_le_add (hTay.trans ((le_of_eq hb).trans hNP.le)) ?_
        exact mul_le_mul_of_nonneg_left (hEp.trans hE2) (by norm_num)
    _ = δ := by ring

end ThreeTen
end DirichletDivisor
