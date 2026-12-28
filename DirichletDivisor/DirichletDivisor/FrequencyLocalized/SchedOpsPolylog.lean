import DirichletDivisor.FrequencyLocalized.FloorBBits
import DirichletDivisor.FrequencyLocalized.EdgeNodeQ

/-!
# The schedule op count is polynomial in `log(1/δ)`, `log(1/σ)`

With `D = lgu δ`, `S = lgu σ`, `W = D + S`: `oracleNodeTerms ≤ 2356 (12400 + 9D + S)^2`,
`edgeNodeTerms ≤ 2356 (50100 + 17 W)^2`, hence the per-node count
`nr ≤ 306280 (17 W + 50900)^4`, and `schedOps ≤ 2L(Wc (a (20 b + 64) + 10) + 10) + 10`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem lgu_le_of_inv (x : ℝ) (hx : 0 < x) (n : ℕ) (h : 1 / x ≤ 2 ^ n) : lgu x ≤ n := by
  have h1 : Real.logb 2 (1 / x) ≤ n := by
    rw [Real.logb_le_iff_le_rpow (by norm_num) (by positivity), Real.rpow_natCast]; exact h
  exact max_le (Nat.cast_nonneg _) h1

theorem logb_ge_one_nonneg (y : ℝ) (hy : 1 ≤ y) : 0 ≤ Real.logb 2 y := Real.logb_nonneg (by norm_num) hy

theorem oracleNodeTerms_poly (τ δ : ℝ) (hδ : 0 < δ) (hτ : 0 < 2 * τ) :
    (oracleNodeTerms τ δ : ℝ) ≤ 2356 * (12400 + 9 * lgu δ + lgu (2 * τ)) ^ 2 := by
  refine (oracleNodeTerms_le τ δ hδ).trans ?_
  have hD := lgu_nonneg δ
  have hS := lgu_nonneg (2 * τ)
  have hy := logb_c_div_le 768 δ (by norm_num) hδ
  have hy0 : 0 ≤ max 0 (Real.logb 2 (768 / δ)) := le_max_left _ _
  set y := max 0 (Real.logb 2 (768 / δ)) + 2 with hydef
  have hy1 : 1 ≤ 4 * y := by linarith
  have e : 4 * y / δ = (4 * y) * (1 / δ) := by ring
  have hO1 : max 0 (Real.logb 2 (4 * y / δ)) ≤ 12304 + 9 * lgu δ := by
    rw [e, Real.logb_mul (by positivity) (by positivity)]
    have h1 := logb_two_le_two_mul (4 * y) (by positivity)
    have h2 : Real.logb 2 (1 / δ) ≤ lgu δ := le_max_right _ _
    refine max_le (by linarith) ?_
    linarith
  have hS' : max 0 (Real.logb 2 (1 / (2 * τ))) = lgu (2 * τ) := rfl
  rw [hS']
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  apply pow_le_pow_left₀ (by positivity)
  linarith

theorem edgeNodeTerms_poly (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    (edgeNodeTerms σ δ : ℝ) ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 := by
  refine (edgeNodeTerms_le σ δ hδ hσ).trans ?_
  have hD := lgu_nonneg δ
  have hS := lgu_nonneg σ
  have hP := poleCn_le_w δ hδ
  have hE := nstar_le_w σ δ hσ hσ1 hδ
  have hP1 : (1 : ℝ) ≤ poleCn δ := poleCn_pos' δ
  have hE1 : (1 : ℝ) ≤ edgeNstar σ δ := by exact_mod_cast (show 1 ≤ edgeNstar σ δ from by
    unfold edgeNstar; omega)
  have key : ∀ q : ℝ, 1 ≤ q → max 0 (Real.logb 2 (1 / (δ / (8 * q)))) + 1 ≤ 16 * q + lgu δ + 1 := by
    intro q hq
    have e : 1 / (δ / (8 * q)) = 8 * q / δ := by field_simp
    rw [e]
    have := logb_c_div_le (8 * q) δ (by linarith) hδ
    linarith
  have k1 := key (poleCn δ) hP1
  have k2 := key (edgeNstar σ δ) hE1
  have hs : max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) = lgu σ := by
    unfold lgu; rw [show 2 * (σ / 2) = σ by ring]
  rw [hs]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  apply pow_le_pow_left₀
  · have hA : (0 : ℝ) ≤ max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1 := by
      have := le_max_left 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))); linarith
    have := le_max_left (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
      (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1)
    linarith
  · have hm : max (max 0 (Real.logb 2 (1 / (δ / (8 * (poleCn δ : ℝ))))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * (edgeNstar σ δ : ℝ))))) + 1) ≤ 16 * (lgu δ + lgu σ) + 50000 + lgu δ + 1 := by
      apply max_le
      · have := k1; nlinarith
      · have := k2; nlinarith
    linarith

end ThreeTen
end DirichletDivisor
