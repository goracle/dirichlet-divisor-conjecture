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

end ThreeTen
end DirichletDivisor
