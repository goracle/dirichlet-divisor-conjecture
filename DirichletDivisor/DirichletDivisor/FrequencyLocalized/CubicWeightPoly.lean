module

public import DirichletDivisor.FrequencyLocalized.QuadWeightedEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Polynomial approximation of the pole weights `1/(τ - k)` (Hiary Lemma 5.3, far part; WP C5)

The Lemma 5.3 reduction produces weights with a pole, `1/(τ - k)`.  Around a centre `k₀` with
`‖(k - k₀)/(τ - k₀)‖ ≤ ρ < 1` the geometric series gives an explicit polynomial approximation with
the exact tail bound `ρ^J / ((1-ρ) ‖τ - k₀‖)`, and the polynomial can be rewritten in powers of
`k/K` (the monomials the moment evaluator consumes) with explicit coefficients
`polyCoeff`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem geom_inv_tail (u : ℂ) (J : ℕ) {ρ : ℝ} (hρ : ρ < 1) (hu : ‖u‖ ≤ ρ) :
    ‖1 / (1 - u) - ∑ j ∈ range J, u ^ j‖ ≤ ρ ^ J / (1 - ρ) := by
  have hu1 : ‖u‖ < 1 := lt_of_le_of_lt hu hρ
  have h1 : (1 : ℂ) - u ≠ 0 := by
    intro h
    have : u = 1 := by linear_combination -h
    rw [this, norm_one] at hu1
    exact lt_irrefl _ hu1
  have h2 : u - 1 ≠ 0 := by
    intro h
    exact h1 (by linear_combination -h)
  have hu_ne : u ≠ 1 := fun h => h1 (by rw [h]; ring)
  have hgeom : ∑ j ∈ range J, u ^ j = (u ^ J - 1) / (u - 1) := geom_sum_eq hu_ne J
  have hdiff : 1 / (1 - u) - ∑ j ∈ range J, u ^ j = u ^ J / (1 - u) := by
    rw [hgeom]
    field_simp
    ring
  rw [hdiff, norm_div, norm_pow]
  have hρ0 : 0 ≤ ρ := (norm_nonneg _).trans hu
  have hlow : 1 - ρ ≤ ‖(1 : ℂ) - u‖ := by
    have := norm_sub_norm_le (1 : ℂ) u
    rw [norm_one] at this
    linarith
  have hpos : 0 < 1 - ρ := by linarith
  calc ‖u‖ ^ J / ‖(1 : ℂ) - u‖ ≤ ‖u‖ ^ J / (1 - ρ) :=
        div_le_div_of_nonneg_left (by positivity) hpos hlow
    _ ≤ ρ ^ J / (1 - ρ) :=
        div_le_div_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) hu J) hpos.le

/-- **Geometric-series approximation of the pole weight** `1/(τ - k)` about `k₀`. -/
theorem inv_pole_poly_approx (τ k₀ k : ℂ) (hτ : τ ≠ k₀) {ρ : ℝ} (hρ : ρ < 1)
    (hk : ‖(k - k₀) / (τ - k₀)‖ ≤ ρ) (J : ℕ) :
    ‖1 / (τ - k) - ∑ j ∈ range J, (k - k₀) ^ j / (τ - k₀) ^ (j + 1)‖ ≤
      ρ ^ J / ((1 - ρ) * ‖τ - k₀‖) := by
  have hd : τ - k₀ ≠ 0 := sub_ne_zero.mpr hτ
  set u : ℂ := (k - k₀) / (τ - k₀) with hu
  have hτk : τ - k = (τ - k₀) * (1 - u) := by
    rw [hu]
    field_simp
    ring
  have hsum : ∑ j ∈ range J, (k - k₀) ^ j / (τ - k₀) ^ (j + 1) =
      (1 / (τ - k₀)) * ∑ j ∈ range J, u ^ j := by
    rw [Finset.mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [hu, div_pow]
    field_simp
    ring
  have hmain : 1 / (τ - k) - ∑ j ∈ range J, (k - k₀) ^ j / (τ - k₀) ^ (j + 1) =
      (1 / (τ - k₀)) * (1 / (1 - u) - ∑ j ∈ range J, u ^ j) := by
    rw [hsum, hτk]
    simp only [one_div, mul_inv]
    ring
  rw [hmain, norm_mul, norm_div, norm_one]
  have hnd : 0 < ‖τ - k₀‖ := norm_pos_iff.mpr hd
  have htail := geom_inv_tail u J hρ hk
  have hρ0 : 0 ≤ ρ := (norm_nonneg _).trans hk
  calc 1 / ‖τ - k₀‖ * ‖1 / (1 - u) - ∑ j ∈ range J, u ^ j‖
      ≤ 1 / ‖τ - k₀‖ * (ρ ^ J / (1 - ρ)) :=
        mul_le_mul_of_nonneg_left htail (by positivity)
    _ = ρ ^ J / ((1 - ρ) * ‖τ - k₀‖) := by
      field_simp

/-- Coefficients of `∑_{j<J} (k - k₀)^j / (τ-k₀)^{j+1}` in the monomials `(k/K)^m`. -/
noncomputable def polyCoeff (K J : ℕ) (τ k₀ : ℂ) (m : ℕ) : ℂ :=
  ∑ j ∈ range J, if m ≤ j then
    ((K : ℂ) ^ m * (j.choose m : ℂ) * (-k₀) ^ (j - m)) / (τ - k₀) ^ (j + 1) else 0

theorem pow_sub_expand (K : ℂ) (hK : K ≠ 0) (k k₀ : ℂ) (j J : ℕ) (hj : j < J) :
    (k - k₀) ^ j = ∑ m ∈ range J,
      (if m ≤ j then K ^ m * (j.choose m : ℂ) * (-k₀) ^ (j - m) else 0) * (k / K) ^ m := by
  simp_rw [ite_mul, zero_mul]
  rw [← Finset.sum_filter]
  have hf : (range J).filter (fun m => m ≤ j) = range (j + 1) := by
    ext m
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  rw [hf, sub_eq_add_neg, add_pow]
  refine sum_congr rfl fun m _ => ?_
  rw [div_pow]
  field_simp

/-- The geometric partial sum is exactly the polynomial `∑_m polyCoeff m (k/K)^m`. -/
theorem geom_partial_eq_poly (K J : ℕ) (hK : (K : ℂ) ≠ 0) (τ k₀ k : ℂ) :
    ∑ j ∈ range J, (k - k₀) ^ j / (τ - k₀) ^ (j + 1) =
      ∑ m ∈ range J, polyCoeff K J τ k₀ m * (k / (K : ℂ)) ^ m := by
  have h1 : ∀ j ∈ range J, (k - k₀) ^ j / (τ - k₀) ^ (j + 1) =
      ∑ m ∈ range J, (if m ≤ j then
        ((K : ℂ) ^ m * (j.choose m : ℂ) * (-k₀) ^ (j - m)) / (τ - k₀) ^ (j + 1) else 0) *
          (k / (K : ℂ)) ^ m := by
    intro j hj
    rw [pow_sub_expand (K : ℂ) hK k k₀ j J (mem_range.mp hj), Finset.sum_div]
    refine sum_congr rfl fun m _ => ?_
    split_ifs <;> ring
  rw [sum_congr rfl h1, Finset.sum_comm]
  refine sum_congr rfl fun m _ => ?_
  unfold polyCoeff
  rw [Finset.sum_mul]

end ThreeTen
end DirichletDivisor
