module

public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53Approx

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit bound on the endpoint weight (WP C9, part 4)

`cubicEndpointsApprox_error` bounds the endpoint part of `∫ F · cubicEMMain` by
`η · cubicEndpointsWeight K j M c`.  Here the weight is bounded by an explicit closed expression, and
then by a polynomial in `M + j` when `|c| K² ≤ 1` (Hiary's range `0 ≤ c ≤ L⁻²`, with `K ≤ L`).

* `emEndpointWeight_le`: `∑_l ‖P_{m,l}(y)‖ ≤ (m+1) · ∏_{i<m} (2π(1+3|c|K²) + (2i+j)/K)` on `[0, K]`;
* `cubicEndpointsWeight_le`: the full weight `≤ 1 + ∑_{s} |B_{2s}/(2s)!| · 4s · ∏`;
* `cubicPXProd_le_pow`: under `|c| K² ≤ 1` and `K ≥ 1`, the product is `≤ (32 + 4M + j)^{2M}`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial Finset
open scoped Nat

/-- The product bound of `cubicPX_cubW_le`. -/
noncomputable def cubicPXProd (K j : ℕ) (c : ℝ) (m : ℕ) : ℝ :=
  ∏ i ∈ range m, (2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) + (2 * i + j) / (K : ℝ))

theorem cubicPXProd_nonneg (K j : ℕ) (c : ℝ) (m : ℕ) : 0 ≤ cubicPXProd K j c m :=
  Finset.prod_nonneg fun i _ => by positivity

/-- **One endpoint weight.**  For `y ∈ [0, K]`. -/
theorem emEndpointWeight_le (K j m : ℕ) (hK : 0 < K) (c y : ℝ) (hy0 : 0 ≤ y) (hyK : y ≤ K) :
    emEndpointWeight K j m c y ≤ ((m : ℝ) + 1) * cubicPXProd K j c m := by
  have hκ : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have hnorm : ‖((y : ℝ) : ℂ)‖ ≤ (K : ℝ) := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hy0]; exact hyK
  unfold emEndpointWeight
  calc ∑ l ∈ range (m + 1), ‖(cubicPX K j c m l).eval ((y : ℂ))‖
      ≤ ∑ _l ∈ range (m + 1), cubicPXProd K j c m := by
        refine Finset.sum_le_sum fun l _ => ?_
        exact (cubW_eval_le hκ hnorm (cubicPX_natDegree_le K j c m l)).trans
          (cubicPX_cubW_le K j hK c m l)
    _ = ((m : ℝ) + 1) * cubicPXProd K j c m := by
        rw [Finset.sum_const, Finset.card_range]; simp

/-- **The total endpoint weight, explicitly.** -/
theorem cubicEndpointsWeight_le (K j M : ℕ) (hK : 0 < K) (c : ℝ) :
    cubicEndpointsWeight K j M c ≤
      1 + ∑ s ∈ Ico 1 M, |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
        (4 * (s : ℝ)) * cubicPXProd K j c (2 * s - 1) := by
  have hK0 : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h0 : (2 : ℝ)⁻¹ * ‖((0 : ℂ)) ^ j‖ + (2 : ℝ)⁻¹ ≤ 1 := by
    have : ‖((0 : ℂ)) ^ j‖ ≤ 1 := by
      rcases Nat.eq_zero_or_pos j with rfl | hj
      · simp
      · simp [zero_pow hj.ne']
    linarith
  unfold cubicEndpointsWeight
  have hsum : ∑ s ∈ Ico 1 M, |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
        (emEndpointWeight K j (2 * s - 1) c (K : ℝ) + emEndpointWeight K j (2 * s - 1) c 0)
      ≤ ∑ s ∈ Ico 1 M, |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
        (4 * (s : ℝ)) * cubicPXProd K j c (2 * s - 1) := by
    refine Finset.sum_le_sum fun s hs => ?_
    have hs1 : 1 ≤ s := (Finset.mem_Ico.mp hs).1
    have hm : (((2 * s - 1 : ℕ) : ℝ) + 1) = 2 * (s : ℝ) := by
      have : ((2 * s - 1 : ℕ) : ℝ) = 2 * (s : ℝ) - 1 := by
        rw [Nat.cast_sub (by omega)]; push_cast; ring
      rw [this]; ring
    have e1 := emEndpointWeight_le K j (2 * s - 1) hK c (K : ℝ) hK0 le_rfl
    have e2 := emEndpointWeight_le K j (2 * s - 1) hK c 0 le_rfl hK0
    rw [hm] at e1 e2
    have hb := abs_nonneg ((_root_.bernoulli (2 * s) / (2 * s)! : ℝ))
    calc _ ≤ |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
          (2 * (s : ℝ) * cubicPXProd K j c (2 * s - 1)
            + 2 * (s : ℝ) * cubicPXProd K j c (2 * s - 1)) :=
          mul_le_mul_of_nonneg_left (add_le_add e1 e2) hb
      _ = _ := by ring
  linarith

/-- Under `|c| K² ≤ 1`, `1 ≤ K`, `i < 2M`, each factor of the product is `≤ 32 + 4M + j`. -/
theorem cubicPXProd_le_pow (K j M : ℕ) (hK : 1 ≤ K) (c : ℝ) (hc : |c| * (K : ℝ) ^ 2 ≤ 1)
    (m : ℕ) (hm : m ≤ 2 * M) :
    cubicPXProd K j c m ≤ ((32 : ℝ) + 4 * M + j) ^ m := by
  have hK1 : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hKpos : (0 : ℝ) < K := by linarith
  unfold cubicPXProd
  calc ∏ i ∈ range m, (2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) + (2 * i + j) / (K : ℝ))
      ≤ ∏ _i ∈ range m, ((32 : ℝ) + 4 * M + j) := by
        refine Finset.prod_le_prod₀ (fun i _ => by positivity) fun i hi => ?_
        have hi' : i < m := Finset.mem_range.mp hi
        have hi2 : (i : ℝ) ≤ 2 * M := by exact_mod_cast (by omega : i ≤ 2 * M)
        have hA : 2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) ≤ 2 * Real.pi * 4 := by
          have : 3 * |c| * (K : ℝ) ^ 2 ≤ 3 := by nlinarith [abs_nonneg c]
          have hp := Real.pi_pos.le
          nlinarith
        have hB : (2 * (i : ℝ) + j) / (K : ℝ) ≤ 4 * M + j := by
          rw [div_le_iff₀ hKpos]
          have hj : (0 : ℝ) ≤ j := Nat.cast_nonneg j
          have hM : (0 : ℝ) ≤ M := Nat.cast_nonneg M
          nlinarith
        have hpi := Real.pi_lt_four
        nlinarith
    _ = ((32 : ℝ) + 4 * M + j) ^ m := by rw [Finset.prod_const, Finset.card_range]

end ThreeTen
end DirichletDivisor
