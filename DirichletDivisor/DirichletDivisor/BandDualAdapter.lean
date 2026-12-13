import DirichletDivisor.BandWeight
import DirichletDivisor.DualBandTail

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Adapter: the band kernel has the decay needed by the dual tail bounds

Combines `bandKernel_abs_le` with `dual_plus_tail` / `dual_minus_tail` and the Poisson identity
`poisson_bandWeight`, to bound a smoothly weighted band cosine sum by its central dual term plus
exponentially small tails. -/

noncomputable def bandK : ℝ := (3 / 8) * 2 ^ 20

noncomputable def bandC : ℝ := 2 * Real.sqrt (2 / 3)

theorem bandK_nonneg : 0 ≤ bandK := by unfold bandK; positivity

theorem bandC_pos : 0 < bandC := by
  unfold bandC
  have : 0 < Real.sqrt (2 / 3) := Real.sqrt_pos.2 (by norm_num)
  linarith

theorem bandKernel_decay (ξ : ℝ) :
    |bandKernel ξ| ≤ bandK * Real.exp (-(bandC * Real.sqrt |ξ|)) := by
  have h := bandKernel_abs_le ξ
  have habs : |2 * ξ / 3| = 2 / 3 * |ξ| := by
    rw [abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
      abs_of_pos (by norm_num : (0 : ℝ) < 3)]
    ring
  have hs : Real.sqrt |2 * ξ / 3| = Real.sqrt (2 / 3) * Real.sqrt |ξ| := by
    rw [habs]
    exact Real.sqrt_mul (by norm_num) _
  have e : -(2 * Real.sqrt |2 * ξ / 3|) = -(bandC * Real.sqrt |ξ|) := by
    rw [hs]
    unfold bandC
    ring
  rw [e] at h
  calc |bandKernel ξ| ≤ _ := h
    _ = bandK * Real.exp (-(bandC * Real.sqrt |ξ|)) := by unfold bandK; ring

/-- Smoothly weighted band cosine sum, minus the central dual term, is exponentially small:
for `0 ≤ x ≤ 1/2` and `T ≥ 1`. -/
theorem bandWeight_cos_sum_sub_central_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ 2 * T / 3) (hMT : 2 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x)
    (hx1 : x ≤ 1 / 2) :
    |∑ n ∈ Finset.Ioc m M, bandWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * bandKernel (T * x)| ≤
      T⁻¹ * (bandK * (Real.exp (-((bandC / 2) * Real.sqrt T)) * (1 + 768 / bandC ^ 4)))
      + T⁻¹ * (2 * bandK * (Real.exp (-(bandC * Real.sqrt (T * x)))
          + Real.exp (-((bandC / 2) * Real.sqrt (T / 2))) * (1 + 768 / bandC ^ 4))) := by
  have hT0 : 0 < T := by linarith
  have hS := poisson_bandWeight T hT0 m M hm1 hmT hMT x
  have hlim := hS.tendsto_sum_nat
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  refine le_of_tendsto' hlim.abs (fun n => ?_)
  have hplus := dual_plus_tail bandK bandC T x bandKernel bandKernel_decay bandK_nonneg
    bandC_pos hT hx0 n
  have hminus := dual_minus_tail bandK bandC T x bandKernel bandKernel_decay bandK_nonneg
    bandC_pos hT 0 (by simpa [abs_of_nonneg hx0] using hx1) n
  simp only [Int.cast_zero, sub_zero, abs_of_nonneg hx0] at hminus
  calc |∑ k ∈ Finset.range n,
        (T⁻¹ * bandKernel (T * (x + ((k : ℝ) + 1))) + T⁻¹ * bandKernel (T * (x - ((k : ℝ) + 1))))|
      ≤ ∑ k ∈ Finset.range n,
        |T⁻¹ * bandKernel (T * (x + ((k : ℝ) + 1))) + T⁻¹ * bandKernel (T * (x - ((k : ℝ) + 1)))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ Finset.range n,
        (T⁻¹ * |bandKernel (T * (x + ((k : ℝ) + 1)))| +
          T⁻¹ * |bandKernel (T * (x - ((k : ℝ) + 1)))|) := by
        apply Finset.sum_le_sum
        intro k _
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_nonneg hTinv]
    _ = T⁻¹ * ∑ k ∈ Finset.range n, |bandKernel (T * (x + ((k : ℝ) + 1)))| +
        T⁻¹ * ∑ k ∈ Finset.range n, |bandKernel (T * (x - ((k : ℝ) + 1)))| := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left hplus hTinv)
        (mul_le_mul_of_nonneg_left hminus hTinv)

end ThreeTen
end DirichletDivisor
