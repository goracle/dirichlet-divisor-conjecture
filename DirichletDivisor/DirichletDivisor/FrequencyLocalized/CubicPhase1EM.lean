module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Boundary
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Recursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Euler–Maclaurin step for the pieces `S₁, S₃, S₄` with a general quadratic factor `G`

`cubic_integral_EM_split` is stated for `G x = F(K+1; a, b; x)`.  The pieces of (4.7) carry
`G_i(y) = F(a₀ + α_i y/…)`, so we restate it for any continuous `G` bounded by `B` on `[-3/4, 3/4]`:
`‖K^{-j} S(G, K+1, j, c, u, v) − ∫ G · cubicEMMain‖ ≤ B ε |v − u|`.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem cubicS_EM_split (G : ℝ → ℂ) (hG : Continuous G) (B : ℝ)
    (hB : ∀ x : ℝ, |x| ≤ 3 / 4 → ‖G x‖ ≤ B) (K j : ℕ) (hK : 4 ≤ K) (c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) {u v : ℝ} (hu : |u| ≤ 3 / 4) (hv : |v| ≤ 3 / 4)
    (hEMint : IntervalIntegrable (fun x : ℝ => G x * cubicEMMain K j M x c)
      MeasureTheory.volume u v) :
    ‖((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c u v -
        ∫ x in u..v, G x * cubicEMMain K j M x c‖ ≤ B * ε * |v - u| := by
  have hQc : Continuous fun x : ℝ => cubicSumW (K + 1) j x 0 c := cubicSumW_continuous (K + 1) j c
  have hint1 : IntervalIntegrable
      (fun x : ℝ => ((K : ℂ) ^ j)⁻¹ * (G x * cubicSumW (K + 1) j x 0 c))
      MeasureTheory.volume u v :=
    (continuous_const.mul (hG.mul hQc)).intervalIntegrable _ _
  have hS : cubicS G (K + 1) j c u v = ∫ x in u..v, G x * cubicSumW (K + 1) j x 0 c := by
    unfold cubicS
    congr 1; funext x; rw [cubicQ_eq_cubicSumW]
  have e : ∀ x : ℝ, G x * (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c) =
      ((K : ℂ) ^ j)⁻¹ * (G x * cubicSumW (K + 1) j x 0 c) - G x * cubicEMMain K j M x c :=
    fun x => by ring
  have heq : ((K : ℂ) ^ j)⁻¹ * cubicS G (K + 1) j c u v -
        ∫ x in u..v, G x * cubicEMMain K j M x c =
      ∫ x in u..v, G x * (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c) := by
    simp_rw [e]
    rw [intervalIntegral.integral_sub hint1 hEMint, intervalIntegral.integral_const_mul, hS]
  rw [heq]
  refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx' => ?_)
  have hxabs : |x| ≤ 3 / 4 := by
    obtain ⟨hu1, hu2⟩ := abs_le.mp hu
    obtain ⟨hv1, hv2⟩ := abs_le.mp hv
    rw [Set.mem_uIoc] at hx'
    rw [abs_le]
    rcases hx' with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> constructor <;> linarith
  have hD := cubicSumW_EM_approx K j hK x c hxabs hc hε0 hε1 hM1 hM hΛ
  show ‖G x * (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c)‖ ≤ _
  rw [norm_mul]
  exact mul_le_mul (hB x hxabs) hD.le (norm_nonneg _) ((norm_nonneg _).trans (hB x hxabs))

end ThreeTen
end DirichletDivisor
