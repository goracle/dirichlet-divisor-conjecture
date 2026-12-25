module

public import DirichletDivisor.FrequencyLocalized.MordellPhase2OuterRe
public import DirichletDivisor.FrequencyLocalized.MordellKLink
public import DirichletDivisor.FrequencyLocalized.MordellPhase2Final
public import DirichletDivisor.FrequencyLocalized.ChebSampleL1

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 2 outer integral with the concrete evaluator `mordellKApprox`

Oracle values `v_j = conj θ · conj(mordellKApprox τ (a+αw x_j) …)` with the log-size parameters of
`mordellK_params` have node error `2^{-p}`.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem mordellOracleVals_node_err_re (τ a w α : ℝ) (p L n : ℕ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hα : 0 ≤ α) (hw : 0 < w) (hU : 2 * (|a| * (Real.sqrt 2 / 2) + 9 / 8 * (α * w)) < Real.sqrt 2 / 2)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) :
    ∀ j < n, ‖mordellOracleVals τ a w α p L n j -
        mordellSampleFn (2 * τ) a (α * w) ((chebNode n j : ℝ) : ℂ)‖ ≤ (1 / 2 : ℝ) ^ p := by
  intro j _
  have hx := chebNode_mem n j
  have hαw : 0 ≤ α * w := mul_nonneg hα hw.le
  have hnode : α * w * chebNode n j ≤ α * w := by nlinarith [hx.2]
  have hnode0 : 0 ≤ α * w * chebNode n j := mul_nonneg hαw hx.1
  have hs : Real.sqrt 2 < 2 := by
    rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have hb : |a| + α * w < 1 / 2 := by
    have h2 : (|a| + α * w) * (Real.sqrt 2 / 2) < 1 / 2 * (Real.sqrt 2 / 2) := by
      have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      nlinarith [abs_nonneg a, Real.sqrt_nonneg 2, mul_nonneg hαw (Real.sqrt_nonneg 2)]
    exact lt_of_mul_lt_mul_right h2 (by positivity)
  have e : mordellSampleFn (2 * τ) a (α * w) ((chebNode n j : ℝ) : ℂ) =
      mordellMomentC (2 * τ) ((a + α * w * chebNode n j : ℝ) : ℂ) := by
    unfold mordellSampleFn
    congr 1
    push_cast
    ring
  rw [e]
  exact norm_oracle_sub_moment_params τ _ hτ hτ4 (by linarith [neg_abs_le a])
    (by linarith [le_abs_self a]) p L hL

/-- **Phase 2 outer integral from the explicit evaluator.** Error
`(12(8/c)2^{-n} + 2n 2^{-p}) w K^{j+1}` against `∑ p_r quadPowInt`. -/
theorem mordell_outer_evaluator_glue_re (τ a w α η β θ c K : ℝ) (n p L : ℕ) (hn : 0 < n)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hα : 0 ≤ α) (hw : 0 < w) (hβ : β ≠ 0) (hK : 0 ≤ K)
    (hU : 2 * (|a| * (Real.sqrt 2 / 2) + 9 / 8 * (α * w)) < Real.sqrt 2 / 2) (hL : 1 ≤ 2 ^ L * (2 * τ)) (j : ℕ) :
    ‖(∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..w, mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) *
          quadPhase (α - θ * y) β (x : ℂ)) -
      ∑ r ∈ range ((∑ k ∈ range n,
          C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).coeff r /
          (w : ℂ) ^ r * quadPowInt η α β θ c w K r j‖ ≤
      (12 * (8 / mordellDecayRate (|a| * (Real.sqrt 2 / 2) + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n +
        2 * n * (1 / 2 : ℝ) ^ p) * w * K ^ (j + 1) :=
  mordell_outer_oracle_glue_re (2 * τ) a w α η β θ c K n hn (by linarith) hα hw hβ hK hU _ _
    (mordellOracleVals_node_err_re τ a w α p L n hτ hτ4 hα hw hU hL) j

end ThreeTen
end DirichletDivisor
