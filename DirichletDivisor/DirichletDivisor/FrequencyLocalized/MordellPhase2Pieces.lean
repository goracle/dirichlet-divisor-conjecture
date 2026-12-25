module

public import DirichletDivisor.FrequencyLocalized.QuadOuterPieces
public import DirichletDivisor.FrequencyLocalized.MordellPhase2FinalRe

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 2, middle band: `N` pieces with the explicit Mordell evaluator

For `u = a + α_m x` on `[0, Nh]`, piece `i` is centred at `a_i = a + α_m i h`.  If every piece lies in
the middle band (`|a_i|/√2 + 9/8 α_m h ≤ R₀ < √2/4`), the outer integral with weight `M₀(2τ, u)` is
within `N (12 (8/c₀) 2^{-n} + 2n 2^{-p}) h K^{j+1}` of the sum of per-piece `quadPowInt` combinations,
`c₀ = π(√2/2 - 2R₀)`.
-/

open Complex MeasureTheory intervalIntegral Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem mordell_outer_pieces_middle (τ a αm h η α β θ c K R₀ : ℝ) (n p L N : ℕ) (hn : 0 < n)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hαm : 0 ≤ αm) (hh : 0 < h) (hβ : β ≠ 0) (hK : 0 ≤ K)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (hR0 : 2 * R₀ < Real.sqrt 2 / 2)
    (hR : ∀ i < N, |a + αm * (i * h)| * (Real.sqrt 2 / 2) + 9 / 8 * (αm * h) ≤ R₀) (j : ℕ) :
    ‖(∫ y in (0 : ℝ)..K, (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)))) *
        ∫ x in (0 : ℝ)..(N * h), mordellMomentC (2 * τ) ((a + αm * x : ℝ) : ℂ) *
          quadPhase (α - θ * y) β (x : ℂ)) -
      ∑ i ∈ Finset.range N,
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ)) *
          ∑ r ∈ Finset.range ((∑ k ∈ range n, C (chebSampleV n
              (mordellOracleVals τ (a + αm * (i * h)) h αm p L n) k) * chebP k).natDegree + 1),
            ((∑ k ∈ range n, C (chebSampleV n
              (mordellOracleVals τ (a + αm * (i * h)) h αm p L n) k) * chebP k).coeff r /
                (h : ℂ) ^ r) *
              quadPowInt (η - θ * (i * h)) (α - 2 * β * (i * h)) β θ c h K r j‖ ≤
      N * ((12 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * R₀))) * (1 / 2 : ℝ) ^ n +
        2 * n * (1 / 2 : ℝ) ^ p) * h * K ^ (j + 1)) := by
  have hσ : 0 < 2 * τ := by linarith
  have hcont : Continuous (fun x : ℝ => mordellMomentC (2 * τ) ((a + αm * x : ℝ) : ℂ)) := by
    have hM : Differentiable ℂ (mordellMomentC (2 * τ)) :=
      fun z => differentiableAt_mordellMomentC (2 * τ) hσ z
    exact hM.continuous.comp (by fun_prop)
  have hc0 : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * R₀) :=
    mul_pos Real.pi_pos (by linarith)
  refine outer_pieces_glue η α β θ c h K _ hβ hh.le hK
    (fun x => mordellMomentC (2 * τ) ((a + αm * x : ℝ) : ℂ)) hcont N
    (fun i => (∑ k ∈ range n, C (chebSampleV n
        (mordellOracleVals τ (a + αm * (i * h)) h αm p L n) k) * chebP k).natDegree + 1)
    (fun i r => (∑ k ∈ range n, C (chebSampleV n
        (mordellOracleVals τ (a + αm * (i * h)) h αm p L n) k) * chebP k).coeff r / (h : ℂ) ^ r)
    ?_ j
  intro i hi x hx
  have hUi := hR i hi
  have hU : 2 * (|a + αm * (i * h)| * (Real.sqrt 2 / 2) + 9 / 8 * (αm * h)) < Real.sqrt 2 / 2 := by
    linarith
  have hnode := mordellOracleVals_node_err_re τ (a + αm * (i * h)) h αm p L n hτ hτ4 hαm hh hU hL
  have hp := mordellMomentC_oracle_pointwise_re (2 * τ) (a + αm * (i * h)) h αm n hn hσ hαm hh hU
    _ _ hnode x hx
  have e : mordellMomentC (2 * τ) ((a + αm * (i * h) + αm * x : ℝ) : ℂ) =
      mordellMomentC (2 * τ) ((a + αm * ((i : ℝ) * h + x) : ℝ) : ℂ) := by
    congr 2; ring
  rw [e] at hp
  refine hp.trans ?_
  have hmono : 8 / mordellDecayRate (|a + αm * (i * h)| * (Real.sqrt 2 / 2) + 9 / 8 * (αm * h)) ≤
      8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * R₀)) := by
    apply div_le_div_of_nonneg_left (by norm_num) hc0
    unfold mordellDecayRate
    have := Real.pi_pos
    nlinarith
  have := mul_le_mul_of_nonneg_left hmono (by norm_num : (0 : ℝ) ≤ 12)
  have h2 := mul_le_mul_of_nonneg_right this (by positivity : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ n)
  linarith

end ThreeTen
end DirichletDivisor
