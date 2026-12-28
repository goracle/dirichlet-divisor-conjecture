import DirichletDivisor.FrequencyLocalized.MordellPhase2Outer
import DirichletDivisor.FrequencyLocalized.MordellPhase2Final
import DirichletDivisor.FrequencyLocalized.MordellPhase2Size
import DirichletDivisor.FrequencyLocalized.MordellPeelSplit

/-!
# Central Mordell window from `n` oracle values (polylog route)

Replaces the Riemann-sum Taylor window `mordellCentralCoeff` (node count polynomial in `1/δ`) by the
Chebyshev polynomial of the explicit evaluator values `mordellOracleVals` at `n` nodes.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The Chebyshev window polynomial from the explicit evaluator (`n` nodes, accuracy `2^{-p}`). -/
noncomputable def chebCentralPoly (τ a w α : ℝ) (p L n : ℕ) : ℂ[X] :=
  ∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k

/-- Monomial coefficients of the window polynomial in the variable `x ∈ [0, w]`. -/
noncomputable def chebCentralCoeff (τ a w α : ℝ) (p L n : ℕ) (r : ℕ) : ℂ :=
  (chebCentralPoly τ a w α p L n).coeff r / (w : ℂ) ^ r

theorem decayRate_central_ge (U : ℝ) (hU : U ≤ 49 / 160) : 1 / 4 ≤ mordellDecayRate U := by
  unfold mordellDecayRate
  have h2 : (1.414 : ℝ) < Real.sqrt 2 := by
    rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hp : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
  nlinarith

/-- **Central window, oracle Chebyshev form.** -/
theorem mordellMoment_central_cheb (τ a w α : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hα : 0 ≤ α) (hw : 0 < w) (hαw : α * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) -
          ∑ r ∈ range n, chebCentralCoeff τ a w α p L n r * (x : ℂ) ^ r‖ ≤
        12 * 32 * (1 / 2 : ℝ) ^ n + 2 * n * (1 / 2 : ℝ) ^ p := by
  intro x hx0 hxw
  have hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2 := by
    have h2 : (1.414 : ℝ) < Real.sqrt 2 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    nlinarith
  have hpt := mordellMomentC_oracle_pointwise (2 * τ) a w α n hn (by linarith) hα hw hU
    (mordellOracleVals τ a w α p L n) ((1 / 2 : ℝ) ^ p)
    (mordellOracleVals_node_err τ a w α p L n hτ hτ4 hα hw hU hL) x ⟨hx0, hxw⟩
  have hdeg := chebQ_natDegree_lt (chebSampleV n (mordellOracleVals τ a w α p L n)) n hn
  have hU' : |a| + 9 / 8 * (α * w) ≤ 49 / 160 := by
    nlinarith
  have hdr := decayRate_central_ge _ hU'
  have hM : 8 / mordellDecayRate (|a| + 9 / 8 * (α * w)) ≤ 32 := by
    rw [div_le_iff₀ (by linarith)]; linarith
  have e : ∑ r ∈ range n, chebCentralCoeff τ a w α p L n r * (x : ℂ) ^ r =
      ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).coeff r / (w : ℂ) ^ r *
          (x : ℂ) ^ r := by
    unfold chebCentralCoeff chebCentralPoly
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : (∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  rw [e]
  refine hpt.trans ?_
  have : 12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n ≤ 12 * 32 * (1 / 2 : ℝ) ^ n := by
    have := pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) n
    nlinarith
  linarith

/-- Signed version: `β < 0` reduces to `(-a, -β)` by evenness of the moment. -/
noncomputable def chebCentralCoeffS (τ a β w : ℝ) (p L n : ℕ) (r : ℕ) : ℂ :=
  if 0 ≤ β then chebCentralCoeff τ a w β p L n r else chebCentralCoeff τ (-a) w (-β) p L n r

theorem mordellMoment_central_cheb_signed (τ a β w : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hw : 0 < w)
    (hβw : |β| * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((a + β * x : ℝ) : ℂ) -
          ∑ r ∈ range n, chebCentralCoeffS τ a β w p L n r * (x : ℂ) ^ r‖ ≤
        12 * 32 * (1 / 2 : ℝ) ^ n + 2 * n * (1 / 2 : ℝ) ^ p := by
  intro x hx0 hxw
  by_cases hβ : 0 ≤ β
  · have := mordellMoment_central_cheb τ a w β p L n hn hτ hτ4 hL ha hβ hw
      (by rw [abs_of_nonneg hβ] at hβw; nlinarith) x hx0 hxw
    simpa [chebCentralCoeffS, hβ] using this
  · rw [not_le] at hβ
    have hab : |-a| ≤ 1 / 4 := by rwa [abs_neg]
    have := mordellMoment_central_cheb τ (-a) w (-β) p L n hn hτ hτ4 hL hab (by linarith) hw
      (by rw [abs_of_neg hβ] at hβw; nlinarith) x hx0 hxw
    have e : mordellMomentC (2 * τ) ((a + β * x : ℝ) : ℂ) =
        mordellMomentC (2 * τ) ((-a + -β * x : ℝ) : ℂ) := by
      rw [← mordellMomentC_neg (2 * τ) (((a + β * x : ℝ)) : ℂ)]
      congr 1; push_cast; ring
    rw [e]
    simpa [chebCentralCoeffS, not_le.2 hβ] using this

end ThreeTen
end DirichletDivisor
