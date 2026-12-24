module

public import DirichletDivisor.FrequencyLocalized.MordellChebOracle
public import DirichletDivisor.FrequencyLocalized.MordellKernelEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# From the evaluator `mordellKApprox` to the Phase 2 polynomial

`K(τ,u) = conj(θ · M₀(2τ, u))`, hence `M₀(2τ,u) = conj θ · conj K(τ,u)` and the oracle values
`v_j = conj θ · conj(mordellKApprox τ u_j …)` are within `mordellKErrBd` of `M₀` at the nodes
`u_j = a + αw x_j`.
-/

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem mordellInt_eq_momentC (σ u : ℝ) :
    mordellInt σ u = mordellTheta * mordellMomentC σ (u : ℂ) := by
  unfold mordellInt mordellMomentC
  congr 1
  refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
  simp only
  unfold mordellNum mordellNumC
  congr 2
  push_cast
  ring

theorem mordellMomentC_eq_conj_K (τ u : ℝ) :
    mordellMomentC (2 * τ) (u : ℂ) =
      (starRingEnd ℂ) mordellTheta * (starRingEnd ℂ) (mordellK τ u) := by
  unfold mordellK
  rw [Complex.conj_conj, mordellInt_eq_momentC]
  have h1 : (starRingEnd ℂ) mordellTheta * mordellTheta = 1 := by
    rw [mul_comm, Complex.mul_conj, Complex.normSq_eq_norm_sq, norm_mordellTheta_one]
    simp
  rw [← mul_assoc, h1, one_mul]

theorem norm_oracle_sub_moment (τ u : ℝ) (Kn m N Jr : ℕ) (hτ : 0 < τ)
    (hu1 : 0 < u + Kn) (hu2 : 0 < -u + Kn) :
    ‖(starRingEnd ℂ) mordellTheta * (starRingEnd ℂ) (mordellKApprox τ u Kn m N Jr) -
        mordellMomentC (2 * τ) (u : ℂ)‖ ≤ mordellKErrBd τ u Kn m N Jr := by
  rw [mordellMomentC_eq_conj_K, ← mul_sub, norm_mul, ← map_sub]
  have hθ : ‖(starRingEnd ℂ) mordellTheta‖ = 1 := by
    rw [RCLike.norm_conj, norm_mordellTheta_one]
  rw [hθ, one_mul, RCLike.norm_conj]
  exact mordellK_approx_err τ u hτ Kn m N Jr hu1 hu2

/-- **Phase 2 boundary polynomial from the Mordell evaluator.** -/
theorem mordellK_phase2_poly (τ a w α aa β : ℝ) (n : ℕ) (hn : 0 < n) (hτ : 0 < τ)
    (hα : 0 ≤ α) (hw : 0 < w) (hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2)
    (Kn m N Jr : ℕ) (hK : |a| + α * w < Kn) (δ : ℝ)
    (hδ : ∀ j < n, mordellKErrBd τ (a + α * w * chebNode n j) Kn m N Jr ≤ δ) :
    ‖(∫ x in (0 : ℝ)..w, mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
        quadPolyInner aa β w
          (fun r => (∑ k ∈ range n, C (chebSampleV n
              (fun j => (starRingEnd ℂ) mordellTheta *
                (starRingEnd ℂ) (mordellKApprox τ (a + α * w * chebNode n j) Kn m N Jr)) k) *
              chebP k).coeff r / (w : ℂ) ^ r)
          ((∑ k ∈ range n, C (chebSampleV n
              (fun j => (starRingEnd ℂ) mordellTheta *
                (starRingEnd ℂ) (mordellKApprox τ (a + α * w * chebNode n j) Kn m N Jr)) k) *
              chebP k).natDegree + 1)‖ ≤
      (12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n + 2 * n * δ) * w := by
  refine mordellMomentC_oracle_quadPoly (2 * τ) a w α aa β n hn (by linarith) hα hw hU _ δ ?_
  intro j hj
  have hx := chebNode_mem n j
  have hαw : 0 ≤ α * w := mul_nonneg hα hw.le
  have hnode : α * w * chebNode n j ≤ α * w := by nlinarith [hx.2]
  have hnode0 : 0 ≤ α * w * chebNode n j := mul_nonneg hαw hx.1
  have habs : |a + α * w * chebNode n j| < Kn := by
    rw [abs_lt]
    constructor <;> [skip; skip] <;> linarith [abs_nonneg a, neg_abs_le a, le_abs_self a]
  have hu1 : 0 < (a + α * w * chebNode n j) + Kn := by linarith [(abs_lt.mp habs).1]
  have hu2 : 0 < -(a + α * w * chebNode n j) + Kn := by linarith [(abs_lt.mp habs).2]
  have e : mordellSampleFn (2 * τ) a (α * w) ((chebNode n j : ℝ) : ℂ) =
      mordellMomentC (2 * τ) ((a + α * w * chebNode n j : ℝ) : ℂ) := by
    unfold mordellSampleFn
    congr 1
    push_cast
    ring
  rw [e]
  exact (norm_oracle_sub_moment τ _ Kn m N Jr hτ hu1 hu2).trans (hδ j hj)

end ThreeTen
end DirichletDivisor
