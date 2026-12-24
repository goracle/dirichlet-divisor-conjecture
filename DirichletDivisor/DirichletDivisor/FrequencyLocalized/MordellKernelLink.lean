module

public import DirichletDivisor.FrequencyLocalized.MordellTermDecay

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Taylor remainder for the actual kernel `K`

`mordellK τ u = conj (mordellInt (2τ) u)` and `mordellInt σ u = θ · M₀(σ, u)`, where `M₀` is the
`k = 0` Mordell moment.  Transporting `mordell_taylor_remainder` through this identity (with
`|θ| = 1` and `|conj z| = |z|`) gives the Taylor remainder for the kernel that the algorithm uses.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

theorem mordellInt_eq_moment (σ u : ℝ) :
    mordellInt σ u = mordellTheta * mordellMoment σ 0 u := by
  unfold mordellInt mordellMoment
  congr 1
  refine MeasureTheory.integral_congr_ae (MeasureTheory.ae_of_all _ fun y => ?_)
  unfold mordellMomentG mordellDerivC
  simp

/-- **Taylor remainder for the kernel `K`**, with the conjugated coefficients. -/
theorem mordellK_taylor_remainder (τ U a b x : ℝ) (n : ℕ) (hτ : 0 < τ)
    (hab : ∀ t ∈ Icc a b, |t| < U) (hx : x ∈ Icc a b) :
    ‖mordellK τ x - ∑ k ∈ Finset.range n,
        (starRingEnd ℂ) (mordellTheta * mordellMoment (2 * τ) k a) *
          ((taylorCoef a x k : ℝ) : ℂ)‖ ≤
      (∫ y : ℝ, mordellDom n (2 * τ) U y) * (x - a) ^ n / (n.factorial : ℝ) := by
  have hσ : 0 < 2 * τ := by linarith
  have h := mordellMoment_taylor_remainder (2 * τ) U hσ a b x n hab hx
  have key : mordellK τ x - ∑ k ∈ Finset.range n,
      (starRingEnd ℂ) (mordellTheta * mordellMoment (2 * τ) k a) *
        ((taylorCoef a x k : ℝ) : ℂ) =
      (starRingEnd ℂ) (mordellTheta *
        (mordellMoment (2 * τ) 0 x - ∑ k ∈ Finset.range n,
          mordellMoment (2 * τ) k a * ((taylorCoef a x k : ℝ) : ℂ))) := by
    unfold mordellK
    simp only [mordellInt_eq_moment, map_mul, map_sub, map_sum, mul_sub, Finset.mul_sum, mul_assoc]
    congr 1
    exact Finset.sum_congr rfl (fun k _ => by rw [Complex.conj_ofReal])
  rw [key, Complex.norm_conj, norm_mul, mordellTheta_norm_one_eq, one_mul]
  exact h
  where
    mordellTheta_norm_one_eq : ‖mordellTheta‖ = 1 := norm_mordellTheta_one

end ThreeTen
end DirichletDivisor
