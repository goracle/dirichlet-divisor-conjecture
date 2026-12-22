module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- **Splitting the saddle error budget.** `saddleTotalErr` is a sum of six pieces; it is `≤ ε` as soon
as the pieces are bounded by `a1, …, a6` with `a1 + … + a6 ≤ ε`. -/
theorem saddleTotalErr_le_of_pieces (i : ℕ) (c β K R T T' : ℝ) (n nE : ℕ)
    (a1 a2 a3 a4 a5 a6 ε : ℝ)
    (h1 : R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) ≤ a1)
    (h2 : T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) ≤ a2)
    (h3 : ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) ≤ a3)
    (h4 : (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) ≤ a4)
    (h5 : (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) ≤ a5)
    (h6 : ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * endMomentTail (endRate c β K) T' p ≤ a6)
    (hsum : a1 + a2 + a3 + a4 + a5 + a6 ≤ ε) :
    saddleTotalErr i c β K R T T' n nE ≤ ε := by
  unfold saddleTotalErr
  linarith

/-- `exp(-x) ≤ η` once `x ≥ -log η` (for `0 < η`). Used for the Gaussian-tail pieces. -/
theorem exp_neg_le_of_neg_log_le (x η : ℝ) (hη : 0 < η) (h : -Real.log η ≤ x) :
    Real.exp (-x) ≤ η := by
  calc Real.exp (-x) ≤ Real.exp (Real.log η) := Real.exp_le_exp.2 (by linarith)
    _ = η := Real.exp_log hη

end ThreeTen
end DirichletDivisor
