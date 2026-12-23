module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointSum

@[expose] public section

set_option linter.style.whitespace false

/-!
# Saddle error at the maximal Gaussian cutoff

`saddleTotalErr_le_closed_final` has a free cutoff `L` constrained by `L ≤ πβ`
(`√(L/(πβ)) ≤ 1`) from above and by several logarithms from below.  Taking the largest
admissible value `L = πβ` makes the Gaussian cutoff `T = 1` and leaves a single regime
requirement on `πβ`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `saddleTotalErr ≤ ε` with `T = 1` (cutoff `L = πβ`). -/
theorem saddleTotalErr_le_regime (i : ℕ) (c β K R : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hT'1 : 1 / Real.sqrt (8 * Real.pi * β) ≤ 1)
    (hn : 1 ≤ n) (hnE : 1 ≤ nE)
    (hb : 1 ≤ 2 * (2 * Real.pi * β))
    (hpbK : 1 ≤ Real.pi * β * K)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β)
    (hB : 24 ≤ ε * 2 ^ n)
    (hC : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ 2 * (Real.pi * β))
    (hD : Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)))
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hG : Real.log ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) /
        (ε / 6)) ≤ endRate c β K * (1 / Real.sqrt (8 * Real.pi * β))) :
    saddleTotalErr i c β K R 1 (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hpb : 0 < Real.pi * β := mul_pos Real.pi_pos hβ
  have h1 : Real.pi * β / (Real.pi * β) = 1 := div_self hpb.ne'
  have e := saddleTotalErr_le_closed_final i c β K R (Real.pi * β) n nE ε hε hβ hK hR hpb hcK hTK
    (le_of_eq (by rw [h1, Real.sqrt_one])) hT'1 hn hnE hb
    (by rw [h1, Real.sqrt_one, mul_one]; exact hb) hpbK hA hB hC hD hE hG
  rw [h1, Real.sqrt_one] at e
  exact e

end ThreeTen
end DirichletDivisor
