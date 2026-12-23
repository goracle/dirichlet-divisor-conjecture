module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsExist
public import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointSum

@[expose] public section

set_option linter.style.whitespace false

/-!
# Budget form of the saddle side conditions `hD`, `hG`

The two side conditions of `saddleTotalErr_le_closed_final` that couple `K`, `β`, `c` and `ε`
through logarithms of products are replaced by *sums of logarithms* (a polylog budget on the
left, the closing-segment decay `K β / √(8πβ)` on the right):

* `hD` ⇐ `i log(2K) + log(6/ε) ≤ π β K / √(8πβ)`;
* `hG` ⇐ `log((i+3nE+1)!) + i log(K+1) + 15 β + log(6/ε) ≤ 2π K β / √(8πβ)`
  (with `|c| K ≤ β/3`, `K ≥ 1`).

In the saddle regime (`β ≥ L`, `K ≥ 1`) the right-hand sides are `≍ K √β` and the left-hand sides
are `O(i log K + n_E log n_E + β + log 1/ε)`, so the condition is `K ≳ √β + polylog/√β`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddle_hD_of_budget (i : ℕ) (β K ε : ℝ) (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K)
    (hpbK : 1 ≤ Real.pi * β * K)
    (hbud : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β))) :
    Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)) := by
  have hpbK0 : 0 < Real.pi * β * K := by linarith
  have h2K : 0 < (2 * K) ^ i := by positivity
  have h6ε : 0 < 6 / ε := by positivity
  have heq : ((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6) =
      ((2 * K) ^ i * (6 / ε)) / (Real.pi * β * K) := by
    field_simp
  have hle : ((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6) ≤ (2 * K) ^ i * (6 / ε) := by
    rw [heq]
    exact div_le_self (by positivity) hpbK
  have hpos : 0 < ((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6) := by positivity
  refine le_trans (Real.log_le_log hpos hle) ?_
  rw [Real.log_mul h2K.ne' h6ε.ne', Real.log_pow]
  exact hbud

theorem saddle_hG_of_budget (i nE : ℕ) (c β K ε : ℝ) (hε : 0 < ε) (hβ : 0 < β)
    (hK1 : 1 ≤ K) (hcK : |c| * K ≤ β / 3)
    (hbud : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * (1 / Real.sqrt (8 * Real.pi * β))) :
    Real.log ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) /
        (ε / 6)) ≤ endRate c β K * (1 / Real.sqrt (8 * Real.pi * β)) := by
  have hK0 : 0 < K := by linarith
  have hcabs : |c| ≤ β / 3 := by
    have : |c| ≤ |c| * K := le_mul_of_one_le_right (abs_nonneg c) hK1
    linarith
  have hcK' : 3 * c * K ≤ β := by
    have h1 : c * K ≤ |c| * K := mul_le_mul_of_nonneg_right (le_abs_self c) hK0.le
    linarith
  have hcK'' : -β ≤ 3 * c * K := by
    have h1 : -(|c| * K) ≤ c * K := by
      have := neg_abs_le c
      nlinarith
    linarith
  have hX : 2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c| ≤ 15 * β := by
    have h1 : |β - 3 * c * K| ≤ 2 * β := abs_le.2 ⟨by linarith, by linarith⟩
    have h2 : 2 * Real.pi * |β - 3 * c * K| ≤ 2 * Real.pi * (2 * β) :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    have h3 : 2 * Real.pi * |c| ≤ 2 * Real.pi * (β / 3) :=
      mul_le_mul_of_nonneg_left hcabs (by positivity)
    nlinarith [Real.pi_lt_d2, Real.pi_pos]
  have hrate : 2 * Real.pi * K * β ≤ endRate c β K := by
    unfold endRate
    have : β ≤ 2 * β - 3 * c * K := by linarith
    have h2 := mul_le_mul_of_nonneg_left this (by positivity : (0 : ℝ) ≤ 2 * Real.pi * K)
    nlinarith
  have hr0 : 0 ≤ 1 / Real.sqrt (8 * Real.pi * β) := by positivity
  have hF : 0 < (((i + 3 * nE + 1).factorial : ℕ) : ℝ) := by
    exact_mod_cast Nat.factorial_pos _
  have hK1pos : 0 < (K + 1) ^ i := by positivity
  have hexp : 0 < Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|) :=
    Real.exp_pos _
  have h6ε : 0 < 6 / ε := by positivity
  have heq : (((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) /
        (ε / 6) =
      (((i + 3 * nE + 1).factorial : ℕ) : ℝ) * ((K + 1) ^ i) *
        Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|) * (6 / ε) := by
    field_simp
  rw [heq, Real.log_mul (by positivity) h6ε.ne', Real.log_mul (by positivity) hexp.ne',
    Real.log_mul hF.ne' hK1pos.ne', Real.log_pow, Real.log_exp]
  have hrhs : 2 * Real.pi * K * β * (1 / Real.sqrt (8 * Real.pi * β)) ≤
      endRate c β K * (1 / Real.sqrt (8 * Real.pi * β)) :=
    mul_le_mul_of_nonneg_right hrate hr0
  linarith

/-- `saddleTotalErr ≤ ε` with the `hD`, `hG` conditions in budget form. -/
theorem saddleTotalErr_le_budget (i : ℕ) (c β K R L : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R) (hL : 0 < L)
    (hK1 : 1 ≤ K)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hT1 : Real.sqrt (L / (Real.pi * β)) ≤ 1)
    (hT'1 : 1 / Real.sqrt (8 * Real.pi * β) ≤ 1)
    (hn : 1 ≤ n) (hnE : 1 ≤ nE)
    (hb : 1 ≤ 2 * (2 * Real.pi * β))
    (hbT : 1 ≤ 2 * (2 * Real.pi * β) * Real.sqrt (L / (Real.pi * β)))
    (hpbK : 1 ≤ Real.pi * β * K)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ L)
    (hB : 24 ≤ ε * 2 ^ n)
    (hC : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ 2 * L)
    (hDb : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)))
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hGb : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * (1 / Real.sqrt (8 * Real.pi * β))) :
    saddleTotalErr i c β K R (Real.sqrt (L / (Real.pi * β)))
      (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε :=
  saddleTotalErr_le_closed_final i c β K R L n nE ε hε hβ hK hR hL hcK hTK hT1 hT'1 hn hnE hb
    hbT hpbK hA hB hC (saddle_hD_of_budget i β K ε hε hβ hK hpbK hDb) hE
    (saddle_hG_of_budget i nE c β K ε hε hβ hK1 hcK hGb)

end ThreeTen
end DirichletDivisor
