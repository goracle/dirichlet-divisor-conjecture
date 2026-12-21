module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParams

@[expose] public section

set_option linter.style.whitespace false

/-!
# Concrete choices of the cut points `T`, `T'` (Hiary Lemma 5.5; WP C7)

`T = sqrt (L / (pi beta))` makes the Gaussian exponent exactly `pi beta T^2 = L`,
and `T' = 1 / sqrt (8 pi beta)` makes the closing-segment condition `hQ` hold
automatically when `|c| K <= beta / 3`.  All remaining conditions of
`saddleTotalErr_le` are then lower bounds on `L`, on `pi beta K`, and on `n`, `nE`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddle_T_sq (β L : ℝ) (hβ : 0 < β) (hL : 0 < L) :
    Real.pi * β * (Real.sqrt (L / (Real.pi * β))) ^ 2 = L := by
  have hpb : 0 < Real.pi * β := mul_pos Real.pi_pos hβ
  rw [Real.sq_sqrt (div_pos hL hpb).le]
  field_simp

theorem saddle_Tprime_sq (β : ℝ) (hβ : 0 < β) :
    (1 / Real.sqrt (8 * Real.pi * β)) ^ 2 = 1 / (8 * Real.pi * β) := by
  have h : 0 < 8 * Real.pi * β := by have := Real.pi_pos; positivity
  rw [div_pow, Real.sq_sqrt h.le, one_pow]

theorem saddle_Tprime_hQ (c β K : ℝ) (hβ : 0 < β)
    (hcK : |c| * K ≤ β / 3) (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K) :
    4 * Real.pi * β * (1 / Real.sqrt (8 * Real.pi * β)) ^ 2 +
      2 * Real.pi * |c| * (1 / Real.sqrt (8 * Real.pi * β)) ^ 3 ≤ 1 := by
  have hπ := Real.pi_pos
  have h8 : 0 < 8 * Real.pi * β := by positivity
  have ht : 0 < 1 / Real.sqrt (8 * Real.pi * β) := by
    have := Real.sqrt_pos.2 h8
    positivity
  set t := 1 / Real.sqrt (8 * Real.pi * β) with htdef
  have ht2 : t ^ 2 = 1 / (8 * Real.pi * β) := saddle_Tprime_sq β hβ
  have h1 : |c| * t ≤ β / 3 :=
    le_trans (mul_le_mul_of_nonneg_left hTK (abs_nonneg c)) hcK
  have e1 : 4 * Real.pi * β * t ^ 2 = 1 / 2 := by
    rw [ht2]
    field_simp
    try ring
  have e2 : 2 * Real.pi * |c| * t ^ 3 ≤ 1 / 12 := by
    calc 2 * Real.pi * |c| * t ^ 3 = 2 * Real.pi * (|c| * t) * t ^ 2 := by ring
      _ ≤ 2 * Real.pi * (β / 3) * t ^ 2 :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left h1 (by positivity)) (by positivity)
      _ = 1 / 12 := by
        rw [ht2]
        field_simp
        try ring
  linarith

/-- Corollary of `saddleTotalErr_le` with the concrete cut points. -/
theorem saddleTotalErr_le_choice (i : ℕ) (c β K R L : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R) (hL : 0 < L)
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
    (hC : Real.log ((∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤
      2 * L)
    (hD : Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)))
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hF : Real.log ((∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤
      endRate c β K * (1 / Real.sqrt (8 * Real.pi * β))) :
    saddleTotalErr i c β K R (Real.sqrt (L / (Real.pi * β)))
      (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hπ := Real.pi_pos
  have hpb : 0 < Real.pi * β := mul_pos hπ hβ
  have h8 : 0 < 8 * Real.pi * β := by positivity
  have hTsq := saddle_T_sq β L hβ hL
  have hTpos : 0 < Real.sqrt (L / (Real.pi * β)) := Real.sqrt_pos.2 (div_pos hL hpb)
  have hT'pos : 0 < 1 / Real.sqrt (8 * Real.pi * β) := by
    have := Real.sqrt_pos.2 h8
    positivity
  have ha : 1 ≤ endRate c β K := le_trans hpbK (endRate_ge c β K hβ hK hcK)
  refine saddleTotalErr_le i c β K R _ _ n nE ε hε hβ hK hR hTpos hT1 hT'pos hT'1
    hn hnE hb hbT ha (saddle_Tprime_hQ c β K hβ hcK hTK) ?_ hB ?_ hD hE hF
  · rw [hTsq]; exact hA
  · have : 2 * Real.pi * β * Real.sqrt (L / (Real.pi * β)) ^ 2 = 2 * L := by
      rw [← hTsq]; ring
    rw [this]; exact hC

end ThreeTen
end DirichletDivisor
