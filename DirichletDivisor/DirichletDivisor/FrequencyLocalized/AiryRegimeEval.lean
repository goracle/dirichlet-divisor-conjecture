module

public import DirichletDivisor.FrequencyLocalized.SaddleRegime
public import DirichletDivisor.FrequencyLocalized.AiryConvexSaddle
public import DirichletDivisor.FrequencyLocalized.CubicSaddleChoice

@[expose] public section

set_option linter.style.whitespace false

/-!
# Real-saddle evaluators with the regime conditions packaged

`SaddleRegimeOK` bundles every condition of `saddleTotalErr_le_regime` that does not depend on
`i`, plus the `i`-dependent ones for all `i ≤ j`.  The evaluators below take it as a hypothesis
and fix `T = 1`, `T' = 1/√(8πs)`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- All regime conditions for `saddleTotalErr ≤ ε` at cutoff `L = πβ`, for every `i ≤ j`. -/
def SaddleRegimeOK (j : ℕ) (c β K R ε : ℝ) (n nE : ℕ) : Prop :=
  0 < ε ∧ 0 < β ∧ 0 < K ∧ 0 < R ∧ |c| * K ≤ β / 3 ∧
  1 / Real.sqrt (8 * Real.pi * β) ≤ K ∧ 1 / Real.sqrt (8 * Real.pi * β) ≤ 1 ∧
  1 ≤ n ∧ 1 ≤ nE ∧ 1 ≤ 2 * (2 * Real.pi * β) ∧ 1 ≤ Real.pi * β * K ∧ 24 ≤ ε * 2 ^ n ∧
  ∀ i : ℕ, i ≤ j →
    Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β ∧
    Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ 2 * (Real.pi * β) ∧
    Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β)) ∧
    24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE ∧
    Real.log ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
        ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)) /
        (ε / 6)) ≤ endRate c β K * (1 / Real.sqrt (8 * Real.pi * β))

theorem SaddleRegimeOK.err {j : ℕ} {c β K R ε : ℝ} {n nE : ℕ}
    (h : SaddleRegimeOK j c β K R ε n nE) (i : ℕ) (hi : i ≤ j) :
    saddleTotalErr i c β K R 1 (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  obtain ⟨hε, hβ, hK, hR, hcK, hTK, hT'1, hn, hnE, hb, hpbK, hB, hi'⟩ := h
  obtain ⟨hA, hC, hD, hE, hG⟩ := hi' i hi
  exact saddleTotalErr_le_regime i c β K R n nE ε hε hβ hK hR hcK hTK hT'1 hn hnE hb hpbK hA hB
    hC hD hE hG

/-- **Concave-saddle evaluation, regime form.** `T = T2 = 1`, `T' = T2' = 1/√(8πs)`; the
error budget is the per-`i` bound `ε'` for both signs of `c`. -/
theorem airy_eval_real_saddle_regime (c η4 η3 η0 y0 s δ U1 U2 : ℝ) (j : ℕ)
    (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ : 0 < δ) (hδ1 : 1 ≤ δ)
    (hδU : δ ≤ U1) (hδU2 : δ ≤ U2)
    (hcU : 5 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s) (ha : 0 ≤ y0 - U1)
    (hc1 : 2 * Real.pi * |c| ≤ 1)
    (n nE n2 nE2 : ℕ) (ε' : ℝ)
    (hreg : SaddleRegimeOK j c s δ (δ * Real.sqrt 2) ε' n nE)
    (hreg2 : SaddleRegimeOK j (-c) s δ (δ * Real.sqrt 2) ε' n2 nE2)
    (ε : ℝ)
    (ht1 : 2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (ht2 : 2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (hw : (∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖) * (2 * ε') ≤ ε / 2) :
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE)‖ ≤ ε := by
  have h2 : (1 : ℝ) ≤ Real.sqrt 2 := by
    have := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 2 by norm_num)
    simpa using this
  have hTR : (1 : ℝ) ≤ δ * Real.sqrt 2 := by nlinarith
  have hT'pos : 0 < 1 / Real.sqrt (8 * Real.pi * s) :=
    one_div_pos.2 (Real.sqrt_pos.2 (by have := Real.pi_pos; positivity))
  obtain ⟨_, _, _, _, hcK, hTK, _, hn1, hnE1, _, _, _, _⟩ := id hreg
  obtain ⟨_, _, _, _, hcK2, hTK2, _, hn21, hnE21, _, _, _, _⟩ := id hreg2
  have hQ := saddle_Tprime_hQ c s δ hs hcK hTK
  have hQ2 : 4 * Real.pi * s * (1 / Real.sqrt (8 * Real.pi * s)) ^ 2 +
      2 * Real.pi * |c| * (1 / Real.sqrt (8 * Real.pi * s)) ^ 3 ≤ 1 := by
    have := saddle_Tprime_hQ (-c) s δ hs hcK2 hTK2
    simpa [abs_neg] using this
  have hsum : ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-c) s δ (δ * Real.sqrt 2) 1 (1 / Real.sqrt (8 * Real.pi * s))
                n2 nE2 +
              saddleTotalErr i c s δ (δ * Real.sqrt 2) 1 (1 / Real.sqrt (8 * Real.pi * s))
                n nE) ≤ ε / 2 := by
    calc _ ≤ ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ * (ε' + ε') := by
          apply Finset.sum_le_sum
          intro i hi
          have hij : i ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
          exact mul_le_mul_of_nonneg_left
            (add_le_add (SaddleRegimeOK.err hreg2 i hij) (SaddleRegimeOK.err hreg i hij)) (norm_nonneg _)
      _ = (∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖) * (2 * ε') := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro i _
          ring
      _ ≤ ε / 2 := hw
  exact airy_eval_real_saddle c η4 η3 η0 y0 s δ U1 U2 j hp hq hs hδ hδU hδU2 hcU hcU2 ha
    1 (1 / Real.sqrt (8 * Real.pi * s)) 1 (1 / Real.sqrt (8 * Real.pi * s)) n nE n2 nE2
    (by omega) (by omega) (by omega) (by omega) one_pos hTR (by rw [one_pow, mul_one]; exact hc1)
    hT'pos hTK hQ one_pos hTR (by rw [one_pow, mul_one]; exact hc1) hT'pos hTK hQ2 ε ht1 ht2 hsum

end ThreeTen
end DirichletDivisor
