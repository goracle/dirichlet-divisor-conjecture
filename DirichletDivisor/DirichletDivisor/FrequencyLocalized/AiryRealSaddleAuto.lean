module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleUniformCap

@[expose] public section

set_option linter.style.whitespace false

/-!
# Concave real-saddle evaluator with automatic parameters

`airy_eval_real_saddle_auto`: the Airy integral near a concave real saddle is evaluated by the
explicit saddle approximation `saddleTotalApprox` with some truncation orders `n, nE, n2, nE2`
(existentially chosen, of logarithmic size by `exists_trunc_order`).  Cutoffs are
`T = T2 = √(satCapL/(πs))` and `T' = 1/√(8πs)`.  The hypotheses are the paper-range conditions
(`4πs ≥ 1`, cap `U ≤ δ√2`, `2π|c|U³ ≤ 1`, the budget `hB`, the tail bounds).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem airy_eval_real_saddle_auto (c η4 η3 η0 y0 s δ U1 U2 U ε' ε : ℝ) (j : ℕ)
    (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ1 : 1 ≤ δ)
    (hδU : δ ≤ U1) (hδU2 : δ ≤ U2)
    (hcU : 5 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s) (ha : 0 ≤ y0 - U1)
    (hb : 1 ≤ 2 * (2 * Real.pi * s)) (hpbK : 1 ≤ Real.pi * s * δ)
    (hε' : 0 < ε') (hU1 : 1 ≤ U) (hUR : U ≤ δ * Real.sqrt 2)
    (hz : 2 * Real.pi * |c| * U ^ 3 ≤ 1)
    (hLU : satCapL j c (δ * Real.sqrt 2) ε' U ≤ Real.pi * s * U ^ 2)
    (hB : 15 * s + ((j : ℝ) + 3 * satNV j δ ε' + 1) *
        Real.log ((j : ℝ) + 3 * satNV j δ ε' + 1) +
      (j : ℝ) * Real.log (2 * δ) + Real.log (6 / ε') ≤
      Real.pi * s * δ * (1 / Real.sqrt (8 * Real.pi * s)))
    (ht1 : 2 * (y0 - δ) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (ht2 : 2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ))) ≤ ε / 4)
    (hw : (∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖) * (2 * ε') ≤ ε / 2) :
    ∃ n nE n2 nE2 : ℕ,
    ((n : ℝ) ≤ satNBound (24 * U ^ (j + 1)) ε' ∧ (n2 : ℝ) ≤ satNBound (24 * U ^ (j + 1)) ε' ∧
      (nE : ℝ) ≤ satNV j δ ε' ∧ (nE2 : ℝ) ≤ satNV j δ ε') ∧
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ n2 nE2 +
                saddleTotalApprox i c s δ n nE)‖ ≤ ε := by
  have hπ := Real.pi_pos
  have hδ0 : 0 < δ := by linarith
  have h2 : (1 : ℝ) ≤ Real.sqrt 2 := by
    have := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 2 by norm_num)
    simpa using this
  have hR1 : 1 ≤ δ * Real.sqrt 2 := by nlinarith
  have h8 : 0 < 8 * Real.pi * s := by positivity
  have h8s : 1 ≤ Real.sqrt (8 * Real.pi * s) := by
    have h := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 8 * Real.pi * s by nlinarith [hb])
    rwa [Real.sqrt_one] at h
  have hT'pos : 0 < 1 / Real.sqrt (8 * Real.pi * s) :=
    one_div_pos.2 (by linarith)
  have hT'1 : 1 / Real.sqrt (8 * Real.pi * s) ≤ 1 := (div_le_one (by linarith)).2 h8s
  have hT'K : 1 / Real.sqrt (8 * Real.pi * s) ≤ δ := le_trans hT'1 hδ1
  have hcK : |c| * δ ≤ s / 3 := by
    have := mul_le_mul_of_nonneg_left hδU (abs_nonneg c)
    nlinarith [abs_nonneg c]
  obtain ⟨n, nE, hn, hnE, hnb, hEb, herr⟩ :=
    saddleTotalErr_uniform_cap j c s δ δ (δ * Real.sqrt 2) U ε' hε' hs hb hδ1 hpbK le_rfl hR1 hU1
      hcK hT'K hLU hB
  have hcK2 : |-c| * δ ≤ s / 3 := by rw [abs_neg]; exact hcK
  have hLU2 : satCapL j (-c) (δ * Real.sqrt 2) ε' U ≤ Real.pi * s * U ^ 2 := by
    rw [satCapL_neg]; exact hLU
  have hB2 := hB
  obtain ⟨n2, nE2, hn2, hnE2, hnb2, hEb2, herr2⟩ :=
    saddleTotalErr_uniform_cap j (-c) s δ δ (δ * Real.sqrt 2) U ε' hε' hs hb hδ1 hpbK le_rfl hR1
      hU1 hcK2 hT'K hLU2 hB
  have hTU := satCapT_le j c s (δ * Real.sqrt 2) ε' U hs hU1 hLU
  have hTU2 := satCapT_le j (-c) s (δ * Real.sqrt 2) ε' U hs hU1 hLU2
  have hTpos := satCapT_pos j c s (δ * Real.sqrt 2) ε' U hs
  have hTpos2 := satCapT_pos j (-c) s (δ * Real.sqrt 2) ε' U hs
  have hzT : ∀ T : ℝ, 0 < T → T ≤ U → 2 * Real.pi * |c| * T ^ 3 ≤ 1 := by
    intro T hT hTU'
    have : T ^ 3 ≤ U ^ 3 := pow_le_pow_left₀ hT.le hTU' 3
    have h0 : 0 ≤ 2 * Real.pi * |c| := by positivity
    nlinarith [mul_le_mul_of_nonneg_left this h0]
  have hQ := saddle_Tprime_hQ c s δ hs hcK hT'K
  have hQ2 : 4 * Real.pi * s * (1 / Real.sqrt (8 * Real.pi * s)) ^ 2 +
      2 * Real.pi * |c| * (1 / Real.sqrt (8 * Real.pi * s)) ^ 3 ≤ 1 := by
    have := saddle_Tprime_hQ (-c) s δ hs hcK2 hT'K
    simpa [abs_neg] using this
  have hsum : ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-c) s δ (δ * Real.sqrt 2)
                (Real.sqrt (satCapL j (-c) (δ * Real.sqrt 2) ε' U / (Real.pi * s)))
                (1 / Real.sqrt (8 * Real.pi * s)) n2 nE2 +
              saddleTotalErr i c s δ (δ * Real.sqrt 2)
                (Real.sqrt (satCapL j c (δ * Real.sqrt 2) ε' U / (Real.pi * s)))
                (1 / Real.sqrt (8 * Real.pi * s)) n nE) ≤ ε / 2 := by
    calc _ ≤ ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ * (ε' + ε') := by
          apply Finset.sum_le_sum
          intro i hi
          have hij : i ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
          exact mul_le_mul_of_nonneg_left (add_le_add (herr2 i hij) (herr i hij))
            (norm_nonneg _)
      _ = (∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖) * (2 * ε') := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro i _
          ring
      _ ≤ ε / 2 := hw
  exact ⟨n, nE, n2, nE2, ⟨hnb, hnb2, hEb, hEb2⟩, airy_eval_real_saddle c η4 η3 η0 y0 s δ U1 U2 j hp hq hs hδ0 hδU hδU2
    hcU hcU2 ha _ (1 / Real.sqrt (8 * Real.pi * s)) _ (1 / Real.sqrt (8 * Real.pi * s)) n nE n2
    nE2 hn hnE hn2 hnE2 hTpos (le_trans hTU hUR) (hzT _ hTpos hTU) hT'pos hT'K hQ hTpos2
    (le_trans hTU2 hUR) (by simpa [abs_neg] using hzT _ hTpos2 hTU2) hT'pos hT'K hQ2 ε ht1 ht2
    hsum⟩

end ThreeTen
end DirichletDivisor
