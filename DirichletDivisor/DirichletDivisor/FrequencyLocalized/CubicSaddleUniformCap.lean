module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleUniform
public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsInst
public import DirichletDivisor.FrequencyLocalized.QuadAiryTails

@[expose] public section

set_option linter.style.whitespace false

/-!
# Real-saddle Airy evaluator with automatically chosen truncation parameters

`airy_eval_real_saddle_auto` is `airy_eval_real_saddle` with the cutoffs `T, T'` and the two pairs
of truncation orders produced from `satCapL`, `saddleTotalErr_uniform` and the `K`-side budget,
so that the only remaining hypotheses are the paper-range conditions (`β ≥ 1/(4π)`, the cap `U`,
`2π|c|U³ ≤ 1`, one polylog budget, and the two first-derivative tails).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem satCapL_neg (j : ℕ) (c R ε U : ℝ) : satCapL j (-c) R ε U = satCapL j c R ε U := by
  unfold satCapL; rw [abs_neg]

theorem satCapT_pos (j : ℕ) (c β R ε U : ℝ) (hβ : 0 < β) :
    0 < Real.sqrt (satCapL j c R ε U / (Real.pi * β)) := by
  have hL : 0 < satCapL j c R ε U := lt_of_lt_of_le one_pos (le_max_left _ _)
  exact Real.sqrt_pos.2 (div_pos hL (mul_pos Real.pi_pos hβ))

theorem satCapT_le (j : ℕ) (c β R ε U : ℝ) (hβ : 0 < β) (hU1 : 1 ≤ U)
    (hLU : satCapL j c R ε U ≤ Real.pi * β * U ^ 2) :
    Real.sqrt (satCapL j c R ε U / (Real.pi * β)) ≤ U := by
  have hpb : 0 < Real.pi * β := mul_pos Real.pi_pos hβ
  rw [Real.sqrt_le_iff]
  refine ⟨by linarith, ?_⟩
  rw [div_le_iff₀ hpb]
  nlinarith

theorem saddleTotalErr_uniform_cap (j : ℕ) (c β K V R U ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hK1 : 1 ≤ K)
    (hpbK : 1 ≤ Real.pi * β * K) (hKV : K ≤ V) (hR1 : 1 ≤ R) (hU1 : 1 ≤ U)
    (hcK : |c| * K ≤ β / 3)
    (hTK : 1 / Real.sqrt (8 * Real.pi * β) ≤ K)
    (hLU : satCapL j c R ε U ≤ Real.pi * β * U ^ 2)
    (hB : 15 * β + ((j : ℝ) + 3 * satNV j V ε + 1) *
        Real.log ((j : ℝ) + 3 * satNV j V ε + 1) +
      (j : ℝ) * Real.log (2 * V) + Real.log (6 / ε) ≤
      Real.pi * β * K * (1 / Real.sqrt (8 * Real.pi * β))) :
    ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧ (n : ℝ) ≤ satNBound (24 * U ^ (j + 1)) ε ∧
      (nE : ℝ) ≤ satNV j V ε ∧ ∀ i : ℕ, i ≤ j →
      saddleTotalErr i c β K R (Real.sqrt (satCapL j c R ε U / (Real.pi * β)))
        (1 / Real.sqrt (8 * Real.pi * β)) n nE ≤ ε := by
  have hπ := Real.pi_pos
  have hK : 0 < K := by linarith
  have hR : 0 < R := by linarith
  have hV1 : 1 ≤ V := le_trans hK1 hKV
  have hpb : 0 < Real.pi * β := mul_pos hπ hβ
  set L := satCapL j c R ε U with hLdef
  have hL1 : 1 ≤ L := le_max_left _ _
  have hL : 0 < L := by linarith
  have hLA : Real.log (R ^ (j + 1) / (ε / 6)) ≤ L :=
    le_trans (le_max_left _ _) (le_max_right _ _)
  have hLΛ : (Real.log (satNBound (24 * U ^ (j + 1)) ε) +
      satNBound (24 * U ^ (j + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
      ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε + 1) *
        Real.log ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε + 1) +
      ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε) * Real.log U +
      Real.log (6 / ε)) / 2 ≤ L :=
    le_trans (le_max_right _ _) (le_max_right _ _)
  set T := Real.sqrt (L / (Real.pi * β)) with hTdef
  set T' := 1 / Real.sqrt (8 * Real.pi * β) with hT'def
  have hTsq : Real.pi * β * T ^ 2 = L := saddle_T_sq β L hβ hL
  have hTpos : 0 < T := Real.sqrt_pos.2 (div_pos hL hpb)
  have h8 : 0 < 8 * Real.pi * β := by positivity
  have h8s : 1 ≤ Real.sqrt (8 * Real.pi * β) := by
    have h := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 8 * Real.pi * β by nlinarith [hb])
    rwa [Real.sqrt_one] at h
  have hT'pos : 0 < T' := by
    have := Real.sqrt_pos.2 h8
    positivity
  have hT'1 : T' ≤ 1 := (div_le_one (by linarith)).2 h8s
  have hTU : T ≤ U := satCapT_le j c β R ε U hβ hU1 hLU
  have hbT : 1 ≤ 2 * (2 * Real.pi * β) * T := by
    set u : ℝ := Real.pi * β with hu
    have hu4 : 1 / 4 ≤ u := by nlinarith [hb, hu]
    have hus : u * T ^ 2 = L := hTsq
    have e : 2 * (2 * Real.pi * β) * T = 4 * (u * T) := by rw [hu]; ring
    rw [e]
    by_contra h
    push Not at h
    have h1 : u * T < 1 / 4 := by linarith
    have h0 : 0 ≤ u * T := by positivity
    have h2 : (u * T) ^ 2 < 1 / 16 := by nlinarith
    have h3 : (u * T) ^ 2 = u * L := by
      calc (u * T) ^ 2 = u * (u * T ^ 2) := by ring
        _ = u * L := by rw [hus]
    have h4 : 1 / 4 ≤ u * L := by
      nlinarith [mul_nonneg (show 0 ≤ u by linarith) (show 0 ≤ L - 1 by linarith)]
    linarith
  have h1 : 1 ≤ 2 * Real.pi * K * β := by nlinarith [hpbK]
  have hQ := saddle_Tprime_hQ c β K hβ hcK hTK
  have hA : Real.log (R ^ (j + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2 := by
    rw [hTsq]; exact hLA
  have hΛ : Real.log (satNBound (24 * U ^ (j + 1)) ε) +
        satNBound (24 * U ^ (j + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
        ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε + 1) *
          Real.log ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε + 1) +
        ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε) * Real.log U +
        Real.log (6 / ε) ≤ 2 * Real.pi * β * T ^ 2 := by
    have e : 2 * Real.pi * β * T ^ 2 = 2 * L := by rw [← hTsq]; ring
    rw [e]; linarith
  -- K-side budgets (as in `saddleTotalErr_le_cap_budget`)
  have hx0 : 0 ≤ Real.pi * β * K * T' := by positivity
  have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg j
  have hNV2 : 2 ≤ satNV j V ε := satNBound_ge_two _ _
  have hlog2 : Real.log (2 * K) ≤ Real.log (2 * V) :=
    Real.log_le_log (by linarith) (by linarith)
  have hlog1 : Real.log (K + 1) ≤ Real.log (2 * V) :=
    Real.log_le_log (by linarith) (by linarith)
  have hCpos : 0 < 24 * ((2 * K) ^ j / (Real.pi * β * K)) := by positivity
  have hCle : 24 * ((2 * K) ^ j / (Real.pi * β * K)) ≤ 24 * (2 * V) ^ j := by
    have h1' : (2 * K) ^ j ≤ (2 * V) ^ j := pow_le_pow_left₀ (by linarith) (by linarith) j
    have h2' : (2 * K) ^ j / (Real.pi * β * K) ≤ (2 * K) ^ j :=
      div_le_self (by positivity) (by linarith)
    linarith
  have hNE : satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε ≤ satNV j V ε :=
    satNBound_mono _ _ ε hε hCpos hCle
  have hNE2 := satNBound_ge_two (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε
  have hAnn : 0 ≤ ((j : ℝ) + 3 * satNV j V ε + 1) *
      Real.log ((j : ℝ) + 3 * satNV j V ε + 1) :=
    mul_nonneg (by linarith) (Real.log_nonneg (by linarith))
  have a3 := mul_log_mono ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε + 1)
    ((j : ℝ) + 3 * satNV j V ε + 1) (by linarith) (by linarith)
  have hiK : (j : ℝ) * Real.log (K + 1) ≤ (j : ℝ) * Real.log (2 * V) :=
    mul_le_mul_of_nonneg_left hlog1 hj0
  have hiK2 : (j : ℝ) * Real.log (2 * K) ≤ (j : ℝ) * Real.log (2 * V) :=
    mul_le_mul_of_nonneg_left hlog2 hj0
  have hlogT' : Real.log (max 1 T') = 0 := by
    rw [max_eq_left hT'1]; exact Real.log_one
  have hDb : (j : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ Real.pi * β * K * T' := by
    have : 0 ≤ 15 * β := by linarith
    linarith
  have hGB : ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε + 1) *
        Real.log ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε + 1) +
      ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε) *
        Real.log (max 1 T') +
      (j : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T' := by
    have e : 2 * Real.pi * K * β * T' = 2 * (Real.pi * β * K * T') := by ring
    rw [e, hlogT']
    linarith
  obtain ⟨n, nE, hn, hnE, hnb, hEb, herr⟩ :=
    saddleTotalErr_uniform j c β K R T T' U ε hε hβ hK hR1 hTpos hT'pos hTU hU1 hK1 hcK hb hbT
      hpbK h1 hQ hA hΛ hDb hGB
  exact ⟨n, nE, hn, hnE, hnb, le_trans hEb hNE, herr⟩

end ThreeTen
end DirichletDivisor
