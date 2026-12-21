module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTailClosed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter selection for the saddle evaluator (Hiary Lemma 5.5; WP C7)

Explicit sufficient conditions on `T, T', n, nE` under which
`saddleTotalErr ≤ ε`.  Each of the six terms is made at most `ε/6`:
exponential terms by a logarithmic lower bound on the exponent, factorial
terms by `2^n ≥ 24/ε`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mul_exp_neg_le (C ε x : ℝ) (hC : 0 ≤ C) (hε : 0 < ε)
    (hx : Real.log (C / ε) ≤ x) : C * Real.exp (-x) ≤ ε := by
  rcases hC.eq_or_lt with h | h
  · subst h
    rw [zero_mul]
    exact hε.le
  · have hpos : 0 < C / ε := div_pos h hε
    have h1 : Real.exp (-x) ≤ Real.exp (-Real.log (C / ε)) :=
      Real.exp_le_exp.2 (by linarith)
    rw [Real.exp_neg (Real.log (C / ε)), Real.exp_log hpos] at h1
    calc C * Real.exp (-x) ≤ C * (C / ε)⁻¹ := mul_le_mul_of_nonneg_left h1 hC
      _ = ε := by field_simp

theorem two_pow_le_two_mul_factorial (n : ℕ) : 2 ^ n ≤ 2 * n.factorial := by
  induction n with
  | zero => simp
  | succ n ih =>
    rcases n with _ | m
    · simp [Nat.factorial]
    · rw [Nat.factorial_succ (m + 1), pow_succ]
      nlinarith [ih, Nat.zero_le (m * (m + 1).factorial)]

theorem fact_term_le (n : ℕ) (hn : 1 ≤ n) :
    ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) ≤ 4 / 2 ^ n := by
  have h2 : (2 : ℝ) ^ n ≤ 2 * (n.factorial : ℝ) := by
    exact_mod_cast two_pow_le_two_mul_factorial n
  have hn' : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hf : (1 : ℝ) ≤ (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
  have hpos : 0 < (n.factorial : ℝ) * n := by positivity
  rw [Nat.cast_succ, ← div_eq_mul_inv, div_le_div_iff₀ hpos (pow_pos two_pos n)]
  have h3 := mul_le_mul (by linarith : (n : ℝ) + 1 ≤ 2 * n) h2 (by positivity)
    (by positivity)
  nlinarith

/-- **Parameter selection.** If the six listed conditions hold, the total
saddle error is at most `ε`.  Every condition is a lower bound on `T²`, `T'`,
`n` or `nE` that is linear in `log(1/ε)` (exponentials) or in `log₂(1/ε)`
(factorials). -/
theorem saddleTotalErr_le (i : ℕ) (c β K R T T' : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R)
    (hT : 0 < T) (hT1 : T ≤ 1) (hT' : 0 < T') (hT'1 : T' ≤ 1)
    (hn : 1 ≤ n) (hnE : 1 ≤ nE)
    (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hbT : 1 ≤ 2 * (2 * Real.pi * β) * T)
    (ha : 1 ≤ endRate c β K)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2)
    (hB : 24 ≤ ε * 2 ^ n)
    (hC : Real.log ((∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤
      2 * Real.pi * β * T ^ 2)
    (hD : Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤ Real.pi * β * K * T')
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hF : Real.log ((∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤
      endRate c β K * T') :
    saddleTotalErr i c β K R T T' n nE ≤ ε := by
  have hπ : 0 < Real.pi := Real.pi_pos
  have hε6 : 0 < ε / 6 := by positivity
  have hpb : 0 < Real.pi * β * K := by positivity
  have hCc : 0 ≤ (2 * K) ^ i / (Real.pi * β * K) := by positivity
  -- term A
  have tA : R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) ≤ ε / 6 :=
    mul_exp_neg_le _ _ _ (by positivity) hε6 hA
  -- term B
  have tB : T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) ≤ ε / 6 := by
    have h1 : T ^ (i + 1) ≤ 1 := pow_le_one₀ hT.le hT1
    have h2 := fact_term_le n hn
    have h3 : (0 : ℝ) ≤ (n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹ := by positivity
    have h4 : 4 / (2 : ℝ) ^ n ≤ ε / 6 := by
      rw [div_le_div_iff₀ (pow_pos two_pos n) (by norm_num)]
      nlinarith
    calc T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)
        ≤ 1 * (4 / (2 : ℝ) ^ n) :=
          mul_le_mul h1 h2 h3 (by norm_num)
      _ ≤ ε / 6 := by linarith
  -- term C
  have tC : ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) ≤ ε / 6 := by
    have h1 := saddle_tail_sum_le i c (2 * Real.pi * β) T n hb hT hT1 hbT
    have h2 := mul_exp_neg_le
      (∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ))
      (ε / 6) (2 * Real.pi * β * T ^ 2)
      (Finset.sum_nonneg (fun m _ => by positivity)) hε6 hC
    exact le_trans h1 h2
  -- term D
  have tD : (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) ≤ ε / 6 := by
    have h := mul_exp_neg_le ((2 * K) ^ i / (Real.pi * β * K)) (ε / 6)
      (Real.pi * β * K * T') hCc hε6 hD
    have e : (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) =
        (2 * K) ^ i / (Real.pi * β * K) * Real.exp (-(Real.pi * β * K * T')) := by ring
    rw [e]; exact h
  -- term E
  have tE : (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) ≤ ε / 6 := by
    have hz0 : 0 ≤ 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 := by positivity
    have h1 := pow_le_one₀ hz0 hQ (n := nE)
    have h2 := fact_term_le nE hnE
    have h3 : (0 : ℝ) ≤ (nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹ := by positivity
    have h5 : (4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹) ≤ 4 / 2 ^ nE := by
      calc _ ≤ 1 * (4 / (2 : ℝ) ^ nE) := mul_le_mul h1 h2 h3 (by norm_num)
        _ = 4 / 2 ^ nE := one_mul _
    have e : (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) =
        (2 * K) ^ i / (Real.pi * β * K) *
          ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
            ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) := by ring
    rw [e]
    calc _ ≤ (2 * K) ^ i / (Real.pi * β * K) * (4 / 2 ^ nE) :=
          mul_le_mul_of_nonneg_left h5 hCc
      _ ≤ ε / 6 := by
          rw [← mul_div_assoc, div_le_div_iff₀ (pow_pos two_pos nE) (by norm_num)]
          nlinarith
  -- term F
  have tF : ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * endMomentTail (endRate c β K) T' p ≤ ε / 6 := by
    have h1 := end_tail_sum_le (endRate c β K) T' (endPolyP i c β K nE) ha hT'.le hT'1
    have h2 := mul_exp_neg_le
      (∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ))
      (ε / 6) (endRate c β K * T')
      (Finset.sum_nonneg (fun p _ => by positivity)) hε6 hF
    exact le_trans h1 h2
  unfold saddleTotalErr
  linarith [tA, tB, tC, tD, tE, tF]

end ThreeTen
end DirichletDivisor
