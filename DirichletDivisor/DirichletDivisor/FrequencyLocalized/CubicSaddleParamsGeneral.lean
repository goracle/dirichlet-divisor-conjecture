module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParams
public import DirichletDivisor.FrequencyLocalized.CubicSaddleTailGeneral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Saddle parameter selection for a general cutoff `T, T'` (no `T ≤ 1`)

`saddleTotalErr_le_gen` is `saddleTotalErr_le` without `T ≤ 1`, `T' ≤ 1`: the factor `T^(i+1)` of
the Taylor-remainder term is absorbed in `hB : 24 T^(i+1) ≤ ε 2^n`, and the Gaussian / endpoint
tail sums carry the factors `(max 1 T)^(i+3m)`, `(max 1 T')^p` (`CubicSaddleTailGeneral`).  This is
the form needed for small `β`, where the natural cutoff `T = √(L/(πβ))` exceeds `1`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddleTotalErr_le_gen (i : ℕ) (c β K R T T' : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R)
    (hT : 0 < T) (hT' : 0 < T')
    (hn : 1 ≤ n) (hnE : 1 ≤ nE)
    (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hbT : 1 ≤ 2 * (2 * Real.pi * β) * T)
    (ha : 1 ≤ endRate c β K)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2)
    (hB : 24 * T ^ (i + 1) ≤ ε * 2 ^ n)
    (hC : Real.log ((∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m))) / (ε / 6)) ≤
      2 * Real.pi * β * T ^ 2)
    (hD : Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤ Real.pi * β * K * T')
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hF : Real.log ((∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) *
          (max 1 T') ^ p)) / (ε / 6)) ≤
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
    have h2 := fact_term_le n hn
    calc T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)
        ≤ T ^ (i + 1) * (4 / (2 : ℝ) ^ n) :=
          mul_le_mul_of_nonneg_left h2 (by positivity)
      _ ≤ ε / 6 := by
          rw [← mul_div_assoc, div_le_div_iff₀ (pow_pos two_pos n) (by norm_num)]
          nlinarith [hB]
  -- term C
  have tC : ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) ≤ ε / 6 := by
    have h1 := saddle_tail_sum_le_gen i c (2 * Real.pi * β) T n hb hT hbT
    have h2 := mul_exp_neg_le
      (∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m)))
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
    have h1 := end_tail_sum_le_gen (endRate c β K) T' (endPolyP i c β K nE) ha hT'.le
    have h2 := mul_exp_neg_le
      (∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) *
          (max 1 T') ^ p))
      (ε / 6) (endRate c β K * T')
      (Finset.sum_nonneg (fun p _ => by positivity)) hε6 hF
    exact le_trans h1 h2
  unfold saddleTotalErr
  linarith [tA, tB, tC, tD, tE, tF]

end ThreeTen
end DirichletDivisor
