module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleBudget
public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsGeneral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed-form and budget form of the saddle side conditions, general cutoffs `T, T'`

`CubicSaddleParamsGeneral.saddleTotalErr_le_gen` has the Gaussian and endpoint weighted sums
`hC`, `hF` with the extra factors `(max 1 T)^(i+3m)`, `(max 1 T')^p`.  Here those sums are bounded
by closed forms (every power is at most the top power `(max 1 T)^(i+3n)`), and `hC`, `hD`, `hF`
are turned into *sums of logarithms*, as in `CubicSaddleBudget` but without `T ≤ 1`.  This is the
form needed in the small-`β` range, where `T = √(L/(π β)) > 1`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddle_moment_sum_le_gen (i : ℕ) (c T : ℝ) (n : ℕ) :
    ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m)) ≤
      (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n) := by
  have hx : 0 ≤ 2 * Real.pi * |c| := by have := Real.pi_pos; positivity
  have hM1 : (1 : ℝ) ≤ max 1 (2 * Real.pi * |c|) := le_max_left _ _
  have hM0 : (0 : ℝ) ≤ max 1 (2 * Real.pi * |c|) := by linarith
  have hT1 : (1 : ℝ) ≤ max 1 T := le_max_left _ _
  have hT0 : (0 : ℝ) ≤ max 1 T := by linarith
  calc ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m))
      ≤ ∑ m ∈ Finset.range n,
          (max 1 (2 * Real.pi * |c|)) ^ n *
            ((((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) := by
        refine Finset.sum_le_sum (fun m hm => ?_)
        have hmn : m < n := Finset.mem_range.1 hm
        rw [saddleMomentCoeff_norm]
        have hf : (1 : ℝ) ≤ (m.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos m
        have h1 : (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) ≤
            (max 1 (2 * Real.pi * |c|)) ^ n :=
          calc (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ)
              ≤ (2 * Real.pi * |c|) ^ m := div_le_self (pow_nonneg hx m) hf
            _ ≤ (max 1 (2 * Real.pi * |c|)) ^ m :=
                pow_le_pow_left₀ hx (le_max_right _ _) m
            _ ≤ (max 1 (2 * Real.pi * |c|)) ^ n := pow_le_pow_right₀ hM1 hmn.le
        have h2 : (((i + 3 * m + 1).factorial : ℕ) : ℝ) ≤
            (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
          exact_mod_cast Nat.factorial_le (by omega)
        have h3 : (max 1 T) ^ (i + 3 * m) ≤ (max 1 T) ^ (i + 3 * n) :=
          pow_le_pow_right₀ hT1 (by omega)
        have h4 : (((i + 3 * m + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * m) ≤
            (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n) :=
          mul_le_mul h2 h3 (pow_nonneg hT0 _) (Nat.cast_nonneg _)
        exact mul_le_mul h1 h4 (by positivity) (pow_nonneg hM0 n)
    _ = (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
          (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring

/-- The moment-sum condition `hC` of `saddleTotalErr_le_gen` follows from a closed-form one. -/
theorem saddle_hC_of_closed_gen (i : ℕ) (c T : ℝ) (n : ℕ) (hn : 1 ≤ n) (ε rhs : ℝ)
    (hε : 0 < ε)
    (h : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) / (ε / 6)) ≤ rhs) :
    Real.log ((∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m))) / (ε / 6)) ≤ rhs := by
  have hε6 : 0 < ε / 6 := by positivity
  have h0 : ‖saddleMomentCoeff i c 0‖ * ((((i + 3 * 0 + 1).factorial : ℕ) : ℝ) *
        (max 1 T) ^ (i + 3 * 0)) ≤
      ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m)) :=
    Finset.single_le_sum (f := fun m =>
      ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
        (max 1 T) ^ (i + 3 * m)))
      (fun m _ => by positivity) (Finset.mem_range.2 (by omega))
  have hpos0 : 0 < ‖saddleMomentCoeff i c 0‖ * ((((i + 3 * 0 + 1).factorial : ℕ) : ℝ) *
        (max 1 T) ^ (i + 3 * 0)) := by
    rw [saddleMomentCoeff_norm]
    simp only [pow_zero, Nat.factorial_zero, Nat.cast_one, div_one, one_mul, mul_zero,
      add_zero]
    positivity
  have hS : 0 < ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * ((((i + 3 * m + 1).factorial : ℕ) : ℝ) *
          (max 1 T) ^ (i + 3 * m)) :=
    lt_of_lt_of_le hpos0 h0
  have hle := saddle_moment_sum_le_gen i c T n
  exact le_trans (Real.log_le_log (div_pos hS hε6)
    (div_le_div_of_nonneg_right hle hε6.le)) h

/-- Closed bound for the endpoint weighted coefficient sum with the cutoff powers. -/
theorem endPolyP_weighted_sum_closed_gen (i : ℕ) (c β K T' : ℝ) (n : ℕ) (hK : 0 ≤ K) :
    ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) *
          (max 1 T') ^ p) ≤
      (max 1 T') ^ (i + 3 * n) *
        ((((i + 3 * n + 1).factorial : ℕ) : ℝ) *
          ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|))) := by
  have hT1 : (1 : ℝ) ≤ max 1 T' := le_max_left _ _
  have hdeg := endPolyP_natDegree_le i c β K n
  have hclosed := endPolyP_weighted_sum_closed i c β K n hK
  have hM0 : (0 : ℝ) ≤ (max 1 T') ^ (i + 3 * n) := pow_nonneg (by linarith) _
  calc ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) *
          (max 1 T') ^ p)
      ≤ ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
          (max 1 T') ^ (i + 3 * n) *
            (‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) := by
        refine Finset.sum_le_sum (fun p hp => ?_)
        have hp' : p ≤ (endPolyP i c β K n).natDegree := Nat.lt_succ_iff.mp (Finset.mem_range.mp hp)
        have hpow : (max 1 T') ^ p ≤ (max 1 T') ^ (i + 3 * n) :=
          pow_le_pow_right₀ hT1 (by omega)
        have hn0 := norm_nonneg ((endPolyP i c β K n).coeff p)
        have hf0 : (0 : ℝ) ≤ (((p + 1).factorial : ℕ) : ℝ) := Nat.cast_nonneg _
        calc ‖(endPolyP i c β K n).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) *
              (max 1 T') ^ p)
            = (‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) *
                (max 1 T') ^ p := by ring
          _ ≤ (‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) *
                (max 1 T') ^ (i + 3 * n) :=
              mul_le_mul_of_nonneg_left hpow (mul_nonneg hn0 hf0)
          _ = _ := by ring
    _ = (max 1 T') ^ (i + 3 * n) *
          ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
            ‖(endPolyP i c β K n).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ) :=
        (Finset.mul_sum _ _ _).symm
    _ ≤ _ := mul_le_mul_of_nonneg_left hclosed hM0

/-- The `hF` condition of `saddleTotalErr_le_gen` follows from a closed-form one. -/
theorem saddle_hF_of_closed_gen (i : ℕ) (c β K T' : ℝ) (n : ℕ) (hK : 0 ≤ K) (ε rhs : ℝ)
    (hε : 0 < ε) (h0 : 0 ≤ rhs)
    (hG : Real.log (((max 1 T') ^ (i + 3 * n) *
        ((((i + 3 * n + 1).factorial : ℕ) : ℝ) *
          ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)))) /
        (ε / 6)) ≤ rhs) :
    Real.log ((∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
        ‖(endPolyP i c β K n).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) *
          (max 1 T') ^ p)) / (ε / 6)) ≤ rhs := by
  have hS := endPolyP_weighted_sum_closed_gen i c β K T' n hK
  have hε6 : 0 < ε / 6 := by positivity
  have hS0 : 0 ≤ ∑ p ∈ Finset.range ((endPolyP i c β K n).natDegree + 1),
      ‖(endPolyP i c β K n).coeff p‖ * ((((p + 1).factorial : ℕ) : ℝ) * (max 1 T') ^ p) :=
    Finset.sum_nonneg (fun p _ => by positivity)
  rcases hS0.eq_or_lt with h | h
  · rw [← h]
    simpa using h0
  · refine le_trans (Real.log_le_log (div_pos h hε6) ?_) hG
    exact div_le_div_of_nonneg_right hS hε6.le

/-- `hD` in budget form for an arbitrary cutoff `T'`. -/
theorem saddle_hD_of_budget_gen (i : ℕ) (β K T' ε : ℝ) (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K)
    (hpbK : 1 ≤ Real.pi * β * K)
    (hbud : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ Real.pi * β * K * T') :
    Real.log (((2 * K) ^ i / (Real.pi * β * K)) / (ε / 6)) ≤ Real.pi * β * K * T' := by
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

/-- `hF` (closed, general `T'`) in budget form: a sum of logarithms. -/
theorem saddle_hG_of_budget_gen (i nE : ℕ) (c β K T' ε : ℝ) (hε : 0 < ε) (hβ : 0 < β)
    (hK1 : 1 ≤ K) (hcK : |c| * K ≤ β / 3) (hT' : 0 ≤ T')
    (hbud : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) +
      ((i + 3 * nE : ℕ) : ℝ) * Real.log (max 1 T') +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T') :
    Real.log (((max 1 T') ^ (i + 3 * nE) *
        ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
          ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)))) /
        (ε / 6)) ≤ endRate c β K * T' := by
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
  have hF : 0 < (((i + 3 * nE + 1).factorial : ℕ) : ℝ) := by
    exact_mod_cast Nat.factorial_pos _
  have hK1pos : 0 < (K + 1) ^ i := by positivity
  have hexp : 0 < Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|) :=
    Real.exp_pos _
  have hM : 0 < (max 1 T') ^ (i + 3 * nE) := by positivity
  have h6ε : 0 < 6 / ε := by positivity
  have heq : ((max 1 T') ^ (i + 3 * nE) *
        ((((i + 3 * nE + 1).factorial : ℕ) : ℝ) *
          ((K + 1) ^ i * Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|)))) /
        (ε / 6) =
      (max 1 T') ^ (i + 3 * nE) * (((i + 3 * nE + 1).factorial : ℕ) : ℝ) * ((K + 1) ^ i) *
        Real.exp (2 * Real.pi * |β - 3 * c * K| + 2 * Real.pi * |c|) * (6 / ε) := by
    field_simp
  rw [heq, Real.log_mul (by positivity) h6ε.ne', Real.log_mul (by positivity) hexp.ne',
    Real.log_mul (by positivity) hK1pos.ne', Real.log_mul hM.ne' hF.ne', Real.log_pow,
    Real.log_pow, Real.log_exp]
  have hrhs : 2 * Real.pi * K * β * T' ≤ endRate c β K * T' :=
    mul_le_mul_of_nonneg_right hrate hT'
  push_cast at hbud ⊢
  linarith

/-- `saddleTotalErr ≤ ε` for arbitrary cutoffs `T, T' > 0`, every side condition in budget form
(sums of logarithms and explicit powers).  Compared with `saddleTotalErr_le_budget` there is no
`T ≤ 1`, `T' ≤ 1`; instead `hB` carries `T^(i+1)`, `hQ` keeps the endpoint remainder small, and the
logarithmic budgets carry `(max 1 T)^(i+3n)`, `(max 1 T')^(i+3nE)`. -/
theorem saddleTotalErr_le_budget_gen (i : ℕ) (c β K R T T' : ℝ) (n nE : ℕ) (ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R)
    (hT : 0 < T) (hT' : 0 < T')
    (hK1 : 1 ≤ K) (hcK : |c| * K ≤ β / 3)
    (hn : 1 ≤ n) (hnE : 1 ≤ nE)
    (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hbT : 1 ≤ 2 * (2 * Real.pi * β) * T)
    (hpbK : 1 ≤ Real.pi * β * K) (h1 : 1 ≤ 2 * Real.pi * K * β)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2)
    (hB : 24 * T ^ (i + 1) ≤ ε * 2 ^ n)
    (hC : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) / (ε / 6)) ≤
      2 * Real.pi * β * T ^ 2)
    (hDb : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ Real.pi * β * K * T')
    (hE : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE)
    (hGb : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) +
      ((i + 3 * nE : ℕ) : ℝ) * Real.log (max 1 T') +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T') :
    saddleTotalErr i c β K R T T' n nE ≤ ε := by
  have hcKle : c * K ≤ β / 3 :=
    le_trans (mul_le_mul_of_nonneg_right (le_abs_self c) hK.le) hcK
  have hcabs : |c| ≤ β / 3 := by
    have : |c| ≤ |c| * K := le_mul_of_one_le_right (abs_nonneg c) hK1
    linarith
  have hrate : 2 * Real.pi * K * β ≤ endRate c β K := by
    unfold endRate
    have hc3 : -(|c| * K) ≤ c * K := by
      have := neg_abs_le c
      nlinarith
    have : β ≤ 2 * β - 3 * c * K := by linarith
    have h2 := mul_le_mul_of_nonneg_left this (by positivity : (0 : ℝ) ≤ 2 * Real.pi * K)
    nlinarith
  have ha : 1 ≤ endRate c β K := le_trans h1 hrate
  have h0 : 0 ≤ endRate c β K * T' := mul_nonneg (by linarith) hT'.le
  exact saddleTotalErr_le_gen i c β K R T T' n nE ε hε hβ hK hR hT hT' hn hnE hb hbT ha hQ hA hB
    (saddle_hC_of_closed_gen i c T n hn ε _ hε hC)
    (saddle_hD_of_budget_gen i β K T' ε hε hβ hK hpbK hDb) hE
    (saddle_hF_of_closed_gen i c β K T' nE hK.le ε _ hε h0
      (saddle_hG_of_budget_gen i nE c β K T' ε hε hβ hK1 hcK hT'.le hGb))

end ThreeTen
end DirichletDivisor
