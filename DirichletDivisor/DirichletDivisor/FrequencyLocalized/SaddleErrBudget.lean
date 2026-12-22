module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided
public import DirichletDivisor.FrequencyLocalized.CubicSaddleTailClosed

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

/-- `C · exp(-x) ≤ a` once `x ≥ -log(a / C)` (for `0 < C`, `0 < a`). -/
theorem const_mul_exp_neg_le (C a x : ℝ) (hC : 0 < C) (ha : 0 < a)
    (h : -Real.log (a / C) ≤ x) : C * Real.exp (-x) ≤ a := by
  have h1 := exp_neg_le_of_neg_log_le x (a / C) (div_pos ha hC) h
  calc C * Real.exp (-x) ≤ C * (a / C) := mul_le_mul_of_nonneg_left h1 hC.le
    _ = a := by field_simp

/-- Piece 1 of the saddle budget (Gaussian cut at `T`). -/
theorem saddle_piece1_le (i : ℕ) (β R T a : ℝ) (hR : 0 < R) (ha : 0 < a)
    (h : -Real.log (a / R ^ (i + 1)) ≤ Real.pi * β * T ^ 2) :
    R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) ≤ a :=
  const_mul_exp_neg_le _ _ _ (pow_pos hR _) ha h

/-- Piece 4 of the saddle budget (end-point decay at `T'`). -/
theorem saddle_piece4_le (i : ℕ) (β K T' a : ℝ) (hβ : 0 < β) (hK : 0 < K) (ha : 0 < a)
    (h : -Real.log (a * (Real.pi * β * K) / (2 * K) ^ i) ≤ Real.pi * β * K * T') :
    (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) ≤ a := by
  have hpi := Real.pi_pos
  have hd : 0 < Real.pi * β * K := by positivity
  have hC : 0 < (2 * K) ^ i := pow_pos (by positivity) _
  rw [div_le_iff₀ hd]
  have := const_mul_exp_neg_le ((2 * K) ^ i) (a * (Real.pi * β * K)) (Real.pi * β * K * T') hC
    (by positivity) (by
      have e : a * (Real.pi * β * K) / (2 * K) ^ i = a * (Real.pi * β * K) / (2 * K) ^ i := rfl
      exact h)
  exact this

theorem two_pow_le_factorial_succ (n : ℕ) : 2 ^ n ≤ (n + 1).factorial := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ, Nat.factorial_succ (n + 1)]
    nlinarith [Nat.zero_le n]

theorem two_pow_le_two_mul_factorial_mul (n : ℕ) (hn : 0 < n) :
    2 ^ n ≤ 2 * n.factorial * n := by
  have h := two_pow_le_factorial_succ n
  rw [Nat.factorial_succ] at h
  nlinarith [Nat.factorial_pos n]

/-- Factorial tail used by pieces 2 and 5: `(n+1)/(n! n) ≤ 2 (n+1)/2^n` for `n ≥ 1`. -/
theorem factorial_tail_le (n : ℕ) (hn : 0 < n) :
    ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) ≤ 2 * ((n : ℝ) + 1) / 2 ^ n := by
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hf : (0 : ℝ) < n.factorial := by exact_mod_cast Nat.factorial_pos n
  have h := two_pow_le_two_mul_factorial_mul n hn
  have h' : (2 : ℝ) ^ n ≤ 2 * n.factorial * n := by exact_mod_cast h
  have hp : (0 : ℝ) < 2 ^ n := by positivity
  have hs : ((n.succ : ℕ) : ℝ) = (n : ℝ) + 1 := by push_cast; ring
  rw [hs, ← div_eq_mul_inv, div_le_div_iff₀ (by positivity) hp]
  nlinarith [mul_pos hf hnpos]

/-- Piece 3 (Gaussian-moment tail sum): `≤ a` once `2πβT² ≥ -log(a/S)`, where
`S = Σ_m ‖coeff_m‖ (i+3m+1)!`, in the regime `1 ≤ 4πβ`, `T ≤ 1`, `1 ≤ 4πβT`. -/
theorem saddle_piece3_le (i : ℕ) (c β T a : ℝ) (n : ℕ) (hb : 1 ≤ 2 * (2 * Real.pi * β))
    (hT : 0 < T) (hT1 : T ≤ 1) (hbT : 1 ≤ 2 * (2 * Real.pi * β) * T) (ha : 0 < a)
    (hS : 0 < ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ))
    (h : -Real.log (a / ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ)) ≤
      2 * Real.pi * β * T ^ 2) :
    ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) ≤ a :=
  (saddle_tail_sum_le i c (2 * Real.pi * β) T n hb hT hT1 hbT).trans
    (const_mul_exp_neg_le _ _ _ hS ha h)

/-- Piece 6 (endpoint-moment tail sum): `≤ a'` once `rate·T' ≥ -log(a'/S)`. -/
theorem saddle_piece6_le (i : ℕ) (c β K T' a' : ℝ) (nE : ℕ)
    (hr : 1 ≤ endRate c β K) (hT0 : 0 ≤ T') (hT1 : T' ≤ 1) (ha : 0 < a')
    (hS : 0 < ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ))
    (h : -Real.log (a' / ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * (((p + 1).factorial : ℕ) : ℝ)) ≤
      endRate c β K * T') :
    ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * endMomentTail (endRate c β K) T' p ≤ a' :=
  (end_tail_sum_le (endRate c β K) T' (endPolyP i c β K nE) hr hT0 hT1).trans
    (const_mul_exp_neg_le _ _ _ hS ha h)

/-- Piece 2 from `factorial_tail_le`. -/
theorem saddle_piece2_le (i : ℕ) (T a : ℝ) (n : ℕ) (hn : 0 < n) (hT : 0 ≤ T)
    (h : T ^ (i + 1) * (2 * ((n : ℝ) + 1) / 2 ^ n) ≤ a) :
    T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) ≤ a :=
  (mul_le_mul_of_nonneg_left (factorial_tail_le n hn) (pow_nonneg hT _)).trans h

/-- Piece 5 from `factorial_tail_le` and `Q ≤ 1`. -/
theorem saddle_piece5_le (i : ℕ) (c β K T' a : ℝ) (nE : ℕ) (hnE : 0 < nE) (hβ : 0 < β)
    (hK : 0 < K) (hT' : 0 ≤ T')
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (h : (2 * K) ^ i * (2 * ((nE : ℝ) + 1) / 2 ^ nE) / (Real.pi * β * K) ≤ a) :
    (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) ≤ a := by
  have hpi := Real.pi_pos
  have hd : 0 < Real.pi * β * K := by positivity
  have hQ0 : 0 ≤ 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 := by positivity
  have hQn : (4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE ≤ 1 :=
    pow_le_one₀ hQ0 hQ
  have hft : 0 ≤ ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹) := by positivity
  have h1 : (4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹) ≤ 2 * ((nE : ℝ) + 1) / 2 ^ nE :=
    calc _ ≤ 1 * ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹) :=
          mul_le_mul_of_nonneg_right hQn hft
      _ ≤ _ := by rw [one_mul]; exact factorial_tail_le nE hnE
  refine le_trans ?_ h
  apply div_le_div_of_nonneg_right _ hd.le
  exact mul_le_mul_of_nonneg_left h1 (pow_nonneg (by positivity) _)

/-- **Combined budget.** If each of the six pieces is bounded by `ε/6` (pieces 2 and 5 in the
closed forms of `saddle_piece2_le`/`saddle_piece5_le`), then `saddleTotalErr ≤ ε`. -/
theorem saddleTotalErr_le_sixth (i : ℕ) (c β K R T T' : ℝ) (n nE : ℕ) (ε : ℝ)
    (h1 : R ^ (i + 1) * Real.exp (-(Real.pi * β * T ^ 2)) ≤ ε / 6)
    (h2 : T ^ (i + 1) * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) ≤ ε / 6)
    (h3 : ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        saddleTailBound (2 * Real.pi * β) T (i + 3 * m) ≤ ε / 6)
    (h4 : (2 * K) ^ i * Real.exp (-(Real.pi * β * K * T')) / (Real.pi * β * K) ≤ ε / 6)
    (h5 : (2 * K) ^ i * ((4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3) ^ nE *
        ((nE.succ : ℝ) * ((nE.factorial : ℝ) * nE)⁻¹)) / (Real.pi * β * K) ≤ ε / 6)
    (h6 : ∑ p ∈ Finset.range ((endPolyP i c β K nE).natDegree + 1),
        ‖(endPolyP i c β K nE).coeff p‖ * endMomentTail (endRate c β K) T' p ≤ ε / 6) :
    saddleTotalErr i c β K R T T' n nE ≤ ε :=
  saddleTotalErr_le_of_pieces i c β K R T T' n nE _ _ _ _ _ _ ε h1 h2 h3 h4 h5 h6 (by linarith)

end ThreeTen
end DirichletDivisor
