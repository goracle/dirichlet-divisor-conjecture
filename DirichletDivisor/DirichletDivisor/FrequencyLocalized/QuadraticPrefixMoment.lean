module

public import DirichletDivisor.FrequencyLocalized.MordellKernelInstance
public import DirichletDivisor.FrequencyLocalized.MomentOracle

@[expose] public section

set_option linter.style.whitespace false

/-!
# Weighted prefix moments from the unweighted theta evaluator

The low band needs the quadratic prefix moments
`μ_m = ∑_{k<s} (k/K)^m e(q₁ k/K + q₂ (k/K)²)` for `m ≤ D`.  They follow from the unweighted
evaluator `thetaEval` by an `m`-th finite difference in the linear coefficient with a tiny step
`h = 1/(8 K 2^q)`:

  `∑_i (-1)^{i+m} C(m,i) thetaSum s (z + i h) τ = ∑_k (e(hk) - 1)^m e(zk + τk²)`,

and `(e(hk) - 1)/(2πi h K) = (k/K)(1 + r_k)` with `|r_k| ≤ 2π h K ≤ 2^{-q}`.  The finite
difference amplifies the evaluator error by `2^m / (2π h K)^m`, which only costs `O(m q)` extra
bits (polylog), and the truncation error is `≤ 2 m s 2^{-q}`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem unitPhase_nat_mul (x : ℝ) (i : ℕ) : unitPhase ((i : ℝ) * x) = unitPhase x ^ i := by
  unfold unitPhase
  rw [← Complex.exp_natCast_mul]
  congr 1
  push_cast
  ring

theorem thetaSum_shift (n : ℕ) (z τ h : ℝ) (i : ℕ) :
    thetaSum n (z + (i : ℝ) * h) τ =
      ∑ k ∈ Finset.range n, unitPhase (h * (k : ℝ)) ^ i *
        unitPhase (z * (k : ℝ) + τ * (k : ℝ) ^ 2) := by
  unfold thetaSum
  apply Finset.sum_congr rfl
  intro k _
  rw [← unitPhase_nat_mul, ← unitPhase_add]
  congr 1
  ring

/-- The `m`-th finite difference of `thetaSum` in the linear coefficient. -/
theorem finiteDiff_thetaSum (n m : ℕ) (z τ h : ℝ) :
    ∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
        thetaSum n (z + (i : ℝ) * h) τ =
      ∑ k ∈ Finset.range n, (unitPhase (h * (k : ℝ)) - 1) ^ m *
        unitPhase (z * (k : ℝ) + τ * (k : ℝ) ^ 2) := by
  simp_rw [thetaSum_shift, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  rw [sub_pow, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  simp only [one_pow, mul_one]
  ring

theorem pow_one_add_sub_one_le (r : ℂ) (ρ : ℝ) (hr : ‖r‖ ≤ ρ) (m : ℕ) :
    ‖(1 + r) ^ m - 1‖ ≤ (1 + ρ) ^ m - 1 := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hρ : 0 ≤ ρ := (norm_nonneg r).trans hr
    have h1 : ‖1 + r‖ ≤ 1 + ρ := (norm_add_le _ _).trans (by rw [norm_one]; linarith)
    have e : (1 + r) ^ (m + 1) - 1 = (1 + r) * ((1 + r) ^ m - 1) + r := by ring
    rw [e]
    calc ‖(1 + r) * ((1 + r) ^ m - 1) + r‖
        ≤ ‖(1 + r) * ((1 + r) ^ m - 1)‖ + ‖r‖ := norm_add_le _ _
      _ ≤ (1 + ρ) * ((1 + ρ) ^ m - 1) + ρ := by
          rw [norm_mul]
          exact add_le_add (mul_le_mul h1 ih (norm_nonneg _) (by linarith)) hr
      _ = (1 + ρ) ^ (m + 1) - 1 := by ring

theorem one_add_pow_sub_one_le (ρ : ℝ) (hρ : 0 ≤ ρ) (m : ℕ) (hm : (m : ℝ) * ρ ≤ 1 / 2) :
    (1 + ρ) ^ m - 1 ≤ 2 * (m : ℝ) * ρ := by
  have hx0 : 0 ≤ (m : ℝ) * ρ := by positivity
  have h1 : (1 + ρ) ^ m ≤ Real.exp ((m : ℝ) * ρ) := by
    rw [Real.exp_natCast_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp ρ]) m
  have h2 : Real.exp ((m : ℝ) * ρ) ≤ 1 + 2 * ((m : ℝ) * ρ) := by
    have := Real.exp_bound_div_one_sub_of_interval hx0 (by linarith)
    refine this.trans ?_
    rw [div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg hx0 (by linarith : 0 ≤ 1 - 2 * ((m : ℝ) * ρ))]
  nlinarith [h1, h2]

theorem unitPhase_sub_one_eq (x : ℝ) (hx0 : 0 ≤ x) (hx1 : 2 * Real.pi * x ≤ 1) :
    ∃ r : ℂ, ‖r‖ ≤ 2 * Real.pi * x ∧
      unitPhase x - 1 = ((2 * Real.pi * x : ℝ) : ℂ) * Complex.I * (1 + r) := by
  rcases eq_or_lt_of_le hx0 with h0 | hpos
  · subst h0
    refine ⟨0, by simp, ?_⟩
    simp [unitPhase]
  · have hu0 : 0 < 2 * Real.pi * x := by positivity
    have hzne : ((2 * Real.pi * x : ℝ) : ℂ) * Complex.I ≠ 0 :=
      mul_ne_zero (by exact_mod_cast hu0.ne') Complex.I_ne_zero
    have hzn : ‖((2 * Real.pi * x : ℝ) : ℂ) * Complex.I‖ = 2 * Real.pi * x := by
      rw [norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_of_nonneg hu0.le]
    have hex : unitPhase x = Complex.exp (((2 * Real.pi * x : ℝ) : ℂ) * Complex.I) := by
      unfold unitPhase
      congr 1
      push_cast
      ring
    refine ⟨(Complex.exp (((2 * Real.pi * x : ℝ) : ℂ) * Complex.I) - 1 -
        ((2 * Real.pi * x : ℝ) : ℂ) * Complex.I) /
        (((2 * Real.pi * x : ℝ) : ℂ) * Complex.I), ?_, ?_⟩
    · rw [norm_div, hzn, div_le_iff₀ hu0]
      have := Complex.norm_exp_sub_one_sub_id_le
        (x := ((2 * Real.pi * x : ℝ) : ℂ) * Complex.I) (by rw [hzn]; exact hx1)
      rw [hzn] at this
      nlinarith
    · rw [hex]
      field_simp <;> ring

theorem pow_mul_div_cancel_aux (c a r : ℂ) (hc : c ≠ 0) (m : ℕ) :
    (c * a * (1 + r)) ^ m / c ^ m = a ^ m * (1 + r) ^ m := by
  rw [mul_assoc, mul_pow, mul_pow]
  exact mul_div_cancel_left₀ _ (pow_ne_zero m hc)

theorem split_aux (s : ℕ) (a φ w : ℕ → ℂ) (c D : ℂ) :
    D / c - ∑ k ∈ Finset.range s, w k * φ k =
      (D - ∑ k ∈ Finset.range s, a k * φ k) / c +
        ∑ k ∈ Finset.range s, (a k / c - w k) * φ k := by
  have h : ∑ k ∈ Finset.range s, (a k / c - w k) * φ k =
      (∑ k ∈ Finset.range s, a k * φ k) / c - ∑ k ∈ Finset.range s, w k * φ k := by
    rw [Finset.sum_div, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [h]
  ring

theorem weight_sub_le (K k m : ℕ) (hK : 0 < K) (hk : k ≤ K) (h : ℝ) (hh : 0 < h)
    (U : ℝ) (hU : 2 * Real.pi * h * K ≤ U) (hU1 : U ≤ 1) (hmU : (m : ℝ) * U ≤ 1 / 2) :
    ‖(unitPhase (h * k) - 1) ^ m / (((2 * Real.pi * h * K : ℝ) : ℂ) * Complex.I) ^ m
        - ((k : ℂ) / (K : ℂ)) ^ m‖ ≤ 2 * (m : ℝ) * U := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hkK : (k : ℝ) ≤ K := by exact_mod_cast hk
  have hx0 : 0 ≤ h * (k : ℝ) := by positivity
  have hxU : 2 * Real.pi * (h * (k : ℝ)) ≤ U := by
    refine le_trans ?_ hU
    have : (0 : ℝ) ≤ 2 * Real.pi * h := by positivity
    nlinarith [mul_nonneg this (sub_nonneg.2 hkK)]
  obtain ⟨r, hr, hrel⟩ := unitPhase_sub_one_eq (h * (k : ℝ)) hx0 (hxU.trans hU1)
  have hcne : (((2 * Real.pi * h * K : ℝ) : ℂ) * Complex.I) ≠ 0 :=
    mul_ne_zero (by exact_mod_cast (by positivity : (2 * Real.pi * h * K : ℝ) ≠ 0))
      Complex.I_ne_zero
  have hKne : (K : ℂ) ≠ 0 := by exact_mod_cast hK.ne'
  have hlin : ((2 * Real.pi * (h * (k : ℝ)) : ℝ) : ℂ) * Complex.I =
      (((2 * Real.pi * h * K : ℝ) : ℂ) * Complex.I) * ((k : ℂ) / (K : ℂ)) := by
    push_cast
    field_simp <;> ring
  have hq : (unitPhase (h * k) - 1) ^ m / (((2 * Real.pi * h * K : ℝ) : ℂ) * Complex.I) ^ m =
      ((k : ℂ) / (K : ℂ)) ^ m * (1 + r) ^ m := by
    rw [hrel, hlin]
    exact pow_mul_div_cancel_aux _ _ _ hcne m
  rw [hq]
  have hkc : ‖((k : ℂ) / (K : ℂ))‖ ≤ 1 := by
    rw [norm_div, Complex.norm_natCast, Complex.norm_natCast, div_le_one hKpos]
    exact hkK
  have hkm : ‖((k : ℂ) / (K : ℂ)) ^ m‖ ≤ 1 := by
    rw [norm_pow]
    exact pow_le_one₀ (norm_nonneg _) hkc
  have hU0 : 0 ≤ U := (hxU.trans' (by positivity))
  have hrU : ‖r‖ ≤ U := hr.trans hxU
  have h1 := (pow_one_add_sub_one_le r U hrU m).trans (one_add_pow_sub_one_le U hU0 m hmU)
  calc ‖((k : ℂ) / (K : ℂ)) ^ m * (1 + r) ^ m - ((k : ℂ) / (K : ℂ)) ^ m‖
      = ‖((k : ℂ) / (K : ℂ)) ^ m‖ * ‖(1 + r) ^ m - 1‖ := by
        rw [← norm_mul]
        congr 1
        ring
    _ ≤ 1 * (2 * (m : ℝ) * U) :=
        mul_le_mul hkm h1 (norm_nonneg _) zero_le_one
    _ = 2 * (m : ℝ) * U := one_mul _

/-- The finite-difference step. -/
noncomputable def momentH (K q : ℕ) : ℝ := 1 / (8 * (K : ℝ) * 2 ^ q)

/-- Weighted prefix moment from the unweighted evaluator, by an `m`-th finite difference. -/
noncomputable def momentEval (p q K s m : ℕ) (q₁ q₂ : ℤ) : ℂ :=
  (∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
      thetaEval (kernelApprox p) s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q)
        ((q₂ : ℝ) / (K : ℝ) ^ 2)) /
    (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m

theorem cubicPrefixMoment_zero_eq (K s m : ℕ) (q₁ q₂ : ℤ) :
    cubicPrefixMoment K s m q₁ q₂ 0 =
      ∑ k ∈ Finset.range s, ((k : ℂ) / (K : ℂ)) ^ m *
        unitPhase (((q₁ : ℝ) / K) * (k : ℝ) + ((q₂ : ℝ) / (K : ℝ) ^ 2) * (k : ℝ) ^ 2) := by
  unfold cubicPrefixMoment cubicBlockPhase
  apply Finset.sum_congr rfl
  intro k _
  congr 2
  push_cast
  ring

/-- **Accuracy of the weighted-moment evaluator.** -/
theorem momentEval_error (p q K s m : ℕ) (q₁ q₂ : ℤ) (hK : 0 < K) (hs : s ≤ K)
    (hmq : 2 * m ≤ 2 ^ q) :
    ‖momentEval p q K s m q₁ q₂ - cubicPrefixMoment K s m q₁ q₂ 0‖ ≤
      2 ^ m * ((1 / 2 : ℝ) ^ p * ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ)) /
          ‖((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I‖ ^ m +
        (s : ℝ) * (2 * (m : ℝ) * (1 / 2 : ℝ) ^ q) := by
  classical
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hKne : (K : ℝ) ≠ 0 := hKpos.ne'
  have hh0 : 0 < momentH K q := by unfold momentH; positivity
  have h2q : (0 : ℝ) < 2 ^ q := by positivity
  have hUe : (1 / 2 : ℝ) ^ q = 1 / 2 ^ q := one_div_pow _ _
  have hU1 : (1 / 2 : ℝ) ^ q ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hmq' : (2 * (m : ℝ)) ≤ 2 ^ q := by exact_mod_cast hmq
  have hmU : (m : ℝ) * (1 / 2 : ℝ) ^ q ≤ 1 / 2 := by
    rw [hUe, mul_one_div, div_le_iff₀ h2q]
    linarith
  have hch : 2 * Real.pi * momentH K q * K ≤ (1 / 2 : ℝ) ^ q := by
    have e : 2 * Real.pi * momentH K q * (K : ℝ) = Real.pi / 4 * (1 / 2 ^ q) := by
      unfold momentH
      field_simp <;> ring
    rw [e, hUe]
    have hp := Real.pi_le_four
    have hpos : 0 < 1 / (2 : ℝ) ^ q := by positivity
    nlinarith
  have hcne : (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ≠ 0 :=
    mul_ne_zero (by exact_mod_cast (by positivity : (2 * Real.pi * momentH K q * K : ℝ) ≠ 0))
      Complex.I_ne_zero
  have hcpow : (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m ≠ 0 :=
    pow_ne_zero _ hcne
  -- the exact finite difference
  have hD0 := finiteDiff_thetaSum s m ((q₁ : ℝ) / K) ((q₂ : ℝ) / (K : ℝ) ^ 2) (momentH K q)
  -- evaluator error part
  have hE : ‖(∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
        thetaEval (kernelApprox p) s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q)
          ((q₂ : ℝ) / (K : ℝ) ^ 2)) -
      ∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
        thetaSum s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q) ((q₂ : ℝ) / (K : ℝ) ^ 2)‖ ≤
      2 ^ m * ((1 / 2 : ℝ) ^ p * ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ)) := by
    rw [← Finset.sum_sub_distrib]
    calc ‖∑ i ∈ Finset.range (m + 1), (((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
            thetaEval (kernelApprox p) s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q)
              ((q₂ : ℝ) / (K : ℝ) ^ 2) -
          ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
            thetaSum s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q) ((q₂ : ℝ) / (K : ℝ) ^ 2))‖
        ≤ ∑ i ∈ Finset.range (m + 1), (m.choose i : ℝ) *
            ((1 / 2 : ℝ) ^ p * ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ)) := by
          refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
          intro i _
          rw [← mul_sub, norm_mul]
          have hc : ‖(-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)‖ = (m.choose i : ℝ) := by
            rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul, Complex.norm_natCast]
          rw [hc]
          exact mul_le_mul_of_nonneg_left
            (thetaEval_kernelApprox_error p s _ _) (Nat.cast_nonneg _)
      _ = 2 ^ m * ((1 / 2 : ℝ) ^ p * ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ)) := by
          rw [← Finset.sum_mul]
          congr 1
          exact_mod_cast Nat.sum_range_choose m
  -- truncation part
  have hT : ‖∑ k ∈ Finset.range s,
      ((unitPhase (momentH K q * (k : ℝ)) - 1) ^ m /
          (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m -
        ((k : ℂ) / (K : ℂ)) ^ m) *
        unitPhase (((q₁ : ℝ) / K) * (k : ℝ) + ((q₂ : ℝ) / (K : ℝ) ^ 2) * (k : ℝ) ^ 2)‖ ≤
      (s : ℝ) * (2 * (m : ℝ) * (1 / 2 : ℝ) ^ q) := by
    refine (norm_sum_le _ _).trans ?_
    calc ∑ k ∈ Finset.range s, ‖((unitPhase (momentH K q * (k : ℝ)) - 1) ^ m /
          (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m -
        ((k : ℂ) / (K : ℂ)) ^ m) *
        unitPhase (((q₁ : ℝ) / K) * (k : ℝ) + ((q₂ : ℝ) / (K : ℝ) ^ 2) * (k : ℝ) ^ 2)‖
        ≤ ∑ k ∈ Finset.range s, 2 * (m : ℝ) * (1 / 2 : ℝ) ^ q := by
          apply Finset.sum_le_sum
          intro k hk
          have hk' : k ≤ K := (Nat.lt_of_lt_of_le (Finset.mem_range.mp hk) hs).le
          rw [norm_mul, unitPhase_norm, mul_one]
          exact weight_sub_le K k m hK hk' (momentH K q) hh0 _ hch hU1 hmU
      _ = (s : ℝ) * (2 * (m : ℝ) * (1 / 2 : ℝ) ^ q) := by
          rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  -- assemble
  have hsplit : momentEval p q K s m q₁ q₂ - cubicPrefixMoment K s m q₁ q₂ 0 =
      ((∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
        thetaEval (kernelApprox p) s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q)
          ((q₂ : ℝ) / (K : ℝ) ^ 2)) -
      ∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
        thetaSum s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q) ((q₂ : ℝ) / (K : ℝ) ^ 2)) /
        (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m +
      ∑ k ∈ Finset.range s,
      ((unitPhase (momentH K q * (k : ℝ)) - 1) ^ m /
          (((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m -
        ((k : ℂ) / (K : ℂ)) ^ m) *
        unitPhase (((q₁ : ℝ) / K) * (k : ℝ) + ((q₂ : ℝ) / (K : ℝ) ^ 2) * (k : ℝ) ^ 2) := by
    rw [cubicPrefixMoment_zero_eq]
    unfold momentEval
    rw [hD0]
    exact split_aux s
      (fun k => (unitPhase (momentH K q * (k : ℝ)) - 1) ^ m)
      (fun k => unitPhase (((q₁ : ℝ) / K) * (k : ℝ) + ((q₂ : ℝ) / (K : ℝ) ^ 2) * (k : ℝ) ^ 2))
      (fun k => ((k : ℂ) / (K : ℂ)) ^ m)
      ((((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I) ^ m)
      (∑ i ∈ Finset.range (m + 1), ((-1 : ℂ) ^ (i + m) * (m.choose i : ℂ)) *
        thetaEval (kernelApprox p) s ((q₁ : ℝ) / K + (i : ℝ) * momentH K q)
          ((q₂ : ℝ) / (K : ℝ) ^ 2))
  rw [hsplit]
  refine (norm_add_le _ _).trans (add_le_add ?_ hT)
  rw [norm_div, norm_pow]
  first
    | exact div_le_div_of_nonneg_right hE (by positivity)
    | gcongr

end ThreeTen
end DirichletDivisor
