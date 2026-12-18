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

/-! ### Explicit parameters for accuracy `2^{-e}` -/

/-- Size parameter `L` with `K (D+1) < 2^L`. -/
def momentL (K D : ℕ) : ℕ := Nat.log 2 (K * (D + 1)) + 1

/-- Finite-difference step exponent. -/
def momentQ (e K D : ℕ) : ℕ := e + 3 + momentL K D

/-- Kernel precision exponent. -/
def momentP (e K D : ℕ) : ℕ := (momentQ e K D + 2) * D + e + 3 + 2 * momentL K D

theorem momentL_spec (K D : ℕ) : K * (D + 1) < 2 ^ momentL K D :=
  Nat.lt_pow_succ_log_self (by norm_num) _

theorem log_succ_mul_sqrt_le (s : ℕ) : ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ) ≤ (s : ℝ) ^ 2 := by
  rcases Nat.eq_zero_or_pos s with h0 | hpos
  · subst h0
    simp
  · have h1 : (Nat.log 2 s : ℝ) + 1 ≤ s := by
      have : Nat.log 2 s < s := Nat.log_lt_self 2 hpos.ne'
      exact_mod_cast this
    have hs1 : (1 : ℝ) ≤ s := by exact_mod_cast hpos
    have h2 : Real.sqrt (s : ℝ) ≤ s := by
      rw [Real.sqrt_le_left (by positivity)]
      nlinarith
    calc ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ) ≤ (s : ℝ) * s :=
          mul_le_mul h1 h2 (Real.sqrt_nonneg _) (by positivity)
      _ = (s : ℝ) ^ 2 := by ring

/-- **Weighted moments to accuracy `2^{-e}`** with the explicit parameters above. -/
theorem momentEval_error_le (e K s m D : ℕ) (q₁ q₂ : ℤ) (hK : 0 < K) (hs : s ≤ K)
    (hm : m ≤ D) :
    ‖momentEval (momentP e K D) (momentQ e K D) K s m q₁ q₂ -
        cubicPrefixMoment K s m q₁ q₂ 0‖ ≤ (1 / 2 : ℝ) ^ e := by
  have hL := momentL_spec K D
  set L := momentL K D with hLdef
  have hLr : (K : ℝ) * ((D : ℝ) + 1) < 2 ^ L := by exact_mod_cast hL
  have hKr : (0 : ℝ) < K := by exact_mod_cast hK
  have hsK : (s : ℝ) ≤ K := by exact_mod_cast hs
  have hmD : (m : ℝ) ≤ D := by exact_mod_cast hm
  have hq : momentQ e K D = e + 3 + L := rfl
  have hmq : 2 * m ≤ 2 ^ momentQ e K D := by
    have h1 : 2 * (D : ℝ) < 2 ^ (momentQ e K D) := by
      rw [hq, pow_add, pow_add]
      have hD1 : (D : ℝ) + 1 ≤ K * ((D : ℝ) + 1) := by
        have : (1 : ℝ) ≤ K := by exact_mod_cast hK
        nlinarith [Nat.cast_nonneg (α := ℝ) D]
      have hDL : (D : ℝ) < 2 ^ L := by linarith
      have h1e : (1 : ℝ) ≤ 2 ^ e := one_le_pow₀ (by norm_num)
      have h2 : (2 : ℝ) ≤ 2 ^ e * 2 ^ 3 := by
        have h8 : (2 : ℝ) ^ 3 = 8 := by norm_num
        rw [h8]; linarith
      have hL0 : (0 : ℝ) < 2 ^ L := by positivity
      have h3 := mul_le_mul_of_nonneg_right h2 hL0.le
      linarith
    have : (2 * (m : ℝ)) ≤ 2 ^ momentQ e K D := by linarith
    exact_mod_cast this
  refine (momentEval_error _ _ K s m q₁ q₂ hK hs hmq).trans ?_
  -- the step term
  have hT2 : (s : ℝ) * (2 * (m : ℝ) * (1 / 2 : ℝ) ^ momentQ e K D) ≤ (1 / 2 : ℝ) ^ (e + 2) := by
    have hpow : (1 / 2 : ℝ) ^ momentQ e K D = (1 / 2) ^ (e + 3) * (1 / 2) ^ L := by
      rw [hq, pow_add]
    have h2L : (2 : ℝ) ^ L * (1 / 2) ^ L = 1 := by
      rw [← mul_pow]; norm_num
    have hpos : (0 : ℝ) < (1 / 2) ^ momentQ e K D := by positivity
    have hnum : (s : ℝ) * (2 * (m : ℝ)) ≤ 2 * 2 ^ L := by
      have : (s : ℝ) * m ≤ K * ((D : ℝ) + 1) := by
        have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg _
        nlinarith [Nat.cast_nonneg (α := ℝ) s, Nat.cast_nonneg (α := ℝ) D]
      nlinarith
    calc (s : ℝ) * (2 * (m : ℝ) * (1 / 2 : ℝ) ^ momentQ e K D)
        = ((s : ℝ) * (2 * (m : ℝ))) * (1 / 2 : ℝ) ^ momentQ e K D := by ring
      _ ≤ (2 * 2 ^ L) * (1 / 2 : ℝ) ^ momentQ e K D := mul_le_mul_of_nonneg_right hnum hpos.le
      _ = 2 * ((2 ^ L * (1 / 2) ^ L) * (1 / 2) ^ (e + 3)) := by rw [hpow]; ring
      _ = (1 / 2 : ℝ) ^ (e + 2) := by
          rw [h2L, one_mul, pow_succ (1 / 2 : ℝ) (e + 2)]
          ring
  -- the evaluator term
  have hT1 : 2 ^ m * ((1 / 2 : ℝ) ^ momentP e K D * ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ)) /
      ‖((2 * Real.pi * momentH K (momentQ e K D) * K : ℝ) : ℂ) * Complex.I‖ ^ m ≤
        (1 / 2 : ℝ) ^ (e + 3) := by
    set q := momentQ e K D with hqdef
    have h2q : (0 : ℝ) < 2 ^ q := by positivity
    have hnorm : ‖((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I‖ =
        Real.pi / (4 * 2 ^ q) := by
      have hh : 0 < momentH K q := by unfold momentH; positivity
      have hx : (0 : ℝ) ≤ 2 * Real.pi * momentH K q * K := by positivity
      rw [norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_of_nonneg hx]
      unfold momentH
      have hKne : (K : ℝ) ≠ 0 := hKr.ne'
      field_simp
      ring
    have hlow : 1 / (2 * 2 ^ q) ≤ ‖((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I‖ := by
      rw [hnorm, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [Real.pi_gt_three]
    have hxpos : 0 < ‖((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I‖ :=
      lt_of_lt_of_le (by positivity) hlow
    have hinv : 1 / ‖((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I‖ ≤ 2 * 2 ^ q := by
      rw [div_le_iff₀ hxpos]
      have := mul_le_mul_of_nonneg_left hlow (by positivity : (0 : ℝ) ≤ 2 * 2 ^ q)
      calc (1 : ℝ) = (2 * 2 ^ q) * (1 / (2 * 2 ^ q)) := by field_simp
        _ ≤ _ := this
        _ = _ := by ring
    have hη : ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ) ≤ 2 ^ (2 * L) := by
      refine (log_succ_mul_sqrt_le s).trans ?_
      have h1 : (s : ℝ) ^ 2 ≤ (K : ℝ) ^ 2 := by
        have : (0 : ℝ) ≤ s := Nat.cast_nonneg _
        nlinarith
      have h2 : (K : ℝ) ^ 2 ≤ (2 ^ L) ^ 2 := by
        have : (K : ℝ) ≤ 2 ^ L := by
          have : (1 : ℝ) ≤ (D : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) D]
          nlinarith
        nlinarith
      calc (s : ℝ) ^ 2 ≤ (K : ℝ) ^ 2 := h1
        _ ≤ (2 ^ L) ^ 2 := h2
        _ = 2 ^ (2 * L) := by rw [← pow_mul]; ring_nf
    set x := ‖((2 * Real.pi * momentH K q * K : ℝ) : ℂ) * Complex.I‖ with hxdef
    have hpowx : 1 / x ^ m ≤ (2 * 2 ^ q) ^ m := by
      rw [← one_div_pow]
      exact pow_le_pow_left₀ (by positivity) hinv m
    have h4m : (4 * 2 ^ q : ℝ) ^ m ≤ (4 * 2 ^ q) ^ D :=
      pow_le_pow_right₀ (by nlinarith [one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2) (n := q)]) hm
    have hp : (1 / 2 : ℝ) ^ momentP e K D * 2 ^ (2 * L) *
        (4 * 2 ^ q) ^ D = (1 / 2) ^ (e + 3) := by
      have hpq : momentP e K D = (q + 2) * D + e + 3 + 2 * L := rfl
      have e4 : (4 * 2 ^ q : ℝ) = 2 ^ (q + 2) := by rw [pow_add]; ring
      have key : ∀ n : ℕ, (1 / 2 : ℝ) ^ n * 2 ^ n = 1 := fun n => by
        rw [← mul_pow]; norm_num
      rw [hpq, e4, ← pow_mul]
      have hsplit : (1 / 2 : ℝ) ^ ((q + 2) * D + e + 3 + 2 * L) =
          (1 / 2) ^ ((q + 2) * D) * (1 / 2) ^ (2 * L) * (1 / 2) ^ (e + 3) := by
        rw [← pow_add, ← pow_add]; congr 1; ring
      rw [hsplit]
      calc (1 / 2 : ℝ) ^ ((q + 2) * D) * (1 / 2) ^ (2 * L) * (1 / 2) ^ (e + 3) * 2 ^ (2 * L) *
            2 ^ ((q + 2) * D)
          = ((1 / 2 : ℝ) ^ ((q + 2) * D) * 2 ^ ((q + 2) * D)) *
            ((1 / 2) ^ (2 * L) * 2 ^ (2 * L)) * (1 / 2) ^ (e + 3) := by ring
        _ = (1 / 2) ^ (e + 3) := by rw [key, key]; ring
    have hxm : 0 < x ^ m := pow_pos hxpos m
    rw [div_le_iff₀ hxm]
    have hη0 : 0 ≤ (1 / 2 : ℝ) ^ momentP e K D := by positivity
    calc 2 ^ m * ((1 / 2 : ℝ) ^ momentP e K D * ((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ))
        = (1 / 2 : ℝ) ^ momentP e K D * (((Nat.log 2 s : ℝ) + 1) * Real.sqrt (s : ℝ)) * 2 ^ m := by
          ring
      _ ≤ (1 / 2 : ℝ) ^ momentP e K D * 2 ^ (2 * L) * 2 ^ m :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hη hη0) (by positivity)
      _ = (1 / 2 : ℝ) ^ momentP e K D * 2 ^ (2 * L) * (2 ^ m * x ^ m * (1 / x ^ m)) := by
          field_simp
      _ ≤ (1 / 2 : ℝ) ^ momentP e K D * 2 ^ (2 * L) * (2 ^ m * x ^ m * (2 * 2 ^ q) ^ m) := by
          gcongr
      _ = (1 / 2 : ℝ) ^ momentP e K D * 2 ^ (2 * L) * (4 * 2 ^ q) ^ m * x ^ m := by
          rw [← mul_pow, ← mul_pow]; ring_nf
      _ ≤ (1 / 2 : ℝ) ^ momentP e K D * 2 ^ (2 * L) * (4 * 2 ^ q) ^ D * x ^ m := by
          gcongr
      _ = (1 / 2) ^ (e + 3) * x ^ m := by rw [hp]
  have h8 : (1 / 2 : ℝ) ^ (e + 3) + (1 / 2 : ℝ) ^ (e + 2) ≤ (1 / 2 : ℝ) ^ e := by
    rw [pow_add, pow_add]
    have : (0 : ℝ) < (1 / 2) ^ e := by positivity
    nlinarith
  linarith

end ThreeTen
end DirichletDivisor
