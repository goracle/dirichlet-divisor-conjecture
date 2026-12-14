import DirichletDivisor.Gevrey
import DirichletDivisor.BandFastColumn
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- Choice of the Taylor order: if `n ≥ 9c + L + 1` then `c/(n+1) ≤ 1/2` and
`2 c^n / n! ≤ exp(-L)`. -/
theorem taylor_pick (c L : ℝ) (hc : 0 ≤ c) (hL : 0 ≤ L) (n : ℕ)
    (hn : 9 * c + L + 1 ≤ (n : ℝ)) :
    c / ((n : ℝ) + 1) ≤ 1 / 2 ∧ c ^ n / (n.factorial : ℝ) * 2 ≤ Real.exp (-L) := by
  have hn0 : (1 : ℝ) ≤ n := by linarith
  have hnpos : (0 : ℝ) < n := by linarith
  have he3 : Real.exp 1 ≤ 3 := (Real.exp_one_lt_d9).le.trans (by norm_num)
  have he2 : 2 ≤ Real.exp 1 := by
    have := Real.add_one_le_exp (1 : ℝ); linarith
  have hepos : 0 < Real.exp 1 := Real.exp_pos 1
  set u : ℝ := Real.exp (-1) with hu
  have hu0 : 0 < u := Real.exp_pos _
  have hue : u * Real.exp 1 = 1 := by
    rw [hu, ← Real.exp_add]; simp
  have hu3 : 1 / 3 ≤ u := by nlinarith
  have huu : 1 / 9 ≤ u * u := by nlinarith
  refine ⟨?_, ?_⟩
  · rw [div_le_iff₀ (by linarith)]
    linarith
  · have hfac := div_exp_pow_le_factorial n
    have hne : 0 < (n : ℝ) / Real.exp 1 := div_pos hnpos hepos
    have hpos : 0 < ((n : ℝ) / Real.exp 1) ^ n := pow_pos hne n
    have h1 : c ^ n / (n.factorial : ℝ) ≤ c ^ n / ((n : ℝ) / Real.exp 1) ^ n :=
      div_le_div_of_nonneg_left (pow_nonneg hc n) hpos hfac
    have hdiv : c ^ n / ((n : ℝ) / Real.exp 1) ^ n = (c / ((n : ℝ) / Real.exp 1)) ^ n :=
      (div_pow c _ n).symm
    have hq : c / ((n : ℝ) / Real.exp 1) ≤ u := by
      rw [div_le_iff₀ hne]
      have hie : (n : ℝ) / Real.exp 1 = n * u := by
        have : u = (Real.exp 1)⁻¹ := by rw [hu, Real.exp_neg]
        rw [this, div_eq_mul_inv]
      rw [hie]
      nlinarith [mul_le_mul_of_nonneg_right huu hnpos.le]
    have hq0 : 0 ≤ c / ((n : ℝ) / Real.exp 1) := div_nonneg hc hne.le
    have h2 : (c / ((n : ℝ) / Real.exp 1)) ^ n ≤ u ^ n := pow_le_pow_left₀ hq0 hq n
    have h3 : u ^ n = Real.exp (-(n : ℝ)) := by
      rw [hu, ← Real.exp_nat_mul]; congr 1; ring
    have h4 : Real.exp (-(n : ℝ)) ≤ Real.exp (-L) * u := by
      have : -L + (-1) = -L - 1 := by ring
      rw [hu, ← Real.exp_add]
      exact Real.exp_le_exp.2 (by linarith)
    have h5 : 2 * u ≤ 1 := by
      have := mul_le_mul_of_nonneg_left he2 hu0.le
      linarith
    have hE : 0 < Real.exp (-L) := Real.exp_pos _
    have h6 : c ^ n / (n.factorial : ℝ) ≤ u ^ n := h1.trans ((le_of_eq hdiv).trans h2)
    calc c ^ n / (n.factorial : ℝ) * 2
        ≤ u ^ n * 2 := mul_le_mul_of_nonneg_right h6 (by norm_num)
      _ ≤ Real.exp (-L) := by
          rw [h3]
          nlinarith [mul_le_mul_of_nonneg_left h5 hE.le]

/-- The chosen Taylor order. -/
noncomputable def fastOrder (N A : ℝ) : ℕ :=
  ⌈9 * (8 * Real.pi * (A * Real.log N / dilC) ^ 2) + A * Real.log N + 1⌉₊

theorem fastOrder_le (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A) :
    (fastOrder N A : ℝ) ≤ 9 * (8 * Real.pi * (A * Real.log N / dilC) ^ 2) + A * Real.log N + 2 := by
  have hc : 0 ≤ 9 * (8 * Real.pi * (A * Real.log N / dilC) ^ 2) + A * Real.log N + 1 := by
    have := Real.log_nonneg hN
    have := Real.pi_pos
    positivity
  have := Nat.ceil_lt_add_one hc
  unfold fastOrder
  linarith

/-- **Fast column error with the chosen order**: no side hypotheses on `n`. -/
theorem column_fast_error_pick (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T) (a : ℕ) :
    |colSum T N m M a - colFast T N A (fastOrder N A) a| ≤ T⁻¹ * (fastConst * N ^ (-A)) := by
  have hN0 : 0 < N := by linarith
  have hlog := Real.log_nonneg hN
  have hpi := Real.pi_pos
  have hc : 0 ≤ 8 * Real.pi * (A * Real.log N / dilC) ^ 2 := by positivity
  have hL : 0 ≤ A * Real.log N := mul_nonneg hA hlog
  have hnge : 9 * (8 * Real.pi * (A * Real.log N / dilC) ^ 2) + A * Real.log N + 1
      ≤ (fastOrder N A : ℝ) := by
    unfold fastOrder; exact Nat.le_ceil _
  obtain ⟨h1, h2⟩ := taylor_pick _ _ hc hL (fastOrder N A) hnge
  have hrp : N ^ (-A) = Real.exp (-(A * Real.log N)) := by
    rw [Real.rpow_def_of_pos hN0]; congr 1; ring
  refine column_fast_error_le T hT m M hm1 hmT hMT N A hN hA hTl (fastOrder N A) h1 ?_ a
  rw [hrp]; exact h2

end ThreeTen
end DirichletDivisor
