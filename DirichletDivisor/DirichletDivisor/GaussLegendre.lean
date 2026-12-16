module
public import DirichletDivisor.Bernstein

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-! # Quadrature error on `[0,1]` from Chebyshev decay on the Bernstein ellipse

This is the abstract content of eq. (8) of the note (§4): a positive-weight rule of total mass
`1` on `[0,1]` that is exact on the Chebyshev basis `T_k(2t-1)`, `k ≤ D`, integrates every `f`
holomorphic and bounded by `M` on a neighbourhood of `E₂` with error at most `4 M 2^{-D}`.
A `p`-point Gauss–Legendre rule is such a rule with `D = 2p - 1` (exactness through degree
`2p-1`, positive weights, total mass one after rescaling to `[0,1]`), giving `8 M 2^{-2p}`;
the factor `32 M₀ 2^{-2p}` of the note is the same bound on `[-1,1]` (mass `2`) with a
cruder constant.  Composite panels are handled by summing this bound over panels.

The Gauss–Legendre rule itself is not constructed here: only its three properties
(nodes in `[0,1]`, nonnegative weights summing to `1`, exactness) are used.
-/

/-- The Chebyshev basis function `T_k(2t-1)` on `[0,1]`. -/
noncomputable def chebT01 (k : ℕ) (t : ℝ) : ℂ :=
  (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (t : ℂ) - 1)

theorem continuous_chebT01 (k : ℕ) : Continuous (chebT01 k) := by
  have h : Continuous (fun z : ℂ => (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval z) :=
    Polynomial.continuous _
  have hc : Continuous (fun t : ℝ => 2 * (t : ℂ) - 1) := by fun_prop
  exact h.comp hc

/-- Partial Chebyshev sum `∑_{k ≤ D} c_k T_k(2t-1)`. -/
noncomputable def chebPartial (c : ℕ → ℂ) (D : ℕ) (t : ℝ) : ℂ :=
  ∑ k ∈ range (D + 1), c k * chebT01 k t

theorem continuous_chebSum (c : ℕ → ℂ) (n : ℕ) :
    Continuous (fun t : ℝ => ∑ k ∈ range n, c k * chebT01 k t) := by
  induction n with
  | zero =>
    simp only [Finset.range_zero, Finset.sum_empty]
    exact continuous_const
  | succ n ih =>
    simp only [Finset.sum_range_succ]
    exact ih.add (continuous_const.mul (continuous_chebT01 n))

theorem continuous_chebPartial (c : ℕ → ℂ) (D : ℕ) : Continuous (chebPartial c D) :=
  continuous_chebSum c (D + 1)

theorem integral_chebSum (c : ℕ → ℂ) (n : ℕ) :
    ∫ t in (0 : ℝ)..1, ∑ k ∈ range n, c k * chebT01 k t
      = ∑ k ∈ range n, ∫ t in (0 : ℝ)..1, c k * chebT01 k t := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [Finset.sum_range_succ]
    have h1 : IntervalIntegrable (fun t : ℝ => ∑ k ∈ range n, c k * chebT01 k t)
        MeasureTheory.volume 0 1 := (continuous_chebSum c n).intervalIntegrable 0 1
    have h2 : IntervalIntegrable (fun t : ℝ => c n * chebT01 n t)
        MeasureTheory.volume 0 1 :=
      (continuous_const.mul (continuous_chebT01 n)).intervalIntegrable 0 1
    rw [intervalIntegral.integral_add h1 h2, ih]

/-- A positive-weight quadrature rule on `[0,1]`, exact on `T_k(2t-1)` for `k ≤ D`. -/
structure PosRule (D : ℕ) where
  n : ℕ
  x : Fin n → ℝ
  w : Fin n → ℝ
  hx : ∀ i, 0 ≤ x i ∧ x i ≤ 1
  hw : ∀ i, 0 ≤ w i
  hmass : ∑ i, w i = 1
  hexact : ∀ k : ℕ, k ≤ D →
    ∑ i, (w i : ℂ) * chebT01 k (x i) = ∫ t in (0 : ℝ)..1, chebT01 k t

/-- Exactness extends by linearity to all partial Chebyshev sums. -/
theorem PosRule.exact_partial {D : ℕ} (R : PosRule D) (c : ℕ → ℂ) :
    ∑ i, (R.w i : ℂ) * chebPartial c D (R.x i) = ∫ t in (0 : ℝ)..1, chebPartial c D t := by
  have h1 : ∀ i, (R.w i : ℂ) * chebPartial c D (R.x i)
      = ∑ k ∈ range (D + 1), c k * ((R.w i : ℂ) * chebT01 k (R.x i)) := by
    intro i
    unfold chebPartial
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  have h2 : ∀ k ∈ range (D + 1),
      ∑ i, c k * ((R.w i : ℂ) * chebT01 k (R.x i))
        = c k * ∫ t in (0 : ℝ)..1, chebT01 k t := by
    intro k hk
    rw [← Finset.mul_sum, R.hexact k (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk))]
  calc ∑ i, (R.w i : ℂ) * chebPartial c D (R.x i)
      = ∑ i, ∑ k ∈ range (D + 1), c k * ((R.w i : ℂ) * chebT01 k (R.x i)) :=
        Finset.sum_congr rfl fun i _ => h1 i
    _ = ∑ k ∈ range (D + 1), ∑ i, c k * ((R.w i : ℂ) * chebT01 k (R.x i)) :=
        Finset.sum_comm
    _ = ∑ k ∈ range (D + 1), c k * ∫ t in (0 : ℝ)..1, chebT01 k t :=
        Finset.sum_congr rfl h2
    _ = ∑ k ∈ range (D + 1), ∫ t in (0 : ℝ)..1, c k * chebT01 k t :=
        Finset.sum_congr rfl fun k _ => by rw [intervalIntegral.integral_const_mul]
    _ = ∫ t in (0 : ℝ)..1, ∑ k ∈ range (D + 1), c k * chebT01 k t :=
        (integral_chebSum c (D + 1)).symm

/-- Every real point of `[0,1]` lies in the filled Bernstein ellipse `E₂`. -/
theorem real_mem_filledE2 {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : (x : ℂ) ∈ filledE2 := by
  have hcos : Real.cos (Real.arccos (2 * x - 1)) = 2 * x - 1 :=
    Real.cos_arccos (by linarith) (by linarith)
  refine ⟨Complex.exp ((Real.arccos (2 * x - 1) : ℂ) * Complex.I), ?_, ?_,
    (jouk01_exp x _ hcos).symm⟩
  · rw [Complex.norm_exp_ofReal_mul_I]
    norm_num
  · rw [Complex.norm_exp_ofReal_mul_I]
    norm_num

/-- **Quadrature error (abstract form of eq. (8)).**
For `f` holomorphic on an open `U ⊇ E₂` and bounded by `M` on `E₂`, a positive rule of mass one
that is exact through Chebyshev degree `D` has error at most `4 M 2^{-D}` on `[0,1]`. -/
theorem quad_error_of_posRule {D : ℕ} (R : PosRule D) (f : ℂ → ℂ) (U : Set ℂ)
    (hU : IsOpen U) (hf : DifferentiableOn ℂ f U) (hsub : filledE2 ⊆ U) (M : ℝ)
    (hM : ∀ t ∈ filledE2, ‖f t‖ ≤ M) :
    ‖∑ i, (R.w i : ℂ) * f (R.x i) - ∫ t in (0 : ℝ)..1, f (t : ℂ)‖
      ≤ 4 * M * (1 / 2 : ℝ) ^ D := by
  obtain ⟨c, -, happ⟩ := chebyshev_approx_E2 f U hU hf hsub M hM
  have hfc : ContinuousOn (fun t : ℝ => f (t : ℂ)) (Set.Icc 0 1) :=
    hf.continuousOn.comp Complex.continuous_ofReal.continuousOn
      (fun t ht => hsub (real_mem_filledE2 ht.1 ht.2))
  have hfi : IntervalIntegrable (fun t : ℝ => f (t : ℂ)) MeasureTheory.volume 0 1 :=
    hfc.intervalIntegrable_of_Icc zero_le_one
  have hPi : IntervalIntegrable (chebPartial c D) MeasureTheory.volume 0 1 :=
    (continuous_chebPartial c D).intervalIntegrable 0 1
  have hP : ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      ‖f (t : ℂ) - chebPartial c D t‖ ≤ 2 * M * (1 / 2 : ℝ) ^ D :=
    fun t h0 h1 => happ D t h0 h1
  have hex := R.exact_partial c
  have e1 : ∑ i, (R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i))
      = ∑ i, (R.w i : ℂ) * f (R.x i) - ∑ i, (R.w i : ℂ) * chebPartial c D (R.x i) := by
    simp only [mul_sub, Finset.sum_sub_distrib]
  have e2 : ∫ t in (0 : ℝ)..1, (f (t : ℂ) - chebPartial c D t)
      = (∫ t in (0 : ℝ)..1, f (t : ℂ)) - ∫ t in (0 : ℝ)..1, chebPartial c D t :=
    intervalIntegral.integral_sub hfi hPi
  have key : ∑ i, (R.w i : ℂ) * f (R.x i) - ∫ t in (0 : ℝ)..1, f (t : ℂ)
      = (∑ i, (R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i)))
        - ∫ t in (0 : ℝ)..1, (f (t : ℂ) - chebPartial c D t) := by
    rw [e2, e1, hex]
    ring
  have b1 : ‖∑ i, (R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i))‖
      ≤ 2 * M * (1 / 2 : ℝ) ^ D :=
    calc ‖∑ i, (R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i))‖
        ≤ ∑ i, ‖(R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i))‖ := norm_sum_le _ _
      _ ≤ ∑ i, R.w i * (2 * M * (1 / 2 : ℝ) ^ D) := by
          refine Finset.sum_le_sum fun i _ => ?_
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (R.hw i)]
          exact mul_le_mul_of_nonneg_left (hP _ (R.hx i).1 (R.hx i).2) (R.hw i)
      _ = 2 * M * (1 / 2 : ℝ) ^ D := by rw [← Finset.sum_mul, R.hmass, one_mul]
  have b2 : ‖∫ t in (0 : ℝ)..1, (f (t : ℂ) - chebPartial c D t)‖
      ≤ 2 * M * (1 / 2 : ℝ) ^ D := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const
      (a := (0 : ℝ)) (b := 1) (C := 2 * M * (1 / 2 : ℝ) ^ D)
      (f := fun t : ℝ => f (t : ℂ) - chebPartial c D t)
      (fun t ht => by
        rw [Set.uIoc_of_le zero_le_one] at ht
        exact hP t ht.1.le ht.2)
    simpa using h
  rw [key]
  calc ‖(∑ i, (R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i)))
        - ∫ t in (0 : ℝ)..1, (f (t : ℂ) - chebPartial c D t)‖
      ≤ ‖∑ i, (R.w i : ℂ) * (f (R.x i) - chebPartial c D (R.x i))‖
        + ‖∫ t in (0 : ℝ)..1, (f (t : ℂ) - chebPartial c D t)‖ := norm_sub_le _ _
    _ ≤ 2 * M * (1 / 2 : ℝ) ^ D + 2 * M * (1 / 2 : ℝ) ^ D := add_le_add b1 b2
    _ = 4 * M * (1 / 2 : ℝ) ^ D := by ring

/-- Gauss–Legendre form: a `p`-point rule (`p = q + 1`) is exact through degree `2p - 1 = 2q + 1`,
so the error is at most `8 M 2^{-2p}`. -/
theorem quad_error_gauss {q : ℕ} (R : PosRule (2 * q + 1)) (f : ℂ → ℂ) (U : Set ℂ)
    (hU : IsOpen U) (hf : DifferentiableOn ℂ f U) (hsub : filledE2 ⊆ U) (M : ℝ)
    (hM : ∀ t ∈ filledE2, ‖f t‖ ≤ M) :
    ‖∑ i, (R.w i : ℂ) * f (R.x i) - ∫ t in (0 : ℝ)..1, f (t : ℂ)‖
      ≤ 8 * M * (1 / 2 : ℝ) ^ (2 * (q + 1)) := by
  have h := quad_error_of_posRule R f U hU hf hsub M hM
  calc _ ≤ 4 * M * (1 / 2 : ℝ) ^ (2 * q + 1) := h
    _ = 8 * M * (1 / 2 : ℝ) ^ (2 * (q + 1)) := by
        rw [show 2 * (q + 1) = (2 * q + 1) + 1 by ring, pow_succ]
        ring

end DirichletDivisor
