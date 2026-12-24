module

public import DirichletDivisor.FrequencyLocalized.AiryLinSmall

@[expose] public section

set_option linter.style.whitespace false

/-!
# The window approximant with well-conditioned moments

`airyLinApproxSel` is `airyLinApprox` with every `airyLinMom` replaced by `linMomSel`, so no piece
divides by a small `2πi η3`.  `airyLinApprox_sub_sel_le` bounds the change: on a piece with
`|t| ≤ M ≤ 1` the two approximants differ by at most
`exp(2π(|c| + |η4|)) · (nm+1)/(nm! nm) · |b - a|`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def airyLinApproxSel (c η4 η3 η0 a b M : ℝ) (j n nm : ℕ) : ℂ :=
  ∑ m ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
    ∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
      (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
        linMomSel η3 a b M (j + 2 * m + i) nm)

theorem phase_norm_one (η0 : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ))‖ = 1 := by
  have h : 2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ) =
      ((2 * Real.pi * η0 : ℝ) : ℂ) * Complex.I := by push_cast; ring
  rw [h, Complex.norm_exp_ofReal_mul_I]

theorem taylorCoeff_norm (m : ℕ) :
    ‖((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ))‖ =
      (2 * Real.pi) ^ m / (m.factorial : ℝ) := by
  have h : 2 * (Real.pi : ℂ) * Complex.I = ((2 * Real.pi : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h, norm_div, norm_pow, norm_mul, Complex.norm_I, mul_one, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi),
    Complex.norm_natCast]

/-- Binomial sum of perturbed moments. -/
theorem binom_sum_diff_le (c η4 : ℝ) (e : ℂ) (he : ‖e‖ = 1) (X Y : ℕ → ℂ) (D : ℝ)
    (hD : 0 ≤ D) (hXY : ∀ k, ‖X k - Y k‖ ≤ D) (m j : ℕ) :
    ‖(∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
          (e * X (j + 2 * m + i))) -
        (∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
          (e * Y (j + 2 * m + i)))‖ ≤ (|c| + |η4|) ^ m * D := by
  rw [← Finset.sum_sub_distrib]
  have hterm : ∀ i ∈ Finset.range (m + 1),
      ‖(m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) * (e * X (j + 2 * m + i)) -
        (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) * (e * Y (j + 2 * m + i))‖ ≤
      |c| ^ i * |η4| ^ (m - i) * (m.choose i : ℝ) * D := by
    intro i _
    have he1 : (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) * (e * X (j + 2 * m + i)) -
        (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) * (e * Y (j + 2 * m + i)) =
        ((m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) * e) *
          (X (j + 2 * m + i) - Y (j + 2 * m + i)) := by ring
    rw [he1, norm_mul, norm_mul, norm_mul, norm_mul, he, mul_one, norm_pow, norm_pow,
      Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs,
      Complex.norm_natCast]
    calc (m.choose i : ℝ) * |c| ^ i * |η4| ^ (m - i) * ‖X (j + 2 * m + i) - Y (j + 2 * m + i)‖
        ≤ (m.choose i : ℝ) * |c| ^ i * |η4| ^ (m - i) * D :=
          mul_le_mul_of_nonneg_left (hXY _) (by positivity)
      _ = |c| ^ i * |η4| ^ (m - i) * (m.choose i : ℝ) * D := by ring
  refine (norm_sum_le _ _).trans ((Finset.sum_le_sum hterm).trans (le_of_eq ?_))
  rw [← Finset.sum_mul, ← add_pow]

theorem airyLinApprox_sub_sel_le (c η4 η3 η0 a b M : ℝ) (j n nm : ℕ) (hnm : 0 < nm)
    (hab : a ≤ b) (hM : ∀ t ∈ Set.Icc a b, |t| ≤ M) (hM1 : M ≤ 1) :
    ‖airyLinApprox c η4 η3 η0 a b j n - airyLinApproxSel c η4 η3 η0 a b M j n nm‖ ≤
      Real.exp (2 * Real.pi * (|c| + |η4|)) *
        (((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) * |b - a|) := by
  have hM0 : 0 ≤ M := by
    have := hM a ⟨le_refl a, hab⟩
    exact (abs_nonneg a).trans this
  set T : ℝ := ((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) with hTdef
  have hT0 : 0 ≤ T := by rw [hTdef]; positivity
  have hD0 : 0 ≤ T * |b - a| := by positivity
  have hmom : ∀ k : ℕ, ‖airyLinMom η3 a b k - linMomSel η3 a b M k nm‖ ≤ T * |b - a| := by
    intro k
    have h := linMomSel_err η3 a b M k nm hnm hab hM
    rw [airyLinMom_integral] at h
    refine h.trans ?_
    have hMk : M ^ k ≤ 1 := pow_le_one₀ hM0 hM1
    calc M ^ k * T * |b - a| ≤ 1 * T * |b - a| := by
          apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
          exact mul_le_mul_of_nonneg_right hMk hT0
      _ = T * |b - a| := by ring
  unfold airyLinApprox airyLinApproxSel
  rw [← Finset.sum_sub_distrib]
  have hstep : ∀ m ∈ Finset.range n,
      ‖((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
          (∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
            (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
              airyLinMom η3 a b (j + 2 * m + i))) -
        ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) *
          (∑ i ∈ Finset.range (m + 1), (m.choose i : ℂ) * (c : ℂ) ^ i * (η4 : ℂ) ^ (m - i) *
            (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)) *
              linMomSel η3 a b M (j + 2 * m + i) nm))‖ ≤
      (2 * Real.pi * (|c| + |η4|)) ^ m / (m.factorial : ℝ) * (T * |b - a|) := by
    intro m _
    rw [← mul_sub, norm_mul, taylorCoeff_norm]
    have hb := binom_sum_diff_le c η4 (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (η0 : ℂ)))
      (phase_norm_one η0) (fun k => airyLinMom η3 a b k)
      (fun k => linMomSel η3 a b M k nm) (T * |b - a|) hD0 hmom m j
    calc (2 * Real.pi) ^ m / (m.factorial : ℝ) * _
        ≤ (2 * Real.pi) ^ m / (m.factorial : ℝ) * ((|c| + |η4|) ^ m * (T * |b - a|)) :=
          mul_le_mul_of_nonneg_left hb (by positivity)
      _ = (2 * Real.pi * (|c| + |η4|)) ^ m / (m.factorial : ℝ) * (T * |b - a|) := by
          have hbase : (2 * Real.pi * (|c| + |η4|)) ^ m =
              (2 * Real.pi) ^ m * (|c| + |η4|) ^ m := mul_pow _ _ m
          rw [hbase]
          ring
  refine (norm_sum_le _ _).trans ((Finset.sum_le_sum hstep).trans ?_)
  rw [← Finset.sum_mul]
  refine mul_le_mul_of_nonneg_right ?_ hD0
  have hx : (0 : ℝ) ≤ 2 * Real.pi * (|c| + |η4|) := by positivity
  have hsum : ∑ m ∈ Finset.range n, (2 * Real.pi * (|c| + |η4|)) ^ m / (m.factorial : ℝ) ≤
      Real.exp (2 * Real.pi * (|c| + |η4|)) := by
    first
      | exact Real.sum_le_exp_of_nonneg hx n
      | exact Real.sum_le_exp_of_nonneg n hx
      | exact Real.sum_div_factorial_le_exp hx n
  exact hsum

end ThreeTen
end DirichletDivisor
