module
public import DirichletDivisor.Composite

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-! # `E_GL`: node/weight perturbation of the composite rule (§4, "Explicit Gauss-node ...")

What is formalized here (everything that is pure analysis/arithmetic):
* `term_perturb`, `composite_perturb`, `composite_perturb_bound`: if nodes move by `≤ η` and
  weights by `≤ ω`, with `‖f‖ ≤ M0` and `f` `M1`-Lipschitz on the real panel, the composite
  rule moves by at most `J n ω M0 + M1 η ∑ w`.
* `weight_enclosure`: `w = 2/D(x)`, `D ≥ 1`, `|D̃ - D| ≤ 4p⁶η ≤ 1/2` ⇒ `|2/D̃ - 2/D| ≤ 16p⁶η`.
* `half_pow_le_inv_pow`: `q log 2 ≥ 47 log N` ⇒ `2^{-q} ≤ N^{-47}`.
* `egl_numeric`: for `N ≥ 2^65536`, `16 (80 L)^7 (660 N² L³) N^{-47} ≤ N^{-35}`.

Markov's inequality (`‖P_p'‖ ≤ p²`) and the Sturm/bisection isolation of the roots are *inputs*
(they enter only through the hypotheses `|D' - D| ≤ 4p⁶η`, `|x̃ - x| ≤ η`).
-/

theorem term_perturb (f : ℝ → ℂ) (w w' x x' M0 M1 ω η : ℝ) (hw : 0 ≤ w)
    (hf : ‖f x'‖ ≤ M0) (hlip : ‖f x' - f x‖ ≤ M1 * η) (hω : |w' - w| ≤ ω) :
    ‖(w' : ℂ) * f x' - (w : ℂ) * f x‖ ≤ ω * M0 + w * (M1 * η) := by
  have e : (w' : ℂ) * f x' - (w : ℂ) * f x
      = ((w' - w : ℝ) : ℂ) * f x' + (w : ℂ) * (f x' - f x) := by
    push_cast
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
    Real.norm_eq_abs, abs_of_nonneg hw]
  have h1 : |w' - w| * ‖f x'‖ ≤ ω * M0 :=
    mul_le_mul hω hf (norm_nonneg _) ((abs_nonneg _).trans hω)
  have h2 : w * ‖f x' - f x‖ ≤ w * (M1 * η) := mul_le_mul_of_nonneg_left hlip hw
  linarith

/-- Composite perturbation, with the double-sum bound. -/
theorem composite_perturb (n : ℕ) (J : ℕ) (f : ℝ → ℂ) (w w' x x' : ℕ → Fin n → ℝ)
    (M0 M1 ω η : ℝ)
    (hw : ∀ j i, 0 ≤ w j i)
    (hf : ∀ j i, ‖f (x' j i)‖ ≤ M0)
    (hlip : ∀ j i, ‖f (x' j i) - f (x j i)‖ ≤ M1 * η)
    (hω : ∀ j i, |w' j i - w j i| ≤ ω) :
    ‖∑ j ∈ range J, ∑ i, (w' j i : ℂ) * f (x' j i)
        - ∑ j ∈ range J, ∑ i, (w j i : ℂ) * f (x j i)‖
      ≤ ∑ j ∈ range J, ∑ i, (ω * M0 + w j i * (M1 * η)) := by
  have e : ∑ j ∈ range J, ∑ i, (w' j i : ℂ) * f (x' j i)
        - ∑ j ∈ range J, ∑ i, (w j i : ℂ) * f (x j i)
      = ∑ j ∈ range J, ∑ i, ((w' j i : ℂ) * f (x' j i) - (w j i : ℂ) * f (x j i)) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_sub_distrib]
  rw [e]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  exact term_perturb f (w j i) (w' j i) (x j i) (x' j i) M0 M1 ω η (hw j i)
    (hf j i) (hlip j i) (hω j i)

/-- Composite perturbation with total weight `≤ W`: error `≤ J n ω M0 + M1 η W`. -/
theorem composite_perturb_bound (n : ℕ) (J : ℕ) (f : ℝ → ℂ) (w w' x x' : ℕ → Fin n → ℝ)
    (M0 M1 ω η W : ℝ)
    (hw : ∀ j i, 0 ≤ w j i)
    (hf : ∀ j i, ‖f (x' j i)‖ ≤ M0)
    (hlip : ∀ j i, ‖f (x' j i) - f (x j i)‖ ≤ M1 * η)
    (hω : ∀ j i, |w' j i - w j i| ≤ ω)
    (hW : ∑ j ∈ range J, ∑ i, w j i ≤ W) (hM1 : 0 ≤ M1 * η) :
    ‖∑ j ∈ range J, ∑ i, (w' j i : ℂ) * f (x' j i)
        - ∑ j ∈ range J, ∑ i, (w j i : ℂ) * f (x j i)‖
      ≤ (J : ℝ) * n * (ω * M0) + M1 * η * W := by
  refine (composite_perturb n J f w w' x x' M0 M1 ω η hw hf hlip hω).trans ?_
  have hs : ∑ j ∈ range J, ∑ i : Fin n, (ω * M0 + w j i * (M1 * η))
      = (J : ℝ) * n * (ω * M0) + (M1 * η) * ∑ j ∈ range J, ∑ i, w j i := by
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    rw [Finset.mul_sum]
    simp only [Finset.mul_sum]
    exact congrArg₂ (fun x y => x + y) (by ring)
      (Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring)
  rw [hs]
  nlinarith [mul_le_mul_of_nonneg_left hW hM1]

/-- Weight enclosure: `w = 2/D(x)`. -/
theorem weight_enclosure (D D' p η : ℝ) (hD : 1 ≤ D) (hη : 0 ≤ η)
    (hd : |D' - D| ≤ 4 * p ^ 6 * η) (hsmall : 4 * p ^ 6 * η ≤ 1 / 2) :
    |2 / D' - 2 / D| ≤ 16 * p ^ 6 * η := by
  have h1 := abs_le.1 hd
  have hD' : 1 / 2 ≤ D' := by linarith [h1.1]
  have hDpos : 0 < D := by linarith
  have hD'pos : 0 < D' := by linarith
  have key : 2 / D' - 2 / D = 2 * (D - D') / (D * D') := by
    field_simp
  have hp : 0 ≤ p ^ 6 := by positivity
  rw [key, abs_div, abs_of_pos (mul_pos hDpos hD'pos), div_le_iff₀ (mul_pos hDpos hD'pos)]
  have h2 : |2 * (D - D')| ≤ 8 * p ^ 6 * η := by
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_sub_comm]
    linarith
  have h3 : 1 / 2 ≤ D * D' := by nlinarith
  have h4 : 0 ≤ 16 * p ^ 6 * η := by positivity
  nlinarith [mul_le_mul_of_nonneg_left h3 h4]

/-- `q log 2 ≥ 47 log N` ⇒ `2^{-q} ≤ N^{-47}`. -/
theorem half_pow_le_inv_pow (N : ℝ) (q : ℕ) (hN : 1 < N)
    (hq : 47 * Real.log N ≤ (q : ℝ) * Real.log 2) :
    (1 / 2 : ℝ) ^ q ≤ (1 / N) ^ 47 := by
  have hNpos : 0 < N := by linarith
  have hpow : (1 / 2 : ℝ) ^ q = Real.exp (-((q : ℝ) * Real.log 2)) := by
    rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 1 / 2), one_div,
      Real.log_inv]
    congr 1
    ring
  have h47 : Real.exp (47 * Real.log N) = N ^ 47 := by
    rw [show (47 : ℝ) = ((47 : ℕ) : ℝ) by norm_num, Real.exp_nat_mul, Real.exp_log hNpos]
  have hinv : (1 / N) ^ 47 = Real.exp (-(47 * Real.log N)) := by
    rw [Real.exp_neg, h47, one_div, inv_pow]
  rw [hpow, hinv]
  exact Real.exp_le_exp.2 (by linarith)

theorem sixty_log_le (N : ℝ) (hN : (14400 : ℝ) ≤ N) : 60 * Real.log N ≤ N := by
  have hN0 : 0 < N := by linarith
  have hs : (120 : ℝ) ≤ Real.sqrt N := by
    apply Real.le_sqrt_of_sq_le
    have : (120 : ℝ) ^ 2 = 14400 := by norm_num
    rw [this]
    exact hN
  have hs0 : 0 < Real.sqrt N := by linarith
  have hlog : Real.log (Real.sqrt N) = Real.log N / 2 := Real.log_sqrt hN0.le
  have hle : Real.log (Real.sqrt N) ≤ Real.sqrt N - 1 := Real.log_le_sub_one_of_pos hs0
  have hmul : Real.sqrt N * Real.sqrt N = N := Real.mul_self_sqrt hN0.le
  have hp := mul_le_mul_of_nonneg_right hs hs0.le
  linarith

/-- `2^65536 ≥ 14400`. -/
theorem big_pow_ge : (14400 : ℝ) ≤ (2 : ℝ) ^ 65536 := by
  have h1 : (2 : ℝ) ^ 14 ≤ (2 : ℝ) ^ 65536 := by
    first
      | exact pow_le_pow_right₀ (by norm_num) (by norm_num)
      | exact pow_le_pow_right (by norm_num) (by norm_num)
  have h2 : (14400 : ℝ) ≤ (2 : ℝ) ^ 14 := by norm_num
  exact le_trans h2 h1

/-- **`E_GL ≤ N^{-35}`.**  With `p ≤ 80 L`, `M0, M1 ≤ 220 N² L³` (so `M0 + 2 M1 ≤ 660 N² L³`) and
`2^{-q} ≤ N^{-47}`, the bound `16 p⁷ (M0 + 2 M1) 2^{-q}` is at most `N^{-35}` for
`N ≥ 14400` (in particular for `N ≥ 2^65536`, see `egl_numeric_big`).  (The note's displayed
constant `280` should read `16·80⁷·660 ≈ 2.2·10¹⁷`; the conclusion is unaffected.) -/
theorem egl_numeric (N : ℝ) (hN : (14400 : ℝ) ≤ N) :
    16 * (80 * Real.log N) ^ 7 * (660 * N ^ 2 * (Real.log N) ^ 3) * (1 / N) ^ 47
      ≤ (1 / N) ^ 35 := by
  have h1 : (1 : ℝ) < N := by linarith
  have hN0 : 0 < N := by linarith
  have hL : 0 ≤ Real.log N := (Real.log_pos h1).le
  have hs := sixty_log_le N hN
  have hr : Real.log N / N ≤ 1 / 60 := by
    rw [div_le_iff₀ hN0]
    linarith
  have hr0 : 0 ≤ Real.log N / N := div_nonneg hL hN0.le
  have h10 : (Real.log N / N) ^ 10 ≤ (1 / 60) ^ 10 := pow_le_pow_left₀ hr0 hr 10
  have e : 16 * (80 * Real.log N) ^ 7 * (660 * N ^ 2 * (Real.log N) ^ 3) * (1 / N) ^ 47
      = (16 * 80 ^ 7 * 660 * (Real.log N / N) ^ 10) * (1 / N) ^ 35 := by
    first
      | (field_simp; done)
      | (field_simp; ring)
  rw [e]
  have hK : 16 * 80 ^ 7 * 660 * (Real.log N / N) ^ 10 ≤ 1 := by
    calc 16 * 80 ^ 7 * 660 * (Real.log N / N) ^ 10
        ≤ 16 * 80 ^ 7 * 660 * (1 / 60) ^ 10 :=
          mul_le_mul_of_nonneg_left h10 (by norm_num)
      _ ≤ 1 := by norm_num
  have hp : 0 ≤ (1 / N) ^ 35 := by positivity
  nlinarith [mul_le_mul_of_nonneg_right hK hp]

theorem egl_numeric_big (N : ℝ) (hN : (2 : ℝ) ^ 65536 ≤ N) :
    16 * (80 * Real.log N) ^ 7 * (660 * N ^ 2 * (Real.log N) ^ 3) * (1 / N) ^ 47
      ≤ (1 / N) ^ 35 :=
  egl_numeric N (le_trans big_pow_ge hN)

end DirichletDivisor
