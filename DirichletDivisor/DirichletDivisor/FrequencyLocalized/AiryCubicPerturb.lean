module

public import DirichletDivisor.FrequencyLocalized.AiryDispatch

@[expose] public section

set_option linter.style.whitespace false

/-!
# Perturbation in the cubic coefficient (Hiary §4.3 / (5.27), small `c`)

When `2π|c|M³ ≤ 1` on the window (`|y| ≤ M`), `e(c y³)` is expanded in powers of `c`:

`∫ y^j e(c y³ + q(y)) = ∑_{k<n} (2πi c)^k/k! · ∫ y^(j+3k) e(q(y)) + R`,
`‖R‖ ≤ (b-a) M^j (2π|c|M³)^n (n+1)/(n!·n)`.

The inner integrals are the quadratic-phase moments (`airyPhaseTerm 0 η4 η3 η0 (j+3k)`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The quadratic-phase factor `e(η4 y² + η3 y + η0)`. -/
noncomputable def airyQuadPhase (η4 η3 η0 y : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
    ((η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)))

theorem airyQuadPhase_norm (η4 η3 η0 y : ℝ) : ‖airyQuadPhase η4 η3 η0 y‖ = 1 := by
  unfold airyQuadPhase
  have : 2 * (Real.pi : ℂ) * Complex.I * ((η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)) =
      ((2 * Real.pi * (η4 * y ^ 2 + η3 * y + η0) : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [this, Complex.norm_exp_ofReal_mul_I]

theorem airyPhaseTerm_split (c η4 η3 η0 y : ℝ) (j : ℕ) :
    airyPhaseTerm c η4 η3 η0 j y =
      (y : ℂ) ^ j * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3) *
        airyQuadPhase η4 η3 η0 y := by
  unfold airyPhaseTerm airyQuadPhase
  rw [show 2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)) =
      2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3 +
        2 * (Real.pi : ℂ) * Complex.I *
          ((η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)) by ring, Complex.exp_add]
  ring

theorem airyPhaseTerm_zero_c (η4 η3 η0 y : ℝ) (m : ℕ) :
    airyPhaseTerm 0 η4 η3 η0 m y = (y : ℂ) ^ m * airyQuadPhase η4 η3 η0 y := by
  rw [airyPhaseTerm_split]
  simp

theorem airy_cubic_pointwise (c η4 η3 η0 y : ℝ) (j : ℕ) (n : ℕ) :
    airyPhaseTerm c η4 η3 η0 j y -
        ∑ k ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k / (k.factorial : ℂ)) *
          airyPhaseTerm 0 η4 η3 η0 (j + 3 * k) y =
      (y : ℂ) ^ j * (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3) -
        ∑ k ∈ Finset.range n,
          (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3) ^ k / (k.factorial : ℂ)) *
        airyQuadPhase η4 η3 η0 y := by
  have h2 : ∀ k : ℕ, ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k / (k.factorial : ℂ)) *
      airyPhaseTerm 0 η4 η3 η0 (j + 3 * k) y =
      (y : ℂ) ^ j * ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3) ^ k /
        (k.factorial : ℂ)) * airyQuadPhase η4 η3 η0 y := by
    intro k
    rw [airyPhaseTerm_zero_c]
    have hk : (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3) ^ k =
        (2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k * (y : ℂ) ^ (3 * k) := by ring
    rw [hk, pow_add]
    ring
  rw [airyPhaseTerm_split, Finset.sum_congr rfl (fun k _ => h2 k), mul_sub, sub_mul,
    Finset.mul_sum, Finset.sum_mul]

theorem airy_cubic_perturb (c η4 η3 η0 a b M : ℝ) (j n : ℕ) (hab : a ≤ b)
    (hM : ∀ y ∈ Set.Icc a b, |y| ≤ M) (hw : 2 * Real.pi * |c| * M ^ 3 ≤ 1) (hn : 0 < n) :
    ‖(∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y) -
        ∑ k ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k /
            (k.factorial : ℂ)) * ∫ y in a..b, airyPhaseTerm 0 η4 η3 η0 (j + 3 * k) y‖ ≤
      (M ^ j * ((2 * Real.pi * |c| * M ^ 3) ^ n *
        ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹))) * |b - a| := by
  have hint : ∀ (c' : ℝ) (m : ℕ), IntervalIntegrable (airyPhaseTerm c' η4 η3 η0 m)
      MeasureTheory.volume a b := fun c' m => (airyPhaseTerm_continuous c' η4 η3 η0 m).intervalIntegrable a b
  have hsum : ∑ k ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k /
      (k.factorial : ℂ)) * ∫ y in a..b, airyPhaseTerm 0 η4 η3 η0 (j + 3 * k) y =
      ∫ y in a..b, ∑ k ∈ Finset.range n, ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k /
        (k.factorial : ℂ)) * airyPhaseTerm 0 η4 η3 η0 (j + 3 * k) y := by
    first
      | rw [intervalIntegral.integral_finsetSum
          (fun k _ => (hint 0 (j + 3 * k)).const_mul
            ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k / (k.factorial : ℂ)))]
      | rw [intervalIntegral.integral_finset_sum
          (fun k _ => (hint 0 (j + 3 * k)).const_mul
            ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k / (k.factorial : ℂ)))]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [intervalIntegral.integral_const_mul]
  have hI2 : IntervalIntegrable (fun y => ∑ k ∈ Finset.range n,
      ((2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)) ^ k / (k.factorial : ℂ)) *
        airyPhaseTerm 0 η4 η3 η0 (j + 3 * k) y) MeasureTheory.volume a b :=
    (continuous_finset_sum _ (fun k _ =>
      continuous_const.mul (airyPhaseTerm_continuous 0 η4 η3 η0 (j + 3 * k)))).intervalIntegrable a b
  rw [hsum, ← intervalIntegral.integral_sub (hint c j) hI2]
  have hM0 : 0 ≤ M := by
    have := hM a ⟨le_refl a, hab⟩
    exact (abs_nonneg a).trans this
  refine intervalIntegral.norm_integral_le_of_norm_le_const ?_
  intro y hy
  rw [Set.uIoc_of_le hab] at hy
  have hyM : |y| ≤ M := hM y ⟨hy.1.le, hy.2⟩
  rw [airy_cubic_pointwise]
  set z : ℂ := 2 * (Real.pi : ℂ) * Complex.I * (c : ℂ) * (y : ℂ) ^ 3 with hz
  have hzn : ‖z‖ = 2 * Real.pi * |c| * |y| ^ 3 := by
    have : z = ((2 * Real.pi * c * y ^ 3 : ℝ) : ℂ) * Complex.I := by
      rw [hz]; push_cast; ring
    rw [this, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_mul,
      abs_mul, abs_mul, abs_pow, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2),
      abs_of_nonneg Real.pi_pos.le]
  have hy3 : |y| ^ 3 ≤ M ^ 3 := pow_le_pow_left₀ (abs_nonneg y) hyM 3
  have hzM : ‖z‖ ≤ 2 * Real.pi * |c| * M ^ 3 := by
    rw [hzn]
    exact mul_le_mul_of_nonneg_left hy3 (by positivity)
  have hz1 : ‖z‖ ≤ 1 := hzM.trans hw
  have hexp := Complex.exp_bound hz1 hn
  rw [norm_mul, norm_mul, airyQuadPhase_norm, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs]
  have hC0 : 0 ≤ ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by positivity
  have hpow : ‖z‖ ^ n ≤ (2 * Real.pi * |c| * M ^ 3) ^ n :=
    pow_le_pow_left₀ (norm_nonneg _) hzM n
  have hyj : |y| ^ j ≤ M ^ j := pow_le_pow_left₀ (abs_nonneg y) hyM j
  calc |y| ^ j * ‖Complex.exp z - ∑ k ∈ Finset.range n, z ^ k / (k.factorial : ℂ)‖
      ≤ M ^ j * (‖z‖ ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) :=
        mul_le_mul hyj hexp (norm_nonneg _) (pow_nonneg hM0 _)
    _ ≤ M ^ j * ((2 * Real.pi * |c| * M ^ 3) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hpow hC0) (pow_nonneg hM0 _)

end ThreeTen
end DirichletDivisor
