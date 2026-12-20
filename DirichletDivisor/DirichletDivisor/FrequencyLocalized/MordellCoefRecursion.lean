module

public import DirichletDivisor.FrequencyLocalized.MordellSechSeries
public import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

@[expose] public section

set_option linter.style.whitespace false

/-!
# A computable recursion for the Taylor coefficients of `e^{-πσz²}/cosh(πθz)`

`mordellCoef σ j` (the coefficients driving the remainder `Rapprox`) was defined only through
`cauchyPowerSeries`. Here we prove

  `∑_{i ≤ j} hcoef i · mordellCoef σ (j - i) = gcoef σ j`,

with `hcoef i = a^i/i!` for even `i` (else `0`), `a = πθ`, and `gcoef σ j = (-πσ)^{j/2}/(j/2)!`
for even `j` (else `0`). Since `hcoef 0 = 1`, this determines `mordellCoef σ j` from the
earlier ones by a finite recurrence using only `+`, `×`, and powers of `a` and `πσ`, which is
what a fixed-point evaluator needs.

Route: `mordellCoef σ j = f^{(j)}(0)/j!` (uniqueness of power series), Leibniz for
`cosh(a z) · f = exp(-πσ z²)` near `0`, `(cosh(a·))^{(i)}(0)`, and the ODE `g' = -2πσ z g`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `a = πθ`. -/
noncomputable def mordellA : ℂ := (Real.pi : ℂ) * mordellTheta

/-- The Gaussian numerator `e^{-πσ z²}`. -/
noncomputable def mordellGauss (σ : ℝ) (z : ℂ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2)

/-- Taylor coefficients of `cosh(a z)`: `a^i/i!` for even `i`, else `0`. -/
noncomputable def mordellHcoef (i : ℕ) : ℂ :=
  if Even i then mordellA ^ i / (i.factorial : ℂ) else 0

/-- Taylor coefficients of `e^{-πσ z²}`. -/
noncomputable def mordellGt (σ : ℝ) (k : ℕ) : ℂ :=
  (-((Real.pi * σ : ℝ) : ℂ)) ^ k / (k.factorial : ℂ)

/-- Taylor coefficient `j` of `e^{-πσ z²}`. -/
noncomputable def mordellGaussCoef (σ : ℝ) (j : ℕ) : ℂ :=
  if Even j then mordellGt σ (j / 2) else 0

theorem mordellCoef_eq_iteratedDeriv (σ : ℝ) (j : ℕ) :
    mordellCoef σ j = iteratedDeriv j (sechGauss σ) 0 / (j.factorial : ℂ) := by
  have h1 := (hasFPowerSeriesOnBall_sechGauss σ).hasFPowerSeriesAt
  have hA : AnalyticAt ℂ (sechGauss σ) 0 := h1.analyticAt
  have h2 := hA.hasFPowerSeriesAt
  have h3 := h1.eq_formalMultilinearSeries h2
  unfold mordellCoef
  rw [h3, FormalMultilinearSeries.coeff_ofScalars]

theorem sech_mul_cosh_eventually (σ : ℝ) :
    Filter.EventuallyEq (nhds (0 : ℂ))
      ((fun z : ℂ => Complex.cosh (mordellA * z)) * sechGauss σ) (mordellGauss σ) := by
  have hmem : Metric.ball (0 : ℂ) (1 / 4) ∈ nhds (0 : ℂ) :=
    Metric.ball_mem_nhds 0 (by norm_num)
  filter_upwards [hmem] with z hz
  have hz' : ‖z‖ ≤ 1 / 4 := (mem_ball_zero_iff.1 hz).le
  have hne : Complex.cosh ((Real.pi : ℂ) * mordellTheta * z) ≠ 0 := by
    intro h0
    have h1 := half_le_norm_cosh_small z hz'
    rw [h0, norm_zero] at h1
    linarith
  show Complex.cosh ((Real.pi : ℂ) * mordellTheta * z) *
      (Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2) /
        Complex.cosh ((Real.pi : ℂ) * mordellTheta * z)) =
    Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * z ^ 2)
  field_simp

theorem coshScaled_iteratedDeriv_zero (i : ℕ) :
    iteratedDeriv i (fun z : ℂ => Complex.cosh (mordellA * z)) 0 =
      if Even i then mordellA ^ i else 0 := by
  have key := congrFun
    (iteratedDeriv_comp_const_mul (Complex.contDiff_cosh (n := i)) mordellA) 0
  rw [key]
  rcases Nat.even_or_odd' i with ⟨k, hk | hk⟩
  · subst hk
    rw [Complex.iteratedDeriv_even_cosh]
    simp
  · subst hk
    rw [Complex.iteratedDeriv_odd_cosh]
    have hne : ¬ Even (2 * k + 1) := Nat.not_even_iff_odd.2 ⟨k, rfl⟩
    rw [if_neg hne]
    simp

theorem leibniz_at_zero (σ : ℝ) (j : ℕ) :
    iteratedDeriv j (mordellGauss σ) 0 =
      ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) *
        iteratedDeriv i (fun z : ℂ => Complex.cosh (mordellA * z)) 0 *
          iteratedDeriv (j - i) (sechGauss σ) 0 := by
  have hh : ContDiffAt ℂ j (fun z : ℂ => Complex.cosh (mordellA * z)) 0 :=
    (Complex.contDiff_cosh.comp (contDiff_const.mul contDiff_id)).contDiffAt
  have hf : ContDiffAt ℂ j (sechGauss σ) 0 :=
    (hasFPowerSeriesOnBall_sechGauss σ).analyticAt.contDiffAt
  rw [← (sech_mul_cosh_eventually σ).iteratedDeriv_eq j]
  exact iteratedDeriv_mul hh hf

/-- The recursion for the Taylor coefficients of `sechGauss`, in terms of Gaussian-numerator
coefficients (first form, with the Gaussian derivative left abstract). -/
theorem mordellCoef_recursion_aux (σ : ℝ) (j : ℕ) :
    ∑ i ∈ Finset.range (j + 1), mordellHcoef i * mordellCoef σ (j - i) =
      iteratedDeriv j (mordellGauss σ) 0 / (j.factorial : ℂ) := by
  rw [leibniz_at_zero σ j, Finset.sum_div]
  refine Finset.sum_congr rfl (fun i hi => ?_)
  have hij : i ≤ j := Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)
  rw [mordellCoef_eq_iteratedDeriv]
  have hH : mordellHcoef i =
      iteratedDeriv i (fun z : ℂ => Complex.cosh (mordellA * z)) 0 / (i.factorial : ℂ) := by
    rw [coshScaled_iteratedDeriv_zero]
    unfold mordellHcoef
    split_ifs <;> simp
  rw [hH]
  have hc : ((j.choose i : ℕ) : ℂ) * (i.factorial : ℂ) * ((j - i).factorial : ℂ) =
      (j.factorial : ℂ) := by
    exact_mod_cast Nat.choose_mul_factorial_mul_factorial hij
  have hch : ((j.choose i : ℕ) : ℂ) ≠ 0 := by
    exact_mod_cast (Nat.choose_pos hij).ne'
  have hi : (i.factorial : ℂ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos i).ne'
  have hji : ((j - i).factorial : ℂ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos (j - i)).ne'
  rw [← hc]
  first
  | (field_simp; done)
  | (field_simp; ring)

/-! ### The Gaussian numerator -/

theorem mordellGauss_deriv (σ : ℝ) (z : ℂ) :
    deriv (mordellGauss σ) z =
      2 * (-((Real.pi * σ : ℝ) : ℂ)) * (z * mordellGauss σ z) := by
  have h1 : HasDerivAt (fun z : ℂ => (-((Real.pi * σ : ℝ) : ℂ)) * z ^ 2)
      ((-((Real.pi * σ : ℝ) : ℂ)) * (2 * z)) z := by
    simpa using (hasDerivAt_pow 2 z).const_mul (-((Real.pi * σ : ℝ) : ℂ))
  have h2 := h1.cexp
  unfold mordellGauss
  rw [h2.deriv]
  ring

theorem mordellGauss_zero (σ : ℝ) : iteratedDeriv 0 (mordellGauss σ) 0 = 1 := by
  simp [mordellGauss]

theorem mordellGauss_one (σ : ℝ) : iteratedDeriv 1 (mordellGauss σ) 0 = 0 := by
  rw [iteratedDeriv_one, mordellGauss_deriv]
  simp

theorem mordellGauss_succ_succ (σ : ℝ) (m : ℕ) :
    iteratedDeriv (m + 2) (mordellGauss σ) 0 =
      2 * (-((Real.pi * σ : ℝ) : ℂ)) * ((m : ℂ) + 1) * iteratedDeriv m (mordellGauss σ) 0 := by
  have hgm : ContDiffAt ℂ m (mordellGauss σ) 0 := by
    unfold mordellGauss
    exact (Complex.contDiff_exp.comp
      (contDiff_const.mul (contDiff_id.pow 2))).contDiffAt
  have hg1 : ContDiffAt ℂ (m + 1) (mordellGauss σ) 0 := by
    unfold mordellGauss
    exact (Complex.contDiff_exp.comp
      (contDiff_const.mul (contDiff_id.pow 2))).contDiffAt
  have hid : ContDiffAt ℂ (m + 1) (fun z : ℂ => z) 0 := contDiffAt_id
  have hz : ContDiffAt ℂ (m + 1) ((fun z : ℂ => z) * mordellGauss σ) 0 := hid.mul hg1
  have hd : deriv (mordellGauss σ) = fun z : ℂ =>
      2 * (-((Real.pi * σ : ℝ) : ℂ)) * (z * mordellGauss σ z) :=
    funext (mordellGauss_deriv σ)
  have key : iteratedDeriv (m + 1) (fun z : ℂ =>
        2 * (-((Real.pi * σ : ℝ) : ℂ)) * (z * mordellGauss σ z)) 0 =
      2 * (-((Real.pi * σ : ℝ) : ℂ)) *
        iteratedDeriv (m + 1) ((fun z : ℂ => z) * mordellGauss σ) 0 :=
    iteratedDeriv_const_mul (2 * (-((Real.pi * σ : ℝ) : ℂ))) hz
  have hmul : iteratedDeriv (m + 1) ((fun z : ℂ => z) * mordellGauss σ) 0 =
      ((m : ℂ) + 1) * iteratedDeriv m (mordellGauss σ) 0 := by
    rw [iteratedDeriv_mul hid hg1, Finset.sum_eq_single 1]
    · first
      | (simp [iteratedDeriv_fun_id_zero]; done)
      | (simp [iteratedDeriv_fun_id_zero]; ring)
    · intro b _ hb
      simp [iteratedDeriv_fun_id_zero, hb]
    · intro h
      have h1 : (1 : ℕ) ∈ Finset.range (m + 1 + 1) := Finset.mem_range.2 (by omega)
      exact absurd h1 h
  rw [show m + 2 = (m + 1) + 1 from rfl, iteratedDeriv_succ', hd, key, hmul]
  ring

/-- Even Taylor coefficients of the Gaussian numerator. -/
theorem mordellGauss_even (σ : ℝ) (k : ℕ) :
    iteratedDeriv (2 * k) (mordellGauss σ) 0 / ((2 * k).factorial : ℂ) = mordellGt σ k := by
  induction k with
  | zero => simp [mordellGauss_zero, mordellGt]
  | succ k ih =>
    have hne : ((2 * k).factorial : ℂ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos _).ne'
    have ih' : iteratedDeriv (2 * k) (mordellGauss σ) 0 =
        mordellGt σ k * ((2 * k).factorial : ℂ) := (div_eq_iff hne).1 ih
    have hf : ((2 * (k + 1)).factorial : ℂ) =
        (2 * (k : ℂ) + 2) * (2 * (k : ℂ) + 1) * ((2 * k).factorial : ℂ) := by
      rw [show 2 * (k + 1) = (2 * k + 1) + 1 from by ring, Nat.factorial_succ,
        Nat.factorial_succ]
      push_cast
      ring
    rw [show 2 * (k + 1) = 2 * k + 2 from by ring, mordellGauss_succ_succ, ih']
    rw [show 2 * k + 2 = 2 * (k + 1) from by ring, hf]
    unfold mordellGt
    rw [Nat.factorial_succ]
    have hk : (k.factorial : ℂ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos _).ne'
    have hk1 : ((k : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero k
    have h2k1 : (2 * (k : ℂ) + 1) ≠ 0 := by exact_mod_cast (by omega : 2 * k + 1 ≠ 0)
    push_cast
    field_simp
    ring

/-- Odd Taylor coefficients of the Gaussian numerator vanish. -/
theorem mordellGauss_odd (σ : ℝ) (k : ℕ) :
    iteratedDeriv (2 * k + 1) (mordellGauss σ) 0 = 0 := by
  induction k with
  | zero => simpa using mordellGauss_one σ
  | succ k ih =>
    rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 2 from by ring, mordellGauss_succ_succ, ih]
    simp

/-- **Recursion for the Taylor coefficients of `e^{-πσz²}/cosh(πθz)`.** With `hcoef 0 = 1`
this determines `mordellCoef σ j` from `mordellCoef σ 0, …, mordellCoef σ (j-1)`. -/
theorem mordellCoef_recursion (σ : ℝ) (j : ℕ) :
    ∑ i ∈ Finset.range (j + 1), mordellHcoef i * mordellCoef σ (j - i) =
      mordellGaussCoef σ j := by
  rw [mordellCoef_recursion_aux]
  rcases Nat.even_or_odd' j with ⟨k, hk | hk⟩
  · subst hk
    have he : Even (2 * k) := even_two_mul k
    unfold mordellGaussCoef
    rw [if_pos he, show 2 * k / 2 = k from by omega]
    exact mordellGauss_even σ k
  · subst hk
    have ho : ¬ Even (2 * k + 1) := Nat.not_even_iff_odd.2 ⟨k, rfl⟩
    unfold mordellGaussCoef
    rw [if_neg ho, mordellGauss_odd]
    simp

end ThreeTen
end DirichletDivisor
