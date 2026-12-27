module

public import DirichletDivisor.FrequencyLocalized.MordellKernelBase
public import DirichletDivisor.FrequencyLocalized.MordellKernel

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact pole / remainder split of the edge Mordell kernel

For `u = -1/2 + s` the integrand of `h(u,σ)` equals `2 N_s(y)` on `y > 0` plus a remainder with
uniform exponential decay: `N_u(y)/cosh(πθy) = 2 N_s(y) - N_s(y) e^{-w}/cosh w`, `w = πθy`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

theorem norm_mordellNum (σ u y : ℝ) :
    ‖mordellNum σ u y‖ = Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * u * (Real.sqrt 2 / 2) * y) := by
  unfold mordellNum
  rw [Complex.norm_exp]
  congr 1
  rw [mordellTheta_eq]
  simp [Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, pow_two]
  ring

/-- The singular part: the half-line Gaussian. -/
noncomputable def edgeE (σ s : ℝ) : ℂ := 2 * mordellTheta * ∫ y in Ioi (0 : ℝ), mordellNum σ s y

/-- The remainder integrand. -/
noncomputable def edgeRint (σ s : ℝ) (y : ℝ) : ℂ :=
  mordellNum σ (-1 / 2 + s) y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) -
    (Ioi (0 : ℝ)).indicator (fun y => 2 * mordellNum σ s y) y

noncomputable def edgeR (σ s : ℝ) : ℂ := mordellTheta * ∫ y : ℝ, edgeRint σ s y

theorem mordellNum_edge_shift (σ s y : ℝ) :
    mordellNum σ (-1 / 2 + s) y =
      mordellNum σ s y * Complex.exp ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) := by
  unfold mordellNum
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem cosh_ne (y : ℝ) : Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) ≠ 0 := by
  intro h
  have := norm_cosh_mordell_ge y
  rw [h, norm_zero] at this
  have : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3 := by positivity
  linarith

theorem edgeRint_pos (σ s y : ℝ) (hy : 0 < y) :
    edgeRint σ s y = -(mordellNum σ s y * Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) /
      Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) := by
  unfold edgeRint
  rw [Set.indicator_of_mem (Set.mem_Ioi.2 hy), mordellNum_edge_shift]
  have hc := cosh_ne y
  set w : ℂ := (Real.pi : ℂ) * mordellTheta * (y : ℂ)
  have e : Complex.cosh w = (Complex.exp w + Complex.exp (-w)) / 2 := by
    rw [Complex.cosh]
  field_simp
  rw [e]
  ring

theorem norm_edgeRint_le (σ s y : ℝ) (hσ : 0 ≤ σ) (hs : |s| ≤ 1 / 4) :
    ‖edgeRint σ s y‖ ≤ 3 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2)) * |y|) := by
  have h2 : (0 : ℝ) < Real.sqrt 2 / 2 := by positivity
  have hcg := norm_cosh_mordell_ge y
  have hcpos : 0 < Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3 := by positivity
  rcases lt_or_ge 0 y with hy | hy
  · rw [edgeRint_pos σ s y hy, norm_neg, norm_div, norm_mul, norm_mordellNum, Complex.norm_exp]
    have hre : (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))).re = -(Real.pi * (Real.sqrt 2 / 2) * y) := by
      rw [mordellTheta_eq]; simp [Complex.mul_re]
    rw [hre, abs_of_pos hy] at *
    have hN : Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * s * (Real.sqrt 2 / 2) * y) ≤
        Real.exp (Real.pi * (Real.sqrt 2 / 2) * y / 2) := by
      apply Real.exp_le_exp.2
      have hs' := abs_le.1 hs
      have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
      nlinarith [Real.pi_pos, mul_pos Real.pi_pos h2, mul_pos (mul_pos Real.pi_pos h2) hy]
    set a : ℝ := Real.pi * (Real.sqrt 2 / 2) * y with ha
    have hcg' : Real.exp a / 3 ≤ ‖Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))‖ := by
      have : Real.pi * y * (Real.sqrt 2 / 2) = a := by rw [ha]; ring
      rwa [this] at hcg
    have hapos : 0 < a := by rw [ha]; positivity
    calc _ ≤ Real.exp (a / 2) * Real.exp (-a) / (Real.exp a / 3) := by
          apply div_le_div₀ (by positivity) (mul_le_mul hN le_rfl (by positivity) (by positivity)) (by positivity) hcg'
      _ = 3 * Real.exp (-(3 * a / 2)) := by
          rw [← Real.exp_add]; field_simp; rw [← Real.exp_add]; congr 1; ring
      _ ≤ 3 * Real.exp (-a) := by
          apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by norm_num)
      _ = _ := by rw [ha]; ring_nf
  · unfold edgeRint
    rw [Set.indicator_of_notMem (by simpa using hy), sub_zero, norm_div, norm_mordellNum]
    have hN : Real.exp (-(Real.pi * σ * y ^ 2) - 2 * Real.pi * (-1 / 2 + s) * (Real.sqrt 2 / 2) * y) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      have hs' := abs_le.1 hs
      have h1 : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
      have h3 : 0 ≤ (-1 / 2 + s) * y := by nlinarith
      have h4 : 0 ≤ Real.pi * (Real.sqrt 2 / 2) * ((-1 / 2 + s) * y) := by positivity
      nlinarith
    have hab : |y| = -y := abs_of_nonpos hy
    calc _ ≤ 1 / (Real.exp (Real.pi * |y| * (Real.sqrt 2 / 2)) / 3) :=
          div_le_div₀ zero_le_one hN (by positivity) hcg
      _ = 3 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2)) * |y|) := by
          rw [one_div, inv_div, div_eq_mul_inv, ← Real.exp_neg]; congr 2; ring

theorem mordellInt_edge_split (σ s : ℝ) (hσ : 0 < σ) :
    mordellInt σ (-1 / 2 + s) = edgeE σ s + edgeR σ s := by
  have hf := integrable_mordell_integrand σ (-1 / 2 + s) hσ
  have hN := integrable_mordellNum σ s hσ
  have hind : Integrable ((Ioi (0 : ℝ)).indicator (fun y => 2 * mordellNum σ s y)) :=
    (hN.const_mul 2).indicator measurableSet_Ioi
  have hR : Integrable (edgeRint σ s) := hf.sub hind
  have e1 : (fun y : ℝ => mordellNum σ (-1 / 2 + s) y /
      Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ))) =
      fun y => edgeRint σ s y + (Ioi (0 : ℝ)).indicator (fun y => 2 * mordellNum σ s y) y := by
    funext y; unfold edgeRint; ring
  unfold mordellInt edgeE edgeR
  rw [e1, integral_add hR hind, integral_indicator measurableSet_Ioi, integral_const_mul]
  ring

end ThreeTen
end DirichletDivisor
