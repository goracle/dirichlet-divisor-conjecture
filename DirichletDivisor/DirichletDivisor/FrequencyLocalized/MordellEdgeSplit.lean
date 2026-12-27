module

public import DirichletDivisor.FrequencyLocalized.MordellKernelBase
public import DirichletDivisor.FrequencyLocalized.MordellKernel
public import DirichletDivisor.FrequencyLocalized.MordellWatson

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

theorem integrable_comp_abs_of_Ioi {f : ℝ → ℝ} (hf : IntegrableOn (fun x => f |x|) (Ioi 0)) :
    Integrable (fun x => f |x|) := by
  have int_Iic : IntegrableOn (fun x ↦ f |x|) (Iic 0) := by
    rw [← Measure.map_neg_eq_self (volume : Measure ℝ)]
    let m : MeasurableEmbedding fun x : ℝ => -x := (Homeomorph.neg ℝ).measurableEmbedding
    rw [m.integrableOn_map_iff]
    simp_rw [Function.comp_def, abs_neg, neg_preimage, neg_Iic, neg_zero]
    exact Iff.mpr integrableOn_Ici_iff_integrableOn_Ioi hf
  rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
  exact int_Iic.union hf

theorem integrable_abs_pow_exp (c : ℝ) (hc : 0 < c) (k : ℕ) :
    Integrable (fun y : ℝ => |y| ^ k * Real.exp (-(c * |y|))) := by
  have h1 := integrableOn_real_pow_mul_exp_neg c hc k
  exact integrable_comp_abs_of_Ioi (f := fun y => y ^ k * Real.exp (-(c * y)))
    (h1.congr_fun (fun y hy => by simp [abs_of_pos (Set.mem_Ioi.1 hy)]) measurableSet_Ioi)

theorem integral_abs_pow_exp (c : ℝ) (hc : 0 < c) (k : ℕ) :
    ∫ y : ℝ, |y| ^ k * Real.exp (-(c * |y|)) = 2 * ((k.factorial : ℝ) / c ^ (k + 1)) := by
  rw [integral_comp_abs (f := fun y => y ^ k * Real.exp (-(c * y))), integral_real_pow_mul_exp_neg c hc k]

/-- The `k`-th Taylor coefficient (in `s`) of the remainder `R_σ` at `s0`. -/
noncomputable def edgeRcoef (σ s0 : ℝ) (k : ℕ) : ℂ :=
  mordellTheta * ∫ y : ℝ, ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k / (k.factorial : ℂ)) *
    edgeRint σ s0 y

theorem norm_edgeRcoef_le (σ s0 : ℝ) (k : ℕ) (hσ : 0 ≤ σ) (hs : |s0| ≤ 1 / 4) :
    ‖edgeRcoef σ s0 k‖ ≤ 6 * (2 * Real.pi) ^ k / (Real.pi * (Real.sqrt 2 / 2)) ^ (k + 1) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2) := by positivity
  have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  unfold edgeRcoef
  rw [norm_mul, norm_mordellTheta_one, one_mul]
  have hb : ∀ y : ℝ, ‖((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k / (k.factorial : ℂ)) *
      edgeRint σ s0 y‖ ≤ (3 * (2 * Real.pi) ^ k / (k.factorial : ℝ)) *
        (|y| ^ k * Real.exp (-(Real.pi * (Real.sqrt 2 / 2) * |y|))) := by
    intro y
    rw [norm_mul, norm_div, norm_pow, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one]
    simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    have h1 := norm_edgeRint_le σ s0 y hσ hs
    have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]; simp
    rw [h2]
    have e : (2 * Real.pi * |y|) ^ k / (k.factorial : ℝ) * ‖edgeRint σ s0 y‖ ≤
        (2 * Real.pi * |y|) ^ k / (k.factorial : ℝ) * (3 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2)) * |y|)) :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    refine e.trans (le_of_eq ?_)
    rw [mul_pow]
    have : -(Real.pi * (Real.sqrt 2 / 2)) * |y| = -(Real.pi * (Real.sqrt 2 / 2) * |y|) := by ring
    rw [this]; ring
  have hint := (integrable_abs_pow_exp _ hc k).const_mul (3 * (2 * Real.pi) ^ k / (k.factorial : ℝ))
  have hI := norm_integral_le_of_norm_le hint (Filter.Eventually.of_forall hb)
  refine hI.trans (le_of_eq ?_)
  rw [integral_const_mul, integral_abs_pow_exp _ hc k]
  field_simp
  norm_num

end ThreeTen
end DirichletDivisor
