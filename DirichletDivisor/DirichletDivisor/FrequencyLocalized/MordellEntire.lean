module

public import DirichletDivisor.FrequencyLocalized.MordellMoments
public import Mathlib.Analysis.SpecialFunctions.Exponential
public import Mathlib.MeasureTheory.Integral.DominatedConvergence

@[expose] public section

set_option linter.style.whitespace false

/-!
# The entire power series for `E(σ,v)`

`E(σ,v) = ∫_{y>0} e^{-πσy²-2πvθy} dy = Σ_n (-2πvθ)^n / n! · M_n(σ)`, with `M_n = gaussMoment`.
Converges for every `v`; proved by dominated convergence (interchanging the exponential series with
the integral).
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set

/-- The linear coefficient `c = -2πvθ` in `e^{c y}`. -/
noncomputable def mordellLin (v : ℝ) : ℂ := -(((2 * Real.pi * v : ℝ) : ℂ) * mordellTheta)

/-- Summands before integration. -/
noncomputable def mordellEntireTerm (σ v : ℝ) (n : ℕ) (y : ℝ) : ℂ :=
  Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2) *
    ((mordellLin v * (y : ℂ)) ^ n / ((n.factorial : ℕ) : ℂ))

theorem mordellNum_eq_exp_mul (σ v y : ℝ) :
    mordellNum σ v y =
      Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2) *
        Complex.exp (mordellLin v * (y : ℂ)) := by
  unfold mordellNum mordellLin
  rw [← Complex.exp_add]
  congr 1
  ring

theorem mordellEntireTerm_hasSum (σ v y : ℝ) :
    HasSum (fun n => mordellEntireTerm σ v n y) (mordellNum σ v y) := by
  have h := NormedSpace.expSeries_div_hasSum_exp (mordellLin v * (y : ℂ))
  rw [← Complex.exp_eq_exp_ℂ] at h
  rw [mordellNum_eq_exp_mul]
  exact h.mul_left _

theorem mordellTheta_norm_eq_one : ‖mordellTheta‖ = 1 := by
  unfold mordellTheta
  have h : (Real.pi : ℂ) / 4 * Complex.I = ((Real.pi / 4 : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h]
  exact Complex.norm_exp_ofReal_mul_I _

theorem mordellLin_norm (v : ℝ) : ‖mordellLin v‖ = 2 * Real.pi * |v| := by
  unfold mordellLin
  rw [norm_neg, norm_mul, Complex.norm_real, mordellTheta_norm_eq_one, mul_one,
    Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos Real.pi_pos]
  norm_num

theorem hasSum_mordellE (σ v : ℝ) (hσ : 0 < σ) :
    HasSum (fun n : ℕ => (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ))
      (mordellE σ v) := by
  have hb : 0 < (((Real.pi * σ : ℝ) : ℂ)).re := by
    rw [Complex.ofReal_re]
    exact mul_pos Real.pi_pos hσ
  let bound : ℕ → ℝ → ℝ := fun n y =>
    ‖Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2)‖ *
      ((‖mordellLin v‖ * y) ^ n / (n.factorial : ℝ))
  have hF_meas : ∀ n, AEStronglyMeasurable (mordellEntireTerm σ v n)
      (volume.restrict (Ioi (0 : ℝ))) := by
    intro n
    refine Continuous.aestronglyMeasurable ?_
    unfold mordellEntireTerm
    fun_prop
  have h_bound : ∀ n, ∀ᵐ y ∂(volume.restrict (Ioi (0 : ℝ))),
      ‖mordellEntireTerm σ v n y‖ ≤ bound n y := by
    intro n
    refine (ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall (fun y hy => ?_))
    have hy0 : 0 ≤ y := le_of_lt hy
    refine le_of_eq ?_
    unfold mordellEntireTerm
    simp only [bound]
    rw [norm_mul, norm_div, norm_pow, norm_mul, Complex.norm_real, Real.norm_of_nonneg hy0,
      Complex.norm_natCast]
    push_cast
    try ring
  have hsum_bound : ∀ y : ℝ, HasSum (fun n => bound n y)
      (‖Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2)‖ * Real.exp (‖mordellLin v‖ * y)) := by
    intro y
    have h := NormedSpace.expSeries_div_hasSum_exp (‖mordellLin v‖ * y)
    rw [← Real.exp_eq_exp_ℝ] at h
    exact h.mul_left _
  have hint : Integrable (fun y : ℝ =>
      ‖Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + ((‖mordellLin v‖ : ℝ) : ℂ) * (y : ℂ) + 0)‖) :=
    (integrable_cexp_quadratic hb _ _).norm
  have hint2 : IntegrableOn (fun y : ℝ => ∑' n, bound n y) (Ioi (0 : ℝ)) := by
    refine hint.integrableOn.congr_fun (fun y _ => ?_) measurableSet_Ioi
    dsimp only
    rw [(hsum_bound y).tsum_eq, add_zero, Complex.exp_add, norm_mul]
    congr 1
    rw [Complex.norm_exp]
    simp
  have hmain := hasSum_integral_of_dominated_convergence (μ := volume.restrict (Ioi (0 : ℝ)))
    (F := fun n y => mordellEntireTerm σ v n y) (f := fun y => mordellNum σ v y)
    bound hF_meas h_bound
    (Filter.Eventually.of_forall (fun y => (hsum_bound y).summable)) hint2
    (Filter.Eventually.of_forall (fun y => mordellEntireTerm_hasSum σ v y))
  unfold mordellE
  convert hmain using 1
  funext n
  have hpt : ∀ y : ℝ, mordellEntireTerm σ v n y =
      (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) *
        ((y ^ n * Real.exp (-(Real.pi * σ) * y ^ 2) : ℝ) : ℂ) := by
    intro y
    unfold mordellEntireTerm
    push_cast
    ring
  simp_rw [hpt]
  rw [integral_const_mul, integral_complex_ofReal]
  rfl

end ThreeTen
end DirichletDivisor
