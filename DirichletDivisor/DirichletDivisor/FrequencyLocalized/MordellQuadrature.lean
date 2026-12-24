module

public import DirichletDivisor.FrequencyLocalized.RiemannSumError

@[expose] public section

set_option linter.style.whitespace false

/-!
# Quadrature for the Mordell moment

`M₀(σ,u) = ∫_{-Y}^{Y} g + tail_Y(u)`.  A left Riemann sum of `g` on `[-Y, Y]` with `N` cells
approximates the first part with error `L (2Y)² / (2N)` (`L` the `y`-Lipschitz constant), and the
tail is bounded by `∫ tailMajor`.  Both are explicit, so the sum evaluates `M₀` with a stated error.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

theorem tailSet_eq_compl (Y : ℝ) : tailSet Y = (Icc (-Y) Y)ᶜ := by
  ext y
  simp only [tailSet, mem_setOf_eq, mem_compl_iff, mem_Icc]
  rw [← abs_le (a := y) (b := Y)]
  exact not_le.symm

theorem continuous_mordellIntegrandC (σ : ℝ) (u : ℂ) :
    Continuous (fun y : ℝ => mordellIntegrandC σ u y) := by
  unfold mordellIntegrandC mordellNumC
  exact Continuous.div (by fun_prop) (by fun_prop) (fun y => cosh_mordell_ne_zero y)

theorem integrable_mordellIntegrandC (σ R : ℝ) (hσ : 0 < σ) (u : ℂ) (hu : ‖u‖ ≤ R) :
    Integrable (fun y : ℝ => mordellIntegrandC σ u y) := by
  refine (integrable_mordellDom 0 σ R hσ).mono' (continuous_mordellIntegrandC σ u).aestronglyMeasurable
    (ae_of_all _ fun y => norm_mordellIntegrandC_le σ R hσ u hu y)

/-- The moment splits into the central integral plus the tail. -/
theorem mordellMomentC_split (σ Y R : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (u : ℂ) (hu : ‖u‖ ≤ R) :
    mordellMomentC σ u = (∫ y in (-Y)..Y, mordellIntegrandC σ u y) + mordellTailC σ Y u := by
  have hint := integrable_mordellIntegrandC σ R hσ u hu
  have hs : MeasurableSet (Icc (-Y) Y) := measurableSet_Icc
  have h1 : mordellMomentC σ u = ∫ y : ℝ, mordellIntegrandC σ u y := rfl
  rw [h1, ← integral_add_compl hs hint]
  congr 1
  · rw [intervalIntegral.integral_of_le (by linarith), integral_Icc_eq_integral_Ioc]
  · unfold mordellTailC
    rw [integral_indicator (by rw [tailSet_eq_compl]; exact hs.compl), tailSet_eq_compl]

theorem norm_mordellTailC_le (σ Y R : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (u : ℂ) (hu : ‖u‖ ≤ R) :
    ‖mordellTailC σ Y u‖ ≤ ∫ y : ℝ, tailMajor σ R Y y := by
  unfold mordellTailC
  exact norm_integral_le_of_norm_le (tailMajor_integrable σ R Y hσ)
    (ae_of_all _ fun y => norm_tail_integrand_le σ R Y hσ hY u hu y)

/-- **Quadrature error for the Mordell moment.** -/
theorem mordell_quadrature_error (σ Y R : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (u : ℂ) (hu : ‖u‖ ≤ R)
    (N : ℕ) (hN : 0 < N) :
    ‖mordellMomentC σ u -
        ((((Y - -Y) / N : ℝ)) : ℂ) *
          ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N))‖ ≤
      (∫ y : ℝ, tailMajor σ R Y y) +
        ((2 * Real.pi * σ * Y + 2 * Real.pi * R + Real.pi * Real.sqrt 2) *
          Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N) := by
  have hsplit := mordellMomentC_split σ Y R hσ hY u hu
  have hq := riemann_sum_error (fun y : ℝ => mordellIntegrandC σ u y) (Icc (-Y) Y)
    ((2 * Real.pi * σ * Y + 2 * Real.pi * R + Real.pi * Real.sqrt 2) *
      Real.exp ((Real.pi * R) ^ 2 / (Real.pi * σ / 2))) (-Y) Y (by linarith) N hN
    (fun x hx y hy => lipschitz_mordellIntegrandC σ R Y hσ u hu x y hx hy) subset_rfl
    (continuous_mordellIntegrandC σ u).continuousOn
  have ht := norm_mordellTailC_le σ Y R hσ hY u hu
  have e : mordellMomentC σ u -
      ((((Y - -Y) / N : ℝ)) : ℂ) *
        ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N)) =
      ((∫ y in (-Y)..Y, mordellIntegrandC σ u y) -
        ((((Y - -Y) / N : ℝ)) : ℂ) *
          ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N))) +
        mordellTailC σ Y u := by
    rw [hsplit]; ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  have := add_le_add hq ht
  linarith

end ThreeTen
end DirichletDivisor
