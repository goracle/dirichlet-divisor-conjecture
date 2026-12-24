module

public import DirichletDivisor.FrequencyLocalized.MordellUniformQuad
public import DirichletDivisor.FrequencyLocalized.MordellPolyApprox

@[expose] public section

set_option linter.style.whitespace false

/-!
# σ-uniform polynomial approximation of the Mordell moment

Same statement as `mordell_quadTaylor_uniform`, with constants that do not blow up as `σ → 0`:
`C_M = 8/c`, tail `8e^{-cY}/c`, Lipschitz `4(2πσY+2πU+π√2)`, `c = π(√2/2 - 2U)`, `U = |a|+r`.
-/

open MeasureTheory Set Metric Finset

namespace DirichletDivisor
namespace ThreeTen

theorem norm_mordellMomentC_le_unif (σ U : ℝ) (hσ : 0 < σ) (hU : 2 * U < Real.sqrt 2 / 2)
    (u : ℂ) (hu : ‖u‖ ≤ U) :
    ‖mordellMomentC σ u‖ ≤ 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * U)) := by
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * U) := mul_pos Real.pi_pos (by linarith)
  have hint := tailMajorU_integrable _ 0 hc le_rfl
  have h := integral_tailMajorU _ 0 hc le_rfl
  have hle : ‖mordellMomentC σ u‖ ≤ ∫ y, tailMajorU (Real.pi * (Real.sqrt 2 / 2 - 2 * U)) 0 y := by
    unfold mordellMomentC
    refine norm_integral_le_of_norm_le hint ?_
    filter_upwards [(Set.countable_singleton (0 : ℝ)).ae_notMem MeasureTheory.volume] with y hy
    have hy' : y ∈ tailSet 0 := by
      simp only [tailSet, mem_setOf_eq]
      exact abs_pos.mpr (by simpa using hy)
    unfold tailMajorU
    rw [Set.indicator_of_mem hy']
    exact norm_mordellIntegrandC_unif σ U hσ u hu y
  rw [h] at hle
  simpa using hle

theorem norm_iteratedDeriv_moment_sub_riemann_le_unif (σ Y a r : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 0 < r) (hU : 2 * (|a| + r) < Real.sqrt 2 / 2) (N : ℕ) (hN : 0 < N) (n : ℕ) :
    ‖iteratedDeriv n (mordellMomentC σ) (a : ℂ) -
        iteratedDeriv n (mordellRiemannSum σ Y N) (a : ℂ)‖ ≤
      n.factorial * (8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) +
        (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2)) *
          (Y - -Y) ^ 2 / (2 * N)) / r ^ n := by
  have hM : Differentiable ℂ (mordellMomentC σ) :=
    fun z => differentiableAt_mordellMomentC σ hσ z
  have hP := differentiable_riemannSum σ Y N
  have hD : Differentiable ℂ (mordellMomentC σ - mordellRiemannSum σ Y N) := hM.sub hP
  have hsub := iteratedDeriv_sub (n := n) (x := (a : ℂ))
    (hM.contDiff.contDiffAt) (hP.contDiff.contDiffAt)
  rw [← hsub]
  refine Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le
    (c := (a : ℂ)) (R := r) (C := 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) +
        (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2)) *
          (Y - -Y) ^ 2 / (2 * N))
    n hr (hD.diffContOnCl (s := ball (a : ℂ) r)) ?_
  intro z hz
  have hz' : ‖z - (a : ℂ)‖ ≤ r := by
    rw [mem_sphere_iff_norm] at hz
    exact hz.le
  have hzu : ‖z‖ ≤ |a| + r := by
    calc ‖z‖ = ‖(z - (a : ℂ)) + (a : ℂ)‖ := by ring_nf
      _ ≤ ‖z - (a : ℂ)‖ + ‖(a : ℂ)‖ := norm_add_le _ _
      _ ≤ r + |a| := by rw [Complex.norm_real, Real.norm_eq_abs]; linarith
      _ = |a| + r := by ring
  exact mordell_quadrature_error_unif σ Y (|a| + r) hσ hY hU z hzu N hN

/-- **σ-uniform approximation of the Mordell moment by the quadrature Taylor polynomial.** -/
theorem mordell_quadTaylor_unif (σ Y a r s : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 0 < r)
    (hU : 2 * (|a| + r) < Real.sqrt 2 / 2)
    (hs : 0 ≤ s) (hsr : s < r) (N : ℕ) (hN : 0 < N) (z : ℂ) (hz : ‖z - (a : ℂ)‖ ≤ s) (n : ℕ) :
    ‖mordellMomentC σ z -
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)‖ ≤
      ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r)))) * (s / r) ^ n +
        (8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) +
        (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2)) *
          (Y - -Y) ^ 2 / (2 * N))) / (1 - s / r) := by
  set E := 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r))) +
        (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2)) *
          (Y - -Y) ^ 2 / (2 * N) with hEdef
  have hcoef : ∀ k : ℕ, ‖iteratedDeriv k (mordellMomentC σ) (a : ℂ) -
      iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)‖ ≤ k.factorial * E / r ^ k :=
    fun k => norm_iteratedDeriv_moment_sub_riemann_le_unif σ Y a r hσ hY hr hU N hN k
  have hE0 : 0 ≤ E := by
    have := (norm_nonneg _).trans (hcoef 0)
    simpa using this
  have hM : Differentiable ℂ (mordellMomentC σ) :=
    fun w => differentiableAt_mordellMomentC σ hσ w
  have h1 := taylor_remainder_cauchy (mordellMomentC σ) hM (a : ℂ) r s
    (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (|a| + r)))) hr hs hsr
    (fun w hw => norm_mordellMomentC_le_unif σ (|a| + r) hσ hU w (by
      rw [mem_sphere_iff_norm] at hw
      calc ‖w‖ = ‖(w - (a : ℂ)) + (a : ℂ)‖ := by ring_nf
        _ ≤ ‖w - (a : ℂ)‖ + ‖(a : ℂ)‖ := norm_add_le _ _
        _ ≤ r + |a| := by rw [Complex.norm_real, Real.norm_eq_abs]; linarith
        _ = |a| + r := by ring)) z hz n
  have h2 := norm_taylor_coeff_err_sum (mordellMomentC σ) (mordellRiemannSum σ Y N) (a : ℂ) r s E
    hr hs hsr hE0 hcoef z hz n
  have e : mordellMomentC σ z -
      ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
        iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ) =
      (mordellMomentC σ z - ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          iteratedDeriv k (mordellMomentC σ) (a : ℂ)) +
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
          (iteratedDeriv k (mordellMomentC σ) (a : ℂ) -
            iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)) := by
    simp only [smul_sub, Finset.sum_sub_distrib]
    ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  have := add_le_add h1 h2
  calc _ ≤ _ := this
    _ = _ := by rw [← add_div]

end ThreeTen
end DirichletDivisor
