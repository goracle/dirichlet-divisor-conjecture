module

public import DirichletDivisor.FrequencyLocalized.MordellQuadrature

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor coefficients of the Mordell moment via the Riemann sum

`P(u) = h Σ_i g(u, y_i)` is entire in `u`, and `∂_u^n g(u,y) = (-2πθy)^n g(u,y)`.  So the
`n`-th Taylor coefficient of `P` at `a` is `h Σ_i (-2πθ y_i)^n g(a, y_i)`, computable from the same
integrand values.  `M₀ - P` is entire and, by `mordell_quadrature_error`, bounded by `E` on the disc
`‖u‖ ≤ |a| + r`, so Cauchy gives `‖(M₀ - P)^{(n)}(a)‖ ≤ n! E / rⁿ`.
-/

open MeasureTheory Set Metric

namespace DirichletDivisor
namespace ThreeTen

/-- The Riemann-sum approximant of the Mordell moment. -/
noncomputable def mordellRiemannSum (σ Y : ℝ) (N : ℕ) (u : ℂ) : ℂ :=
  ((((Y - -Y) / N : ℝ)) : ℂ) *
    ∑ i ∈ Finset.range N, mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N))

theorem hasDerivAt_integrandC_u (σ : ℝ) (y : ℝ) (u : ℂ) :
    HasDerivAt (fun x : ℂ => mordellIntegrandC σ x y)
      ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellIntegrandC σ u y) u := by
  have := (hasDerivAt_mordellNumC σ y u).div_const
    (Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)))
  unfold mordellIntegrandC
  convert this using 1
  ring

theorem differentiable_integrandC_u (σ : ℝ) (y : ℝ) :
    Differentiable ℂ (fun x : ℂ => mordellIntegrandC σ x y) :=
  fun u => (hasDerivAt_integrandC_u σ y u).differentiableAt

/-- `∂_u^n g = c^n g` with `c = -2πθy`. -/
theorem iteratedDeriv_integrandC_u (σ : ℝ) (y : ℝ) (n : ℕ) :
    iteratedDeriv n (fun x : ℂ => mordellIntegrandC σ x y) =
      fun u => (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ n * mordellIntegrandC σ u y := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [iteratedDeriv_succ, ih]
    funext u
    have h : HasDerivAt (fun x : ℂ => (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ n *
        mordellIntegrandC σ x y)
        ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ n *
          ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) * mordellIntegrandC σ u y)) u :=
      (hasDerivAt_integrandC_u σ y u).const_mul _
    rw [h.deriv]
    ring

/-- `n`-th derivative of the Riemann sum at `u`. -/
theorem iteratedDeriv_riemannSum (σ Y : ℝ) (N : ℕ) (n : ℕ) :
    iteratedDeriv n (mordellRiemannSum σ Y N) =
      fun u => ((((Y - -Y) / N : ℝ)) : ℂ) *
        ∑ i ∈ Finset.range N,
          (-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * ((Y - -Y) / N) : ℝ) : ℂ))) ^ n *
            mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N)) := by
  induction n with
  | zero => funext u; simp [mordellRiemannSum]
  | succ n ih =>
    rw [iteratedDeriv_succ, ih]
    funext u
    have hs : HasDerivAt (fun x : ℂ => ((((Y - -Y) / N : ℝ)) : ℂ) *
        ∑ i ∈ Finset.range N,
          (-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * ((Y - -Y) / N) : ℝ) : ℂ))) ^ n *
            mordellIntegrandC σ x (-Y + i * ((Y - -Y) / N)))
        (((((Y - -Y) / N : ℝ)) : ℂ) *
          ∑ i ∈ Finset.range N,
            (-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * ((Y - -Y) / N) : ℝ) : ℂ))) ^ n *
              ((-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * ((Y - -Y) / N) : ℝ) : ℂ))) *
                mordellIntegrandC σ u (-Y + i * ((Y - -Y) / N)))) u := by
      refine HasDerivAt.const_mul _ ?_
      refine HasDerivAt.fun_sum (fun i _ => ?_)
      exact (hasDerivAt_integrandC_u σ _ u).const_mul _
    rw [hs.deriv]
    congr 1
    refine Finset.sum_congr rfl (fun i _ => ?_)
    ring

theorem differentiable_riemannSum (σ Y : ℝ) (N : ℕ) : Differentiable ℂ (mordellRiemannSum σ Y N) := by
  intro u
  unfold mordellRiemannSum
  refine DifferentiableAt.const_mul ?_ _
  exact DifferentiableAt.fun_sum (fun i _ => (differentiable_integrandC_u σ _) u)

/-- **Quadrature + Cauchy bound for the `n`-th Taylor coefficient** of the Mordell moment at `a`:
it equals the `n`-th coefficient of the Riemann sum up to `n! E / rⁿ`. -/
theorem norm_iteratedDeriv_moment_sub_riemann_le (σ Y a r : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 0 < r) (N : ℕ) (hN : 0 < N) (n : ℕ) :
    ‖iteratedDeriv n (mordellMomentC σ) (a : ℂ) -
        iteratedDeriv n (mordellRiemannSum σ Y N) (a : ℂ)‖ ≤
      n.factorial * ((∫ y : ℝ, tailMajor σ (|a| + r) Y y) +
        ((2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
          Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N))
        / r ^ n := by
  have hM : Differentiable ℂ (mordellMomentC σ) :=
    fun z => differentiableAt_mordellMomentC σ hσ z
  have hP := differentiable_riemannSum σ Y N
  have hD : Differentiable ℂ (mordellMomentC σ - mordellRiemannSum σ Y N) := hM.sub hP
  have hsub := iteratedDeriv_sub (n := n) (x := (a : ℂ))
    (hM.contDiff.contDiffAt) (hP.contDiff.contDiffAt)
  rw [← hsub]
  refine Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le
    (c := (a : ℂ)) (R := r) (C := (∫ y : ℝ, tailMajor σ (|a| + r) Y y) +
        ((2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
          Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N))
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
  exact mordell_quadrature_error σ Y (|a| + r) hσ hY z hzu N hN

end ThreeTen
end DirichletDivisor
