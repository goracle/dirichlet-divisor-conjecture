module

public import DirichletDivisor.FrequencyLocalized.MordellPolyApproxUnif
public import DirichletDivisor.FrequencyLocalized.MordellAssembly

@[expose] public section

set_option linter.style.whitespace false

/-!
# σ-uniform assembly and parameter choice

`mordellMomentC_quadPoly_error_unif`: integrated error of the quadrature polynomial against
`quadPhase`, with σ-uniform constants; and `exists_quadPoly_params_unif`: explicit `Y, n, N`
reaching any accuracy `η`, with `Y = log(8/(cε))/c`.
-/

open MeasureTheory Set Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The Mordell decay rate `c(U) = π(√2/2 - 2U)`. -/
noncomputable def mordellDecayRate (U : ℝ) : ℝ := Real.pi * (Real.sqrt 2 / 2 - 2 * U)

/-- Uniform tail-plus-quadrature error. -/
noncomputable def mordellQuadErr (σ Y U : ℝ) (N : ℕ) : ℝ :=
  8 * Real.exp (-mordellDecayRate U * Y) / mordellDecayRate U +
    (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * N)

theorem mordellDecayRate_pos (U : ℝ) (hU : 2 * U < Real.sqrt 2 / 2) : 0 < mordellDecayRate U :=
  mul_pos Real.pi_pos (by linarith)

theorem mordellMomentC_quadPoly_error_unif (σ Y a r w α aa β : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 0 < r) (hU : 2 * (|a| + r) < Real.sqrt 2 / 2) (hα : 0 ≤ α) (hw : 0 ≤ w)
    (hs : α * w < r) (N : ℕ) (hN : 0 < N) (n : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
        quadPolyInner aa β w
          (fun k => ((k.factorial : ℂ))⁻¹ * (α : ℂ) ^ k *
            iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)) n‖ ≤
      (((8 / mordellDecayRate (|a| + r)) * (α * w / r) ^ n + mordellQuadErr σ Y (|a| + r) N) /
        (1 - α * w / r)) * w := by
  have hM : Differentiable ℂ (mordellMomentC σ) :=
    fun z => differentiableAt_mordellMomentC σ hσ z
  have hcont : Continuous (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ)) :=
    hM.continuous.comp (by fun_prop)
  refine quadPoly_approx_err_on aa β w _ hw _ n (fun x : ℝ => mordellMomentC σ ((a + α * x : ℝ) : ℂ))
    hcont.continuousOn ?_
  intro x hx
  have hαx : 0 ≤ α * x := mul_nonneg hα hx.1
  have hαxw : α * x ≤ α * w := mul_le_mul_of_nonneg_left hx.2 hα
  have hz : ‖((a + α * x : ℝ) : ℂ) - (a : ℂ)‖ ≤ α * w := by
    have : ((a + α * x : ℝ) : ℂ) - (a : ℂ) = ((α * x : ℝ) : ℂ) := by push_cast; ring
    rw [this, Complex.norm_real, Real.norm_of_nonneg hαx]
    exact hαxw
  have h := mordell_quadTaylor_unif σ Y a r (α * w) hσ hY hr hU (mul_nonneg hα hw) hs N hN
    ((a + α * x : ℝ) : ℂ) hz n
  have hsum : ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((a + α * x : ℝ) : ℂ) - (a : ℂ)) ^ k •
      iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ) =
      ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ * (α : ℂ) ^ k *
        iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have : ((a + α * x : ℝ) : ℂ) - (a : ℂ) = (α : ℂ) * (x : ℂ) := by push_cast; ring
    rw [this, smul_eq_mul, smul_eq_mul, mul_pow]
    ring
  rw [hsum] at h
  exact h

theorem exists_quadPoly_params_unif (σ U q η : ℝ) (hσ : 0 < σ) (hU0 : 0 ≤ U) (hU : 2 * U < Real.sqrt 2 / 2)
    (hq0 : 0 ≤ q) (hq1 : q < 1) (hη : 0 < η) :
    ∃ (Y : ℝ) (n N : ℕ), 0 ≤ Y ∧ 0 < N ∧
      ((8 / mordellDecayRate U) * q ^ n + mordellQuadErr σ Y U N) / (1 - q) ≤ η := by
  have hc := mordellDecayRate_pos U hU
  have h1q : 0 < 1 - q := by linarith
  set ε := η * (1 - q) / 3 with hε
  have hε0 : 0 < ε := by positivity
  set CM := 8 / mordellDecayRate U with hCM
  have hCM0 : 0 ≤ CM := by positivity
  obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one (div_pos hε0 (by linarith : 0 < CM + 1)) hq1
  have hn' : CM * q ^ n ≤ ε := by
    have := (lt_div_iff₀ (by linarith : 0 < CM + 1)).mp hn
    nlinarith [pow_nonneg hq0 n]
  -- Y: need 8 e^{-cY}/c ≤ ε, i.e. Y ≥ log(8/(cε))/c
  set Y := max 0 (Real.log (8 / (mordellDecayRate U * ε)) / mordellDecayRate U) with hYdef
  have hY0 : 0 ≤ Y := le_max_left _ _
  have htail : 8 * Real.exp (-mordellDecayRate U * Y) / mordellDecayRate U ≤ ε := by
    have hpos : 0 < 8 / (mordellDecayRate U * ε) := by positivity
    have hYge : Real.log (8 / (mordellDecayRate U * ε)) ≤ mordellDecayRate U * Y := by
      have : Real.log (8 / (mordellDecayRate U * ε)) / mordellDecayRate U ≤ Y := le_max_right _ _
      have h := (div_le_iff₀ hc).mp this
      linarith [mul_comm Y (mordellDecayRate U)]
    have hexp : 8 / (mordellDecayRate U * ε) ≤ Real.exp (mordellDecayRate U * Y) := by
      calc 8 / (mordellDecayRate U * ε) = Real.exp (Real.log (8 / (mordellDecayRate U * ε))) :=
            (Real.exp_log hpos).symm
        _ ≤ _ := Real.exp_le_exp.mpr hYge
    have hE : Real.exp (-mordellDecayRate U * Y) * Real.exp (mordellDecayRate U * Y) = 1 := by
      rw [← Real.exp_add]; simp
    have hEp := Real.exp_pos (-mordellDecayRate U * Y)
    rw [div_le_iff₀ hc]
    rw [div_le_iff₀ (by positivity)] at hexp
    nlinarith
  set L := 4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) with hL
  have hL0 : 0 ≤ L := by positivity
  obtain ⟨N, hN⟩ := exists_nat_gt (L * (Y - -Y) ^ 2 / (2 * ε))
  have hNpos : (0 : ℝ) < N := lt_of_le_of_lt (by positivity) hN
  have hNn : 0 < N := by exact_mod_cast hNpos
  refine ⟨Y, n, N, hY0, hNn, ?_⟩
  have hquad : L * (Y - -Y) ^ 2 / (2 * N) ≤ ε := by
    rw [div_le_iff₀ (by positivity)]
    have := (div_lt_iff₀ (by positivity : (0 : ℝ) < 2 * ε)).mp hN
    nlinarith
  rw [div_le_iff₀ h1q]
  have : η * (1 - q) = 3 * ε := by rw [hε]; ring
  rw [this]
  unfold mordellQuadErr
  have hquad' : 4 * (2 * Real.pi * σ * Y + 2 * Real.pi * U + Real.pi * Real.sqrt 2) *
      (Y - -Y) ^ 2 / (2 * N) ≤ ε := hquad
  linarith

/-- **σ-uniform accuracy statement.** -/
theorem mordellMomentC_quadPoly_eta_unif (σ a r w α aa β η : ℝ) (hσ : 0 < σ) (hr : 0 < r)
    (hU : 2 * (|a| + r) < Real.sqrt 2 / 2) (hα : 0 ≤ α) (hw : 0 ≤ w) (hs : α * w < r)
    (hη : 0 < η) :
    ∃ (Y : ℝ) (n N : ℕ), 0 ≤ Y ∧ 0 < N ∧
      ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
          quadPolyInner aa β w
            (fun k => ((k.factorial : ℂ))⁻¹ * (α : ℂ) ^ k *
              iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)) n‖ ≤ η * w := by
  obtain ⟨Y, n, N, hY0, hN, hbd⟩ := exists_quadPoly_params_unif σ (|a| + r) (α * w / r) η hσ (by positivity) hU
    (div_nonneg (mul_nonneg hα hw) hr.le) ((div_lt_one hr).mpr hs) hη
  refine ⟨Y, n, N, hY0, hN, ?_⟩
  refine (mordellMomentC_quadPoly_error_unif σ Y a r w α aa β hσ hY0 hr hU hα hw hs N hN n).trans ?_
  exact mul_le_mul_of_nonneg_right hbd hw

end ThreeTen
end DirichletDivisor
