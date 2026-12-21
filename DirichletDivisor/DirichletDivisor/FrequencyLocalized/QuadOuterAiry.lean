module

public import DirichletDivisor.FrequencyLocalized.QuadOuterEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# The exact outer integrand is an Airy-type phase (Hiary Lemma 5.5, reduction to (5.27))

For `V(a,β) = e(a²/(4β)) (F∞ + F(a/(2β)))` and `a = α - θy`, the quadratic factor
`e((α-θy)²/(4β))` combines with `e(c y³)` into the single cubic phase
`e(c y³ + η₄ y² + η₃ y + η₀)` with `η₄ = θ²/(4β)`, `η₃ = -αθ/(2β)`, `η₀ = α²/(4β)`.
So the `F∞` part of the outer integral is exactly `F∞ · ∫ y^j e(c y³ + η₄ y² + η₃ y + η₀) dy`,
the integral (5.27) of the paper.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- The Fresnel constant `F∞ = e^{-iπ/4} (1/2) √(π/(2πβ))`. -/
noncomputable def fresnelInf (β : ℝ) : ℂ :=
  uRot * ((Real.sqrt (Real.pi / (2 * Real.pi * β)) / 2 : ℝ) : ℂ)

/-- The Fresnel primitive `∫₀^s e(-βu²) du`. -/
noncomputable def fresnelPrim (β s : ℝ) : ℂ :=
  ∫ x in (0 : ℝ)..s, quadPhase 0 β (x : ℂ)

theorem quadHalfLineValue_eq (a β : ℝ) :
    quadHalfLineValue a β =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((a ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        (fresnelInf β + fresnelPrim β (a / (2 * β))) := rfl

/-- The Airy-type cubic phase `y^j e(c y³ + η₄ y² + η₃ y + η₀)`. -/
noncomputable def airyPhaseTerm (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) : ℂ :=
  ((y : ℂ) ^ j) *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)))

theorem airyPhaseTerm_continuous (c η4 η3 η0 : ℝ) (j : ℕ) :
    Continuous (airyPhaseTerm c η4 η3 η0 j) := by
  unfold airyPhaseTerm
  fun_prop

/-- **Phase factorization.** -/
theorem quadOuterExact_phase (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (y : ℝ) :
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        quadHalfLineValue (α - θ * y) β =
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y *
        (fresnelInf β + fresnelPrim β ((α - θ * y) / (2 * β))) := by
  rw [quadHalfLineValue_eq]
  unfold airyPhaseTerm
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ
  have hexp :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (y : ℂ) ^ 3 + ((θ ^ 2 / (4 * β) : ℝ) : ℂ) * (y : ℂ) ^ 2 +
          ((-(α * θ) / (2 * β) : ℝ) : ℂ) * (y : ℂ) + ((α ^ 2 / (4 * β) : ℝ) : ℂ))) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp
    ring
  calc
    (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
        (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ)) *
          (fresnelInf β + fresnelPrim β ((α - θ * y) / (2 * β))))
      = ((y : ℂ) ^ j) *
          (Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((((α - θ * y) ^ 2 / (4 * β) : ℝ)) : ℂ))) *
          (fresnelInf β + fresnelPrim β ((α - θ * y) / (2 * β))) := by ring
    _ = _ := by rw [hexp]

theorem fresnelPrim_neg (β s : ℝ) : fresnelPrim β (-s) = -fresnelPrim β s := by
  unfold fresnelPrim
  have h := intervalIntegral.integral_comp_neg (a := 0) (b := s)
    (fun x : ℝ => quadPhase 0 β (x : ℂ))
  simp only [neg_zero] at h
  have h2 : (∫ x in (0 : ℝ)..s, quadPhase 0 β (((-x : ℝ)) : ℂ)) =
      ∫ x in (0 : ℝ)..s, quadPhase 0 β (x : ℂ) :=
    intervalIntegral.integral_congr fun x _ => quadPhase_zero_even β x
  have h3 : (∫ x in (-s)..0, quadPhase 0 β (x : ℂ)) =
      ∫ x in (0 : ℝ)..s, quadPhase 0 β (x : ℂ) := by rw [← h]; exact h2
  have hcont : Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
    (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal
  have hI : ∀ a b : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ))
      MeasureTheory.volume a b := fun a b => hcont.intervalIntegrable a b
  have h4 := intervalIntegral.integral_add_adjacent_intervals (hI (-s) 0) (hI 0 (-s))
  rw [intervalIntegral.integral_same] at h4
  have h5 : (∫ x in (0 : ℝ)..(-s), quadPhase 0 β (x : ℂ)) =
      -∫ x in (-s)..0, quadPhase 0 β (x : ℂ) := by
    rw [intervalIntegral.integral_symm]
  rw [h5, h3]

theorem fresnelPrim_zero (β : ℝ) : fresnelPrim β 0 = 0 := by
  simp [fresnelPrim]

theorem quadHalfLineValue_zero (β : ℝ) : quadHalfLineValue 0 β = fresnelInf β := by
  rw [quadHalfLineValue_eq]
  simp [fresnelPrim_zero]

/-- **Fresnel tail.**  For `s > 0`, `‖F∞ - F(s)‖ ≤ C/(2βs)`, `C = 1/(√2π) + 1/(2π)`. -/
theorem fresnelInf_sub_prim_le (β s : ℝ) (hβ : 0 < β) (hs : 0 < s) :
    ‖fresnelInf β - fresnelPrim β s‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (2 * β * s)) + 1 / (2 * Real.pi * (2 * β * s)) := by
  have h := quad_finite_interval_error 0 β s hβ (by positivity)
  rw [quadHalfLineValue_zero, sub_zero] at h
  rw [norm_sub_rev]
  simpa [fresnelPrim, sub_zero] using h

/-- For `τ < 0`, `‖F∞ + F(τ)‖ ≤ C/(2β|τ|)`. -/
theorem fresnelInf_add_prim_neg_le (β τ : ℝ) (hβ : 0 < β) (hτ : τ < 0) :
    ‖fresnelInf β + fresnelPrim β τ‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (2 * β * (-τ))) +
        1 / (2 * Real.pi * (2 * β * (-τ))) := by
  have h := fresnelInf_sub_prim_le β (-τ) hβ (by linarith)
  rw [fresnelPrim_neg, sub_neg_eq_add] at h
  exact h

theorem fresnelPrim_continuous (β : ℝ) : Continuous fun s : ℝ => fresnelPrim β s := by
  have hcont : Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
    (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal
  exact intervalIntegral.continuous_primitive
    (fun a b => hcont.intervalIntegrable a b) 0

/-- **Splitting the exact outer integral.**  The `F∞` part is `F∞` times the Airy-type integral
(5.27); what remains is the Airy phase against the Fresnel primitive `F((α-θy)/(2β))`. -/
theorem quadOuterExact_split (α β θ c : ℝ) (hβ : β ≠ 0) (j : ℕ) (a b : ℝ) :
    (∫ y in a..b,
        (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          quadHalfLineValue (α - θ * y) β) =
      fresnelInf β *
          (∫ y in a..b,
            airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y) +
        ∫ y in a..b,
          airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y *
            fresnelPrim β ((α - θ * y) / (2 * β)) := by
  have hP := airyPhaseTerm_continuous c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β))
    (α ^ 2 / (4 * β)) j
  have hF : Continuous fun y : ℝ => fresnelPrim β ((α - θ * y) / (2 * β)) :=
    (fresnelPrim_continuous β).comp (by fun_prop)
  have hcongr : ∀ y ∈ Set.uIcc a b,
      (((y : ℂ) ^ j) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          quadHalfLineValue (α - θ * y) β =
        fresnelInf β *
            airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y +
          airyPhaseTerm c (θ ^ 2 / (4 * β)) (-(α * θ) / (2 * β)) (α ^ 2 / (4 * β)) j y *
            fresnelPrim β ((α - θ * y) / (2 * β)) := by
    intro y _
    rw [quadOuterExact_phase α β θ c hβ j y]
    ring
  rw [intervalIntegral.integral_congr hcongr, intervalIntegral.integral_add,
    intervalIntegral.integral_const_mul]
  · exact (continuous_const.mul hP).intervalIntegrable a b
  · exact (hP.mul hF).intervalIntegrable a b

end ThreeTen
end DirichletDivisor
