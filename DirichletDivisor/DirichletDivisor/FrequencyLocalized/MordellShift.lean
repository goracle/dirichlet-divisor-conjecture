module

public import DirichletDivisor.FrequencyLocalized.MordellKernel

@[expose] public section

set_option linter.style.whitespace false

/-!
# The step-`σ` difference equation of the Mordell kernel, reduced to one contour shift

Let `F_u(y) = e^{-πσy² - 2πuθy} / cosh(πθy)` (a meromorphic function of complex `y`, `θ = e^{πi/4}`).
Because `θ² = i`, shifting `y ↦ y + θ` sends `cosh(πθy) ↦ -cosh(πθy)` and the numerator picks up
`e^{-πi(σ+2u)}` while `u ↦ u + σ`:

  `F_u(y + θ) = - e^{-πi(σ+2u)} · F_{u+σ}(y)`.            (`mordellF_shift`)

So `∫_ℝ F_u - ∫_ℝ F_u(· + θ) = I(u) + e^{-πi(σ+2u)} I(u+σ)`.  The left-hand side is the difference
of two horizontal-line integrals of `F_u` across the strip `0 ≤ Im ≤ 1/√2` (the lines `ℝ` and
`ℝ + θ`), which contains exactly one simple pole, at `y = θ/2`.  Its value is a residue:

  `MordellShift σ u : ∫_ℝ F_u - ∫_ℝ F_u(·+θ) = 2 θ⁻¹ e^{-πi(u + σ/4)}`.   (checked numerically)

`MordellShift` is the **only** analytic input still open for `MordellDiff2`; everything else is
proved here.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The complex-variable Mordell integrand. -/
noncomputable def mordellF (σ u : ℝ) (y : ℂ) : ℂ :=
  Complex.exp (-((Real.pi : ℂ) * (σ : ℂ)) * y ^ 2 -
      2 * (Real.pi : ℂ) * (u : ℂ) * mordellTheta * y) /
    Complex.cosh ((Real.pi : ℂ) * mordellTheta * y)

theorem mordellInt_eq (σ u : ℝ) :
    mordellInt σ u = mordellTheta * ∫ y : ℝ, mordellF σ u (y : ℂ) := by
  unfold mordellInt
  congr 1
  apply MeasureTheory.integral_congr_ae
  refine Filter.Eventually.of_forall (fun y => ?_)
  show mordellNum σ u y / Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y : ℂ)) =
    mordellF σ u (y : ℂ)
  unfold mordellF mordellNum
  congr 2
  push_cast
  ring

theorem mordellF_shift (σ u : ℝ) (y : ℂ) :
    mordellF σ u (y + mordellTheta) =
      -(Complex.exp (-(Complex.I * Real.pi * ((σ + 2 * u : ℝ) : ℂ)))) * mordellF σ (u + σ) y := by
  have hsq := mordellTheta_sq
  have hcz : (Real.pi : ℂ) * mordellTheta * (y + mordellTheta) =
      (Real.pi : ℂ) * mordellTheta * y + (Real.pi : ℂ) * Complex.I := by
    linear_combination (Real.pi : ℂ) * hsq
  have hc : Complex.cosh ((Real.pi : ℂ) * mordellTheta * (y + mordellTheta)) =
      -Complex.cosh ((Real.pi : ℂ) * mordellTheta * y) := by
    rw [hcz, Complex.cosh_add, Complex.cosh_mul_I, Complex.sinh_mul_I, Complex.cos_pi,
      Complex.sin_pi]
    ring
  have hn : Complex.exp (-((Real.pi : ℂ) * (σ : ℂ)) * (y + mordellTheta) ^ 2 -
        2 * (Real.pi : ℂ) * (u : ℂ) * mordellTheta * (y + mordellTheta)) =
      Complex.exp (-(Complex.I * Real.pi * ((σ + 2 * u : ℝ) : ℂ))) *
        Complex.exp (-((Real.pi : ℂ) * (σ : ℂ)) * y ^ 2 -
          2 * (Real.pi : ℂ) * ((u + σ : ℝ) : ℂ) * mordellTheta * y) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    linear_combination (-((Real.pi : ℂ) * (σ : ℂ) + 2 * (Real.pi : ℂ) * (u : ℂ))) * hsq
  unfold mordellF
  rw [hn, hc]
  ring

/-- **The single remaining analytic input for the step-`σ` equation**: the residue of `F_u` at
`θ/2` between the lines `ℝ` and `ℝ + θ`. -/
def MordellShift (σ u : ℝ) : Prop :=
  (∫ y : ℝ, mordellF σ u (y : ℂ)) - (∫ y : ℝ, mordellF σ u ((y : ℂ) + mordellTheta)) =
    2 * mordellTheta⁻¹ * Complex.exp (-(Complex.I * Real.pi * ((u + σ / 4 : ℝ) : ℂ)))

/-- Step-`σ` difference equation: `h(u+σ,σ) + e^{πi(2u+σ)} h(u,σ) = 2 e^{πi(u+3σ/4)}`. -/
theorem mordellInt_diff2 (σ u : ℝ) (hS : MordellShift σ u) :
    mordellInt σ (u + σ) +
        Complex.exp (Complex.I * Real.pi * ((2 * u + σ : ℝ) : ℂ)) * mordellInt σ u =
      2 * Complex.exp (Complex.I * Real.pi * ((u + 3 * σ / 4 : ℝ) : ℂ)) := by
  unfold MordellShift at hS
  have hint : (∫ y : ℝ, mordellF σ u ((y : ℂ) + mordellTheta)) =
      -(Complex.exp (-(Complex.I * Real.pi * ((σ + 2 * u : ℝ) : ℂ)))) *
        ∫ y : ℝ, mordellF σ (u + σ) (y : ℂ) := by
    simp_rw [mordellF_shift]
    exact MeasureTheory.integral_const_mul _ _
  rw [hint] at hS
  rw [mordellInt_eq, mordellInt_eq]
  set A := ∫ y : ℝ, mordellF σ u (y : ℂ) with hA
  set B := ∫ y : ℝ, mordellF σ (u + σ) (y : ℂ) with hB
  set θ := mordellTheta with hθ
  set e := Complex.exp (Complex.I * Real.pi * ((2 * u + σ : ℝ) : ℂ)) with he
  set c := Complex.exp (-(Complex.I * Real.pi * ((σ + 2 * u : ℝ) : ℂ))) with hc
  set g := Complex.exp (-(Complex.I * Real.pi * ((u + σ / 4 : ℝ) : ℂ))) with hg
  have hθne : θ ≠ 0 := Complex.exp_ne_zero _
  have hec : e * c = 1 := by
    rw [he, hc, ← Complex.exp_add]
    have : Complex.I * Real.pi * ((2 * u + σ : ℝ) : ℂ) +
        -(Complex.I * Real.pi * ((σ + 2 * u : ℝ) : ℂ)) = 0 := by
      push_cast
      ring
    rw [this, Complex.exp_zero]
  have hθθ : θ * θ⁻¹ = 1 := mul_inv_cancel₀ hθne
  have hexpo : e * g = Complex.exp (Complex.I * Real.pi * ((u + 3 * σ / 4 : ℝ) : ℂ)) := by
    rw [he, hg, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hS' : A + c * B = 2 * θ⁻¹ * g := by
    linear_combination hS
  linear_combination (θ * e) * hS' - (θ * B) * hec + (2 * e * g) * hθθ + 2 * hexpo

theorem conj_cexp_I_pi (r : ℝ) :
    (starRingEnd ℂ) (Complex.exp (Complex.I * Real.pi * (r : ℂ))) =
      Complex.exp (-(Complex.I * Real.pi * (r : ℂ))) := by
  rw [← Complex.exp_conj]
  congr 1
  simp only [map_mul, Complex.conj_I, Complex.conj_ofReal]
  ring

/-- `MordellDiff2` for the conjugated kernel, given the contour-shift input at every `u`. -/
theorem mordellK_diff2 (τ : ℝ) (hτ : 0 < τ) (hS : ∀ u : ℝ, MordellShift (2 * τ) u) :
    MordellDiff2 (mordellK τ) τ := by
  intro u
  have h := mordellInt_diff2 (2 * τ) u (hS u)
  have hc := congrArg (starRingEnd ℂ) h
  rw [map_add, map_mul, map_mul, conj_cexp_I_pi, conj_cexp_I_pi] at hc
  have h2 : (starRingEnd ℂ) (2 : ℂ) = 2 := by
    first | exact map_ofNat _ 2 | simp
  rw [h2] at hc
  unfold mordellK
  have e1 : unitPhase (-(u + τ)) =
      Complex.exp (-(Complex.I * Real.pi * ((2 * u + 2 * τ : ℝ) : ℂ))) := by
    unfold unitPhase
    congr 1
    push_cast
    ring
  have e2 : unitPhase (-(u + 3 * τ / 2) / 2) =
      Complex.exp (-(Complex.I * Real.pi * ((u + 3 * (2 * τ) / 4 : ℝ) : ℂ))) := by
    unfold unitPhase
    congr 1
    push_cast
    ring
  have e3 : ((2 * u + 2 * τ : ℝ) : ℂ) = ((2 * u + 2 * τ : ℝ) : ℂ) := rfl
  rw [e1, e2]
  have hu : (u + 2 * τ : ℝ) = u + 2 * τ := rfl
  rw [hc]
  push_cast
  ring_nf
