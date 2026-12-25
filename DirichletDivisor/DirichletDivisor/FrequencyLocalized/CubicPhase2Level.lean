module

public import DirichletDivisor.FrequencyLocalized.QuadSumFTheta
public import DirichletDivisor.FrequencyLocalized.ThetaNormalize

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 2, one level with `x` symbolic: normalisation at an affine linear coefficient

The integer shifts used by `thetaNormalize` depend only on the constant part `a`, so they pass through
the affine term `α x`:

`thetaSum m (a + αx) τ = (conj?) thetaSum m (a' + α' x) τ'` where `(a', τ', f) = thetaNormalize a τ`
and `α' = ± α` according to the conjugation flag `f`.  Together with `quadSumF_reduction` (the exact
shortening, `thetaPrefactor_affine`, `thetaBoundaryR_affine`) this is one full level of (4.13).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Slope after normalisation: conjugation negates the slope. -/
noncomputable def thetaSlope (a τ α : ℝ) : ℝ :=
  if (thetaNormalize a τ).2.2 then -α else α

theorem thetaSum_affine_normalize (m : ℕ) (a α x τ : ℝ) :
    thetaSum m (a + α * x) τ =
      if (thetaNormalize a τ).2.2 then
        (starRingEnd ℂ) (thetaSum m ((thetaNormalize a τ).1 + thetaSlope a τ α * x)
          (thetaNormalize a τ).2.1)
      else thetaSum m ((thetaNormalize a τ).1 + thetaSlope a τ α * x) (thetaNormalize a τ).2.1 := by
  have e1 : thetaSum m (a + α * x) τ =
      thetaSum m (a + α * x + (thetaA τ : ℝ) / 2) (thetaT1 τ) := by
    have := thetaSum_add_half_int m (a + α * x) (thetaT1 τ) (thetaA τ)
    rw [show thetaT1 τ + (thetaA τ : ℝ) / 2 = τ by unfold thetaT1; ring] at this
    exact this
  have e2 : thetaSum m (thetaZ2 a τ + α * x) (thetaT1 τ) =
      thetaSum m (a + α * x + (thetaA τ : ℝ) / 2) (thetaT1 τ) := by
    have := thetaSum_add_int_left m (thetaZ2 a τ + α * x) (thetaT1 τ)
      (round (a + (thetaA τ : ℝ) / 2))
    rw [show thetaZ2 a τ + α * x + ((round (a + (thetaA τ : ℝ) / 2) : ℤ) : ℝ) =
        a + α * x + (thetaA τ : ℝ) / 2 by unfold thetaZ2; ring] at this
    exact this.symm
  rw [e1, ← e2]
  unfold thetaSlope thetaNormalize
  by_cases h : thetaT1 τ < 0
  · simp only [h, if_true]
    have := thetaSum_neg m (thetaZ2 a τ + α * x) (thetaT1 τ)
    rw [show -(thetaZ2 a τ + α * x) = -thetaZ2 a τ + -α * x by ring] at this
    rw [this, Complex.conj_conj]
  · simp [h]

end ThreeTen
end DirichletDivisor
