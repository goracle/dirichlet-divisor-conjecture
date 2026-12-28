module

public import DirichletDivisor.FrequencyLocalized.MordellCenteredHalflineMagnitude
public import DirichletDivisor.FrequencyLocalized.ThetaLevelAmplification

@[expose] public section

set_option linter.style.whitespace false

/-!
# Unrolling the concrete theta recursion's error budget

Rationality of `τ` (`ThetaTauRat D`) gives `1/√(2τ) ≤ √D`, and `thetaPrefactorFxTotalErrorBound_le_sqrtD`
bounds the prefactor error uniformly, so every positive level amplifies by at most
`A = √D + thetaPrefactorFxTotalErrorBoundSqrtD q P D`.  With a uniform local charge `c` per level and
leaf error `ℓ`, the budget after `f` levels is `≤ A^f (ℓ + f c)`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem inv_sqrt_two_tau_le_sqrt (D : ℕ) (τ : ℝ) (hτ : ThetaTauRat D τ) (hτpos : 0 < τ) :
    1 / Real.sqrt (2 * τ) ≤ Real.sqrt (D : ℝ) := by
  have hroot : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by linarith)
  have hD : (0 : ℝ) < D := by
    obtain ⟨u, m, hm, hmD, _⟩ := hτ
    exact_mod_cast (lt_of_lt_of_le hm hmD)
  have hlow := hτ.lower_bound hτpos
  have hprod : 1 ≤ (D : ℝ) * (2 * τ) := by
    rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 * (D : ℝ))] at hlow
    nlinarith
  have h := Real.sqrt_le_sqrt hprod
  have h' : 1 ≤ Real.sqrt (D : ℝ) * Real.sqrt (2 * τ) := by
    simpa [Real.sqrt_mul (Nat.cast_nonneg D)] using h
  rw [div_le_iff₀ hroot]
  linarith

theorem thetaEvalFixedPointConcreteErrorAux_unroll
    (leaf : ThetaFixedPointGeometricLeaf) (halfline : ThetaCenteredHalflineMagnitudeOracle)
    (q P Q C N Jr K D : ℕ) (A c ℓ : ℝ) (hA1 : 1 ≤ A) (hc0 : 0 ≤ c) (hℓ0 : 0 ≤ ℓ)
    (hA : Real.sqrt (D : ℝ) + thetaPrefactorFxTotalErrorBoundSqrtD q P D ≤ A)
    (hleaf : ∀ (S n : ℕ) (z : ℝ) (hz : ThetaZRat S z), leaf.errorBound q P S n z hz ≤ ℓ)
    (hc : ∀ (n S : ℕ) (z τ : ℝ) (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
      (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4),
      1 / 2 ^ (q + 2) + thetaPrefactorFxTotalErrorBound q P τ * (thetaDualLen n τ : ℝ) +
        thetaEvalFixedPointConcreteBoundaryErrorBound q P Q C N Jr K S D (thetaDualLen n τ) n z τ
          hz hτRat hτpos (halfline.bound S D (thetaDualLen n τ) n z τ hz hτRat hτpos hτ4) +
        thetaEvalFixedPointConcreteBoundaryErrorBound q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos
          (halfline.bound S D 0 0 z τ hz hτRat hτpos hτ4) ≤ c)
    (hnn : ∀ f n S z τ hz hτRat hτ4,
      0 ≤ thetaEvalFixedPointConcreteErrorAux leaf halfline q P Q C N Jr K f n S D z τ hz hτRat hτ4) :
    ∀ f n S z τ hz hτRat hτ4,
      thetaEvalFixedPointConcreteErrorAux leaf halfline q P Q C N Jr K f n S D z τ hz hτRat hτ4 ≤
        A ^ f * (ℓ + f * c) := by
  intro f
  induction f with
  | zero => intro n S z τ hz hτRat hτ4; simpa [thetaEvalFixedPointConcreteErrorAux] using hℓ0
  | succ f ih =>
    intro n S z τ hz hτRat hτ4
    have hA0 : 0 ≤ A := by linarith
    have hf : (0 : ℝ) ≤ f := Nat.cast_nonneg f
    have hp : 1 ≤ A ^ f := one_le_pow₀ hA1
    have hpA : 1 ≤ A ^ f * A := by nlinarith
    have hfin : 0 ≤ A ^ (f + 1) * (ℓ + ((f + 1 : ℕ) : ℝ) * c) := by positivity
    simp only [thetaEvalFixedPointConcreteErrorAux]
    by_cases hn : n = 0
    · simp only [hn, dite_true]; exact hfin
    · simp only [hn, dite_false]
      by_cases hτ0 : τ ≤ 0
      · simp only [hτ0, if_true]
        refine le_trans (hleaf S n z hz) ?_
        push_cast
        rw [pow_succ A f]
        nlinarith [mul_nonneg hℓ0 (by linarith : (0:ℝ) ≤ A ^ f * A - 1), mul_nonneg hc0 hf,
          mul_nonneg (mul_nonneg hc0 hf) (by linarith : (0:ℝ) ≤ A ^ f * A - 1),
          mul_nonneg hc0 (by linarith : (0:ℝ) ≤ A ^ f * A)]
      · simp only [hτ0, if_false]
        have hτpos : 0 < τ := lt_of_not_ge hτ0
        have hamp : 1 / Real.sqrt (2 * τ) + thetaPrefactorFxTotalErrorBound q P τ ≤ A :=
          le_trans (add_le_add (inv_sqrt_two_tau_le_sqrt D τ hτRat hτpos)
            (thetaPrefactorFxTotalErrorBound_le_sqrtD q P D τ hτRat hτpos)) hA
        have hamp0 : 0 ≤ 1 / Real.sqrt (2 * τ) + thetaPrefactorFxTotalErrorBound q P τ := by
          have := thetaPrefactorFxTotalErrorBound_nonneg q P τ hτpos
          positivity
        have hrec := ih (thetaDualLen n τ) (S * D) (thetaNZ z τ).1 (thetaNZ z τ).2.1
          (thetaZRat_dual hz hτRat hτpos hτ4) (thetaTauRat_dual hτRat hτpos hτ4 z)
          (thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))).2.2
        have hrec0 := hnn f (thetaDualLen n τ) (S * D) (thetaNZ z τ).1 (thetaNZ z τ).2.1
          (thetaZRat_dual hz hτRat hτpos hτ4) (thetaTauRat_dual hτRat hτpos hτ4 z)
          (thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))).2.2
        have hloc := hc n S z τ hz hτRat hτpos hτ4
        set E := thetaEvalFixedPointConcreteErrorAux leaf halfline q P Q C N Jr K f
          (thetaDualLen n τ) (S * D) D (thetaNZ z τ).1 (thetaNZ z τ).2.1
          (thetaZRat_dual hz hτRat hτpos hτ4) (thetaTauRat_dual hτRat hτpos hτ4 z)
          (thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))).2.2
        have hmul : (1 / Real.sqrt (2 * τ) + thetaPrefactorFxTotalErrorBound q P τ) * E ≤
            A * (A ^ f * (ℓ + f * c)) :=
          mul_le_mul hamp hrec hrec0 hA0
        push_cast
        rw [pow_succ A f]
        simp only [one_div] at hloc hmul ⊢
        nlinarith [mul_nonneg hc0 (by linarith : (0:ℝ) ≤ A ^ f * A - 1), hloc, hmul]

end ThreeTen
end DirichletDivisor
