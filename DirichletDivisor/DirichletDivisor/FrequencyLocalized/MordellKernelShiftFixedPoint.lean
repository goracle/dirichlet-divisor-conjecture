module

public import DirichletDivisor.FrequencyLocalized.MordellKernelIntegerShift
public import DirichletDivisor.FrequencyLocalized.ThetaRationalPhase

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point words for the Gaussian corrections in integer kernel shifts

The Gaussian correction in the Mordell step-1 equation is exactly
negative two times i times the usual theta prefactor at x + 1/2. This module
reuses the certified prefactor evaluator and implements that rotation/scaling
exactly on integer Gaussian coordinates.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- An exact integer-coordinate multiplication by negative two i. -/
def GFx.negTwoI (a : GFx) : GFx :=
  ⟨2 * a.im, -2 * a.re⟩

theorem GFx.val_negTwoI (p : ℕ) (a : GFx) :
    GFx.val p (GFx.negTwoI a) = -2 * Complex.I * GFx.val p a := by
  apply Complex.ext
  · simp [GFx.val, GFx.negTwoI, Complex.mul_re]
    <;> ring
  · simp [GFx.val, GFx.negTwoI, Complex.mul_im]
    <;> ring

/-- A rational input remains rational after adding an integer. -/
theorem thetaZRat_add_int {S : ℕ} {z : ℝ} (hz : ThetaZRat S z) (j : ℤ) :
    ThetaZRat S (z + (j : ℝ)) := by
  obtain ⟨r, s, hs, hsS, hzEq⟩ := hz
  refine ⟨r + j * (s : ℤ), s, hs, hsS, ?_⟩
  rw [hzEq]
  push_cast
  field_simp
  <;> ring

/-- Adding one half doubles the available denominator bound. -/
theorem thetaZRat_add_half {S : ℕ} {z : ℝ} (hz : ThetaZRat S z) :
    ThetaZRat (2 * S) (z + 1 / 2) := by
  obtain ⟨r, s, hs, hsS, hzEq⟩ := hz
  refine ⟨2 * r + s, 2 * s, by omega, ?_, ?_⟩
  · exact Nat.mul_le_mul_left 2 hsS
  · rw [hzEq]
    push_cast
    field_simp
    <;> ring

/-- Rationality of every half-integer translate of a rational argument. -/
theorem thetaZRat_add_nat_half {S : ℕ} {z : ℝ}
    (hz : ThetaZRat S z) (j : ℕ) :
    ThetaZRat (2 * S) (z + (j : ℝ) + 1 / 2) := by
  have hzj : ThetaZRat S (z + (j : ℝ)) :=
    thetaZRat_add_int hz (j : ℤ)
  exact thetaZRat_add_half hzj

/-- The exact phase identity relating the shift Gaussian to the theta prefactor. -/
theorem mordellKShiftGaussian_eq_negTwoI_thetaPrefactor
    (τ x : ℝ) (hτ : 0 < τ) :
    mordellKShiftGaussian τ x =
      -2 * Complex.I * thetaPrefactor (x + 1 / 2) τ := by
  have hquarter : unitPhase (-(1 / 4 : ℝ)) = -Complex.I := by
    rw [unitPhase_neg_eq_conj, unitPhase_quarter]
    simp
  have hphase :
      unitPhase (-1 / 8 - (x + 1 / 2) ^ 2 / (4 * τ)) =
        unitPhase (-(1 / 4 : ℝ)) *
          unitPhase (1 / 8 - (x + 1 / 2) ^ 2 / (4 * τ)) := by
    rw [← unitPhase_add]
    congr 1
    ring
  unfold mordellKShiftGaussian thetaPrefactor
  rw [hphase, hquarter]
  have hsqrt : (Real.sqrt (2 * τ) : ℂ) ≠ 0 := by
    exact_mod_cast (ne_of_gt (Real.sqrt_pos.2 (by positivity)))
  field_simp [hsqrt]
  <;> ring

/-- Fixed-point word for the Gaussian correction in the step-1 Mordell equation. -/
noncomputable def mordellKShiftGaussianFx
    (q P S D : ℕ) (τ x : ℝ)
    (hx : ThetaZRat S (x + 1 / 2))
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4) : GFx :=
  GFx.negTwoI
    (thetaPrefactorFx q P S D (x + 1 / 2) τ hx hτ hτ0 hτ4)

/-- Decoding the Gaussian correction word is an exact negative-two-i
rotation and scaling of the represented theta-prefactor word. -/
theorem mordellKShiftGaussianFx_val
    (q P S D : ℕ) (τ x : ℝ)
    (hx : ThetaZRat S (x + 1 / 2))
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    GFx.val (q + 2)
        (mordellKShiftGaussianFx q P S D τ x hx hτ hτ0 hτ4) =
      -2 * Complex.I *
        GFx.val (q + 2)
          (thetaPrefactorFx q P S D (x + 1 / 2) τ hx hτ hτ0 hτ4) := by
  rw [mordellKShiftGaussianFx, GFx.val_negTwoI]

/-- Certified error for the fixed-point Gaussian correction. The exact
coordinate rotation doubles, but does not otherwise alter, the prefactor error. -/
theorem mordellKShiftGaussianFx_error
    (q P S D : ℕ) (τ x : ℝ)
    (hx : ThetaZRat S (x + 1 / 2))
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2)
        (mordellKShiftGaussianFx q P S D τ x hx hτ hτ0 hτ4) -
      mordellKShiftGaussian τ x‖ ≤
      2 * (2 / 2 ^ (q + 2) +
        (1 / Real.sqrt (2 * τ) + 1 / 2 ^ (q + 2)) *
          thetaRationalPhaseError q P) := by
  have hpref := thetaPrefactorFx_error q P S D (x + 1 / 2) τ
    hx hτ hτ0 hτ4 hq hP
  rw [mordellKShiftGaussianFx_val,
    mordellKShiftGaussian_eq_negTwoI_thetaPrefactor τ x hτ0]
  calc
    ‖(-2 * Complex.I *
          GFx.val (q + 2)
            (thetaPrefactorFx q P S D (x + 1 / 2) τ hx hτ hτ0 hτ4)) -
        (-2 * Complex.I * thetaPrefactor (x + 1 / 2) τ)‖
        = ‖-2 * Complex.I *
            (GFx.val (q + 2)
                (thetaPrefactorFx q P S D (x + 1 / 2) τ hx hτ hτ0 hτ4) -
              thetaPrefactor (x + 1 / 2) τ)‖ := by
            congr 1
            ring
    _ = ‖-2 * Complex.I‖ *
          ‖GFx.val (q + 2)
              (thetaPrefactorFx q P S D (x + 1 / 2) τ hx hτ hτ0 hτ4) -
            thetaPrefactor (x + 1 / 2) τ‖ := norm_mul _ _
    _ = 2 *
          ‖GFx.val (q + 2)
              (thetaPrefactorFx q P S D (x + 1 / 2) τ hx hτ hτ0 hτ4) -
            thetaPrefactor (x + 1 / 2) τ‖ := by norm_num
    _ ≤ 2 * (2 / 2 ^ (q + 2) +
          (1 / Real.sqrt (2 * τ) + 1 / 2 ^ (q + 2)) *
            thetaRationalPhaseError q P) := by
      exact mul_le_mul_of_nonneg_left hpref (by norm_num)

end ThreeTen
end DirichletDivisor
