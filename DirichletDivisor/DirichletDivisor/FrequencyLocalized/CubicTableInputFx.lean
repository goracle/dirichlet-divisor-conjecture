module

public import DirichletDivisor.FrequencyLocalized.FixedPointUnitPhase
public import DirichletDivisor.FrequencyLocalized.ThetaRationalPhase
public import DirichletDivisor.FrequencyLocalized.CubicTableFFTCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Certified fixed-point input entries of the Hiary table (WP R5, input layer)

`CubicTableFFTCost` leaves `φ`, the cost of one FFT input entry `k ↦ k^l e(Q k)`, abstract.
This file supplies the *accuracy* half of that layer, reusing the low band's certified rational
unit phase `ratUnitPhaseFx`.

For a polynomial phase with integer coefficients `a₀, …, a_d` and a common positive denominator
`b`, the phase at an integer `k` is the exact rational `A(k) / b` with
`A(k) = ∑ aᵢ kⁱ ∈ ℤ`.  The range reduction `A(k) mod b` is therefore exact (it is done inside
`ratUnitPhaseFx` by `centeredResidue`), so no real-number phase is ever rounded before
exponentiation.  Multiplying by the exact integer `k^l` costs no further rounding.  The result:

* `phaseEntryFx_error`: every entry with `k < N` is within `N^l · thetaRationalPhaseError q P`
  of `k^l e(Q k)` at scale `q + 2`;
* `phaseInputFx_error`: the same for the whole zero-padded input vector of
  `phaseRowInput`, indexed by `ZMod R` (the vector the FFT of `CubicTableFFTCost` consumes).

The error of the FFT applied to this vector, and the bit cost of one entry, are separate layers.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Multiplication of a fixed-point word by an exact integer (no rounding). -/
def GFx.scaleInt (c : ℤ) (z : GFx) : GFx := ⟨c * z.re, c * z.im⟩

theorem GFx.val_scaleInt (p : ℕ) (c : ℤ) (z : GFx) :
    GFx.val p (GFx.scaleInt c z) = (c : ℂ) * GFx.val p z := by
  apply Complex.ext
  · simp [GFx.val, GFx.scaleInt, Complex.mul_re]
    <;> ring
  · simp [GFx.val, GFx.scaleInt, Complex.mul_im]
    <;> ring

/-- The integer numerator `A(k) = ∑_{i ≤ d} aᵢ kⁱ` of a polynomial phase with common
denominator. -/
def polyPhaseNumer (a : ℕ → ℤ) (d : ℕ) (k : ℕ) : ℤ :=
  ∑ i ∈ Finset.range (d + 1), a i * (k : ℤ) ^ i

/-- The real phase `A(k) / b`. -/
noncomputable def polyPhaseReal (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (k : ℕ) : ℝ :=
  (polyPhaseNumer a d k : ℝ) / (b : ℝ)

/-- Fixed-point entry `k^l e(A(k)/b)`: certified unit phase times the exact integer `k^l`. -/
def phaseEntryFx (q P l : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (k : ℕ) : GFx :=
  GFx.scaleInt ((k : ℤ) ^ l) (ratUnitPhaseFx q P (polyPhaseNumer a d k) b)

theorem thetaRationalPhaseError_nonneg (q P : ℕ) : 0 ≤ thetaRationalPhaseError q P := by
  unfold thetaRationalPhaseError
  positivity

/-- **Accuracy of one input entry.** -/
theorem phaseEntryFx_error (q P l N : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (k : ℕ) (hk : k < N) :
    ‖GFx.val (q + 2) (phaseEntryFx q P l a d b k) -
        (((k : ℝ) : ℂ)) ^ l * unitPhase (polyPhaseReal a d b k)‖ ≤
      (N : ℝ) ^ l * thetaRationalPhaseError q P := by
  have h := ratUnitPhaseFx_error q P (polyPhaseNumer a d k) b hb hq hP
  have h' : ‖GFx.val (q + 2) (ratUnitPhaseFx q P (polyPhaseNumer a d k) b) -
      unitPhase (polyPhaseReal a d b k)‖ ≤ thetaRationalPhaseError q P := by
    unfold thetaRationalPhaseError polyPhaseReal
    exact h
  have e : GFx.val (q + 2) (phaseEntryFx q P l a d b k) -
        (((k : ℝ) : ℂ)) ^ l * unitPhase (polyPhaseReal a d b k) =
      (((k : ℝ) : ℂ)) ^ l *
        (GFx.val (q + 2) (ratUnitPhaseFx q P (polyPhaseNumer a d k) b) -
          unitPhase (polyPhaseReal a d b k)) := by
    unfold phaseEntryFx
    rw [GFx.val_scaleInt]
    push_cast
    ring
  rw [e, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (Nat.cast_nonneg k)]
  have hkN : (k : ℝ) ≤ (N : ℝ) := by exact_mod_cast hk.le
  exact mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg k) hkN l) h' (norm_nonneg _)
    (by positivity)

/-- The zero-padded fixed-point input vector (the vector fed to the FFT). -/
def phaseInputFx (q P l N R : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) : ZMod R → GFx := fun j =>
  if j.val < N then phaseEntryFx q P l a d b j.val else ⟨0, 0⟩

/-- **Accuracy of the whole input vector**, entrywise against `phaseRowInput`. -/
theorem phaseInputFx_error (q P l N R : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (j : ZMod R) :
    ‖GFx.val (q + 2) (phaseInputFx q P l N R a d b j) -
        phaseRowInput R N l (polyPhaseReal a d b) j‖ ≤
      (N : ℝ) ^ l * thetaRationalPhaseError q P := by
  unfold phaseInputFx phaseRowInput
  by_cases hj : j.val < N
  · simp only [hj, if_true]
    exact phaseEntryFx_error q P l N a d b hb hq hP j.val hj
  · simp only [hj, if_false]
    have h0 : GFx.val (q + 2) (⟨0, 0⟩ : GFx) = 0 := by
      apply Complex.ext <;> simp [GFx.val]
    rw [h0, sub_zero, norm_zero]
    have := thetaRationalPhaseError_nonneg q P
    positivity

end ThreeTen
end DirichletDivisor
