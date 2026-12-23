module

public import DirichletDivisor.FrequencyLocalized.MordellKernelShiftSumFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point evaluation of negative integer Mordell-kernel shifts

The step-1 Mordell relation can be run backwards:
K(x-1) = G(x-1) - K(x). This module iterates that recurrence and evaluates
all Gaussian corrections at rational points by reusing the certified
fixed-point theta-prefactor word.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The reverse one-step recurrence, obtained from the forward equation
at x-1. -/
theorem mordellK_pred_shift (τ x : ℝ) (hτ : 0 < τ) :
    mordellK τ (x - 1) =
      mordellKShiftGaussian τ (x - 1) - mordellK τ x := by
  have h := mordellK_succ_shift τ (x - 1) hτ
  have harg : (x - 1) + 1 = x := by ring
  rw [harg] at h
  linear_combination h

/-- Exact reduction of a negatively shifted Mordell argument. The Gaussian
corrections are encountered in descending order:
v-1, v-2, ..., v-b. -/
theorem mordellK_integerShift_sub
    (τ v : ℝ) (hτ : 0 < τ) (b : ℕ) :
    mordellK τ (v - (b : ℝ)) =
      (-1 : ℂ) ^ b * mordellK τ v +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            mordellKShiftGaussian τ (v - ((j : ℝ) + 1)) := by
  induction b with
  | zero =>
      simp
  | succ b ih =>
      have hnext :
          mordellK τ (v - ((b + 1 : ℕ) : ℝ)) =
            mordellKShiftGaussian τ (v - ((b : ℝ) + 1)) -
              mordellK τ (v - (b : ℝ)) := by
        have hrec := mordellK_pred_shift τ (v - (b : ℝ)) hτ
        have harg : (v - (b : ℝ)) - 1 =
            v - ((b : ℝ) + 1) := by ring
        rw [harg] at hrec
        convert hrec using 1 <;> push_cast <;> ring
      rw [hnext, ih, Finset.sum_range_succ]
      have hprefix :
          (∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ ((b + 1) - 1 - j) *
              mordellKShiftGaussian τ (v - ((j : ℝ) + 1))) =
          ∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ (b - j) *
              mordellKShiftGaussian τ (v - ((j : ℝ) + 1)) := by
        apply Finset.sum_congr rfl
        intro j hj
        congr 1
      have hlast :
          (-1 : ℂ) ^ ((b + 1) - 1 - b) *
              mordellKShiftGaussian τ (v - ((b : ℝ) + 1)) =
            mordellKShiftGaussian τ (v - ((b : ℝ) + 1)) := by
        have he : (b + 1) - 1 - b = 0 := by omega
        rw [he, pow_zero, one_mul]
      have hcoeff : -((-1 : ℂ) ^ b) = (-1 : ℂ) ^ (b + 1) := by
        rw [pow_succ]
        ring
      have hsum :
          -(∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) *
                mordellKShiftGaussian τ (v - ((j : ℝ) + 1))) =
            ∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - j) *
                mordellKShiftGaussian τ (v - ((j : ℝ) + 1)) := by
        rw [← Finset.sum_neg_distrib]
        apply Finset.sum_congr rfl
        intro j hj
        have hjlt : j < b := Finset.mem_range.mp hj
        have he : b - j = (b - 1 - j) + 1 := by omega
        rw [he, pow_succ]
        ring
      rw [hprefix, hlast, ← hcoeff, ← hsum]
      ring

/-- Error propagation through the finite descending shift sum. Every
alternating coefficient has norm one, and integer-coordinate accumulation
is exact, so errors add linearly with the number of correction terms. -/
theorem mordellKIntegerShiftFixedPointWord_sub_error
    (p b : ℕ) (τ v : ℝ) (hτ : 0 < τ)
    (kHat : GFx) (gHat : ℕ → GFx) (εBase εGaussian : ℝ)
    (hBase :
      ‖GFx.val p kHat - mordellK τ v‖ ≤ εBase)
    (hGaussian : ∀ j : ℕ, j < b →
      ‖GFx.val p (gHat j) -
        mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖ ≤ εGaussian) :
    ‖GFx.val p (mordellKIntegerShiftFixedPointWord b kHat gHat) -
        mordellK τ (v - (b : ℝ))‖ ≤
      εBase + (b : ℝ) * εGaussian := by
  have hsum :
      (∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j)) -
        (∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            mordellKShiftGaussian τ (v - ((j : ℝ) + 1))) =
      ∑ j ∈ Finset.range b,
        (-1 : ℂ) ^ (b - 1 - j) *
          (GFx.val p (gHat j) -
            mordellKShiftGaussian τ (v - ((j : ℝ) + 1))) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j hj
    ring
  have hdecomp :
      GFx.val p (mordellKIntegerShiftFixedPointWord b kHat gHat) -
          mordellK τ (v - (b : ℝ)) =
        (-1 : ℂ) ^ b * (GFx.val p kHat - mordellK τ v) +
          ∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ (b - 1 - j) *
              (GFx.val p (gHat j) -
                mordellKShiftGaussian τ (v - ((j : ℝ) + 1))) := by
    rw [mordellKIntegerShiftFixedPointWord_val,
      mordellK_integerShift_sub τ v hτ b]
    calc
      _ = (-1 : ℂ) ^ b *
            (GFx.val p kHat - mordellK τ v) +
          ((∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j)) -
            (∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) *
                mordellKShiftGaussian τ (v - ((j : ℝ) + 1)))) := by ring
      _ = _ := by rw [hsum]
  have hconst :
      (∑ j ∈ Finset.range b, εGaussian) =
        (b : ℝ) * εGaussian := by simp
  have hcoeffBase : ‖(-1 : ℂ) ^ b‖ = 1 := by simp
  have hcoeff (j : ℕ) :
      ‖(-1 : ℂ) ^ (b - 1 - j)‖ = 1 := by simp
  rw [hdecomp]
  calc
    ‖(-1 : ℂ) ^ b * (GFx.val p kHat - mordellK τ v) +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            (GFx.val p (gHat j) -
              mordellKShiftGaussian τ (v - ((j : ℝ) + 1)))‖
        ≤ ‖(-1 : ℂ) ^ b * (GFx.val p kHat - mordellK τ v)‖ +
          ‖∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ (b - 1 - j) *
              (GFx.val p (gHat j) -
                mordellKShiftGaussian τ (v - ((j : ℝ) + 1)))‖ :=
          norm_add_le _ _
    _ ≤ εBase + ∑ j ∈ Finset.range b, εGaussian := by
          apply add_le_add
          · rw [norm_mul, hcoeffBase, one_mul]
            exact hBase
          · calc
              ‖∑ j ∈ Finset.range b,
                  (-1 : ℂ) ^ (b - 1 - j) *
                    (GFx.val p (gHat j) -
                      mordellKShiftGaussian τ (v - ((j : ℝ) + 1)))‖
                  ≤ ∑ j ∈ Finset.range b,
                    ‖(-1 : ℂ) ^ (b - 1 - j) *
                      (GFx.val p (gHat j) -
                        mordellKShiftGaussian τ (v - ((j : ℝ) + 1)))‖ :=
                      norm_sum_le _ _
              _ ≤ ∑ j ∈ Finset.range b, εGaussian := by
                    apply Finset.sum_le_sum
                    intro j hj
                    calc
                      ‖(-1 : ℂ) ^ (b - 1 - j) *
                          (GFx.val p (gHat j) -
                            mordellKShiftGaussian τ (v - ((j : ℝ) + 1)))‖
                          = ‖(-1 : ℂ) ^ (b - 1 - j)‖ *
                            ‖GFx.val p (gHat j) -
                              mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖ :=
                              norm_mul _ _
                      _ = ‖GFx.val p (gHat j) -
                            mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖ := by
                              rw [hcoeff j]
                              simp
                      _ ≤ εGaussian :=
                            hGaussian j (Finset.mem_range.mp hj)
    _ = εBase + (b : ℝ) * εGaussian := by rw [hconst]

/-- Rationality is preserved when moving down by a natural number and then
adding the half-unit required by the Gaussian phase. -/
theorem thetaZRat_sub_nat_add_half
    {S : ℕ} {z : ℝ} (hz : ThetaZRat S z) (j : ℕ) :
    ThetaZRat (2 * S) (z - ((j : ℝ) + 1) + 1 / 2) := by
  have hzShift :
      ThetaZRat S (z + (-((j + 1 : ℕ) : ℤ) : ℝ)) :=
    by simpa only [Int.cast_neg] using thetaZRat_add_int hz (-((j + 1 : ℕ) : ℤ))
  have harg :
      z - ((j : ℝ) + 1) =
        z + (-((j + 1 : ℕ) : ℤ) : ℝ) := by
    push_cast
    ring
  rw [harg]
  exact thetaZRat_add_half hzShift

/-- The negative-shift Gaussian correction words at all descending
integer translates of a rational base point. -/
noncomputable def mordellKShiftGaussianSubFamilyFx
    (q P S D : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    ℕ → GFx :=
  fun j =>
    mordellKShiftGaussianFx q P (2 * S) D τ
      (v - ((j : ℝ) + 1))
      (thetaZRat_sub_nat_add_half hv j) hτ hτ0 hτ4

/-- Uniform error bound for a single descending Gaussian correction. -/
theorem mordellKShiftGaussianSubFamilyFx_error
    (q P S D : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (j : ℕ) :
    ‖GFx.val (q + 2)
        (mordellKShiftGaussianSubFamilyFx q P S D τ v hv hτ hτ0 hτ4 j) -
      mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖ ≤
      mordellKShiftGaussianFxErrorBound q P τ := by
  have h := mordellKShiftGaussianFx_error q P (2 * S) D τ
    (v - ((j : ℝ) + 1))
    (thetaZRat_sub_nat_add_half hv j) hτ hτ0 hτ4 hq hP
  simpa [mordellKShiftGaussianSubFamilyFx,
    mordellKShiftGaussianFxErrorBound] using h

/-- Assemble the descending Gaussian words with the exact alternating
coefficients from the reverse Mordell recurrence. -/
noncomputable def mordellKIntegerShiftNegativeFixedPointFx
    (q P S D b : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (kHat : GFx) : GFx :=
  mordellKIntegerShiftFixedPointWord b kHat
    (mordellKShiftGaussianSubFamilyFx q P S D τ v hv hτ hτ0 hτ4)

/-- Certified error of the assembled negative integer shift. The initial
kernel error is followed by b descending Gaussian errors. -/
theorem mordellKIntegerShiftNegativeFixedPointFx_error
    (q P S D b : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (kHat : GFx) (εBase : ℝ)
    (hBase :
      ‖GFx.val (q + 2) kHat - mordellK τ v‖ ≤ εBase) :
    ‖GFx.val (q + 2)
        (mordellKIntegerShiftNegativeFixedPointFx
          q P S D b τ v hv hτ hτ0 hτ4 kHat) -
        mordellK τ (v - (b : ℝ))‖ ≤
      εBase + (b : ℝ) * mordellKShiftGaussianFxErrorBound q P τ := by
  apply mordellKIntegerShiftFixedPointWord_sub_error
    (q + 2) b τ v hτ0 kHat
    (mordellKShiftGaussianSubFamilyFx q P S D τ v hv hτ hτ0 hτ4)
    εBase (mordellKShiftGaussianFxErrorBound q P τ) hBase
  intro j hj
  exact mordellKShiftGaussianSubFamilyFx_error
    q P S D τ v hv hτ hτ0 hτ4 hq hP j

end ThreeTen
end DirichletDivisor
