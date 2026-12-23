module

public import DirichletDivisor.FrequencyLocalized.MordellKernelShiftFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Finite fixed-point composition of integer Mordell-kernel shifts

The exact integer-shift recurrence is assembled in one Gaussian fixed-point
word. The initial kernel approximation is multiplied by its alternating
sign, and all Gaussian corrections are accumulated as an exact signed integer
sum. There is no rounding in this final accumulation. Its error is therefore
the initial kernel error plus the sum of the individual Gaussian errors.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The alternating Gaussian correction sum, accumulated in integer
coordinates at the common fixed-point scale. -/
def mordellKIntegerShiftCorrectionWord
    (b : ℕ) (gHat : ℕ → GFx) : GFx :=
  ⟨∑ j ∈ Finset.range b,
      (-1 : ℤ) ^ (b - 1 - j) * (gHat j).re,
    ∑ j ∈ Finset.range b,
      (-1 : ℤ) ^ (b - 1 - j) * (gHat j).im⟩

/-- The correction-sum word decodes to the corresponding complex sum exactly. -/
theorem mordellKIntegerShiftCorrectionWord_val
    (p b : ℕ) (gHat : ℕ → GFx) :
    GFx.val p (mordellKIntegerShiftCorrectionWord b gHat) =
      ∑ j ∈ Finset.range b,
        (-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j) := by
  have hs (j : ℕ) :
      (-1 : ℂ) ^ (b - 1 - j) =
        (((-1 : ℝ) ^ (b - 1 - j) : ℝ) : ℂ) := by
    simp
  have htermRe (j : ℕ) :
      ((-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j)).re =
        (-1 : ℝ) ^ (b - 1 - j) *
          (((gHat j).re : ℝ) / 2 ^ p) := by
    rw [hs j, Complex.re_ofReal_mul]
    simp [GFx.val]
  have htermIm (j : ℕ) :
      ((-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j)).im =
        (-1 : ℝ) ^ (b - 1 - j) *
          (((gHat j).im : ℝ) / 2 ^ p) := by
    rw [hs j, Complex.im_ofReal_mul]
    simp [GFx.val]
  have hSre :
      (∑ j ∈ Finset.range b,
        (-1 : ℝ) ^ (b - 1 - j) * (((gHat j).re : ℝ) / 2 ^ p)) =
      (∑ j ∈ Finset.range b,
        (-1 : ℝ) ^ (b - 1 - j) * (gHat j).re) / 2 ^ p := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j hj
    ring
  have hSim :
      (∑ j ∈ Finset.range b,
        (-1 : ℝ) ^ (b - 1 - j) * (((gHat j).im : ℝ) / 2 ^ p)) =
      (∑ j ∈ Finset.range b,
        (-1 : ℝ) ^ (b - 1 - j) * (gHat j).im) / 2 ^ p := by
    rw [Finset.sum_div]
    apply Finset.sum_congr rfl
    intro j hj
    ring
  apply Complex.ext
  · have hL :
        (GFx.val p (mordellKIntegerShiftCorrectionWord b gHat)).re =
          (((∑ j ∈ Finset.range b,
            (-1 : ℤ) ^ (b - 1 - j) * (gHat j).re : ℤ) : ℝ)) / 2 ^ p := rfl
    rw [hL, Complex.re_sum]
    simp only [htermRe]
    rw [hSre]
    push_cast
    ring
  · have hL :
        (GFx.val p (mordellKIntegerShiftCorrectionWord b gHat)).im =
          (((∑ j ∈ Finset.range b,
            (-1 : ℤ) ^ (b - 1 - j) * (gHat j).im : ℤ) : ℝ)) / 2 ^ p := rfl
    rw [hL, Complex.im_sum]
    simp only [htermIm]
    rw [hSim]
    push_cast
    ring

/-- The exact alternating sign on the unshifted kernel word. -/
def mordellKIntegerShiftSignWord (b : ℕ) (kHat : GFx) : GFx :=
  ⟨(-1 : ℤ) ^ b * kHat.re, (-1 : ℤ) ^ b * kHat.im⟩

theorem mordellKIntegerShiftSignWord_val
    (p b : ℕ) (kHat : GFx) :
    GFx.val p (mordellKIntegerShiftSignWord b kHat) =
      (-1 : ℂ) ^ b * GFx.val p kHat := by
  obtain ⟨r, hr, hrc⟩ : ∃ r : ℝ, r = (-1 : ℝ) ^ b ∧ (-1 : ℂ) ^ b = (r : ℂ) :=
    ⟨(-1 : ℝ) ^ b, rfl, by simp⟩
  rw [hrc]
  apply Complex.ext
  · simp [GFx.val, mordellKIntegerShiftSignWord, Complex.mul_re, ← hr]
    <;> ring
  · simp [GFx.val, mordellKIntegerShiftSignWord, Complex.mul_im, ← hr]
    <;> ring

/-- The complete fixed-point word for the shifted kernel: signed initial
kernel plus the finite alternating sum of Gaussian correction words. -/
def mordellKIntegerShiftFixedPointWord
    (b : ℕ) (kHat : GFx) (gHat : ℕ → GFx) : GFx :=
  GFx.add (mordellKIntegerShiftSignWord b kHat)
    (mordellKIntegerShiftCorrectionWord b gHat)

/-- Exact decoding of the complete integer-shift word. -/
theorem mordellKIntegerShiftFixedPointWord_val
    (p b : ℕ) (kHat : GFx) (gHat : ℕ → GFx) :
    GFx.val p (mordellKIntegerShiftFixedPointWord b kHat gHat) =
      (-1 : ℂ) ^ b * GFx.val p kHat +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j) := by
  rw [mordellKIntegerShiftFixedPointWord, GFx.val_add,
    mordellKIntegerShiftSignWord_val,
    mordellKIntegerShiftCorrectionWord_val]

/-- Error propagation through the finite alternating shift sum. Every
coefficient has norm one, and the final integer-coordinate accumulation is
exact, so errors add linearly with the number of correction terms. -/
theorem mordellKIntegerShiftFixedPointWord_error
    (p b : ℕ) (τ v : ℝ) (hτ : 0 < τ)
    (kHat : GFx) (gHat : ℕ → GFx) (εBase εGaussian : ℝ)
    (hBase :
      ‖GFx.val p kHat - mordellK τ v‖ ≤ εBase)
    (hGaussian : ∀ j : ℕ, j < b →
      ‖GFx.val p (gHat j) -
        mordellKShiftGaussian τ (v + (j : ℝ))‖ ≤ εGaussian) :
    ‖GFx.val p (mordellKIntegerShiftFixedPointWord b kHat gHat) -
        mordellK τ (v + (b : ℝ))‖ ≤
      εBase + (b : ℝ) * εGaussian := by
  have hsum :
      (∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j)) -
        (∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            mordellKShiftGaussian τ (v + (j : ℝ))) =
      ∑ j ∈ Finset.range b,
        (-1 : ℂ) ^ (b - 1 - j) *
          (GFx.val p (gHat j) -
            mordellKShiftGaussian τ (v + (j : ℝ))) := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j hj
    ring
  have hdecomp :
      GFx.val p (mordellKIntegerShiftFixedPointWord b kHat gHat) -
          mordellK τ (v + (b : ℝ)) =
        (-1 : ℂ) ^ b * (GFx.val p kHat - mordellK τ v) +
          ∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ (b - 1 - j) *
              (GFx.val p (gHat j) -
                mordellKShiftGaussian τ (v + (j : ℝ))) := by
    rw [mordellKIntegerShiftFixedPointWord_val,
      mordellK_integerShift τ v hτ b]
    calc
      _ = (-1 : ℂ) ^ b *
            (GFx.val p kHat - mordellK τ v) +
          ((∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) * GFx.val p (gHat j)) -
            (∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) *
                mordellKShiftGaussian τ (v + (j : ℝ)))) := by ring
      _ = _ := by rw [hsum]
  have hconst :
      (∑ j ∈ Finset.range b, εGaussian) =
        (b : ℝ) * εGaussian := by
    simp
  have hcoeffBase : ‖(-1 : ℂ) ^ b‖ = 1 := by
    simp
  have hcoeff (j : ℕ) :
      ‖(-1 : ℂ) ^ (b - 1 - j)‖ = 1 := by
    simp
  rw [hdecomp]
  calc
    ‖(-1 : ℂ) ^ b * (GFx.val p kHat - mordellK τ v) +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            (GFx.val p (gHat j) -
              mordellKShiftGaussian τ (v + (j : ℝ)))‖
        ≤ ‖(-1 : ℂ) ^ b * (GFx.val p kHat - mordellK τ v)‖ +
          ‖∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ (b - 1 - j) *
              (GFx.val p (gHat j) -
                mordellKShiftGaussian τ (v + (j : ℝ)))‖ :=
          norm_add_le _ _
    _ ≤ εBase + ∑ j ∈ Finset.range b, εGaussian := by
          apply add_le_add
          · rw [norm_mul, hcoeffBase, one_mul]
            exact hBase
          · calc
              ‖∑ j ∈ Finset.range b,
                  (-1 : ℂ) ^ (b - 1 - j) *
                    (GFx.val p (gHat j) -
                      mordellKShiftGaussian τ (v + (j : ℝ)))‖
                  ≤ ∑ j ∈ Finset.range b,
                    ‖(-1 : ℂ) ^ (b - 1 - j) *
                      (GFx.val p (gHat j) -
                        mordellKShiftGaussian τ (v + (j : ℝ)))‖ :=
                      norm_sum_le _ _
              _ ≤ ∑ j ∈ Finset.range b, εGaussian := by
                    apply Finset.sum_le_sum
                    intro j hj
                    calc
                      ‖(-1 : ℂ) ^ (b - 1 - j) *
                          (GFx.val p (gHat j) -
                            mordellKShiftGaussian τ (v + (j : ℝ)))‖
                          = ‖(-1 : ℂ) ^ (b - 1 - j)‖ *
                            ‖GFx.val p (gHat j) -
                              mordellKShiftGaussian τ (v + (j : ℝ))‖ :=
                              norm_mul _ _
                      _ = ‖GFx.val p (gHat j) -
                            mordellKShiftGaussian τ (v + (j : ℝ))‖ := by
                              rw [hcoeff j]
                              simp
                      _ ≤ εGaussian :=
                            hGaussian j (Finset.mem_range.mp hj)
    _ = εBase + (b : ℝ) * εGaussian := by rw [hconst]

/-- Uniform certified error for each fixed-point Gaussian correction. -/
noncomputable def mordellKShiftGaussianFxErrorBound
    (q P : ℕ) (τ : ℝ) : ℝ :=
  2 * (2 / 2 ^ (q + 2) +
    (1 / Real.sqrt (2 * τ) + 1 / 2 ^ (q + 2)) *
      thetaRationalPhaseError q P)

/-- The rational Gaussian correction words at all integer translates of a
rational base point. The extra factor two in the phase denominator accounts
for the half-integer shift. -/
noncomputable def mordellKShiftGaussianFamilyFx
    (q P S D : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    ℕ → GFx :=
  fun j =>
    mordellKShiftGaussianFx q P (2 * S) D τ (v + (j : ℝ))
      (thetaZRat_add_nat_half hv j) hτ hτ0 hτ4

/-- Complete fixed-point word for an arbitrary nonnegative integer shift,
using the already-certified Gaussian evaluator at each correction point. -/
noncomputable def mordellKIntegerShiftFixedPointFx
    (q P S D b : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (kHat : GFx) : GFx :=
  mordellKIntegerShiftFixedPointWord b kHat
    (mordellKShiftGaussianFamilyFx q P S D τ v hv hτ hτ0 hτ4)

/-- Error of the assembled fixed-point integer shift. The initial kernel
error is followed by at most b Gaussian errors, each supplied by the
certified rational-phase/prefactor evaluator. -/
theorem mordellKIntegerShiftFixedPointFx_error
    (q P S D b : ℕ) (τ v : ℝ) (hv : ThetaZRat S v)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (kHat : GFx) (εBase : ℝ)
    (hBase :
      ‖GFx.val (q + 2) kHat - mordellK τ v‖ ≤ εBase) :
    ‖GFx.val (q + 2)
        (mordellKIntegerShiftFixedPointFx q P S D b τ v hv hτ hτ0 hτ4
          kHat) -
        mordellK τ (v + (b : ℝ))‖ ≤
      εBase + (b : ℝ) * mordellKShiftGaussianFxErrorBound q P τ := by
  apply mordellKIntegerShiftFixedPointWord_error
    (q + 2) b τ v hτ0 kHat
    (mordellKShiftGaussianFamilyFx q P S D τ v hv hτ hτ0 hτ4)
    εBase (mordellKShiftGaussianFxErrorBound q P τ) hBase
  intro j hj
  have h := mordellKShiftGaussianFx_error q P (2 * S) D τ
    (v + (j : ℝ)) (thetaZRat_add_nat_half hv j)
    hτ hτ0 hτ4 hq hP
  simpa [mordellKShiftGaussianFamilyFx, mordellKShiftGaussianFxErrorBound] using h

end ThreeTen
end DirichletDivisor
