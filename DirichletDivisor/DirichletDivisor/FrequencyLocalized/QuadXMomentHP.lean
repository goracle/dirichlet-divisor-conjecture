module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentShiftValue
public import DirichletDivisor.FrequencyLocalized.QuadXMomentReflValue
public import DirichletDivisor.FrequencyLocalized.QuadOuterTermValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# x-moments with route-B (any-accuracy) values
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def xmomentShiftValHP (η α β c K xa xb δ εA : ℝ) (j r : ℕ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xa - β * xa ^ 2 : ℝ) : ℂ)) *
    xmomentVal (η - (-1) * xa) (α - 2 * β * xa) β (-1) c K (xb - xa) εA j r
      (fun i => lb55Val c (η - (-1) * xa) (j + i) (α - 2 * β * xa) (-(-1)) β (xb - xa) K δ)

noncomputable def xmomentShiftErrHP (η α β c K xa xb δ εA : ℝ) (j r : ℕ) : ℝ :=
  xmomentErr (η - (-1) * xa) (α - 2 * β * xa) β (-1) c K (xb - xa) εA j r (fun _ => δ)

theorem xmoment_shifted_value_hp (η α β c K xa xb δ εA : ℝ) (j r : ℕ) (hβ : 0 < β)
    (hK : 0 < K) (hxab : xa ≤ xb) (hδ : 0 < δ) (hεA : 0 < εA) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((x - xa : ℝ) : ℂ) ^ r * quadPhase (α - (-1) * y) β (x : ℂ)) -
      xmomentShiftValHP η α β c K xa xb δ εA j r‖ ≤ xmomentShiftErrHP η α β c K xa xb δ εA j r := by
  have h := xmoment_outer_value (η - (-1) * xa) (α - 2 * β * xa) β (-1) c K (xb - xa) εA j r hβ
    hK.le (by linarith) hεA
    (fun i => lb55Val c (η - (-1) * xa) (j + i) (α - 2 * β * xa) (-(-1)) β (xb - xa) K δ)
    (fun _ => δ)
    (fun i _ => lemma55_large_beta_neg_value _ _ β (-1) c K (xb - xa) δ (j + i) hβ hK.le
      (by linarith) (by norm_num) hδ)
  exact xmoment_shifted_of η α β (-1) c K xa xb _ j r _ h

noncomputable def xmomentReflValHP (η α β c K xa xb δ εA : ℝ) (j r : ℕ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * xb - β * xb ^ 2 : ℝ) : ℂ)) *
    xmomentVal (η - 1 * xb) (2 * β * xb - α) β (-1) c K (xb - xa) εA j r
      (fun i => lb55Val c (η - 1 * xb) (j + i) (2 * β * xb - α) (-(-1)) β (xb - xa) K δ)

noncomputable def xmomentReflErrHP (η α β c K xa xb δ εA : ℝ) (j r : ℕ) : ℝ :=
  xmomentErr (η - 1 * xb) (2 * β * xb - α) β (-1) c K (xb - xa) εA j r (fun _ => δ)

theorem xmoment_refl_value_hp (η α β c K xa xb δ εA : ℝ) (j r : ℕ) (hβ : 0 < β)
    (hK : 0 < K) (hxab : xa ≤ xb) (hδ : 0 < δ) (hεA : 0 < εA) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 η 0 j y *
        ∫ x in xa..xb, ((xb - x : ℝ) : ℂ) ^ r * quadPhase (α - 1 * y) β (x : ℂ)) -
      xmomentReflValHP η α β c K xa xb δ εA j r‖ ≤ xmomentReflErrHP η α β c K xa xb δ εA j r := by
  have h := xmoment_outer_value (η - 1 * xb) (2 * β * xb - α) β (-1) c K (xb - xa) εA j r hβ
    hK.le (by linarith) hεA
    (fun i => lb55Val c (η - 1 * xb) (j + i) (2 * β * xb - α) (-(-1)) β (xb - xa) K δ)
    (fun _ => δ)
    (fun i _ => lemma55_large_beta_neg_value _ _ β (-1) c K (xb - xa) δ (j + i) hβ hK.le
      (by linarith) (by norm_num) hδ)
  exact xmoment_refl_of η α β 1 c K xa xb _ j r _ h

end ThreeTen
end DirichletDivisor
