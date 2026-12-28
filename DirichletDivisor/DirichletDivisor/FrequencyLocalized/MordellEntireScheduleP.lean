module

public import DirichletDivisor.FrequencyLocalized.MordellESelector

@[expose] public section

set_option linter.style.whitespace false

/-!
# Schedule for the entire-series arithmetic error

With `δ = 2^{-p}`, if `εw ≤ δ` (guaranteed by `P ≥ p + log₂(20 (P+1) v²/σ)`), `W ≤ w0` and
`Amp ≤ a0`, then the arithmetic error of the entire-series branch is
`≤ δ · 2K (w0+3)^K (2 + K (2 a0 e^{w0} + 1))`.  The factor `(w0+3)^K` costs `K log₂(w0+3)` bits.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellEntireFxEffectiveArithmeticErrorBound_le_schedule
    (p P m sn sd vn vd : ℕ) (w0 a0 : ℝ)
    (hδ1 : 1 / (2 : ℝ) ^ p ≤ 1)
    (hεw : 20 * ((P : ℝ) + 1) / 2 ^ P * (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)) ≤ 1 / 2 ^ p)
    (hW0 : 0 ≤ mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd))
    (hW : mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ w0)
    (hA0 : 0 ≤ mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd))
    (hA : mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ a0) :
    mordellEntireFxEffectiveArithmeticErrorBound p P m sn sd vn vd ≤
      (1 / 2 ^ p) * (2 * (mordellEntireCutoff sn sd vn vd m : ℝ) *
        (w0 + 3) ^ (mordellEntireCutoff sn sd vn vd m) *
        (2 + (mordellEntireCutoff sn sd vn vd m : ℝ) * (2 * a0 * Real.exp w0 + 1))) := by
  unfold mordellEntireFxEffectiveArithmeticErrorBound
  simp only []
  set K := mordellEntireCutoff sn sd vn vd m
  set δ : ℝ := 1 / 2 ^ p with hδ
  set W := mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)
  set εw := 1 / 2 ^ (p + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P * (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)) with hεwd
  have hδ0 : 0 ≤ δ := by positivity
  have h2 : (1 : ℝ) / 2 ^ (p + 1) = δ / 2 := by rw [hδ, pow_succ]; field_simp
  have hεw1 : 1 / 2 ^ (p + 1) + εw ≤ 2 * δ := by
    have : εw ≤ δ / 2 + δ := by rw [hεwd, h2]; linarith
    linarith
  have hεw0 : 0 ≤ 1 / 2 ^ (p + 1) + εw := by
    have : 0 ≤ εw := by
      rw [hεwd]
      have : 0 ≤ 20 * ((P : ℝ) + 1) / 2 ^ P * (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)) := by positivity
      positivity
    positivity
  have hbase : W + (1 / 2 ^ (p + 1) + εw) + 1 ≤ w0 + 3 := by linarith
  have hbase0 : 0 ≤ W + (1 / 2 ^ (p + 1) + εw) + 1 := by linarith
  have hpow : (W + (1 / 2 ^ (p + 1) + εw) + 1) ^ K ≤ (w0 + 3) ^ K := pow_le_pow_left₀ hbase0 hbase K
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have he : Real.exp W ≤ Real.exp w0 := Real.exp_le_exp.2 hW
  have hinner : 2 / 2 ^ p + (K : ℝ) * (mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) * Real.exp W *
      (1 / 2 ^ (p + 1) + εw) + 1 / 2 ^ p) ≤ δ * (2 + K * (2 * a0 * Real.exp w0 + 1)) := by
    have a1 : mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) * Real.exp W ≤ a0 * Real.exp w0 :=
      mul_le_mul hA he (Real.exp_pos _).le (le_trans hA0 hA)
    have a2 := mul_le_mul a1 hεw1 hεw0 (by have := Real.exp_pos w0; nlinarith [le_trans hA0 hA])
    have : 2 / (2 : ℝ) ^ p = 2 * δ := by rw [hδ]; ring
    rw [this]
    nlinarith [mul_le_mul_of_nonneg_left a2 hK]
  calc _ ≤ 2 * (K : ℝ) * ((w0 + 3) ^ K * (δ * (2 + K * (2 * a0 * Real.exp w0 + 1)))) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        exact mul_le_mul hpow hinner (by
          have : 0 ≤ 2 / (2 : ℝ) ^ p := by positivity
          have h3 : 0 ≤ (K : ℝ) * (mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) * Real.exp W *
            (1 / 2 ^ (p + 1) + εw) + 1 / 2 ^ p) := by
            apply mul_nonneg hK; have := Real.exp_pos W; positivity
          linarith) (pow_nonneg (by linarith) _)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
