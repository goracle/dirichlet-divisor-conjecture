module

public import DirichletDivisor.FrequencyLocalized.MordellEntireEps

@[expose] public section

set_option linter.style.whitespace false

/-!
# Uniform bounds for `W` and `Amp` on the half-line samples

For `σ ≥ s0` (`0 < s0 ≤ 1`) and `0 ≤ v ≤ V`: `W ≤ π V² / s0` and `Amp ≤ (V+1)/s0`.  With `s0 = 1/D`
(`σ = 2τ ≥ 1/D`) these are `O(D V²)` and `O(D V)`, the `w0`, `a0` of the entire-series schedule lemma.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellW_le_uniform (σ v s0 V : ℝ) (hs0 : 0 < s0) (hσ : s0 ≤ σ) (hv0 : 0 ≤ v) (hvV : v ≤ V) :
    mordellW σ v ≤ Real.pi * V ^ 2 / s0 := by
  unfold mordellW
  have hσ0 : 0 < σ := lt_of_lt_of_le hs0 hσ
  rw [div_le_div_iff₀ hσ0 hs0]
  have h1 : v ^ 2 ≤ V ^ 2 := pow_le_pow_left₀ hv0 hvV 2
  have := Real.pi_pos
  nlinarith [mul_le_mul_of_nonneg_left h1 this.le, mul_nonneg (mul_nonneg this.le (sq_nonneg V)) (sub_nonneg.2 hσ)]

theorem mordellAmp_le_uniform (σ v s0 V : ℝ) (hs0 : 0 < s0) (hs1 : s0 ≤ 1) (hσ : s0 ≤ σ)
    (hv0 : 0 ≤ v) (hvV : v ≤ V) :
    mordellAmp σ v ≤ (V + 1) / s0 := by
  unfold mordellAmp
  have hσ0 : 0 < σ := lt_of_lt_of_le hs0 hσ
  have hV : 0 ≤ V := le_trans hv0 hvV
  apply max_le
  · have hsq : s0 ≤ Real.sqrt σ := by
      have h1 : s0 ≤ Real.sqrt s0 := by
        rw [Real.le_sqrt hs0.le hs0.le]; nlinarith
      exact le_trans h1 (Real.sqrt_le_sqrt hσ)
    have : 1 / (2 * Real.sqrt σ) ≤ 1 / s0 := by
      rw [div_le_div_iff₀ (by have := Real.sqrt_pos.2 hσ0; positivity) hs0]
      nlinarith
    calc _ ≤ 1 / s0 := this
      _ ≤ (V + 1) / s0 := by gcongr; linarith
  · rw [abs_of_nonneg hv0]
    calc v / σ ≤ V / s0 := div_le_div₀ hV hvV hs0 hσ
      _ ≤ (V + 1) / s0 := by gcongr; linarith

end ThreeTen
end DirichletDivisor
