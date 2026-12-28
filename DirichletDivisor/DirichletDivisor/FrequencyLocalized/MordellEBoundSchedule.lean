module

public import DirichletDivisor.FrequencyLocalized.MordellESelectorSchedule
public import DirichletDivisor.FrequencyLocalized.MordellEntireScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellWAmpBounds

@[expose] public section

set_option linter.style.whitespace false

/-!
# BE: the scheduled bound for the E sample errors

Selector true: `EerrBd + Watson ≤ eA + wB`.  Selector false: tail `≤ δ` and arithmetic
`≤ δ · F(Kc)` with `F(Kc) = 2 Kc (w0+3)^Kc (2 + Kc (2 a0 e^{w0} + 1))`, where `w0 = π(4N+2)/3`,
`a0` from `mordellAmp_le_of_W`, and `Kc` bounds the entire cutoff.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellEntireScheduleFactor_mono (w0 a0 : ℝ) (hw : 0 ≤ w0) (ha : 0 ≤ a0) {K Kc : ℕ}
    (h : K ≤ Kc) :
    2 * (K : ℝ) * (w0 + 3) ^ K * (2 + (K : ℝ) * (2 * a0 * Real.exp w0 + 1)) ≤
      2 * (Kc : ℝ) * (w0 + 3) ^ Kc * (2 + (Kc : ℝ) * (2 * a0 * Real.exp w0 + 1)) := by
  have hK : (K : ℝ) ≤ Kc := by exact_mod_cast h
  have hK0 : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have hp : (w0 + 3) ^ K ≤ (w0 + 3) ^ Kc := pow_le_pow_right₀ (by linarith) h
  have hc : 0 ≤ 2 * a0 * Real.exp w0 + 1 := by have := Real.exp_pos w0; positivity
  have h1 : 2 * (K : ℝ) ≤ 2 * Kc := by linarith
  have h2 : 2 + (K : ℝ) * (2 * a0 * Real.exp w0 + 1) ≤ 2 + Kc * (2 * a0 * Real.exp w0 + 1) := by
    nlinarith
  have h3 := mul_le_mul h1 hp (by positivity) (by positivity)
  exact mul_le_mul h3 h2 (by positivity) (by positivity)

theorem mordellEFxEffectiveErrorBound_le_BE
    (p P Q m N sn sd vn vd Kc : ℕ) (δ eA wB a0 : ℝ)
    (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hδ : δ = 1 / 2 ^ p) (hδ1 : δ ≤ 1)
    (hWat : mordellWatsonSafeSelector N sn sd vn vd = true →
      EerrBd ((sn : ℝ) / sd) ((vn : ℝ) / vd) m N ≤ eA ∧
        mordellWatsonFxErrorBound p P Q N ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ wB)
    (hA : mordellWatsonSafeSelector N sn sd vn vd = false →
      mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ a0)
    (hA0 : 0 ≤ mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd))
    (hW0 : 0 ≤ mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd))
    (hεw : 20 * ((P : ℝ) + 1) / 2 ^ P * (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)) ≤ δ)
    (hcut : mordellEntireCutoff sn sd vn vd m ≤ Kc)
    (htail : mordellWatsonSafeSelector N sn sd vn vd = false →
      16 / 3 * a0 * Real.exp (Real.pi * (4 * N + 2) / 3) * (1 / 2 : ℝ) ^ m ≤ δ) :
    mordellEFxEffectiveErrorBound p P Q m N sn sd vn vd ≤
      max (eA + wB) (δ + δ * (2 * (Kc : ℝ) * (Real.pi * (4 * N + 2) / 3 + 3) ^ Kc *
        (2 + (Kc : ℝ) * (2 * a0 * Real.exp (Real.pi * (4 * N + 2) / 3) + 1)))) := by
  apply mordellEFxEffectiveErrorBound_le_branches
  · intro h
    obtain ⟨h1, h2⟩ := hWat h
    exact le_trans (add_le_add h1 h2) (le_max_left _ _)
  · intro h
    have hW := mordellW_le_of_selector_false N sn sd vn vd hsn hsd hvd h
    have hw0 : 0 ≤ Real.pi * (4 * (N : ℝ) + 2) / 3 := by positivity
    have ha0 : mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ a0 := hA h
    have hentire := mordellEntireFxEffectiveArithmeticErrorBound_le_schedule p P m sn sd vn vd
      (Real.pi * (4 * N + 2) / 3) a0 (by rw [hδ] at hδ1; exact hδ1) (by rw [hδ] at hεw; exact hεw)
      hW0 hW hA0 ha0
    have hmono := mordellEntireScheduleFactor_mono (Real.pi * (4 * N + 2) / 3) a0 hw0
      (le_trans hA0 ha0) hcut
    have hδ0 : 0 ≤ δ := by rw [hδ]; positivity
    have ht := htail h
    have hexp : Real.exp (mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)) ≤
        Real.exp (Real.pi * (4 * N + 2) / 3) := Real.exp_le_exp.mpr hW
    have hpm : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ m := by positivity
    have hexp0 := Real.exp_pos (mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd))
    have hexp1 := Real.exp_pos (Real.pi * (4 * N + 2) / 3)
    have htl : 16 / 3 * mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) *
        Real.exp (mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)) * (1 / 2 : ℝ) ^ m ≤ δ := by
      refine le_trans ?_ ht
      have h1 := mul_le_mul ha0 hexp hexp0.le (le_trans hA0 ha0)
      have h2 := mul_le_mul_of_nonneg_right h1 hpm
      nlinarith [h2]
    refine le_trans ?_ (le_max_right _ _)
    subst hδ
    have hF := mul_le_mul_of_nonneg_left hmono (by positivity : (0 : ℝ) ≤ 1 / 2 ^ p)
    first
    | linarith
    | (unfold mordellEFxEffectiveErrorBound; linarith)

end ThreeTen
end DirichletDivisor
