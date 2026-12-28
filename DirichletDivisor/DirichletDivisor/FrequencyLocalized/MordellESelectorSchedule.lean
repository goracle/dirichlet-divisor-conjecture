module

public import DirichletDivisor.FrequencyLocalized.MordellWatsonScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellEntireScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointInputs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Selector case split for the effective E error

The effective error is the Watson branch error when the integer selector fires and the entire-series error
otherwise; so it is bounded by the max of the two scheduled branch bounds.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellEFxEffectiveErrorBound_le_branches
    (p P Q m N sn sd vn vd : ℕ) (B : ℝ)
    (hW : mordellWatsonSafeSelector N sn sd vn vd = true →
      EerrBd ((sn : ℝ) / sd) ((vn : ℝ) / vd) m N +
        mordellWatsonFxErrorBound p P Q N ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ B)
    (hE : mordellWatsonSafeSelector N sn sd vn vd = false →
      16 / 3 * mordellAmp ((sn : ℝ) / sd) ((vn : ℝ) / vd) *
          Real.exp (mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)) * (1 / 2 : ℝ) ^ m +
        mordellEntireFxEffectiveArithmeticErrorBound p P m sn sd vn vd ≤ B) :
    mordellEFxEffectiveErrorBound p P Q m N sn sd vn vd ≤ B := by
  unfold mordellEFxEffectiveErrorBound
  by_cases h : mordellWatsonSafeSelector N sn sd vn vd = true
  · rw [if_pos h]; exact hW h
  · have h' : mordellWatsonSafeSelector N sn sd vn vd = false := by simpa using h
    rw [if_neg h]; exact hE h'

/-- Both finite coefficient norm envelopes are `≤ 4 · 5^N` for `0 < σ ≤ 1`. -/
theorem mordellHCoefFiniteNormBound_le_five (N : ℕ) : mordellHCoefFiniteNormBound N ≤ 4 * 5 ^ N := by
  unfold mordellHCoefFiniteNormBound
  have := Real.pi_lt_d2
  have h : (Real.pi + 1) ^ N ≤ 5 ^ N := pow_le_pow_left₀ (by positivity) (by linarith) N
  have : (0 : ℝ) ≤ 5 ^ N := by positivity
  linarith

theorem mordellCoefRecFiniteNormBound_le_five (σ : ℝ) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (N : ℕ) :
    mordellCoefRecFiniteNormBound σ N ≤ 4 * 5 ^ N := by
  unfold mordellCoefRecFiniteNormBound
  have hpi := Real.pi_lt_d2
  have hexp : Real.exp (Real.pi * σ / 16) ≤ 2 := by
    have h1 : Real.pi * σ / 16 ≤ 1 / 2 := by nlinarith [Real.pi_pos]
    have h2 := Real.exp_bound_div_one_sub_of_interval' (x := Real.pi * σ / 16)
      (by have := Real.pi_pos; positivity) (by linarith)
    calc Real.exp (Real.pi * σ / 16) ≤ 1 / (1 - Real.pi * σ / 16) := h2.le
      _ ≤ 2 := by rw [div_le_iff₀ (by linarith)]; linarith
  have h4 : (4 : ℝ) ^ N ≤ 5 ^ N := pow_le_pow_left₀ (by norm_num) (by norm_num) N
  have h4' : (0 : ℝ) ≤ 4 ^ N := by positivity
  nlinarith [Real.exp_pos (Real.pi * σ / 16)]

/-- When the Watson selector fails, the entire-series scale `W = π v²/σ` is only `O(N)`:
`W ≤ π (4N+2) / 3`. This replaces the (large) `π V²/s0` bound on that branch. -/
theorem mordellW_le_of_selector_false (N sn sd vn vd : ℕ) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd)
    (hsel : mordellWatsonSafeSelector N sn sd vn vd = false) :
    mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) ≤ Real.pi * (4 * N + 2) / 3 := by
  unfold mordellWatsonSafeSelector at hsel
  have hnot := of_decide_eq_false hsel
  have hsnR : (0 : ℝ) < sn := by exact_mod_cast hsn
  have hsdR : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hvdR : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hpi := Real.pi_pos
  unfold mordellW
  by_cases hvn : 0 < vn
  · have hlt : 3 * vn ^ 2 * sd < (4 * N + 2) * vd ^ 2 * sn := by
      by_contra h
      exact hnot ⟨hvn, not_lt.1 h⟩
    have hltR : 3 * (vn : ℝ) ^ 2 * sd < (4 * N + 2) * (vd : ℝ) ^ 2 * sn := by exact_mod_cast hlt
    have : ((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd) ≤ (4 * N + 2) / 3 := by
      have e : ((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd) = ((vn : ℝ) ^ 2 * sd) / ((vd : ℝ) ^ 2 * sn) := by
        field_simp
      rw [e, div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith [hltR]
    calc Real.pi * ((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)
        = Real.pi * (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)) := by ring
      _ ≤ Real.pi * ((4 * N + 2) / 3) := mul_le_mul_of_nonneg_left this hpi.le
      _ = _ := by ring
  · have : vn = 0 := by omega
    subst this
    have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
    simp
    positivity

end ThreeTen
end DirichletDivisor
