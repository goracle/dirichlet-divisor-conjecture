module

public import DirichletDivisor.FrequencyLocalized.CubicParamExplicit
public import DirichletDivisor.FrequencyLocalized.CubicNearRange

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary ranges for the far regime (Lemma 5.3, far part)

Dichotomy with threshold `Θ = 2(s + l) + 2`:

* `|t| ≤ Θ`: near partition, with `N = 4(s+l)+4` pieces (`near_range_hT` applied with `s + l` in
  place of `l`), Taylor degree `T ≥ 6`, and precision growth `exp(26(s+l+1))`;
* `|t| > Θ ≥ 2s`: single closed-form far evaluation.  `far_regime_data` shows that with centre
  `k₀ = (s-1)/2` and radius `R = (s-1)/2` the pole ratio is `ρ = R/|t-k₀| ≤ 1/3`, so the halving
  time is `m = 1`, and every pole is at distance `δ ≥ 1` from `t`, so `W = 1/δ ≤ 1`.  Hence the
  far-regime parameters of `far_budget_explicit` carry no growth in `|t|`.
-/

namespace DirichletDivisor.ThreeTen

theorem far_regime_data (s : ℕ) (hs : 1 ≤ s) (t : ℝ) (ht : 2 * (s : ℝ) ≤ |t|) :
    (∀ k : ℕ, k < s → |(k : ℝ) - ((s : ℝ) - 1) / 2| ≤ ((s : ℝ) - 1) / 2) ∧
    ((s : ℝ) - 1) / 2 < |t - ((s : ℝ) - 1) / 2| ∧
    ((s : ℝ) - 1) / 2 / |t - ((s : ℝ) - 1) / 2| ≤ 1 / 3 ∧
    (∀ k : ℕ, k < s → 1 ≤ |t - (k : ℝ)|) := by
  have hs1 : (1 : ℝ) ≤ s := by exact_mod_cast hs
  have hk0 : 0 ≤ ((s : ℝ) - 1) / 2 := by linarith
  have hdist : (3 * (s : ℝ) + 1) / 2 ≤ |t - ((s : ℝ) - 1) / 2| := by
    have h := abs_sub_abs_le_abs_sub t (((s : ℝ) - 1) / 2)
    rw [abs_of_nonneg hk0] at h
    linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k hk
    have h1 : (k : ℝ) + 1 ≤ s := by exact_mod_cast hk
    have h2 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    rw [abs_le]
    constructor <;> linarith
  · linarith
  · rw [div_le_iff₀ (by linarith)]
    linarith
  · intro k hk
    have h1 : (k : ℝ) + 1 ≤ s := by exact_mod_cast hk
    have h := abs_sub_abs_le_abs_sub t (k : ℝ)
    rw [abs_of_nonneg (Nat.cast_nonneg k : (0 : ℝ) ≤ k)] at h
    linarith

end DirichletDivisor.ThreeTen
