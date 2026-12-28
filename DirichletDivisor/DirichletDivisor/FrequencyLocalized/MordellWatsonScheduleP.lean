module

public import DirichletDivisor.FrequencyLocalized.MordellWeightScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellESelector

@[expose] public section

set_option linter.style.whitespace false

/-!
# Schedule for the Watson-series arithmetic error

For `v ≥ 1` and rho/rate-inverse errors `≤ η ≤ 1`, the Watson fixed-point error is
`≤ δ + 8 N δ + (16 N² + N) η`, `δ = 2^{-p}`: polynomial in `N`, so `η = δ / (17 N²)` (a `P, Q` choice of
`p + O(log N)` bits) gives `≤ (1 + 9N) δ + δ`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellWatsonFxErrorBound_le_schedule (p P Q N : ℕ) (σ v η : ℝ) (hσ : 0 ≤ σ) (hv : 1 ≤ v)
    (hη1 : η ≤ 1)
    (hρ : mordellRhoFxErrorBound p P σ v ≤ η)
    (hr : mordellRateInvFxErrorBound p P Q v ≤ η) :
    mordellWatsonFxErrorBound p P Q N σ v ≤
      1 / 2 ^ p + 8 * N * (1 / 2 ^ p) + (16 * (N : ℝ) ^ 2 + N) * η := by
  unfold mordellWatsonFxErrorBound
  have hv0 : 0 < v := by linarith
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hr0 : 0 ≤ mordellRateInvFxErrorBound p P Q v := by
    unfold mordellRateInvFxErrorBound; positivity
  have hη0 : 0 ≤ η := le_trans hr0 hr
  have hc : 1 / (6 * v) + mordellRateInvFxErrorBound p P Q v ≤ 2 := by
    have : 1 / (6 * v) ≤ 1 / 6 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
    linarith
  have hc0 : 0 ≤ 1 / (6 * v) + mordellRateInvFxErrorBound p P Q v := by positivity
  have hρ0 : 0 ≤ mordellRhoFxErrorBound p P σ v := by
    unfold mordellRhoFxErrorBound; positivity
  have h1 : (N : ℝ) * (4 * (2 * N * mordellRhoFxErrorBound p P σ v + 1 / 2 ^ p)) ≤
      N * (4 * (2 * N * η + 1 / 2 ^ p)) := by gcongr
  have h2 := mul_le_mul hc h1 (by positivity) (by norm_num)
  have h3 : mordellRateInvFxErrorBound p P Q v * N ≤ η * N := mul_le_mul_of_nonneg_right hr hN
  nlinarith [h2, h3, mul_nonneg hN hη0, mul_nonneg hN hδ, mul_nonneg (mul_nonneg hN hN) hη0]

/-- Watson error for `v ≥ v0 > 0` (the selector only gives `v² ≥ (4N+2) σ / 3`):
`≤ δ + (1/(6 v0) + η) · N (4 (2 N η + δ)) + η N`. -/
theorem mordellWatsonFxErrorBound_le_schedule_v0 (p P Q N : ℕ) (σ v v0 η : ℝ) (hσ : 0 ≤ σ) (hv0 : 0 < v0)
    (hv : v0 ≤ v)
    (hρ : mordellRhoFxErrorBound p P σ v ≤ η)
    (hr : mordellRateInvFxErrorBound p P Q v ≤ η) :
    mordellWatsonFxErrorBound p P Q N σ v ≤
      1 / 2 ^ p + (1 / (6 * v0) + η) * ((N : ℝ) * (4 * (2 * N * η + 1 / 2 ^ p))) + η * N := by
  unfold mordellWatsonFxErrorBound
  have hvp : 0 < v := lt_of_lt_of_le hv0 hv
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hr0 : 0 ≤ mordellRateInvFxErrorBound p P Q v := by
    unfold mordellRateInvFxErrorBound; positivity
  have hη0 : 0 ≤ η := le_trans hr0 hr
  have hc : 1 / (6 * v) + mordellRateInvFxErrorBound p P Q v ≤ 1 / (6 * v0) + η := by
    have : 1 / (6 * v) ≤ 1 / (6 * v0) := one_div_le_one_div_of_le (by positivity) (by nlinarith)
    linarith
  have hc0 : 0 ≤ 1 / (6 * v) + mordellRateInvFxErrorBound p P Q v := by positivity
  have hρ0 : 0 ≤ mordellRhoFxErrorBound p P σ v := by
    unfold mordellRhoFxErrorBound; positivity
  have h1 : (N : ℝ) * (4 * (2 * N * mordellRhoFxErrorBound p P σ v + 1 / 2 ^ p)) ≤
      N * (4 * (2 * N * η + 1 / 2 ^ p)) := by gcongr
  have h2 := mul_le_mul hc h1 (by positivity) (by positivity)
  have h3 : mordellRateInvFxErrorBound p P Q v * N ≤ η * N := mul_le_mul_of_nonneg_right hr hN
  linarith

end ThreeTen
end DirichletDivisor
