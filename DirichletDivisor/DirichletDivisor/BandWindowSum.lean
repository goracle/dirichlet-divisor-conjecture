module
public import DirichletDivisor.BandWindow
public import DirichletDivisor.ThreeTen.ReciprocalFrequencyBands

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Total window size over the dyadic bands `T_j = H 2^j`, `j < J`:
`Σ_j #window N (Y z0_j) ≤ 4 c Y / H + J` with `c = (A ln N / dilC)^2`. -/
theorem band_windows_total_le (N Y H A : ℝ) (hN : 1 ≤ N) (hY : 0 ≤ Y) (hH : 0 < H)
    (hA : 0 ≤ A) (J : ℕ) :
    ∑ j ∈ Finset.range J, ((window N (Y * nearThreshold (H * 2 ^ j) N A)).card : ℝ)
      ≤ 4 * (A * Real.log N / dilC) ^ 2 * Y / H + J := by
  set c : ℝ := (A * Real.log N / dilC) ^ 2 with hc
  have hc0 : 0 ≤ c := by positivity
  have hterm : ∀ j ∈ Finset.range J,
      ((window N (Y * nearThreshold (H * 2 ^ j) N A)).card : ℝ)
        ≤ 2 * c * (Y / (H * 2 ^ j)) + 1 := by
    intro j _
    have hT : 0 < H * 2 ^ j := by positivity
    have hL : 0 ≤ Y * nearThreshold (H * 2 ^ j) N A := by
      unfold nearThreshold
      positivity
    have heq : Y * nearThreshold (H * 2 ^ j) N A = c * (Y / (H * 2 ^ j)) := by
      unfold nearThreshold
      rw [← hc]
      field_simp
    have h := card_window_le N _ (by linarith) hL
    rw [heq] at h ⊢
    linarith
  calc ∑ j ∈ Finset.range J, ((window N (Y * nearThreshold (H * 2 ^ j) N A)).card : ℝ)
      ≤ ∑ j ∈ Finset.range J, (2 * c * (Y / (H * 2 ^ j)) + 1) := Finset.sum_le_sum hterm
    _ = 2 * c * ∑ j ∈ Finset.range J, Y / (H * 2 ^ j) + J := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      simp
    _ ≤ 2 * c * (2 * Y / H) + J := by
      have := geometric_band_width_le Y H hH hY J
      have h2 : 2 * c * ∑ j ∈ Finset.range J, Y / (H * 2 ^ j) ≤ 2 * c * (2 * Y / H) :=
        mul_le_mul_of_nonneg_left this (by positivity)
      linarith
    _ = 4 * c * Y / H + J := by ring

end ThreeTen
end DirichletDivisor
