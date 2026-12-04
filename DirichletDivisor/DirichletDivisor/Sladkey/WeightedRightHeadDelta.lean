module

public import Mathlib
public import DirichletDivisor.Sladkey.WeightedRightHeadWindow

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma R: the width error `delta5` in the chain model, and the combined model threshold

Build-confirmed in the owner-reported green aggregate build at repo head d6408fc (2026-12-04).
The results here are q→∞ model width bounds and model threshold combinations, not an exact-tree
proof of the standalone Lemma R. This module is not on the `WeightedHstep` correctness dependency path.

In the `q -> infinity` chain model the width error at a node is
`delta5(1) = s/(s-1) - 2 s/(s-1)^2 * (sqrt(Delta^2 + (s-1) Delta) - Delta)`
(`delta5Model`), which is the exact `delta5(1) = 1 + (K - sqrt(rho^2+2T+1) + rho)/(2p)` with the
chain quantities replaced by their `q -> infinity` values.  It is decreasing in `Delta`.

* `delta5Model_le` : for `7 <= s <= 29/2` and `Delta >= 10`, `delta5Model s Delta <= 23/100`.
  (The a priori bound `Delta > 10` from (W) with `x5 - delta5(x5) >= 0`.)
* `model_threshold_S` : regime S of the window theorem needs only (d).
* `model_threshold_width` : the model window theorem with the width error `eta` bounded by the
  model `delta5(1)`; hypothesis `10 <= Delta = I/s^2` is the a priori width bound.
-/

namespace WeightedRightHeadWindow

/-- Model value of `delta5(1)` as a function of `s` and `Delta`. -/
noncomputable def delta5Model (s Δ : ℝ) : ℝ :=
  s / (s - 1) - 2 * s / (s - 1) ^ 2 * (Real.sqrt (Δ ^ 2 + (s - 1) * Δ) - Δ)

theorem delta5Model_le (s Δ : ℝ) (hs : 7 ≤ s) (hs' : s ≤ 29 / 2) (hΔ : 10 ≤ Δ) :
    delta5Model s Δ ≤ 23 / 100 := by
  have hs0 : 0 < s := by linarith
  have hu0 : 0 < s - 1 := by linarith
  have hsne : s ≠ 0 := ne_of_gt hs0
  -- the lower bound `R` for `sqrt(Delta^2 + (s-1) Delta) - Delta`
  set R : ℝ := (s - 1) * (77 / 100 * s + 23 / 100) / (2 * s) with hRdef
  have hR2 : R * (2 * s) = (s - 1) * (77 / 100 * s + 23 / 100) := by
    rw [hRdef]; field_simp
  have hkey : ((s - 1) - 2 * R) * s = 23 / 100 * (s - 1) ^ 2 := by
    linear_combination (-1 : ℝ) * hR2
  have hnn : 0 ≤ (s - 1) - 2 * R := by
    by_contra h
    push_neg at h
    have : ((s - 1) - 2 * R) * s < 0 := mul_neg_of_neg_of_pos h hs0
    nlinarith [sq_nonneg (s - 1), hkey]
  -- polynomial inequality on `[7, 29/2]`
  have hpoly : (77 / 100 * s + 23 / 100) ^ 2 ≤ 92 / 10 * s := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr hs')]
  -- `R^2 <= 10 * (s - 1 - 2 R)`
  have hRsq : R ^ 2 ≤ 10 * ((s - 1) - 2 * R) := by
    have h4 : 0 < 4 * s ^ 2 := by have := pow_pos hs0 2; linarith
    have e1 : 4 * s ^ 2 * R ^ 2 = ((s - 1) * (77 / 100 * s + 23 / 100)) ^ 2 := by
      rw [← hR2]; ring
    have e2 : 4 * s ^ 2 * (10 * ((s - 1) - 2 * R))
        = 40 * s * (23 / 100 * (s - 1) ^ 2) := by
      calc 4 * s ^ 2 * (10 * ((s - 1) - 2 * R))
          = 40 * s * (((s - 1) - 2 * R) * s) := by ring
        _ = 40 * s * (23 / 100 * (s - 1) ^ 2) := by rw [hkey]
    have hm : ((s - 1) * (77 / 100 * s + 23 / 100)) ^ 2
        ≤ 40 * s * (23 / 100 * (s - 1) ^ 2) := by
      have h1 : 0 ≤ (s - 1) ^ 2 := sq_nonneg _
      have h2 := mul_le_mul_of_nonneg_left hpoly h1
      nlinarith [h2]
    have : 4 * s ^ 2 * R ^ 2 ≤ 4 * s ^ 2 * (10 * ((s - 1) - 2 * R)) := by
      rw [e1, e2]; exact hm
    exact le_of_mul_le_mul_left this h4
  -- `Delta + R <= sqrt (Delta^2 + (s-1) Delta)`
  have hΔR : (Δ + R) ^ 2 ≤ Δ ^ 2 + (s - 1) * Δ := by
    have h3 : 10 * ((s - 1) - 2 * R) ≤ Δ * ((s - 1) - 2 * R) :=
      mul_le_mul_of_nonneg_right hΔ hnn
    nlinarith [hRsq, h3]
  have hsq : Δ + R ≤ Real.sqrt (Δ ^ 2 + (s - 1) * Δ) :=
    le_trans (le_abs_self _) (Real.abs_le_sqrt hΔR)
  have hr : R ≤ Real.sqrt (Δ ^ 2 + (s - 1) * Δ) - Δ := by linarith
  have hcoef : 0 ≤ 2 * s / (s - 1) ^ 2 := div_nonneg (by linarith) (sq_nonneg _)
  have hmul := mul_le_mul_of_nonneg_left hr hcoef
  have hval : s / (s - 1) - 2 * s / (s - 1) ^ 2 * R = 23 / 100 := by
    rw [hRdef]
    have h1 : s - 1 ≠ 0 := ne_of_gt hu0
    have h2 : s ≠ 0 := ne_of_gt hs0
    field_simp
    ring
  unfold delta5Model
  linarith

/-- Regime S of the model window theorem needs only (d). -/
theorem model_threshold_S (s I : ℝ) (hs : 577 / 40 ≤ s) (hI : 0 < I)
    (hd : 4 < I * wa s + I * wa (s - 1) / 2) : Istar s ≤ I := by
  have hs3 : 3 < s := by linarith
  have hden : 0 < (s - 2) ^ 2 * (s - 1) * (3 * s + 1) := by
    have e2 : 0 < s - 2 := by linarith
    have e1 : 0 < s - 1 := by linarith
    have e3 : 0 < 3 * s + 1 := by linarith
    exact mul_pos (mul_pos (pow_pos e2 2) e1) e3
  have wa1 : 0 < wa s := wa_pos s (by linarith)
  have wa2 : 0 < wa (s - 1) := wa_pos (s - 1) (by linarith)
  by_contra hlt
  push_neg at hlt
  have hc : 0 < wa s + wa (s - 1) / 2 := by linarith
  have hP := polyS_pos s hs
  have hq : 0 ≤ (3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32)
      / ((s - 2) ^ 2 * (s - 1) * (3 * s + 1)) := div_nonneg hP.le hden.le
  have hS := identS s hs3
  have hmul : I * (wa s + wa (s - 1) / 2) < Istar s * (wa s + wa (s - 1) / 2) :=
    mul_lt_mul_of_pos_right hlt hc
  nlinarith

/-- Model window theorem with the width error controlled by the model `delta5(1)`:
the a priori width bound `10 <= Delta = I/s^2` (from (W)) is all that is needed on `s <= 29/2`;
for `s >= 29/2` only (d) is used. -/
theorem model_threshold_width (s I η : ℝ) (hs : 7 ≤ s) (hI : 0 < I)
    (hΔ : 10 ≤ I / s ^ 2) (hη : η ≤ delta5Model s (I / s ^ 2))
    (hd : 4 < I * wa s + I * wa (s - 1) / 2)
    (hf : 13 - η < I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4) :
    Istar s ≤ I := by
  rcases le_total s (29 / 2) with hsm | hsb
  · have h1 := delta5Model_le s (I / s ^ 2) hs hsm hΔ
    exact model_threshold s I η hs hI (by linarith) hd hf
  · exact model_threshold_S s I (by linarith) hI hd

end WeightedRightHeadWindow
