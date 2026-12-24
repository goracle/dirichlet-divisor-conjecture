module

public import DirichletDivisor.FrequencyLocalized.MordellAssembly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter choice: any target accuracy `η` is reachable

For `0 ≤ s < r`, `q = s/r`, and any `η > 0` there are `Y ≥ 0`, `n`, `N > 0` with

`(C_M qⁿ + (tail(Y) + L(Y)(2Y)²/(2N))) / (1 - q) ≤ η`.

Each of the three pieces is made at most `ε = η(1-q)/3`: `n` from `qⁿ → 0`, `Y` from
`exists_tail_width_le` (`Y = O(√log(1/η))`), and `N ≥ L(Y)(2Y)²/(2ε)`.
-/

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

theorem exists_quadPoly_params (σ a r s η : ℝ) (hσ : 0 < σ) (hr : 0 < r) (hs : 0 ≤ s)
    (hsr : s < r) (hη : 0 < η) :
    ∃ (Y : ℝ) (n N : ℕ), 0 ≤ Y ∧ 0 < N ∧
      ((∫ y : ℝ, mordellDom 0 σ (|a| + r) y) * (s / r) ^ n +
        ((∫ y : ℝ, tailMajor σ (|a| + r) Y y) +
          ((2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
            Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))) * (Y - -Y) ^ 2 / (2 * N))) /
        (1 - s / r) ≤ η := by
  set q := s / r with hq
  have hq0 : 0 ≤ q := div_nonneg hs hr.le
  have hq1 : q < 1 := (div_lt_one hr).mpr hsr
  have h1q : 0 < 1 - q := by linarith
  set ε := η * (1 - q) / 3 with hε
  have hε0 : 0 < ε := by positivity
  set CM := ∫ y : ℝ, mordellDom 0 σ (|a| + r) y with hCM
  have hCM0 : 0 ≤ CM := integral_nonneg fun y => by
    rw [mordellDom0_eq]; positivity
  -- n
  obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one (div_pos hε0 (by linarith : 0 < CM + 1)) hq1
  have hn' : CM * q ^ n ≤ ε := by
    have := (lt_div_iff₀ (by linarith : 0 < CM + 1)).mp hn
    nlinarith [pow_nonneg hq0 n]
  -- Y
  obtain ⟨Y, hY0, hY⟩ := exists_tail_width_le σ (|a| + r) ε hσ hε0
  -- N
  set L := (2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
    Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2)) with hL
  have hL0 : 0 ≤ L := by positivity
  obtain ⟨N, hN⟩ := exists_nat_gt (L * (Y - -Y) ^ 2 / (2 * ε))
  have hNpos : (0 : ℝ) < N := lt_of_le_of_lt (by positivity) hN
  have hNn : 0 < N := by exact_mod_cast hNpos
  refine ⟨Y, n, N, hY0, hNn, ?_⟩
  have hquad : L * (Y - -Y) ^ 2 / (2 * N) ≤ ε := by
    rw [div_le_iff₀ (by positivity)]
    have := (div_lt_iff₀ (by positivity : (0 : ℝ) < 2 * ε)).mp hN
    nlinarith
  rw [div_le_iff₀ h1q]
  have : η * (1 - q) = 3 * ε := by rw [hε]; ring
  rw [this]
  have hquad' : (2 * Real.pi * σ * Y + 2 * Real.pi * (|a| + r) + Real.pi * Real.sqrt 2) *
      Real.exp ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2)) * (Y - -Y) ^ 2 / (2 * N) ≤ ε :=
    hquad
  linarith

/-- **Final accuracy statement for the x-integral.** For every `η > 0` there are explicit
`Y, n, N` such that the integral of `M₀(a+αx)·quadPhase` over `[0,w]` is within `η·w` of the
explicit quadrature polynomial integral. -/
theorem mordellMomentC_quadPoly_eta (σ a r w α aa β η : ℝ) (hσ : 0 < σ) (hr : 0 < r) (hα : 0 ≤ α)
    (hw : 0 ≤ w) (hs : α * w < r) (hη : 0 < η) :
    ∃ (Y : ℝ) (n N : ℕ), 0 ≤ Y ∧ 0 < N ∧
      ‖(∫ x in (0 : ℝ)..w, mordellMomentC σ ((a + α * x : ℝ) : ℂ) * quadPhase aa β (x : ℂ)) -
          quadPolyInner aa β w
            (fun k => ((k.factorial : ℂ))⁻¹ * (α : ℂ) ^ k *
              iteratedDeriv k (mordellRiemannSum σ Y N) (a : ℂ)) n‖ ≤ η * w := by
  obtain ⟨Y, n, N, hY0, hN, hbd⟩ :=
    exists_quadPoly_params σ a r (α * w) η hσ hr (mul_nonneg hα hw) hs hη
  refine ⟨Y, n, N, hY0, hN, ?_⟩
  refine (mordellMomentC_quadPoly_error σ Y a r w α aa β hσ hY0 hr hα hw hs N hN n).trans ?_
  exact mul_le_mul_of_nonneg_right hbd hw

end ThreeTen
end DirichletDivisor
