module

public import DirichletDivisor.FrequencyLocalized.MordellWatsonSeries

@[expose] public section

set_option linter.style.whitespace false

/-!
# Geometric decay of the Watson remainder

With `B_N = (πσ)^N/N! · (2N)!/(Re s)^{2N+1}` one has `B_{N+1} = (2N+1)/w · B_N`
(`w = πv²/σ`, using `(Re s)² = 2π²v²`), so for `4N+2 ≤ w` the bound is `≤ 2^{-N}/Re s`
(`mordellE_watson_geo`).  Hence `N ≈ log₂(1/ε)` terms give accuracy `ε` once `w ≳ 4 log₂(1/ε)`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Set Finset

/-- The Watson remainder bound. -/
noncomputable def watsonB (σ v : ℝ) (N : ℕ) : ℝ :=
  (Real.pi * σ) ^ N / (N.factorial : ℝ) *
    (((2 * N).factorial : ℝ) / ((mordellRate v).re) ^ (2 * N + 1))

theorem mordellC_sq : mordellC ^ 2 = 1 / 2 := by
  unfold mordellC
  rw [div_pow, Real.sq_sqrt (by norm_num)]
  norm_num

theorem mordellRate_re_sq (v : ℝ) : ((mordellRate v).re) ^ 2 = 2 * Real.pi ^ 2 * v ^ 2 := by
  rw [mordellRate_re]
  calc (2 * Real.pi * v * mordellC) ^ 2 = 4 * Real.pi ^ 2 * v ^ 2 * mordellC ^ 2 := by ring
    _ = 2 * Real.pi ^ 2 * v ^ 2 := by rw [mordellC_sq]; ring

theorem watsonB_zero (σ v : ℝ) : watsonB σ v 0 = 1 / (mordellRate v).re := by
  unfold watsonB
  simp

theorem watsonB_succ (σ v : ℝ) (hσ : 0 < σ) (hv : 0 < v) (N : ℕ) :
    watsonB σ v (N + 1) = σ * (2 * (N : ℝ) + 1) / (Real.pi * v ^ 2) * watsonB σ v N := by
  have hres : 0 < (mordellRate v).re := mordellRate_re_pos v hv
  unfold watsonB
  have hf : (2 * (N + 1)).factorial = (2 * N + 1 + 1) * ((2 * N + 1) * (2 * N).factorial) := by
    rw [show 2 * (N + 1) = (2 * N + 1) + 1 by ring, Nat.factorial_succ, Nat.factorial_succ]
  have hp : ((mordellRate v).re) ^ (2 * (N + 1) + 1) =
      ((mordellRate v).re) ^ (2 * N + 1) * ((mordellRate v).re) ^ 2 := by ring
  rw [hf, hp, mordellRate_re_sq, Nat.factorial_succ]
  push_cast
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have hv' : v ≠ 0 := hv.ne'
  have hNf : (N.factorial : ℝ) ≠ 0 := by positivity
  have hr : ((mordellRate v).re) ^ (2 * N + 1) ≠ 0 := by positivity
  field_simp
  ring

theorem watsonB_le (σ v : ℝ) (hσ : 0 < σ) (hv : 0 < v) (N : ℕ)
    (hN : 4 * (N : ℝ) + 2 ≤ mordellW σ v) :
    watsonB σ v N ≤ (1 / 2 : ℝ) ^ N * (1 / (mordellRate v).re) := by
  have hres : 0 < (mordellRate v).re := mordellRate_re_pos v hv
  have key : ∀ j : ℕ, j ≤ N → watsonB σ v j ≤ (1 / 2 : ℝ) ^ j * (1 / (mordellRate v).re) := by
    intro j
    induction j with
    | zero =>
      intro _
      rw [watsonB_zero]
      simp
    | succ j ih =>
      intro hj
      have hjN : j ≤ N := Nat.le_of_succ_le hj
      have ihj := ih hjN
      have hjR : (j : ℝ) ≤ N := by exact_mod_cast hjN
      rw [watsonB_succ σ v hσ hv j]
      have hB : 0 ≤ watsonB σ v j := by
        unfold watsonB
        positivity
      have hratio : σ * (2 * (j : ℝ) + 1) / (Real.pi * v ^ 2) ≤ 1 / 2 := by
        have hw : 4 * (j : ℝ) + 2 ≤ Real.pi * v ^ 2 / σ := by
          unfold mordellW at hN
          linarith
        rw [le_div_iff₀ hσ] at hw
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith
      calc σ * (2 * (j : ℝ) + 1) / (Real.pi * v ^ 2) * watsonB σ v j
          ≤ 1 / 2 * watsonB σ v j := mul_le_mul_of_nonneg_right hratio hB
        _ ≤ 1 / 2 * ((1 / 2 : ℝ) ^ j * (1 / (mordellRate v).re)) :=
            mul_le_mul_of_nonneg_left ihj (by norm_num)
        _ = (1 / 2 : ℝ) ^ (j + 1) * (1 / (mordellRate v).re) := by ring
  exact key N le_rfl

/-- **Watson series, geometric accuracy.** -/
theorem mordellE_watson_geo (σ v : ℝ) (hσ : 0 < σ) (hv : 0 < v) (N : ℕ)
    (hN : 4 * (N : ℝ) + 2 ≤ mordellW σ v) :
    ‖mordellE σ v - ∑ m ∈ range N,
        (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
          (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1))‖ ≤
      (1 / 2 : ℝ) ^ N * (1 / (mordellRate v).re) :=
  (mordellE_watson σ v hσ hv N).trans (watsonB_le σ v hσ hv N hN)

end ThreeTen
end DirichletDivisor
