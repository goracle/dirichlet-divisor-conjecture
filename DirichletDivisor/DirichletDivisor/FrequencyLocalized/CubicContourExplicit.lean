module

public import DirichletDivisor.FrequencyLocalized.CubicContourShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit parameters for the contour-shift estimate (Hiary Lemma 5.4; WP C7)

`cubic_lemma54_final` bounds the shifted cubic `y`-integral by a truncation term, a Taylor term,
the closing vertical segment and an explicit moment sum.  The first two terms are driven to any
`η > 0` by the explicit choices

* `T ≥ 4 log (2 A / η)` with `A = 4^{j+1} j!`   (`T = O(j log j + log 1/η)`);
* `n ≥ clog₂ ⌈4 A / η⌉`, under `2π|c| T³ ≤ 1/2`   (`n = O(j log j + log 1/η)`).

Then `‖∫‖ ≤ η + R^{j+1} + (moment sum)`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Truncation: `T ≥ 4 log (A/ε)` makes `A e^{-T/4} ≤ ε`. -/
theorem exp_quarter_le (A ε T : ℝ) (hA : 0 < A) (hε : 0 < ε)
    (hT : 4 * Real.log (A / ε) ≤ T) : A * Real.exp (-(T / 4)) ≤ ε := by
  have hx : 0 < A / ε := div_pos hA hε
  have h1 : Real.exp (-Real.log (A / ε)) = (A / ε)⁻¹ := by
    rw [Real.exp_neg, Real.exp_log hx]
  have h2 : Real.exp (-(T / 4)) ≤ (A / ε)⁻¹ :=
    (Real.exp_le_exp.2 (by linarith)).trans_eq h1
  calc A * Real.exp (-(T / 4)) ≤ A * (A / ε)⁻¹ :=
        mul_le_mul_of_nonneg_left h2 hA.le
    _ = ε := by field_simp

/-- Taylor term: `ρ ≤ 1/2` and `n ≥ clog₂ ⌈2A/ε⌉` make the Taylor remainder at most `ε`. -/
theorem taylor_term_le (A ε ρ : ℝ) (n : ℕ) (hn : 0 < n) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 2)
    (hA : 0 < A) (hε : 0 < ε) (hnn : Nat.clog 2 ⌈2 * A / ε⌉₊ ≤ n) :
    A * (ρ ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))) ≤ ε := by
  have hnR : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hfac : (1 : ℝ) ≤ (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
  have hfrac : ((n.succ : ℝ) / ((n.factorial : ℝ) * n)) ≤ 2 := by
    rw [div_le_iff₀ (by positivity)]
    have : (n.succ : ℝ) = (n : ℝ) + 1 := by push_cast; ring
    rw [this]
    nlinarith
  have hρn : ρ ^ n ≤ (1 / 2 : ℝ) ^ n := pow_le_pow_left₀ hρ0 hρ n
  have hpow : ⌈2 * A / ε⌉₊ ≤ 2 ^ n :=
    (Nat.le_pow_clog (by norm_num) _).trans (Nat.pow_le_pow_right (by norm_num) hnn)
  have hpowR : ((⌈2 * A / ε⌉₊ : ℕ) : ℝ) ≤ (2 : ℝ) ^ n := by exact_mod_cast hpow
  have h1 : 2 * A / ε ≤ (2 : ℝ) ^ n := (Nat.le_ceil _).trans hpowR
  rw [div_le_iff₀ hε] at h1
  have h2pos : (0 : ℝ) < 2 ^ n := by positivity
  have hhalf : 2 * A * (1 / 2 : ℝ) ^ n ≤ ε := by
    rw [one_div, inv_pow, ← div_eq_mul_inv, div_le_iff₀ h2pos]
    linarith
  have hnn0 : 0 ≤ ρ ^ n := pow_nonneg hρ0 n
  calc A * (ρ ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n)))
      ≤ A * ((1 / 2 : ℝ) ^ n * 2) := by
        apply mul_le_mul_of_nonneg_left _ hA.le
        exact mul_le_mul hρn hfrac (by positivity) (by positivity)
    _ = 2 * A * (1 / 2 : ℝ) ^ n := by ring
    _ ≤ ε := hhalf

/-- **Lemma 5.4 with explicit parameters.**  With `A = 4^{j+1} j!`, `T ≥ 4 log (2A/η)`,
`2π|c|T³ ≤ 1/2` and `n ≥ clog₂ ⌈4A/η⌉`, the truncation and Taylor errors total at most `η`. -/
theorem cubic_lemma54_explicit (j : ℕ) (c x R T : ℝ) (n : ℕ) (η : ℝ) (hη : 0 < η)
    (hR : 0 < R) (hT : 0 ≤ T) (hTR : T ≤ R) (hn : 0 < n) (hx : 1 / 4 ≤ x)
    (hcR : |c| * R ^ 2 ≤ 1 / 36)
    (hρ : 2 * Real.pi * |c| * T ^ 3 ≤ 1 / 2)
    (hTexp : 4 * Real.log (4 ^ (j + 1) * (j.factorial : ℝ) / (η / 2)) ≤ T)
    (hnn : Nat.clog 2 ⌈2 * (4 ^ (j + 1) * (j.factorial : ℝ)) / (η / 2)⌉₊ ≤ n) :
    ‖∫ y in (0 : ℝ)..(R * (Real.sqrt 3 / 2)), cubicPhaseIntegrand j c x (y : ℂ)‖ ≤
      η + R ^ (j + 1) +
        ∑ m ∈ Finset.range n, (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) *
          ((2 / (Real.pi * x)) ^ (j + 3 * m + 1) * ((j + 3 * m).factorial : ℝ)) := by
  have hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1 := by linarith
  have h := cubic_lemma54_final j c x R T n hR hT hTR hn hx hcR hz
  have hA : (0 : ℝ) < 4 ^ (j + 1) * (j.factorial : ℝ) := by positivity
  have hη2 : 0 < η / 2 := by positivity
  have e1 := exp_quarter_le _ _ T hA hη2 hTexp
  have hρ0 : 0 ≤ 2 * Real.pi * |c| * T ^ 3 := by positivity
  have e2 := taylor_term_le _ _ _ n hn hρ0 hρ hA hη2 hnn
  linarith [h, e1, e2]

end ThreeTen
end DirichletDivisor
