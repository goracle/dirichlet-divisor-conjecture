module

public import DirichletDivisor.FrequencyLocalized.MordellTailChoice

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor remainder of the tail, uniform on a smaller disc

With `T = ∫ tailMajor σ (|a|+r) Y` and the Cauchy bound `‖f^{(k)}(a)‖ ≤ k!·T/rᵏ` for the tail
`f = mordellTailC σ Y`, the degree-`n` Taylor polynomial of `f` at `a` approximates `f(z)` on
`‖z - a‖ ≤ s < r` with error `T·(s/r)ⁿ / (1 - s/r)`.  The error decays geometrically in `n` and is
uniform on the disc.
-/

open MeasureTheory Set Metric Filter Topology Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The `k`-th Taylor term of the tail at `a`, evaluated at `z`. -/
noncomputable def tailTaylorTerm (σ Y a : ℝ) (z : ℂ) (k : ℕ) : ℂ :=
  ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k • iteratedDeriv k (mordellTailC σ Y) (a : ℂ)

theorem norm_tailTaylorTerm_le (σ Y a r s : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 0 < r) (hs : 0 ≤ s)
    (z : ℂ) (hz : ‖z - (a : ℂ)‖ ≤ s) (k : ℕ) :
    ‖tailTaylorTerm σ Y a z k‖ ≤
      (∫ y : ℝ, tailMajor σ (|a| + r) Y y) * (s / r) ^ k := by
  unfold tailTaylorTerm
  rw [norm_smul, norm_smul, norm_inv, Complex.norm_natCast, norm_pow]
  have hD := norm_iteratedDeriv_mordellTailC_le σ Y a r hσ hY hr k
  have hfac : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  have hzk : ‖z - (a : ℂ)‖ ^ k ≤ s ^ k := pow_le_pow_left₀ (norm_nonneg _) hz k
  set T := ∫ y : ℝ, tailMajor σ (|a| + r) Y y with hT
  have hT0 : 0 ≤ T := by
    refine integral_nonneg fun y => ?_
    unfold tailMajor
    have := Real.exp_pos (-(Real.pi * σ / 4) * Y ^ 2)
    have := Real.exp_pos ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))
    have := Real.exp_pos (-(Real.pi * σ / 4) * y ^ 2)
    positivity
  have hnorm : ‖iteratedDeriv k (mordellTailC σ Y) (a : ℂ)‖ ≤ k.factorial * T / r ^ k := hD
  calc (k.factorial : ℝ)⁻¹ * (‖z - (a : ℂ)‖ ^ k * ‖iteratedDeriv k (mordellTailC σ Y) (a : ℂ)‖)
      ≤ (k.factorial : ℝ)⁻¹ * (s ^ k * (k.factorial * T / r ^ k)) := by
        gcongr
    _ = T * (s / r) ^ k := by
        rw [div_pow]; field_simp

/-- **Taylor remainder for the tail, uniform on `‖z - a‖ ≤ s`.** -/
theorem norm_tail_taylor_remainder (σ Y a r s : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hr : 0 < r)
    (hs : 0 ≤ s) (hsr : s < r) (z : ℂ) (hz : ‖z - (a : ℂ)‖ ≤ s) (n : ℕ) :
    ‖mordellTailC σ Y z - ∑ k ∈ range n, tailTaylorTerm σ Y a z k‖ ≤
      (∫ y : ℝ, tailMajor σ (|a| + r) Y y) * (s / r) ^ n / (1 - s / r) := by
  set T := ∫ y : ℝ, tailMajor σ (|a| + r) Y y with hT
  have hT0 : 0 ≤ T := by
    refine integral_nonneg fun y => ?_
    unfold tailMajor
    have := Real.exp_pos (-(Real.pi * σ / 4) * Y ^ 2)
    have := Real.exp_pos ((Real.pi * (|a| + r)) ^ 2 / (Real.pi * σ / 2))
    have := Real.exp_pos (-(Real.pi * σ / 4) * y ^ 2)
    positivity
  have hdiff : DifferentiableOn ℂ (mordellTailC σ Y) (ball (a : ℂ) r) :=
    fun z _ => (differentiableAt_mordellTailC σ Y hσ z).differentiableWithinAt
  have hzball : z ∈ ball (a : ℂ) r := by
    rw [mem_ball, dist_eq_norm]; linarith
  have hsum := Complex.hasSum_taylorSeries_on_ball hdiff hzball
  unfold tailTaylorTerm
  have hsum' : HasSum (fun k => ((k.factorial : ℂ))⁻¹ • (z - (a : ℂ)) ^ k •
      iteratedDeriv k (mordellTailC σ Y) (a : ℂ)) (mordellTailC σ Y z) := hsum
  have hshift := (hasSum_nat_add_iff' n).mpr hsum'
  set q := s / r with hq
  have hq0 : 0 ≤ q := div_nonneg hs hr.le
  have hq1 : q < 1 := (div_lt_one hr).mpr hsr
  have hg : HasSum (fun k : ℕ => T * (q ^ n) * q ^ k) (T * (q ^ n) * (1 - q)⁻¹) :=
    (hasSum_geometric_of_lt_one hq0 hq1).mul_left (T * q ^ n)
  have key := HasSum.norm_le_of_bounded hshift hg (fun k => ?_)
  · rw [div_eq_mul_inv]
    exact key
  · have hb := norm_tailTaylorTerm_le σ Y a r s hσ hY hr hs z hz (k + n)
    unfold tailTaylorTerm at hb
    calc _ ≤ T * q ^ (k + n) := hb
      _ = T * (q ^ n) * q ^ k := by ring
