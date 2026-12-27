module

public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAll

@[expose] public section

set_option linter.style.whitespace false

/-!
# Gluing windows for the rem double integral
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem remI_split (c K : ℝ) (j : ℕ) (xa xb xc q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G) :
    remI c K j xa xc q0 q1 q2 G =
      remI c K j xa xb q0 q1 q2 G + remI c K j xb xc q0 q1 q2 G := by
  unfold remI
  have hairyc := airyPhaseTerm_continuous c 0 0 0 j
  have h1 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G hG)).intervalIntegrable _ _
  have h2 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xb..xc, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xb xc G hG)).intervalIntegrable _ _
  rw [← intervalIntegral.integral_add h1 h2]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  show _ = _
  rw [← mul_add]
  congr 1
  have hc : Continuous fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x :=
    (unitPhase_continuous.comp (by fun_prop)).mul hG
  exact (intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable _ _)
    (hc.intervalIntegrable _ _)).symm

/-- A uniform partition of `[xa, xa + n w]` into `n` windows of length `w`. -/
theorem remI_partition (c K : ℝ) (j : ℕ) (xa w q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (n : ℕ) :
    remI c K j xa (xa + n * w) q0 q1 q2 G =
      ∑ i ∈ range n, remI c K j (xa + i * w) (xa + (i + 1) * w) q0 q1 q2 G := by
  induction n with
  | zero =>
    simp only [Nat.cast_zero, zero_mul, add_zero, Finset.sum_range_zero]
    unfold remI
    simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ← ih,
      remI_split c K j xa (xa + n * w) (xa + ((n + 1 : ℕ) : ℝ) * w) q0 q1 q2 G hG]
    push_cast
    rfl

/-- Value-error composition over a partition. -/
theorem remI_partition_value (c K : ℝ) (j : ℕ) (xa w q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (n : ℕ) (V : ℕ → ℂ) (E : ℕ → ℝ)
    (h : ∀ i ∈ range n, ‖remI c K j (xa + i * w) (xa + (i + 1) * w) q0 q1 q2 G - V i‖ ≤ E i) :
    ‖remI c K j xa (xa + n * w) q0 q1 q2 G - ∑ i ∈ range n, V i‖ ≤ ∑ i ∈ range n, E i := by
  rw [remI_partition c K j xa w q0 q1 q2 G hG n, ← Finset.sum_sub_distrib]
  exact (norm_sum_le _ _).trans (Finset.sum_le_sum h)


/-- A partition of `[p 0, p n]` at arbitrary breakpoints. -/
theorem remI_chain (c K : ℝ) (j : ℕ) (q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (p : ℕ → ℝ) (n : ℕ) :
    remI c K j (p 0) (p n) q0 q1 q2 G = ∑ i ∈ range n, remI c K j (p i) (p (i + 1)) q0 q1 q2 G := by
  induction n with
  | zero =>
    simp only [Finset.sum_range_zero]
    unfold remI
    simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ← ih, remI_split c K j (p 0) (p n) (p (n + 1)) q0 q1 q2 G hG]

theorem remI_chain_value (c K : ℝ) (j : ℕ) (q0 q1 q2 : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (p : ℕ → ℝ) (n : ℕ) (V : ℕ → ℂ) (E : ℕ → ℝ)
    (h : ∀ i ∈ range n, ‖remI c K j (p i) (p (i + 1)) q0 q1 q2 G - V i‖ ≤ E i) :
    ‖remI c K j (p 0) (p n) q0 q1 q2 G - ∑ i ∈ range n, V i‖ ≤ ∑ i ∈ range n, E i := by
  rw [remI_chain c K j q0 q1 q2 G hG p n, ← Finset.sum_sub_distrib]
  exact (norm_sum_le _ _).trans (Finset.sum_le_sum h)

end ThreeTen
end DirichletDivisor
