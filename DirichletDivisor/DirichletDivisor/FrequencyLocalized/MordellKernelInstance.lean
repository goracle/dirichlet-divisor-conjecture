module

public import DirichletDivisor.FrequencyLocalized.MordellKernelParams
public import DirichletDivisor.FrequencyLocalized.ThetaEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# A `KernelApprox` instance from the Mordell evaluator

`mordellK_params` gives accuracy `2^{-p}` for `|u| ≤ 1/2`.  The recursion queries the kernel on
`[-1/2, 2]`; the step-`1` relation `K(u) + K(u+1) = G(u)` extends the evaluator to that range with
no loss of accuracy (`K(u+1) = G(u) - K(u)`), using at most two shifts.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The right-hand side of the step-`1` relation. -/
noncomputable def kernelG (τ v : ℝ) : ℂ :=
  2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase (-1 / 8 - (v + 1 / 2) ^ 2 / (4 * τ))

/-- Shift an evaluator on `[-1/2,1/2]` by `k` units using `K(u) = G(u-1) - K(u-1)`. -/
noncomputable def kernelShift (A : ℝ → ℂ) (τ : ℝ) : ℕ → ℝ → ℂ
  | 0, u => A u
  | k + 1, u => kernelG τ (u - 1) - kernelShift A τ k (u - 1)

theorem kernelShift_error (A : ℝ → ℂ) (τ : ℝ) (hτ : 0 < τ) (ε : ℝ) (k : ℕ) :
    ∀ u : ℝ, ‖A (u - k) - mordellK τ (u - k)‖ ≤ ε →
      ‖kernelShift A τ k u - mordellK τ u‖ ≤ ε := by
  induction k with
  | zero =>
    intro u h
    simpa [kernelShift] using h
  | succ k ih =>
    intro u h
    have hd := mordellK_diff1 τ hτ (u - 1)
    have hu : u - 1 + 1 = u := by ring
    rw [hu] at hd
    have h' : ‖A ((u - 1) - k) - mordellK τ ((u - 1) - k)‖ ≤ ε := by
      have e : (u - 1) - (k : ℝ) = u - ((k + 1 : ℕ) : ℝ) := by push_cast; ring
      rw [e]
      exact h
    have hk := ih (u - 1) h'
    have hG : kernelG τ (u - 1) = mordellK τ (u - 1) + mordellK τ u := hd.symm
    have e : kernelShift A τ (k + 1) u - mordellK τ u =
        -(kernelShift A τ k (u - 1) - mordellK τ (u - 1)) := by
      show kernelG τ (u - 1) - kernelShift A τ k (u - 1) - mordellK τ u = _
      rw [hG]
      ring
    rw [e, norm_neg]
    exact hk

/-- The scale parameter `L` with `1 ≤ 2^L · 2τ`. -/
noncomputable def kernelLog (τ : ℝ) : ℕ := Nat.log 2 ⌈1 / (2 * τ)⌉₊ + 1

theorem kernelLog_spec (τ : ℝ) (hτ : 0 < τ) : 1 ≤ 2 ^ kernelLog τ * (2 * τ) := by
  unfold kernelLog
  have h1 : 1 / (2 * τ) ≤ (⌈1 / (2 * τ)⌉₊ : ℝ) := Nat.le_ceil _
  have h2 : ⌈1 / (2 * τ)⌉₊ < 2 ^ (Nat.log 2 ⌈1 / (2 * τ)⌉₊ + 1) :=
    Nat.lt_pow_succ_log_self (by norm_num) _
  have h3 : (⌈1 / (2 * τ)⌉₊ : ℝ) < 2 ^ (Nat.log 2 ⌈1 / (2 * τ)⌉₊ + 1) := by
    exact_mod_cast h2
  have h4 := lt_of_le_of_lt h1 h3
  rw [div_lt_iff₀ (by positivity)] at h4
  exact h4.le

/-- The base evaluator on `|u| ≤ 1/2`, accuracy `2^{-p}`. -/
noncomputable def kernelBase (p : ℕ) (τ u : ℝ) : ℂ :=
  mordellKApprox τ u (11 * (p + 7))
    (7 * (p + kernelLog τ + 4 + 11 * (p + 7)) + (6 + 11 * (p + 7)))
    (p + kernelLog τ + 4 + 11 * (p + 7)) (p + 7)

theorem kernelBase_acc (p : ℕ) (τ u : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hu0 : -(1 / 2) ≤ u) (hu1 : u ≤ 1 / 2) :
    ‖kernelBase p τ u - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p :=
  mordellK_params τ u hτ hτ4 hu0 hu1 p (kernelLog τ) (kernelLog_spec τ hτ)

/-- The full evaluator on `u ≥ -1/2`. -/
noncomputable def kernelKt (p : ℕ) (τ u : ℝ) : ℂ :=
  kernelShift (kernelBase p τ) τ ⌈u - 1 / 2⌉₊ u

theorem kernelKt_acc (p : ℕ) (τ : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (u : ℝ)
    (hu0 : -1 / 2 ≤ u) (_hu1 : u ≤ 2) :
    ‖kernelKt p τ u - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p := by
  unfold kernelKt
  apply kernelShift_error _ τ hτ _ _ u
  have hup : u - 1 / 2 ≤ (⌈u - 1 / 2⌉₊ : ℝ) := Nat.le_ceil _
  have hlow : -(1 / 2) ≤ u - (⌈u - 1 / 2⌉₊ : ℝ) := by
    by_cases h : 0 ≤ u - 1 / 2
    · have := Nat.ceil_lt_add_one h
      linarith
    · have h0 : ⌈u - 1 / 2⌉₊ = 0 := Nat.ceil_eq_zero.2 (by linarith)
      rw [h0]
      simp
      linarith
  exact kernelBase_acc p τ _ hτ hτ4 hlow (by linarith)

/-- The kernel approximation, accuracy `2^{-p}`. -/
noncomputable def kernelApprox (p : ℕ) : KernelApprox where
  Kt := kernelKt p
  eps := (1 / 2 : ℝ) ^ p
  eps_nonneg := by positivity
  acc := fun τ hτ hτ4 u h1 h2 => kernelKt_acc p τ hτ hτ4 u h1 h2

/-- **End-to-end theta-sum accuracy** with the explicit Mordell evaluator. -/
theorem thetaEval_kernelApprox_error (p n : ℕ) (z τ : ℝ) :
    ‖thetaEval (kernelApprox p) n z τ - thetaSum n z τ‖ ≤
      (1 / 2 : ℝ) ^ p * ((Nat.log 2 n : ℝ) + 1) * Real.sqrt (n : ℝ) :=
  thetaEval_error (kernelApprox p) n z τ

end ThreeTen
end DirichletDivisor
