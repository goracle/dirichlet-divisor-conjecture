module

public import DirichletDivisor.FrequencyLocalized.MordellKernelInstance
public import DirichletDivisor.FrequencyLocalized.ThetaPhase1Wrapper

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1 (middle modes): the kernel evaluator on all of `ℝ`, and the remainder error

`kernelKt_acc` (`MordellKernelInstance`) is stated on `[-1/2, 2]`, but its proof only uses `u ≥ -1/2`:
the step-`1` relation shifts the base evaluator up.  Shifting *down*, `K(u) = G(u) - K(u+1)`, covers
`u < -1/2`.  So `kernelKtAll` is `2^{-p}`-accurate for **every** real `u` (`0 < τ ≤ 1/4`), in
particular on `[-1/2-δ, 2+δ]` for any `δ`, which is where the boundary terms of the scheduled
iteration query it.  Combined with `bd2_sub_le` and `sched_total_error` this bounds the accumulated
remainder `schedRem` of the iteration.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Shift an evaluator down: `K(u) = G(u) - K(u+1)` applied `k` times. -/
noncomputable def kernelShiftDown (A : ℝ → ℂ) (τ : ℝ) : ℕ → ℝ → ℂ
  | 0, u => A u
  | k + 1, u => kernelG τ u - kernelShiftDown A τ k (u + 1)

theorem kernelShiftDown_error (A : ℝ → ℂ) (τ : ℝ) (hτ : 0 < τ) (ε : ℝ) (k : ℕ) :
    ∀ u : ℝ, ‖A (u + k) - mordellK τ (u + k)‖ ≤ ε →
      ‖kernelShiftDown A τ k u - mordellK τ u‖ ≤ ε := by
  induction k with
  | zero =>
    intro u h
    simpa [kernelShiftDown] using h
  | succ k ih =>
    intro u h
    have hd := mordellK_diff1 τ hτ u
    have h' : ‖A ((u + 1) + k) - mordellK τ ((u + 1) + k)‖ ≤ ε := by
      have e : (u + 1) + (k : ℝ) = u + ((k + 1 : ℕ) : ℝ) := by push_cast; ring
      rw [e]
      exact h
    have hk := ih (u + 1) h'
    have hG : kernelG τ u = mordellK τ u + mordellK τ (u + 1) := hd.symm
    have e : kernelShiftDown A τ (k + 1) u - mordellK τ u =
        -(kernelShiftDown A τ k (u + 1) - mordellK τ (u + 1)) := by
      show kernelG τ u - kernelShiftDown A τ k (u + 1) - mordellK τ u = _
      rw [hG]
      ring
    rw [e, norm_neg]
    exact hk

theorem kernelKt_acc_all_up (p : ℕ) (τ : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (u : ℝ)
    (hu0 : -1 / 2 ≤ u) : ‖kernelKt p τ u - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p := by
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

/-- The kernel evaluator on all of `ℝ`. -/
noncomputable def kernelKtAll (p : ℕ) (τ u : ℝ) : ℂ :=
  if -1 / 2 ≤ u then kernelKt p τ u else kernelShiftDown (kernelBase p τ) τ ⌈-1 / 2 - u⌉₊ u

/-- **The kernel evaluator is `2^{-p}`-accurate at every real `u`.** -/
theorem kernelKtAll_acc (p : ℕ) (τ : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (u : ℝ) :
    ‖kernelKtAll p τ u - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p := by
  unfold kernelKtAll
  by_cases h : -1 / 2 ≤ u
  · rw [if_pos h]
    exact kernelKt_acc_all_up p τ hτ hτ4 u h
  · rw [if_neg h]
    apply kernelShiftDown_error _ τ hτ _ _ u
    have hpos : 0 ≤ -1 / 2 - u := by linarith [not_le.mp h]
    have h1 : -1 / 2 - u ≤ (⌈-1 / 2 - u⌉₊ : ℝ) := Nat.le_ceil _
    have h2 := Nat.ceil_lt_add_one hpos
    exact kernelBase_acc p τ _ hτ hτ4 (by linarith) (by linarith)

/-! ### The accumulated remainder -/

/-- The exact kernels of the schedule: `K_l = mordellK |τ'_l|`. -/
noncomputable def schedKExact (s0 : RecipState) : ℕ → ℝ → ℂ :=
  fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|

/-- The evaluator kernels of the schedule. -/
noncomputable def schedKApprox (s0 : RecipState) (p : ℕ) : ℕ → ℝ → ℂ :=
  fun l => kernelKtAll p |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|

theorem schedRem_sub_le (s0 : RecipState) (n0 L : ℕ) (x : ℝ) (p : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0) :
    ‖schedRem s0 n0 (schedKApprox s0 p) L x - schedRem s0 n0 (schedKExact s0) L x‖ ≤
      L * Real.sqrt n0 * (1 / 2 : ℝ) ^ p := by
  have h := sched_total_error s0 n0 (schedKExact s0) (schedKApprox s0 p) L x ((1 / 2 : ℝ) ^ p)
    (fun l hl _ => by
      have hpos : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| :=
        abs_pos.mpr (hτ l hl)
      apply bd2_sub_le
      · exact kernelKtAll_acc p _ hpos (schedLevel_τ'_abs_le _) _
      · exact kernelKtAll_acc p _ hpos (schedLevel_τ'_abs_le _) _)
    (by positivity)
  unfold schedRem
  rw [← sum_sub_distrib]
  convert h using 2
  refine sum_congr rfl fun l _ => ?_
  rw [mul_sub]

/-- The exact kernels satisfy the Mordell difference equations the iteration needs, so
`phase1_pointwise` / `phase1_piece_integral` apply with `K = schedKExact`. -/
theorem schedKExact_diff (s0 : RecipState) (L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates s0 l)).τ' (schedStates s0 l) ≠ 0) :
    (∀ l < L, MordellDiff1 (schedKExact s0 l)
      |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) ∧
    (∀ l < L, MordellDiff2 (schedKExact s0 l)
      |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :=
  ⟨fun l hl => mordellK_diff1 _ (abs_pos.mpr (hτ l hl)),
   fun l hl => mordellK_diff2_of_pos _ (abs_pos.mpr (hτ l hl))⟩

end ThreeTen
end DirichletDivisor
