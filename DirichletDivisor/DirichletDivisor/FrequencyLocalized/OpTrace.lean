import DirichletDivisor.FrequencyLocalized.MordellOps

/-!
# Loop-skeleton op trace for the schedule evaluator (R5, first step)

The operation counts `mordellWinOps`, `levelOps`, `schedOps` are closed forms.  Here the same counts
are produced by *iterating the evaluator's loops* (coefficient loop, window loop, term loop) and
summing per-step costs, so the closed forms are theorems about the loop structure rather than
stated numbers.  The per-operation costs (`mordellCoefOps`) remain the stated cost model.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Trace of one window polynomial: a loop over `N` coefficients, then the Horner evaluation. -/
def winTrace (N nr : ℕ) : ℕ := (∑ _k ∈ range N, (mordellCoefOps nr + 4)) + 10

/-- Trace of one level: a loop over its `W * N` windows. -/
def levelTrace (W N Nd nr : ℕ) : ℕ := (∑ _i ∈ range (W * N), winTrace Nd nr) + 10

/-- Trace of the schedule: a loop over the `2L` kernel terms. -/
def schedTrace (L W N Nd nr : ℕ) : ℕ := (∑ _t ∈ range (2 * L), levelTrace W N Nd nr) + 10

theorem winTrace_eq (N nr : ℕ) : winTrace N nr = mordellWinOps N nr := by
  unfold winTrace mordellWinOps; simp [Finset.sum_const, mul_comm]

theorem levelTrace_eq (W N Nd nr : ℕ) : levelTrace W N Nd nr = levelOps W N Nd nr := by
  unfold levelTrace levelOps; simp [Finset.sum_const, winTrace_eq]

theorem schedTrace_eq (L W N Nd nr : ℕ) : schedTrace L W N Nd nr = schedOps L W N Nd nr := by
  unfold schedTrace schedOps; simp [Finset.sum_const, levelTrace_eq]

end ThreeTen
end DirichletDivisor
