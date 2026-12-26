module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# First-order Euler–Maclaurin on an integer interval (the truncated-Poisson step)

The finite-interval B-process (`notes/old_notes/3-10_finite_interval_bprocess.md` §1) starts from the
sum over `a ∈ (m, M]` of a `C¹` function.  This file proves the exact first-order
Euler–Maclaurin identity, written unit interval by unit interval so that no sawtooth
`{t}` (and no measure-zero bookkeeping) is needed:

  `Σ_{m < k ≤ M} f(k) = ∫_m^M f + (f(M) - f(m))/2 + Σ_{m ≤ k < M} ∫_k^{k+1} (t - k - ½) f'(t) dt`.

* `em_unit`         : the single-interval identity (integration by parts);
* `euler_maclaurin` : the identity above, for `f` differentiable on `[m, ∞)` with
  continuous derivative.

The remainder is the `B₁({t})`-weighted integral; expanding `B₁({t})` in its Fourier series
turns it into the `ν ≠ 0` Poisson terms `J_ν` of (1.1).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset intervalIntegral MeasureTheory

/-- **One unit interval.**  `∫_k^{k+1} (t - k - ½) f'(t) dt = (f(k+1) + f(k))/2 - ∫_k^{k+1} f`. -/
theorem em_unit (f f' : ℝ → ℝ) (k : ℝ)
    (hf : ∀ x ∈ Set.Icc k (k + 1), HasDerivAt f (f' x) x)
    (hf' : ContinuousOn f' (Set.Icc k (k + 1))) :
    ∫ t in k..k + 1, (t - k - 1 / 2) * f' t = (f (k + 1) + f k) / 2 - ∫ t in k..k + 1, f t := by
  have hk : k ≤ k + 1 := by linarith
  have hu : ∀ x ∈ Set.uIcc k (k + 1), HasDerivAt (fun t : ℝ => t - k - 1 / 2) 1 x := by
    intro x _
    exact ((hasDerivAt_id' x).sub_const k).sub_const (1 / 2)
  have hv : ∀ x ∈ Set.uIcc k (k + 1), HasDerivAt f (f' x) x := by
    intro x hx
    rw [Set.uIcc_of_le hk] at hx
    exact hf x hx
  have hv' : IntervalIntegrable f' volume k (k + 1) := by
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le hk]
    exact hf'
  have h := integral_mul_deriv_eq_deriv_mul hu hv intervalIntegrable_const hv'
  simp only [one_mul] at h
  rw [h]
  ring

/-- **First-order Euler–Maclaurin** on `(m, M]`, remainder written per unit interval. -/
theorem euler_maclaurin (f f' : ℝ → ℝ) (m : ℕ)
    (hf : ∀ x : ℝ, (m : ℝ) ≤ x → HasDerivAt f (f' x) x)
    (hf' : ContinuousOn f' (Set.Ici (m : ℝ))) (M : ℕ) (hmM : m ≤ M) :
    ∑ k ∈ Ioc m M, f k
      = (∫ t in (m : ℝ)..(M : ℝ), f t) + (f M - f m) / 2
        + ∑ k ∈ Ico m M, ∫ t in (k : ℝ)..(k : ℝ) + 1, (t - k - 1 / 2) * f' t := by
  have hcont : ContinuousOn f (Set.Ici (m : ℝ)) :=
    fun x hx => (hf x hx).continuousAt.continuousWithinAt
  induction M, hmM using Nat.le_induction with
  | base => simp
  | succ M hmM ih =>
    have hmM' : (m : ℝ) ≤ (M : ℝ) := by exact_mod_cast hmM
    rw [Finset.sum_Ioc_succ_top hmM, Finset.sum_Ico_succ_top hmM, ih]
    have i1 : IntervalIntegrable f volume (m : ℝ) (M : ℝ) := by
      apply ContinuousOn.intervalIntegrable
      apply hcont.mono
      intro x hx
      rw [Set.uIcc_of_le hmM'] at hx
      exact hx.1
    have i2 : IntervalIntegrable f volume (M : ℝ) ((M : ℝ) + 1) := by
      apply ContinuousOn.intervalIntegrable
      apply hcont.mono
      intro x hx
      rw [Set.uIcc_of_le (show (M : ℝ) ≤ (M : ℝ) + 1 by linarith)] at hx
      exact hmM'.trans hx.1
    have hadd := integral_add_adjacent_intervals i1 i2
    have hu := em_unit f f' (M : ℝ)
      (fun x hx => hf x (hmM'.trans hx.1))
      (hf'.mono (fun x hx => hmM'.trans hx.1))
    push_cast
    rw [← hadd]
    linarith

end ThreeTen
end DirichletDivisor
