module

public import DirichletDivisor.FrequencyLocalized.CubicEMAiryBridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Euler–Maclaurin main term, assembled

`cubicEMMain K j M x c` has four kinds of part:

    ∫₀^K f  +  ½f(0)  +  ½f(K)  +  ∑_{s ∈ [1,M)} (B_{2s}/(2s)!) • (f^(2s-1)(K) - f^(2s-1)(0)),

with `f = cubicIntegrand K j x c`.  The integral is handled by `cubicIntegrand_integral_approx`;
the two endpoint values are *exact* — `f(0) = 0^j` and `f(K) = e(cK³ + xK)`, both closed forms a
machine evaluates directly — so they contribute no error at all.  That leaves the `M - 1` Bernoulli
terms, which this file takes as a hypothesis: each endpoint-derivative difference approximable
within `εD`.

So the mid band's remaining analytic debt is exactly one statement — the derivatives
`f^(2s-1)` at `0` and `K` — and `cubicEMMain_approx` is what consumes it.  The weight
`‖B_{2s}/(2s)!‖` appears as a factor on `εD`, which is also the quantity the ledger has to sum over
`s` when it fixes `M`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

/-- An exactly computable quantity is approximable with no error. -/
theorem approx_exact (X : ℂ) : ∃ v : ℂ, ‖X - v‖ ≤ 0 := by
  refine ⟨X, ?_⟩
  simp

/-- `f(0) = 0^j`: the integrand vanishes at the left endpoint for `j ≥ 1`, and is `1` for `j = 0`. -/
theorem cubicIntegrand_at_zero (K j : ℕ) (x c : ℝ) :
    cubicIntegrand K j x c 0 = (0 : ℂ) ^ j := by
  unfold cubicIntegrand unitPhase
  norm_num

/-- `f(K) = e(cK³ + xK)`: a unit phase, evaluated directly. -/
theorem cubicIntegrand_at_endpoint (K j : ℕ) (x c : ℝ) (hK : 0 < K) :
    cubicIntegrand K j x c (K : ℝ) = unitPhase (c * (K : ℝ) ^ 3 + x * (K : ℝ)) := by
  have hKR : ((K : ℝ)) ≠ 0 := by
    have : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
    exact ne_of_gt this
  unfold cubicIntegrand
  rw [div_self hKR]
  norm_num

/-- **The Euler–Maclaurin main term is approximable**, given the endpoint derivatives. -/
theorem cubicEMMain_approx (K j M : ℕ) (x c ε εD : ℝ) (hK : 0 < K) (hε : 0 < ε)
    (hD : ∀ s ∈ Finset.Ico 1 M, ∃ v : ℂ,
      ‖(iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) 0) - v‖
        ≤ εD) :
    ∃ v : ℂ, ‖cubicEMMain K j M x c - v‖ ≤
      ε + ∑ s ∈ Finset.Ico 1 M,
        ‖(((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ * εD := by
  have hsmul : ∀ (r : ℝ) (z : ℂ), r • z = ((r : ℂ)) * z := by
    intro r z
    first
    | exact Complex.real_smul r z
    | simp [Complex.real_smul]
  -- the integral
  have hI := cubicIntegrand_integral_approx K j x c ε hK hε
  -- the two endpoint terms are exact
  have h0 : ∃ v : ℂ, ‖(2 : ℝ)⁻¹ • cubicIntegrand K j x c 0 - v‖ ≤ 0 := approx_exact _
  have hKpt : ∃ v : ℂ, ‖(2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ) - v‖ ≤ 0 := approx_exact _
  -- the Bernoulli terms, as a weighted sum
  have hsum : ∃ v : ℂ,
      ‖(∑ s ∈ Finset.Ico 1 M, (((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ) *
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) 0)) - v‖ ≤
        ∑ s ∈ Finset.Ico 1 M, ‖(((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ * εD :=
    approx_weighted_sum (Finset.Ico 1 M)
      (fun s => iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
          (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
        iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) 0)
      (fun s => (((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)) (fun _ => εD) hD
  -- restate the weighted sum with the `•` the definition uses
  have hsum' : ∃ v : ℂ,
      ‖(∑ s ∈ Finset.Ico 1 M, ((bernoulli (2 * s) / (2 * s)! : ℝ)) •
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) 0)) - v‖ ≤
        ∑ s ∈ Finset.Ico 1 M, ‖(((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ * εD := by
    have hconv : (∑ s ∈ Finset.Ico 1 M, ((bernoulli (2 * s) / (2 * s)! : ℝ)) •
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) 0)) =
        ∑ s ∈ Finset.Ico 1 M, (((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ) *
          (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
            iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
              (Icc (0 : ℝ) (K : ℝ)) 0) :=
      Finset.sum_congr rfl (fun s _ => hsmul _ _)
    rw [hconv]
    exact hsum
  -- assemble
  have hcomb := approx_add _ _ _ _ (approx_add _ _ _ _ (approx_add _ _ _ _ hI h0) hKpt) hsum'
  unfold cubicEMMain
  exact approx_mono _ _ _ (le_of_eq (by ring)) hcomb

end ThreeTen
end DirichletDivisor
