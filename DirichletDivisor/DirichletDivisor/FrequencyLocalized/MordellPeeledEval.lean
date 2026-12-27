module

public import DirichletDivisor.FrequencyLocalized.MordellPeeledQuad
public import DirichletDivisor.FrequencyLocalized.MordellCoeffQuadrature

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed form of the Taylor coefficients of the peeled Riemann sum

`iteratedDeriv k (mordellPeeledRiemann σ Y N) u` is a finite sum of closed-form terms (derivative of
`mordellIntegrandC` in `u` multiplies by `-2πθy`; the second sum is the shift `u ↦ u+1`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem iteratedDeriv_integrandC_shift (σ y : ℝ) (n : ℕ) (u : ℂ) :
    iteratedDeriv n (fun x : ℂ => mordellIntegrandC σ (x + 1) y) u =
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ n * mordellIntegrandC σ (u + 1) y := by
  have h := congrFun (iteratedDeriv_comp_add_const n (fun x : ℂ => mordellIntegrandC σ x y) (1 : ℂ)) u
  rw [h, iteratedDeriv_integrandC_u]

theorem iteratedDeriv_peeledRiemann (σ Y : ℝ) (N : ℕ) (n : ℕ) (u : ℂ) :
    iteratedDeriv n (mordellPeeledRiemann σ Y N) u =
      ((((0 : ℝ) - -Y) / N : ℝ) : ℂ) *
        ∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta *
            ((-Y + i * (((0 : ℝ) - -Y) / N) : ℝ) : ℂ))) ^ n *
          mordellIntegrandC σ u (-Y + i * (((0 : ℝ) - -Y) / N)) -
      (((Y - (0 : ℝ)) / N : ℝ) : ℂ) *
        ∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta *
            (((0 : ℝ) + i * ((Y - (0 : ℝ)) / N) : ℝ) : ℂ))) ^ n *
          mordellIntegrandC σ (u + 1) ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N)) := by
  induction n generalizing u with
  | zero => simp [mordellPeeledRiemann]
  | succ n ih =>
    rw [iteratedDeriv_succ]
    have hfun : deriv (iteratedDeriv n (mordellPeeledRiemann σ Y N)) =
        deriv (fun x : ℂ => (((((0 : ℝ) - -Y) / N : ℝ) : ℂ) *
        ∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta *
            ((-Y + i * (((0 : ℝ) - -Y) / N) : ℝ) : ℂ))) ^ n *
          mordellIntegrandC σ x (-Y + i * (((0 : ℝ) - -Y) / N)) -
      (((Y - (0 : ℝ)) / N : ℝ) : ℂ) *
        ∑ i ∈ range N, (-(2 * (Real.pi : ℂ) * mordellTheta *
            (((0 : ℝ) + i * ((Y - (0 : ℝ)) / N) : ℝ) : ℂ))) ^ n *
          mordellIntegrandC σ (x + 1) ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N)))) := by
      congr 1; funext x; exact ih x
    rw [hfun]
    have h1 : ∀ i : ℕ, ∀ c : ℂ, HasDerivAt (fun x : ℂ => c ^ n * mordellIntegrandC σ x
        (-Y + i * (((0 : ℝ) - -Y) / N))) (c ^ n * ((-(2 * (Real.pi : ℂ) * mordellTheta *
          ((-Y + i * (((0 : ℝ) - -Y) / N) : ℝ) : ℂ))) * mordellIntegrandC σ u
            (-Y + i * (((0 : ℝ) - -Y) / N)))) u := fun i c =>
      (hasDerivAt_integrandC_u σ _ u).const_mul _
    have h2 : ∀ i : ℕ, ∀ c : ℂ, HasDerivAt (fun x : ℂ => c ^ n * mordellIntegrandC σ (x + 1)
        ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N))) (c ^ n * ((-(2 * (Real.pi : ℂ) * mordellTheta *
          (((0 : ℝ) + i * ((Y - (0 : ℝ)) / N) : ℝ) : ℂ))) * mordellIntegrandC σ (u + 1)
            ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N)))) u := fun i c => by
      have := (hasDerivAt_integrandC_u σ ((0 : ℝ) + i * ((Y - (0 : ℝ)) / N)) (u + 1)).comp_add_const u 1
      exact this.const_mul _
    have hs1 := HasDerivAt.const_mul (((((0 : ℝ) - -Y) / N : ℝ) : ℂ))
      (HasDerivAt.fun_sum (u := range N) (fun i _ => h1 i
        ((-(2 * (Real.pi : ℂ) * mordellTheta * ((-Y + i * (((0 : ℝ) - -Y) / N) : ℝ) : ℂ))))))
    have hs2 := HasDerivAt.const_mul ((((Y - (0 : ℝ)) / N : ℝ) : ℂ))
      (HasDerivAt.fun_sum (u := range N) (fun i _ => h2 i
        ((-(2 * (Real.pi : ℂ) * mordellTheta * (((0 : ℝ) + i * ((Y - (0 : ℝ)) / N) : ℝ) : ℂ))))))
    have hd := (hs1.sub hs2).deriv
    refine Eq.trans hd ?_
    congr 2
    · exact congrArg _ (by funext i; ring)
    · exact congrArg _ (by funext i; ring)

end ThreeTen
end DirichletDivisor
