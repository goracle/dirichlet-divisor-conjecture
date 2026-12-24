module

public import DirichletDivisor.FrequencyLocalized.TaylorChainRemainder
public import DirichletDivisor.FrequencyLocalized.MordellMomentBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Taylor expansion of the Mordell integral in the shift `u`, with explicit remainder

For `σ > 0` and `u` in `(-U, U)`, let `M_k(u) = ∫ mordellMomentG k σ u y dy`.  Then
`∂_u M_k = M_{k+1}` (`hasDerivAt_mordellD`), and `‖M_k(u)‖ ≤ ∫ mordellDom k` on `|u| ≤ U`.
Feeding this into `taylor_chain_remainder` gives, for `a, x ∈ [-V, V]` with `V < U`,

  `‖M_0(x) - ∑_{k<n} M_k(a) (x-a)^k/k!‖ ≤ ∫ mordellDom n · (x-a)^n / n!`,

and the right side has the closed form `(2π)^n e^{c₀} b^{-(n+1)/2} Γ((n+1)/2) (x-a)^n/n!`.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

/-- The `k`-th Mordell moment as a function of the shift. -/
noncomputable def mordellMoment (σ : ℝ) (k : ℕ) (u : ℝ) : ℂ :=
  ∫ y : ℝ, mordellMomentG k σ u y

theorem norm_mordellMoment_le (σ U : ℝ) (hσ : 0 < σ) (k : ℕ) (u : ℝ) (hu : |u| ≤ U) :
    ‖mordellMoment σ k u‖ ≤ ∫ y : ℝ, mordellDom k σ U y := by
  unfold mordellMoment
  exact MeasureTheory.norm_integral_le_of_norm_le (integrable_mordellDom k σ U hσ)
    (MeasureTheory.ae_of_all _ fun y => mordellG_norm_le_dom k σ U u y hσ hu)

/-- **Taylor expansion of the Mordell moment with explicit remainder.** -/
theorem mordellMoment_taylor_remainder (σ U : ℝ) (hσ : 0 < σ) (a b x : ℝ) (n : ℕ)
    (hab : ∀ t ∈ Icc a b, |t| < U) (hx : x ∈ Icc a b) :
    ‖mordellMoment σ 0 x - ∑ k ∈ Finset.range n, mordellMoment σ k a *
        ((taylorCoef a x k : ℝ) : ℂ)‖ ≤
      (∫ y : ℝ, mordellDom n σ U y) * (x - a) ^ n / (n.factorial : ℝ) := by
  refine taylor_chain_remainder a b (∫ y : ℝ, mordellDom n σ U y) n
    (fun k => mordellMoment σ k) ?_ ?_ x hx
  · intro k t ht
    exact hasDerivAt_mordellD k σ U t hσ (hab t ht)
  · intro t ht
    exact norm_mordellMoment_le σ U hσ n t (hab t ht).le

end ThreeTen
end DirichletDivisor
