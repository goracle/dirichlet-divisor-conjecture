module

public import DirichletDivisor.ThreeTen.RhoDerivNumerators

set_option linter.style.whitespace false

@[expose] public section

/-!
# Exact chain rule in the rho-coordinate

For `G` smooth on `(0, ∞)`, the `m`-th `v`-derivative of `G ∘ r` is
`∑_{j ≤ m} rhoDerivCoeff m j (r v) * G^{(j)} (r v)`.  This connects the
coefficient bounds (3)–(4) to the global chirp symbol.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem differentiable_rhoDerivCoeff (m j : ℕ) (rho : ℝ) :
    DifferentiableAt ℝ (rhoDerivCoeff m j) rho := by
  have hfun : rhoDerivCoeff m j = fun x : ℝ =>
      (rhoDerivNumerator m j).eval x / (1 + x ^ 2) ^ (2 * m) :=
    funext fun x => rhoDerivCoeff_eq_eval_div m j x
  rw [hfun]
  have hP : DifferentiableAt ℝ (fun x : ℝ => (rhoDerivNumerator m j).eval x) rho := by
    fun_prop
  have hden : DifferentiableAt ℝ (fun x : ℝ => (1 + x ^ 2) ^ (2 * m)) rho := by
    fun_prop
  exact hP.div hden (pow_ne_zero _ (by positivity))

theorem shift_sum (u : ℕ → ℝ) (m : ℕ) (h0 : u 0 = 0) (hm : u (m + 1) = 0) :
    ∑ j ∈ Finset.range (m + 1), u j = ∑ i ∈ Finset.range (m + 1), u (i + 1) := by
  rw [Finset.sum_range_succ' u m, Finset.sum_range_succ _ m, h0, hm]

theorem deriv_rhoDerivCoeff_zero_right (m : ℕ) (x : ℝ) :
    deriv (rhoDerivCoeff m 0) x = 0 := by
  cases m with
  | zero =>
      have : rhoDerivCoeff 0 0 = fun _ => (1 : ℝ) := by
        funext y
        rfl
      rw [this]
      simp
  | succ m =>
      have : rhoDerivCoeff (m + 1) 0 = fun _ => (0 : ℝ) := by
        funext y
        rfl
      rw [this]
      simp

theorem deriv_rhoDerivCoeff_above (m : ℕ) (x : ℝ) :
    deriv (rhoDerivCoeff m (m + 1)) x = 0 := by
  rw [rhoDerivCoeff_eq_zero_of_lt m (m + 1) (by omega)]
  simp

/-- Exact chain rule for the global Morse coordinate. -/
theorem iteratedDeriv_comp_r (G : ℝ → ℝ)
    (hG : ∀ (j : ℕ) (ρ : ℝ), 0 < ρ → DifferentiableAt ℝ (iteratedDeriv j G) ρ)
    (m : ℕ) :
    iteratedDeriv m (fun v => G (r v)) =
      fun v => ∑ j ∈ Finset.range (m + 1),
        rhoDerivCoeff m j (r v) * iteratedDeriv j G (r v) := by
  induction m with
  | zero =>
      funext v
      simp [rhoDerivCoeff]
  | succ m ih =>
      funext v
      rw [iteratedDeriv_succ, ih]
      have hr : HasDerivAt r (rhoA (r v)) v := hasDerivAt_r_rational v
      have hterm : ∀ j ∈ Finset.range (m + 1),
          HasDerivAt
            (fun w => rhoDerivCoeff m j (r w) * iteratedDeriv j G (r w))
            ((deriv (rhoDerivCoeff m j) (r v) * rhoA (r v)) *
                iteratedDeriv j G (r v) +
              rhoDerivCoeff m j (r v) *
                (iteratedDeriv (j + 1) G (r v) * rhoA (r v))) v := by
        intro j _
        have hc : HasDerivAt (fun w => rhoDerivCoeff m j (r w))
            (deriv (rhoDerivCoeff m j) (r v) * rhoA (r v)) v :=
          ((differentiable_rhoDerivCoeff m j (r v)).hasDerivAt).comp v hr
        have hg : HasDerivAt (fun w => iteratedDeriv j G (r w))
            (iteratedDeriv (j + 1) G (r v) * rhoA (r v)) v := by
          have h := ((hG j (r v) (r_pos v)).hasDerivAt).comp v hr
          rw [iteratedDeriv_succ]
          exact h
        exact hc.mul hg
      have hsum : HasDerivAt
          (fun w => ∑ j ∈ Finset.range (m + 1),
            rhoDerivCoeff m j (r w) * iteratedDeriv j G (r w))
          (∑ j ∈ Finset.range (m + 1),
            ((deriv (rhoDerivCoeff m j) (r v) * rhoA (r v)) *
                iteratedDeriv j G (r v) +
              rhoDerivCoeff m j (r v) *
                (iteratedDeriv (j + 1) G (r v) * rhoA (r v)))) v := by
        first
          | exact HasDerivAt.fun_sum hterm
          | exact HasDerivAt.sum hterm
      refine hsum.deriv.trans ?_
      have h0 := deriv_rhoDerivCoeff_zero_right m (r v)
      have hm := deriv_rhoDerivCoeff_above m (r v)
      have hA : ∑ j ∈ Finset.range (m + 1),
            (deriv (rhoDerivCoeff m j) (r v) * rhoA (r v)) *
              iteratedDeriv j G (r v) =
          ∑ i ∈ Finset.range (m + 1),
            (deriv (rhoDerivCoeff m (i + 1)) (r v) * rhoA (r v)) *
              iteratedDeriv (i + 1) G (r v) :=
        shift_sum (fun j => (deriv (rhoDerivCoeff m j) (r v) * rhoA (r v)) *
          iteratedDeriv j G (r v)) m (by simp [h0]) (by simp [hm])
      rw [Finset.sum_add_distrib]
      rw [Finset.sum_range_succ'
        (fun j => rhoDerivCoeff (m + 1) j (r v) * iteratedDeriv j G (r v)) (m + 1)]
      simp only [rhoDerivCoeff_succ, rhoDerivCoeff_pos_zero, zero_mul, add_zero]
      rw [hA, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun i _ => by ring)

/-- Triangle-inequality form of the chain rule. -/
theorem abs_iteratedDeriv_comp_r_le (G : ℝ → ℝ)
    (hG : ∀ (j : ℕ) (ρ : ℝ), 0 < ρ → DifferentiableAt ℝ (iteratedDeriv j G) ρ)
    (m : ℕ) (v : ℝ) :
    |iteratedDeriv m (fun v => G (r v)) v| ≤
      ∑ j ∈ Finset.range (m + 1),
        |rhoDerivCoeff m j (r v)| * |iteratedDeriv j G (r v)| := by
  rw [iteratedDeriv_comp_r G hG m]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (le_of_eq ?_)
  exact Finset.sum_congr rfl (fun j _ => abs_mul _ _)

end ThreeTen
end DirichletDivisor
