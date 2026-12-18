module

public import DirichletDivisor.FrequencyLocalized.CubicParitySplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# The decoupling identity for the cubic sum (Hiary (3.16), WP C4)

Exact orthogonality on `[-1/2, 1/2]`:

  `∫_{-1/2}^{1/2} F(n; a - x, b) · Q(n, j; x, c) dx = ∑_{k<n} k^j e(a k + b k² + c k³)`

where `F(n; a, b) = ∑_{m<n} e(a m + b m²)` and `Q(n, j; x, c) = ∑_{k<n} k^j e(x k + c k³)`.
Hiary's `1/K^j` normalisation and the index range `0..K` are `range (K+1)` here.  This is the
identity that moves the cubic coefficient into an integral against a *quadratic* sum.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset intervalIntegral

theorem unitPhase_continuous : Continuous unitPhase := by
  unfold unitPhase
  exact Complex.continuous_exp.comp (continuous_const.mul Complex.continuous_ofReal)

/-- Orthogonality of the unit-period characters on `[-1/2, 1/2]`. -/
theorem integral_unitPhase_mul_int (t : ℤ) :
    ∫ x in (-(1 / 2) : ℝ)..(1 / 2), unitPhase (x * (t : ℝ)) = if t = 0 then 1 else 0 := by
  by_cases ht : t = 0
  · subst ht
    simp [unitPhase]
    norm_num
  · rw [if_neg ht]
    set c : ℂ := 2 * (Real.pi : ℂ) * Complex.I * (t : ℂ) with hcdef
    have hc : c ≠ 0 := by
      rw [hcdef]
      have : (t : ℂ) ≠ 0 := by exact_mod_cast ht
      have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
      simp [this, hpi, Complex.I_ne_zero]
    have hfun : ∀ x : ℝ, unitPhase (x * (t : ℝ)) = Complex.exp (c * (x : ℂ)) := by
      intro x
      unfold unitPhase
      congr 1
      rw [hcdef]
      push_cast
      ring
    simp_rw [hfun]
    rw [integral_exp_mul_complex hc]
    have hexp : Complex.exp c = 1 := by
      have := Complex.exp_int_mul_two_pi_mul_I t
      rw [← this]
      congr 1
      rw [hcdef]
      ring
    have h2 : Complex.exp (c * (((1 / 2 : ℝ)) : ℂ)) = Complex.exp (c * (((-(1 / 2) : ℝ)) : ℂ)) := by
      rw [show c * (((1 / 2 : ℝ)) : ℂ) = c * (((-(1 / 2) : ℝ)) : ℂ) + c by push_cast; ring,
        Complex.exp_add, hexp, mul_one]
    rw [h2, sub_self, zero_div]

/-- Finite sums commute with interval integrals (robust to the `finset_sum`/`finsetSum` rename). -/
theorem integral_sum_comm {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℂ) (a b : ℝ)
    (h : ∀ i ∈ s, IntervalIntegrable (f i) MeasureTheory.volume a b) :
    ∫ x in a..b, ∑ i ∈ s, f i x = ∑ i ∈ s, ∫ x in a..b, f i x := by
  first
    | exact intervalIntegral.integral_finsetSum h
    | exact intervalIntegral.integral_finset_sum h
    | exact integral_finset_sum s h

/-- **Decoupling identity.** -/
theorem cubic_decouple (n j : ℕ) (a b c : ℝ) :
    ∫ x in (-(1 / 2) : ℝ)..(1 / 2),
        (∑ m ∈ range n, unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)) *
          (∑ k ∈ range n, ((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) =
      cubicSumW n j a b c := by
  have key : ∀ (x : ℝ) (m k : ℕ),
      unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) *
          (((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) =
        (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
          unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ)) := by
    intro x m k
    have h1 : unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) *
        unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3) =
        unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3) *
          unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ)) := by
      rw [← unitPhase_add, ← unitPhase_add]
      congr 1
      push_cast
      ring
    calc _ = ((k : ℂ) ^ j) * (unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2) *
            unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) := by ring
      _ = _ := by rw [h1]; ring
  have hexpand : ∀ x : ℝ,
      (∑ m ∈ range n, unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)) *
          (∑ k ∈ range n, ((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) =
        ∑ m ∈ range n, ∑ k ∈ range n,
          (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
            unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ)) := by
    intro x
    rw [Finset.sum_mul_sum]
    exact sum_congr rfl fun m _ => sum_congr rfl fun k _ => key x m k
  simp_rw [hexpand]
  have hcont : ∀ (m k : ℕ), Continuous fun x : ℝ =>
      (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
        unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ)) := fun m k =>
    continuous_const.mul (unitPhase_continuous.comp (continuous_id.mul continuous_const))
  have hcs : ∀ m : ℕ, Continuous fun x : ℝ => ∑ k ∈ range n,
      (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
        unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ)) := fun m => by
    first
      | exact continuous_finset_sum _ fun k _ => hcont m k
      | exact continuous_finsetSum _ fun k _ => hcont m k
      | exact continuous_finsetSum _ fun k _ => hcont m k
      | exact Continuous.finsetSum fun k _ => hcont m k
      | exact Continuous.finset_sum _ fun k _ => hcont m k
  rw [integral_sum_comm (range n) (fun (m : ℕ) (x : ℝ) => ∑ k ∈ range n,
      (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
        unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ))) _ _
    (fun m _ => (hcs m).intervalIntegrable _ _)]
  have hinner : ∀ m ∈ range n,
      ∫ x in (-(1 / 2) : ℝ)..(1 / 2), ∑ k ∈ range n,
        (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
          unitPhase (x * (((k : ℤ) - (m : ℤ) : ℤ) : ℝ)) =
      ∑ k ∈ range n,
        (((k : ℕ) : ℂ) ^ j * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) *
          (if ((k : ℤ) - (m : ℤ)) = 0 then 1 else 0) := by
    intro m _
    rw [integral_sum_comm _ _ _ _ (fun k _ => (hcont m k).intervalIntegrable _ _)]
    refine sum_congr rfl fun k _ => ?_
    rw [intervalIntegral.integral_const_mul, integral_unitPhase_mul_int]
  rw [sum_congr rfl hinner, Finset.sum_comm]
  unfold cubicSumW
  refine sum_congr rfl fun k hk => ?_
  rw [Finset.sum_eq_single k]
  · simp
  · intro m _ hmk
    have : ((k : ℤ) - (m : ℤ)) ≠ 0 := by omega
    simp [this]
  · intro h
    exact absurd hk h

end ThreeTen
end DirichletDivisor
