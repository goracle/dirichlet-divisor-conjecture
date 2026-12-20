module

public import DirichletDivisor.FrequencyLocalized.ThetaEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rational structure of the Mordell recursion's quadratic coefficients (low band)

`thetaEvalAux` falls back to a direct sum of `n` terms when `2 n τ < 1`, and the series-term
ledger `thetaEvalCost_le` charges this as `n`, which is not polylogarithmic. That fallback was
introduced because `kernelLog τ ≈ log (1/τ)` is unbounded for arbitrary real `τ`.

For the application the coefficients are rational: the top-level `τ` is `q₂ / K²`. This module
proves that the recursion preserves a common-denominator shape:

* `ThetaTauRat D τ`: `τ = u / (2 m)` for an integer `u` and a natural `0 < m ≤ D`.
* `thetaTauRat_normalize`: normalising any `t = p / n` with `0 < n ≤ D` gives `ThetaTauRat D`.
* `thetaTauRat_dual`: one dual step `τ ↦ |T₁(-1/(4τ))|` preserves `ThetaTauRat D`
  (for `0 < τ ≤ 1/4`), with the same `D`.
* `ThetaTauRat.lower_bound`: positive `τ` with `ThetaTauRat D τ` satisfies `1/(2D) ≤ τ`.

So with `D = K²` every level's `τ` is either exactly `0` (a geometric sum, closed form) or at
least `1/(2K²)`, giving `log (1/τ) ≤ 2 log₂ K + 1` at every level. The kernel branch can then
replace the direct-sum branch, at kernel scale `2 log₂ K + O(1)`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `τ = u / (2 m)` with `u : ℤ` and `0 < m ≤ D`. -/
def ThetaTauRat (D : ℕ) (τ : ℝ) : Prop :=
  ∃ (u : ℤ) (m : ℕ), 0 < m ∧ m ≤ D ∧ τ = (u : ℝ) / (2 * (m : ℝ))

/-- A positive `ThetaTauRat D` coefficient is at least `1/(2D)`. -/
theorem ThetaTauRat.lower_bound {D : ℕ} {τ : ℝ} (h : ThetaTauRat D τ) (hτ : 0 < τ) :
    1 / (2 * (D : ℝ)) ≤ τ := by
  obtain ⟨u, m, hm, hmD, rfl⟩ := h
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hDR : (m : ℝ) ≤ D := by exact_mod_cast hmD
  have hu0 : (0 : ℝ) < (u : ℝ) := by
    by_contra hneg
    push Not at hneg
    have : (u : ℝ) / (2 * (m : ℝ)) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hneg (by positivity)
    linarith
  have hu1 : (1 : ℝ) ≤ (u : ℝ) := by
    have h1 : (0 : ℤ) < u := by exact_mod_cast hu0
    have h2 : (1 : ℤ) ≤ u := by omega
    exact_mod_cast h2
  have hDpos : (0 : ℝ) < D := lt_of_lt_of_le hmR hDR
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_nonneg (sub_nonneg.2 hu1) hDpos.le]

/-- A positive-or-zero `ThetaTauRat D` coefficient is zero or at least `1/(2D)`. -/
theorem ThetaTauRat.zero_or_lower_bound {D : ℕ} {τ : ℝ} (h : ThetaTauRat D τ) (h0 : 0 ≤ τ) :
    τ = 0 ∨ 1 / (2 * (D : ℝ)) ≤ τ := by
  rcases h0.eq_or_lt with h1 | h1
  · exact Or.inl h1.symm
  · exact Or.inr (h.lower_bound h1)

/-- Normalising any rational `t = p / n` with `0 < n ≤ D` gives a `ThetaTauRat D`
coefficient: `T₁ t = (2p - a n) / (2n)` for the nearest-half-integer index `a`. -/
theorem thetaTauRat_normalize (D n : ℕ) (hn : 0 < n) (hnD : n ≤ D) (p : ℤ)
    (w t : ℝ) (ht : t = (p : ℝ) / (n : ℝ)) :
    ThetaTauRat D (thetaNormalize w t).2.1 := by
  have hnR : (n : ℝ) ≠ 0 := by
    have : (0 : ℝ) < n := by exact_mod_cast hn
    exact this.ne'
  obtain ⟨a, ha⟩ : ∃ a : ℤ, a = thetaA t := ⟨_, rfl⟩
  have hT1 : thetaT1 t =
      ((2 * p - a * (n : ℤ) : ℤ) : ℝ) / (2 * (n : ℝ)) := by
    have h1 : thetaT1 t = t - (a : ℝ) / 2 := by
      unfold thetaT1
      rw [ha]
    rw [h1, ht]
    push_cast
    field_simp
  unfold thetaNormalize
  by_cases hneg : thetaT1 t < 0
  · rw [if_pos hneg]
    show ThetaTauRat D (-(thetaT1 t))
    refine ⟨-(2 * p - a * (n : ℤ)), n, hn, hnD, ?_⟩
    rw [hT1]
    push_cast
    ring
  · rw [if_neg hneg]
    show ThetaTauRat D (thetaT1 t)
    exact ⟨2 * p - a * (n : ℤ), n, hn, hnD, hT1⟩

/-- One dual step of the recursion preserves `ThetaTauRat D` (same `D`). -/
theorem thetaTauRat_dual {D : ℕ} {τ : ℝ} (h : ThetaTauRat D τ) (hτ : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (z : ℝ) :
    ThetaTauRat D (thetaNZ z τ).2.1 := by
  obtain ⟨u, m, hm, hmD, rfl⟩ := h
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hu0 : (0 : ℝ) < (u : ℝ) := by
    by_contra hneg
    push Not at hneg
    have : (u : ℝ) / (2 * (m : ℝ)) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hneg (by positivity)
    linarith
  have hu0' : (0 : ℤ) < u := by exact_mod_cast hu0
  obtain ⟨u', hu'⟩ : ∃ u' : ℕ, u = (u' : ℤ) := ⟨u.toNat, (Int.toNat_of_nonneg hu0'.le).symm⟩
  subst hu'
  have hu'pos : 0 < u' := by exact_mod_cast hu0'
  have hu'R : (0 : ℝ) < u' := by exact_mod_cast hu'pos
  have hle : (2 * u' : ℝ) ≤ m := by
    have h1 : (((u' : ℤ) : ℝ)) / (2 * (m : ℝ)) ≤ 1 / 4 := hτ4
    push_cast at h1
    rw [div_le_iff₀ (by positivity)] at h1
    linarith
  have hle' : 2 * u' ≤ m := by exact_mod_cast hle
  refine thetaTauRat_normalize D (2 * u') (by omega) (by omega) (-(m : ℤ))
    (z / (2 * (((u' : ℤ) : ℝ) / (2 * (m : ℝ))))) _ ?_
  push_cast
  field_simp
  norm_num

/-- Every dual-level coefficient is zero or at least `1/(2D)`. -/
theorem thetaTauRat_dual_zero_or_lower {D : ℕ} {τ : ℝ} (h : ThetaTauRat D τ) (hτ : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (z : ℝ) :
    (thetaNZ z τ).2.1 = 0 ∨ 1 / (2 * (D : ℝ)) ≤ (thetaNZ z τ).2.1 :=
  (thetaTauRat_dual h hτ hτ4 z).zero_or_lower_bound
    (thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))).2.1

/-- The top-level normalised coefficient of `q / K²` is a `ThetaTauRat (K^2)`. -/
theorem thetaTauRat_init (K : ℕ) (hK : 0 < K) (q : ℤ) (z : ℝ) :
    ThetaTauRat (K ^ 2) (thetaNormalize z ((q : ℝ) / (K : ℝ) ^ 2)).2.1 := by
  refine thetaTauRat_normalize (K ^ 2) (K ^ 2) (by positivity) le_rfl q z _ ?_
  push_cast
  rfl

end ThreeTen
end DirichletDivisor
