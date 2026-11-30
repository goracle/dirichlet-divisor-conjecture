import DirichletDivisor.Sladkey.Fold

set_option linter.style.whitespace false

/-!
# Sladkey: (DL) reduced to the survival statement of `h0_proved` Prop. 3

`h0_proved` Prop. 3: for `c ≤ 10⁻⁴`, `n ≥ 10¹¹`, every visited node with `m ≤ c t` and `D ≤ 9 c t`
(`t = n^(1/3)`) is non-terminal and passes all five tests, hence is not a fallback.

This file does the elementary part: *survival ⇒ (DL)*, using only `m ≤ p < D`.

* `farey_DL`          : `¬(m ≤ c t ∧ D ≤ 9 c t) → c t < D`, at one Farey pair;
* `hDL_of_survival`   : the per-leaf hypothesis `hDL` of `run_fallback_bound` from
  the cited survival statement `Surv`.

The analytic input `Surv` (H1R Props 5, 6, Lemma 3 and `h0_proved` Prop. 3) stays a hypothesis.
-/

namespace DirichletDivisor
namespace Sladkey

theorem farey_m_le_p (F : Farey) : F.m ≤ F.p := min_le_left _ _

/-- At one Farey pair: not (small `m` and small `D`) forces `D > c t`. -/
theorem farey_DL (F : Farey) (ct : ℝ)
    (h : ¬ ((F.m : ℝ) ≤ ct ∧ (F.D : ℝ) ≤ 9 * ct)) : ct < (F.D : ℝ) := by
  by_contra hle
  push_neg at hle
  apply h
  have hD0 : (0 : ℝ) ≤ F.D := Nat.cast_nonneg _
  have hmD : (F.m : ℝ) ≤ F.D := by
    exact_mod_cast (farey_m_le_p F).trans F.p_lt_D.le
  exact ⟨hmD.trans hle, by linarith⟩
  

/-- (DL) from a disjunctive form of the survival statement.

For every fallback leaf, either its smaller product exceeds c*t,
or its Farey determinant parameter exceeds 9*c*t.
-/
theorem hDL_of_m_or_D_large
    (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (t c : ℝ) (ht : 0 < t) (hc : 0 < c)
    (h : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      c * t < ((nodeF (s, l)).m : ℝ) ∨
      9 * (c * t) < ((nodeF (s, l)).D : ℝ)) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      c * t < ((nodeF (s, l)).D : ℝ) := by
  intro s hs l hl
  rcases h s hs l hl with hm | hD
  · have hmd : (nodeF (s, l)).m ≤ (nodeF (s, l)).D := by
      exact (farey_m_le_p (nodeF (s, l))).trans
        (nodeF (s, l)).p_lt_D.le
    exact lt_of_lt_of_le hm (by exact_mod_cast hmd)
  · have hct : 0 < c * t := mul_pos hc ht
    linarith

/-- **(DL) from survival.**  `Surv` is `h0_proved` Prop. 3, contraposed: no fallback leaf has
both `m ≤ c t` and `D ≤ 9 c t`. -/
theorem hDL_of_survival (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ) (t c : ℝ)
    (Surv : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      ¬ (((nodeF (s, l)).m : ℝ) ≤ c * t ∧ ((nodeF (s, l)).D : ℝ) ≤ 9 * (c * t))) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), c * t < ((nodeF (s, l)).D : ℝ) :=
  fun s hs l hl => farey_DL _ _ (Surv s hs l hl)

end Sladkey
end DirichletDivisor
