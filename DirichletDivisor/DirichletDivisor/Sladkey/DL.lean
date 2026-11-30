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
    


/-- Small determinant implies the curvature hypothesis used by H1R. -/
theorem small_D_curvature
    (n : ℕ) (t c : ℝ) (D : ℕ)
    (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hDpos : 0 < D) (hD : (D : ℝ) ≤ 9 * c * t) :
    (D : ℝ) ≤ (2 / 5 : ℝ) *
      Real.sqrt ((n : ℝ) / (D : ℝ)) := by
  have hDposR : (0 : ℝ) < (D : ℝ) := by
    exact_mod_cast hDpos
  have hc9 : 9 * c ≤ (9 / 10000 : ℝ) := by
    nlinarith [hc_small]
  have hcoef : (9 * c) ^ 3 ≤ (4 / 25 : ℝ) := by
    calc
      (9 * c) ^ 3 ≤ (9 / 10000 : ℝ) ^ 3 :=
        pow_le_pow_left₀ (by positivity) hc9 3
      _ ≤ 4 / 25 := by norm_num
  have hcube : (D : ℝ) ^ 3 ≤ (4 / 25 : ℝ) * (n : ℝ) := by
    calc
      (D : ℝ) ^ 3 ≤ (9 * c * t) ^ 3 :=
        pow_le_pow_left₀ (Nat.cast_nonneg D) hD 3
      _ = (9 * c) ^ 3 * t ^ 3 := by ring
      _ ≤ (4 / 25 : ℝ) * t ^ 3 :=
        mul_le_mul_of_nonneg_right hcoef (by positivity)
      _ = (4 / 25 : ℝ) * (n : ℝ) := by rw [← hn]
  have hsq : ((5 / 2 : ℝ) * D) ^ 2 ≤
      (n : ℝ) / (D : ℝ) := by
    rw [le_div_iff₀ hDposR]
    nlinarith [hcube]
  by_contra hnot
  have hlt : (2 / 5 : ℝ) *
      Real.sqrt ((n : ℝ) / (D : ℝ)) < D :=
    lt_of_not_ge hnot
  have hlt' : Real.sqrt ((n : ℝ) / (D : ℝ)) <
      (5 / 2 : ℝ) * D := by
    nlinarith
  have hsq' := mul_self_lt_mul_self
    (Real.sqrt_nonneg ((n : ℝ) / (D : ℝ))) hlt'
  have hsqrt_sq :
      Real.sqrt ((n : ℝ) / (D : ℝ)) *
          Real.sqrt ((n : ℝ) / (D : ℝ)) =
        (n : ℝ) / (D : ℝ) := by
    simpa [pow_two] using
      (Real.sq_sqrt
        (show 0 ≤ (n : ℝ) / (D : ℝ) by positivity))
  nlinarith [hsq, hsqrt_sq, hsq']

/-- Farey-pair version of the small-D curvature bound. -/
theorem farey_small_D_curvature
    (n : ℕ) (t c : ℝ) (F : Farey)
    (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hp : 0 < F.p)
    (hD : (F.D : ℝ) ≤ 9 * c * t) :
    (F.D : ℝ) ≤ (2 / 5 : ℝ) *
      Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
  have hDpos : 0 < F.D :=
    lt_of_lt_of_le hp F.p_lt_D.le
  exact small_D_curvature n t c F.D ht hn hc0 hc_small hDpos hD


/-- **(DL) from survival.**  `Surv` is `h0_proved` Prop. 3, contraposed: no fallback leaf has
both `m ≤ c t` and `D ≤ 9 c t`. -/
theorem hDL_of_survival (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ) (t c : ℝ)
    (Surv : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s),
      ¬ (((nodeF (s, l)).m : ℝ) ≤ c * t ∧ ((nodeF (s, l)).D : ℝ) ≤ 9 * (c * t))) :
    ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), c * t < ((nodeF (s, l)).D : ℝ) :=
  fun s hs l hl => farey_DL _ _ (Surv s hs l hl)

end Sladkey
end DirichletDivisor
