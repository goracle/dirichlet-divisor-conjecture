import DirichletDivisor.Sladkey.SurvLam
import DirichletDivisor.Sladkey.Prop6Right

set_option linter.style.whitespace false

/-!
# Sladkey: the `j`-witness for `stepCore_branch_left` / `stepCore_branch_right`

`stepCore_branch_left` wants `mh` with `40 j ≤ mh`, `40 < mh` and
`mh · (K + √(K²−1)) = √(n/p)`; `stepCore_branch_right` wants the mirror with `mw`, `√(n/q)`.
Both are `LBR Lemma 1(f)` once `Λ > 40` (`lam_gt_forty_small`):

* `left_jwit`  : `p ≤ q`, `2 p j ≤ K`  ⇒  `mh := √(n/p)/(K+√(K²−1))` works
  (`jbound_core` : `j Λ ≤ m_h`; `short_side_pq` and `p ≤ q` : `Λ < m_w ≤ m_h`);
* `right_jwit` : `q ≤ p`, `2 q j ≤ K`  ⇒  `mw := √(n/q)/(K+√(K²−1))` works.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_jwit (n : ℕ) (hn : 0 < n) (F : Farey) (hp : 0 < F.p) (hpq : F.p ≤ F.q)
    (hΛ : 40 < LamOf n (F.p : ℝ) (F.q : ℝ) (F.D : ℝ)) (j : ℕ) (hj : 2 * F.p * j ≤ F.K) :
    ∃ mh : ℝ, 40 * (j : ℝ) ≤ mh ∧ 40 < mh ∧
      mh * ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) = Real.sqrt ((n : ℝ) / (F.p : ℝ)) := by
  have hq : 0 < F.q := lt_of_lt_of_le hp hpq
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hKR : (0 : ℝ) < F.K := by exact_mod_cast F.K_pos
  have hK2 : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hqD : (F.q : ℝ) < (F.D : ℝ) := by exact_mod_cast F_q_lt_D F hp
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hs := short_side_pq (F.p : ℝ) (F.q : ℝ) (F.K : ℝ) (F.D : ℝ) (n : ℝ) hpR hqR hKR hK2 hqD hnR
  have hjK := jbound_core (F.p : ℝ) (F.q : ℝ) (F.K : ℝ) (F.D : ℝ) (n : ℝ) (j : ℝ) hpR hqR hKR
    hK2 hqD.le (by exact_mod_cast hj) (Nat.cast_nonneg _) hnR
  have hpq' : (F.p : ℝ) ≤ (F.q : ℝ) := by exact_mod_cast hpq
  have hsq : Real.sqrt ((n : ℝ) / (F.q : ℝ)) ≤ Real.sqrt ((n : ℝ) / (F.p : ℝ)) :=
    Real.sqrt_le_sqrt (div_le_div_of_nonneg_left hnR.le hpR hpq')
  have hden : 0 < (F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1) := by positivity
  have hmwh : Real.sqrt ((n : ℝ) / (F.q : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) ≤
      Real.sqrt ((n : ℝ) / (F.p : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) :=
    div_le_div_of_nonneg_right hsq hden.le
  unfold LamOf at hΛ
  refine ⟨Real.sqrt ((n : ℝ) / (F.p : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)),
    ?_, ?_, ?_⟩
  · have h40 := mul_le_mul_of_nonneg_left hΛ.le (Nat.cast_nonneg j : (0 : ℝ) ≤ (j : ℝ))
    linarith [h40, hjK]
  · linarith [hs, hmwh, hΛ]
  · exact div_mul_cancel₀ _ hden.ne'

theorem right_jwit (n : ℕ) (hn : 0 < n) (F : Farey) (hq : 0 < F.q) (hqp : F.q ≤ F.p)
    (hΛ : 40 < LamOf n (F.q : ℝ) (F.p : ℝ) (F.D : ℝ)) (j : ℕ) (hj : 2 * F.q * j ≤ F.K) :
    ∃ mw : ℝ, 40 * (j : ℝ) ≤ mw ∧ 40 < mw ∧
      mw * ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) = Real.sqrt ((n : ℝ) / (F.q : ℝ)) := by
  have hp : 0 < F.p := lt_of_lt_of_le hq hqp
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hKR : (0 : ℝ) < F.K := by exact_mod_cast F.K_pos
  have hK2 : (F.K : ℝ) ^ 2 = 4 * (F.q : ℝ) * (F.p : ℝ) + 1 := by
    have h : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
    rw [h]; ring
  have hpD : (F.p : ℝ) < (F.D : ℝ) := by exact_mod_cast F_p_lt_D F
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hs := short_side_pq (F.q : ℝ) (F.p : ℝ) (F.K : ℝ) (F.D : ℝ) (n : ℝ) hqR hpR hKR hK2 hpD hnR
  have hjK := jbound_core (F.q : ℝ) (F.p : ℝ) (F.K : ℝ) (F.D : ℝ) (n : ℝ) (j : ℝ) hqR hpR hKR
    hK2 hpD.le (by exact_mod_cast hj) (Nat.cast_nonneg _) hnR
  have hqp' : (F.q : ℝ) ≤ (F.p : ℝ) := by exact_mod_cast hqp
  have hsq : Real.sqrt ((n : ℝ) / (F.p : ℝ)) ≤ Real.sqrt ((n : ℝ) / (F.q : ℝ)) :=
    Real.sqrt_le_sqrt (div_le_div_of_nonneg_left hnR.le hqR hqp')
  have hden : 0 < (F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1) := by positivity
  have hmhw : Real.sqrt ((n : ℝ) / (F.p : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) ≤
      Real.sqrt ((n : ℝ) / (F.q : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) :=
    div_le_div_of_nonneg_right hsq hden.le
  unfold LamOf at hΛ
  refine ⟨Real.sqrt ((n : ℝ) / (F.q : ℝ)) / ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)),
    ?_, ?_, ?_⟩
  · have h40 := mul_le_mul_of_nonneg_left hΛ.le (Nat.cast_nonneg j : (0 : ℝ) ≤ (j : ℝ))
    linarith [h40, hjK]
  · linarith [hs, hmhw, hΛ]
  · exact div_mul_cancel₀ _ hden.ne'

end Sladkey
end DirichletDivisor
