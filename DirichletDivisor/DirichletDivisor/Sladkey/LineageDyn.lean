module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sladkey: the right-lineage dynamics for `g_w`  (right_chain_strips Theorem 10, left start)

Pure real sequences (no `Node`).  Along a right lineage `N₀, N₁, …, N_M` (`N₀` a left child):

* `g j = g_w(N_j)`, `μ j = μ_w(N_j)`, `ε j = ε₂(N_j)`, `f j` = "the row strip fires at `N_j`",
  `k j = K_j/(2q) = k 0 + j`, `X = (n/q³)^{1/4}`, `Rf e = r_q(e)/(2q)`;
* (Lemma 3 + Lemma 2)  `ε_{j+1} = ε_j + [f_j]`,  `g_{j+1} = g_j + ε_{j+1} − 1`,
  `μ_{j+1} = μ_j + [f_j](Rf(ε_j) − k_j) − 1`;
* (Remark 4)  `g_j ≤ 0 → (f_j ↔ μ_j ≤ 0)`;
* (Lemma 9)   `k_j ≤ 0.1613 X` for `1 ≤ j ≤ M`;
* start data  `g₀ ∈ (−1, 0]`, `μ₀ ≥ g₀ + X√e₀ − e₀`  (Cor. 7), `e₀ ≤ 1.1`.

`lineage_gw_le` : `g_j ≤ 0` for all `j ≤ M`.  Cases A/B/C of the note are the three branches of
one induction: invariant `A(j)` = no strip yet (`g_j = g₀ + j(e₀−1)`, `μ_j = μ₀ − j > −1`), or
`B(j)` = strip at `j₁` (`g_j = g₀ + j e₀ − j₁`, `μ_j > −1 + Rf(e₀) − k_j`).
The only start-data input not derived here is `hGA` (Case A with `e₀ ≥ 1`, from Cor. 6).
-/

namespace DirichletDivisor
namespace Sladkey

/-- Case B/C bound: a strip at `j₁` (`μ₀ ≤ j₁`) and `j₁ < j ≤ 0.1613 X` give `g₀ + j e₀ − j₁ ≤ 0`. -/
theorem gb_le (X s0 g0 μ0 : ℝ) (j1 j : ℕ) (hX : 5 ≤ X) (hs0 : 0 ≤ s0) (hs1 : s0 < 1)
    (hg0le : g0 ≤ 0) (hg0gt : -1 < g0) (hμ0 : g0 + X * s0 - s0 ^ 2 ≤ μ0) (hf : μ0 ≤ j1)
    (hj1 : j1 < j) (hjL : (j : ℝ) ≤ 1613 / 10000 * X) : g0 + j * s0 ^ 2 - j1 ≤ 0 := by
  have hjs : (j : ℝ) * s0 ^ 2 ≤ 1613 / 10000 * X * s0 ^ 2 :=
    mul_le_mul_of_nonneg_right hjL (sq_nonneg s0)
  have hfin : 1613 / 10000 * X * s0 ^ 2 = 1613 / 10000 * (X * s0) * s0 := by ring
  have hs2 : s0 ^ 2 ≤ s0 := by nlinarith
  rcases Nat.eq_zero_or_pos j1 with h0 | hpos
  · subst h0
    simp only [Nat.cast_zero] at hf ⊢
    have h1 : s0 * (X - 1) ≤ -g0 := by nlinarith
    have h2 : 4 * s0 ≤ -g0 := by nlinarith
    have hXs : X * s0 ≤ 5 / 4 * (-g0) := by nlinarith
    have hprod : (X * s0) * s0 ≤ (5 / 4 * (-g0)) * ((-g0) / 4) :=
      mul_le_mul hXs (by linarith) hs0 (by linarith)
    have hd : (-g0) * (-g0) ≤ -g0 := by nlinarith
    nlinarith [hjs, hfin, hprod, hd]
  · have hj1R : (1 : ℝ) ≤ j1 := by exact_mod_cast hpos
    have hj1j : (j1 : ℝ) + 1 ≤ j := by exact_mod_cast hj1
    have hXs : X * s0 < j1 + 2 := by nlinarith
    have hs : s0 < 3613 / 10000 := by
      by_contra hcon
      push_neg at hcon
      nlinarith [mul_le_mul_of_nonneg_left hcon (by linarith : (0 : ℝ) ≤ X)]
    have hprod : (X * s0) * s0 ≤ (j1 + 2) * (3613 / 10000) :=
      mul_le_mul hXs.le hs.le hs0 (by linarith)
    nlinarith [hjs, hfin, hprod]

theorem lineage_gw_le (X e0 s0 g0 μ0 : ℝ) (M : ℕ) (g μ ε k : ℕ → ℝ) (f : ℕ → Prop)
    (Rf : ℝ → ℝ)
    (hX : 5 ≤ X) (hs0 : 0 ≤ s0) (he0 : e0 = s0 ^ 2) (he0le : e0 ≤ 11 / 10)
    (hg0 : g 0 = g0) (hμ00 : μ 0 = μ0) (hε0 : ε 0 = e0)
    (hg0le : g0 ≤ 0) (hg0gt : -1 < g0) (hμ0 : g0 + X * s0 - s0 ^ 2 ≤ μ0)
    (hGA : 1 ≤ e0 → ∀ j : ℕ, (j : ℝ) ≤ 1613 / 10000 * X → g0 + j * (e0 - 1) ≤ 0)
    (hRf : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e)
    (hk : ∀ j : ℕ, k j = k 0 + j) (hk0 : 0 ≤ k 0)
    (hsurv : ∀ j : ℕ, 1 ≤ j → j ≤ M → k j ≤ 1613 / 10000 * X)
    (hfire : ∀ j, j < M → g j ≤ 0 → (f j ↔ μ j ≤ 0))
    (hεf : ∀ j, j < M → f j → ε (j + 1) = ε j + 1)
    (hεn : ∀ j, j < M → ¬ f j → ε (j + 1) = ε j)
    (hg : ∀ j, j < M → g (j + 1) = g j + ε (j + 1) - 1)
    (hμf : ∀ j, j < M → f j → μ (j + 1) = μ j + (Rf (ε j) - k j) - 1)
    (hμn : ∀ j, j < M → ¬ f j → μ (j + 1) = μ j - 1) :
    ∀ j, j ≤ M → g j ≤ 0 := by
  have hs02 : s0 ≤ 21 / 20 := by nlinarith
  have hsX : s0 ≤ X := by linarith
  have hXs0 : 0 ≤ X * s0 - s0 ^ 2 := by nlinarith [mul_nonneg hs0 (sub_nonneg.2 hsX)]
  have key : ∀ j, j ≤ M → g j ≤ 0 ∧
      (((∀ i, i < j → ¬ f i) ∧ ε j = e0 ∧ g j = g0 + j * (e0 - 1) ∧ μ j = μ0 - j ∧ -1 < μ j) ∨
       ∃ j1 : ℕ, j1 < j ∧ μ0 ≤ j1 ∧ e0 < 1 ∧ ε j = e0 + 1 ∧ g j = g0 + j * e0 - j1 ∧
          -1 + Rf e0 - k j < μ j) := by
    intro j
    induction j with
    | zero =>
      intro _
      refine ⟨by rw [hg0]; exact hg0le, Or.inl ⟨fun i hi => absurd hi (by omega), hε0, ?_, ?_, ?_⟩⟩
      · rw [hg0]; simp
      · rw [hμ00]; simp
      · rw [hμ00]; linarith
    | succ j ih =>
      intro hjM
      have hj : j < M := by omega
      obtain ⟨hgj, hcase⟩ := ih (by omega)
      have hjL : ((j + 1 : ℕ) : ℝ) ≤ 1613 / 10000 * X := by
        have h1 := hsurv (j + 1) (by omega) hjM
        have h2 := hk (j + 1)
        push_cast at h2 ⊢
        linarith
      push_cast at hjL
      rcases hcase with ⟨hnof, hεj, hgjeq, hμjeq, hμj1⟩ | ⟨j1, hj1, hμ0j1, he1, hεj, hgjeq, hμj1⟩
      · by_cases hfj : f j
        · have hμle : μ j ≤ 0 := (hfire j hj hgj).1 hfj
          have he1 : e0 < 1 := by
            by_contra hcon
            push_neg at hcon
            have hs1 : 1 ≤ s0 := by
              by_contra h; push_neg at h; nlinarith
            have h3 : X ≤ X * s0 := by nlinarith
            rw [hμjeq] at hμle
            nlinarith
          have hs1 : s0 < 1 := by
            by_contra h; push_neg at h; nlinarith
          have hε1 := hεf j hj hfj
          have hμ1 := hμf j hj hfj
          have hg1 := hg j hj
          have hk1 : k (j + 1) = k 0 + j + 1 := by rw [hk (j + 1)]; push_cast; ring
          have hkj := hk j
          refine ⟨?_, Or.inr ⟨j, by omega, by rw [hμjeq] at hμle; linarith, he1, ?_, ?_, ?_⟩⟩
          · have := gb_le X s0 g0 μ0 j (j + 1) hX hs0 hs1 hg0le hg0gt hμ0
              (by rw [hμjeq] at hμle; linarith) (by omega) (by exact_mod_cast hjL)
            have e : g (j + 1) = g0 + ((j + 1 : ℕ) : ℝ) * s0 ^ 2 - j := by
              rw [hg1, hε1, hgjeq, hεj, he0]; push_cast; ring
            rw [e]; exact this
          · rw [hε1, hεj]
          · rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
          · rw [hμ1, hεj]; push_cast; linarith
        · have hε1 := hεn j hj hfj
          have hμ1 := hμn j hj hfj
          have hg1 := hg j hj
          have hμpos : 0 < μ j := by
            by_contra h; push_neg at h
            exact hfj ((hfire j hj hgj).2 h)
          have hgeq : g (j + 1) = g0 + ((j + 1 : ℕ) : ℝ) * (e0 - 1) := by
            rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
          refine ⟨?_, Or.inl ⟨?_, by rw [hε1, hεj], hgeq, ?_, ?_⟩⟩
          · rw [hgeq]
            by_cases h1 : e0 ≤ 1
            · have : ((j + 1 : ℕ) : ℝ) * (e0 - 1) ≤ 0 :=
                mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg _) (by linarith)
              linarith
            · push_neg at h1
              exact hGA h1.le _ (by exact_mod_cast hjL)
          · intro i hi
            rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | h
            · exact hnof i h
            · rw [h]; exact hfj
          · rw [hμ1, hμjeq]; push_cast; ring
          · rw [hμ1]; linarith
      · have hjpos : 1 ≤ j := by omega
        have hkjL := hsurv j hjpos (by omega)
        have hR := hRf e0 (by rw [he0]; positivity) he1.le
        have hμpos : 0 < μ j := by linarith
        have hfj : ¬ f j := fun h => by linarith [(hfire j hj hgj).1 h]
        have hε1 := hεn j hj hfj
        have hμ1 := hμn j hj hfj
        have hg1 := hg j hj
        have hk1 : k (j + 1) = k 0 + j + 1 := by rw [hk (j + 1)]; push_cast; ring
        have hkj := hk j
        have hs1 : s0 < 1 := by
          by_contra h; push_neg at h; nlinarith
        have hgeq : g (j + 1) = g0 + ((j + 1 : ℕ) : ℝ) * e0 - j1 := by
          rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
        refine ⟨?_, Or.inr ⟨j1, by omega, hμ0j1, he1, by rw [hε1, hεj], hgeq, ?_⟩⟩
        · rw [hgeq, he0]
          exact gb_le X s0 g0 μ0 j1 (j + 1) hX hs0 hs1 hg0le hg0gt hμ0 hμ0j1 (by omega)
            (by exact_mod_cast hjL)
        · rw [hμ1]; linarith
  exact fun j hj => (key j hj).1

end Sladkey
end DirichletDivisor
