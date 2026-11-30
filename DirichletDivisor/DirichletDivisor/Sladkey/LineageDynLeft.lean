module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sladkey: the left-lineage dynamics for `g`  (span_law Theorem 3(c), height half)

Pure real sequences (no `Node`).  Along a left lineage `N₀, N₁, …, N_M` (`N₀` a right child or a
root, `N_{j+1}` the left child of `N_j`):

* `g j = g(N_j)`, `μ j = μ(N_j)`, `ε j = ε₁(N_j)`, `f j` = "the column strip fires at `N_j`",
  `k j = K_j/(2p) = k 0 + j`, `X = (n/p³)^{1/4}`, `Rf e = r(e)/(2p)`;
* (left child, Prop. 2)  `g_{j+1} = g_j + ε_{j+1} − 1`;  strip: `ε_{j+1} = ε_j + [f_j]`,
  `μ_{j+1} = μ_j + [f_j](Rf(ε_j) − k_j) − 1`;
* (Remark 4)  `g_j ≤ 0 → (f_j ↔ μ_j ≤ 0)`;
* (left-chain survival)  `k_j ≤ 0.1613 X` for `1 ≤ j ≤ M`;
* start data  `g₀ = ε₀ − 1 − θ`, `θ ∈ [0,1]`, `ε₀ − 1 ≤ 2θ²/X²` (Cor. 6, factor 2 as in `Eof_gap_le`), `μ₀ ≥ X √ε₀ − 2` (Cor. 7).

`lineage_g_le` : `g_j ≤ 0` for all `j ≤ M`.  Same three cases as in the note:
`A(j)` = no strip yet, `B(j)` = strip at `j₁` (`j₁ = 0` uses `Rf ≥ 0.66 X`, `j₁ ≥ 1` uses `Rf ≥ 0.41 X`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- After a strip at `j₁` (`X s₀ − 2 ≤ j₁`) and `j₁ < j ≤ 0.1613 X`: `(1+j) s₀² ≤ 1 + j₁ + θ`. -/
theorem gb_le_h (X s0 θ : ℝ) (j1 j : ℕ) (hX : 5 ≤ X) (hs0 : 0 ≤ s0) (hθ : 0 ≤ θ)
    (hf : X * s0 - 2 ≤ j1) (hj1 : j1 < j) (hjL : (j : ℝ) ≤ 1613 / 10000 * X) :
    (1 + (j : ℝ)) * s0 ^ 2 - (1 + (j1 : ℝ)) - θ ≤ 0 := by
  have ha : (0 : ℝ) ≤ j1 := Nat.cast_nonneg _
  have hj1R : (j1 : ℝ) + 1 ≤ j := by exact_mod_cast hj1
  have hXpos : 0 < X := by linarith
  have hXs : X * s0 ≤ (j1 : ℝ) + 2 := by linarith
  have hs3 : s0 ≤ 3613 / 10000 := by
    by_contra hcon
    push Not at hcon
    have := mul_lt_mul_of_pos_left hcon hXpos
    linarith
  have h5 : 5 * s0 ≤ (j1 : ℝ) + 2 := by
    have := mul_nonneg (sub_nonneg.2 hX) hs0
    nlinarith
  have h1 : (j : ℝ) * s0 ^ 2 ≤ 1613 / 10000 * X * s0 ^ 2 :=
    mul_le_mul_of_nonneg_right hjL (sq_nonneg s0)
  have h2 : (X * s0) * s0 ≤ ((j1 : ℝ) + 2) * (3613 / 10000) :=
    mul_le_mul hXs hs3 hs0 (by linarith)
  have h3 : s0 ^ 2 ≤ 3613 / 10000 * s0 := by nlinarith
  nlinarith [h1, h2, h3, h5, ha, hθ]

theorem lineage_g_le (X θ e0 s0 μ0 : ℝ) (M : ℕ) (g μ ε k : ℕ → ℝ) (f : ℕ → Prop)
    (Rf : ℝ → ℝ)
    (hX : 5 ≤ X) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hs0 : 0 ≤ s0) (he0 : e0 = s0 ^ 2)
    (hκ : e0 ≤ 1 + 2 * θ ^ 2 / X ^ 2)
    (hg0 : g 0 = e0 - 1 - θ) (hμ00 : μ 0 = μ0) (hε0 : ε 0 = e0)
    (hμ0 : X * s0 - 2 ≤ μ0)
    (hRf1 : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e)
    (hRf2 : ∀ e, 0 ≤ e → e ≤ 4 / 25 → 66 / 100 * X ≤ Rf e)
    (hk : ∀ j : ℕ, k j = k 0 + j) (hk0 : 0 ≤ k 0)
    (hsurv : ∀ j : ℕ, 1 ≤ j → j ≤ M → k j ≤ 1613 / 10000 * X)
    (hfire : ∀ j, j < M → g j ≤ 0 → (f j ↔ μ j ≤ 0))
    (hεf : ∀ j, j < M → f j → ε (j + 1) = ε j + 1)
    (hεn : ∀ j, j < M → ¬ f j → ε (j + 1) = ε j)
    (hg : ∀ j, j < M → g (j + 1) = g j + ε (j + 1) - 1)
    (hμf : ∀ j, j < M → f j → μ (j + 1) = μ j + (Rf (ε j) - k j) - 1)
    (hμn : ∀ j, j < M → ¬ f j → μ (j + 1) = μ j - 1) :
    ∀ j, j ≤ M → g j ≤ 0 := by
  have hXpos : 0 < X := by linarith
  have hθsq : θ ^ 2 ≤ θ := by nlinarith
  have hA : ∀ i : ℕ, (i : ℝ) ≤ 1613 / 10000 * X → (1 + (i : ℝ)) * (e0 - 1) ≤ θ := by
    intro i hi
    rcases le_or_gt e0 1 with h | h
    · have : (1 + (i : ℝ)) * (e0 - 1) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
      linarith
    · have hX2 : X ≤ X ^ 2 := by nlinarith
      have hiX : 2 * (1 + (i : ℝ)) ≤ X ^ 2 := by linarith
      have hκ2 : e0 - 1 ≤ 2 * θ ^ 2 / X ^ 2 := by linarith
      calc (1 + (i : ℝ)) * (e0 - 1) ≤ (1 + (i : ℝ)) * (2 * θ ^ 2 / X ^ 2) :=
            mul_le_mul_of_nonneg_left hκ2 (by positivity)
        _ = (2 * (1 + (i : ℝ)) * θ ^ 2) / X ^ 2 := by ring
        _ ≤ θ := by
            rw [div_le_iff₀ (pow_pos hXpos 2)]
            have h1 := mul_le_mul_of_nonneg_right hiX (sq_nonneg θ)
            have h2 := mul_le_mul_of_nonneg_left hθsq (sq_nonneg X)
            nlinarith [h1, h2]
  have hg00 : g 0 ≤ 0 := by
    have := hA 0 (by rw [Nat.cast_zero]; linarith)
    rw [Nat.cast_zero] at this
    rw [hg0]
    linarith
  have key : ∀ j, j ≤ M → g j ≤ 0 ∧
      (((∀ i, i < j → ¬ f i) ∧ ε j = e0 ∧ g j = e0 - 1 - θ + (j : ℝ) * (e0 - 1) ∧
          μ j = μ0 - j ∧ (1 ≤ j → -1 < μ j)) ∨
       ∃ j1 : ℕ, j1 < j ∧ μ0 ≤ j1 ∧ e0 < 1 ∧ ε j = e0 + 1 ∧
          g j = e0 - 1 - θ + (j : ℝ) * e0 - j1 ∧
          (-1 + 41 / 100 * X - k j < μ j ∨ (-2 + 66 / 100 * X - k j ≤ μ j ∧ j1 = 0))) := by
    intro j
    induction j with
    | zero =>
      intro _
      refine ⟨hg00, Or.inl ⟨fun i hi => absurd hi (by omega), hε0, ?_, ?_, fun h => absurd h (by omega)⟩⟩
      · rw [hg0]; simp
      · rw [hμ00]; simp
    | succ j ih =>
      intro hjM
      have hj : j < M := by omega
      obtain ⟨hgj, hcase⟩ := ih (by omega)
      have hjL : ((j + 1 : ℕ) : ℝ) ≤ 1613 / 10000 * X := by
        have h1 := hsurv (j + 1) (by omega) hjM
        have h2 := hk (j + 1)
        push_cast at h2 ⊢
        linarith
      have hkk : k (j + 1) = k j + 1 := by
        rw [hk (j + 1), hk j]; push_cast; ring
      rcases hcase with ⟨hnof, hεj, hgjeq, hμjeq, hμj1⟩ |
        ⟨j1, hj1, hμ0j1, he1, hεj, hgjeq, hμcase⟩
      · by_cases hfj : f j
        · have hμle : μ j ≤ 0 := (hfire j hj hgj).1 hfj
          have hμ0j : μ0 ≤ (j : ℝ) := by rw [hμjeq] at hμle; linarith
          have hXsj : X * s0 - 2 ≤ (j : ℝ) := by linarith
          have hjLj : (j : ℝ) ≤ 1613 / 10000 * X := by
            rcases Nat.eq_zero_or_pos j with h0 | hpos
            · have : (j : ℝ) = 0 := by rw [h0]; simp
              rw [this]; linarith
            · have h1 := hsurv j hpos (by omega)
              have h2 := hk j
              linarith
          have hs1 : s0 < 1 := by
            by_contra h
            push Not at h
            have h3 : X ≤ X * s0 := by nlinarith
            linarith
          have he1 : e0 < 1 := by rw [he0]; nlinarith
          have hε1 := hεf j hj hfj
          have hμ1 := hμf j hj hfj
          have hg1 := hg j hj
          have hμ1' : μ (j + 1) = μ j + (Rf e0 - k j) - 1 := by rw [hμ1, hεj]
          have hgeqB : g (j + 1) = e0 - 1 - θ + ((j + 1 : ℕ) : ℝ) * e0 - j := by
            rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
          have hR1 := hRf1 e0 (by rw [he0]; positivity) he1.le
          refine ⟨?_, Or.inr ⟨j, by omega, hμ0j, he1, by rw [hε1, hεj], hgeqB, ?_⟩⟩
          · rw [hgeqB, he0]
            have := gb_le_h X s0 θ j (j + 1) hX hs0 hθ0 hXsj (by omega) hjL
            push_cast at this ⊢
            linarith
          · rcases Nat.eq_zero_or_pos j with h0 | hjpos
            · right
              have hj0R : (j : ℝ) = 0 := by rw [h0]; simp
              have hXs0 : 0 ≤ X * s0 := mul_nonneg hXpos.le hs0
              have hs2 : s0 ≤ 2 / 5 := by
                have := mul_nonneg (sub_nonneg.2 hX) hs0
                nlinarith
              have he2 : e0 ≤ 4 / 25 := by rw [he0]; nlinarith
              have hR2 := hRf2 e0 (by rw [he0]; positivity) he2
              refine ⟨?_, h0⟩
              linarith
            · left
              have := hμj1 hjpos
              linarith
        · have hε1 := hεn j hj hfj
          have hμ1 := hμn j hj hfj
          have hg1 := hg j hj
          have hμpos : 0 < μ j := by
            by_contra h
            push Not at h
            exact hfj ((hfire j hj hgj).2 h)
          have hgeq : g (j + 1) = e0 - 1 - θ + ((j + 1 : ℕ) : ℝ) * (e0 - 1) := by
            rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
          refine ⟨?_, Or.inl ⟨?_, by rw [hε1, hεj], hgeq, ?_, ?_⟩⟩
          · rw [hgeq]
            have := hA (j + 1) hjL
            push_cast at this ⊢
            linarith
          · intro i hi
            rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | h
            · exact hnof i h
            · rw [h]; exact hfj
          · rw [hμ1, hμjeq]; push_cast; ring
          · intro _
            rw [hμ1]; linarith
      · have hjpos : 1 ≤ j := by omega
        have hkjL := hsurv j hjpos (by omega)
        have hμpos : 0 < μ j := by
          rcases hμcase with h1 | ⟨h1, -⟩
          · linarith
          · linarith
        have hfj : ¬ f j := fun h => by linarith [(hfire j hj hgj).1 h]
        have hε1 := hεn j hj hfj
        have hμ1 := hμn j hj hfj
        have hg1 := hg j hj
        have hgeq : g (j + 1) = e0 - 1 - θ + ((j + 1 : ℕ) : ℝ) * e0 - j1 := by
          rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
        refine ⟨?_, Or.inr ⟨j1, by omega, hμ0j1, he1, by rw [hε1, hεj], hgeq, ?_⟩⟩
        · rw [hgeq, he0]
          have := gb_le_h X s0 θ j1 (j + 1) hX hs0 hθ0 (by linarith) (by omega) hjL
          push_cast at this ⊢
          linarith
        · rcases hμcase with h1 | ⟨h1, h2⟩
          · left; linarith
          · right; exact ⟨by linarith, h2⟩
  exact fun j hj => (key j hj).1

end Sladkey
end DirichletDivisor
