import DirichletDivisor.FrequencyLocalized.ExpSumEvaluator

/-!
# WP9(iii): grid size of the degree-`S` table

The set of grid index vectors `(m_1,…,m_S)` with `|m_s| ≤ R_s` has `∏_s (2 R_s + 1)` elements; with
`R_s = ⌈B_s/w_s + 1/2⌉`, `w_s = 1/(8 S N^s)` (and `w_1 = 2^{-T}`) this is the paper's `N^{O(S²)}`-type
grid count that multiplies the per-point FFT cost.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem grid_vec_card (S : ℕ) (R : ℕ → ℕ) :
    ∃ G : Finset (ℕ → ℤ), G.card ≤ ∏ s ∈ Finset.Icc 1 S, (2 * R s + 1) ∧
      ∀ m : ℕ → ℤ, (∀ s ∈ Finset.Icc 1 S, |m s| ≤ (R s : ℤ)) →
        ∃ m' ∈ G, ∀ s ∈ Finset.Icc 1 S, m' s = m s := by
  classical
  let P : Finset (∀ s ∈ Finset.Icc 1 S, ℤ) :=
    Finset.pi (Finset.Icc 1 S) (fun s => Finset.Icc (-(R s : ℤ)) (R s))
  let e : (∀ s ∈ Finset.Icc 1 S, ℤ) → (ℕ → ℤ) := fun f s =>
    if h : s ∈ Finset.Icc 1 S then f s h else 0
  refine ⟨P.image e, ?_, ?_⟩
  · refine Finset.card_image_le.trans ?_
    rw [Finset.card_pi]
    refine Finset.prod_le_prod' fun s _ => ?_
    simp [Int.card_Icc]
    omega
  · intro m hm
    refine ⟨e (fun s _ => m s), Finset.mem_image.2 ⟨fun s _ => m s, ?_, rfl⟩, fun s hs => ?_⟩
    · rw [Finset.mem_pi]
      intro s hs
      rw [Finset.mem_Icc]
      have := abs_le.1 (hm s hs)
      exact ⟨this.1, this.2⟩
    · show (if h : s ∈ Finset.Icc 1 S then m s else 0) = m s
      rw [dif_pos hs]

end ThreeTen
end DirichletDivisor
