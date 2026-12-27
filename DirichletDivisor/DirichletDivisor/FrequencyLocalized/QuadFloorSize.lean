module

public import DirichletDivisor.FrequencyLocalized.QuadErrAff

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the accuracy-free floor coefficient

The floor coefficient `lvFloorA` of a level telescopes over its `20 N` windows, so it is at most
`K^(j+1) ‖γ‖ (xb − xa)`, independently of `N`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem pClamp_mem (u β xa xb : ℝ) (n0 : ℤ) (k : ℕ) (hx : xa ≤ xb) :
    xa ≤ pClamp u β xa xb n0 k ∧ pClamp u β xa xb n0 k ≤ xb := by
  unfold pClamp
  exact ⟨le_max_left _ _, max_le hx (min_le_left _ _)⟩

theorem lvFloorA_le (γ : ℂ) (u β K xa xb : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hx : xa ≤ xb) :
    lvFloorA γ u β K xa xb j n0 N ≤ K ^ j * K * ((xb - xa) * ‖γ‖) := by
  unfold lvFloorA kwinFloorA
  have hc : 0 ≤ K ^ j * K := by positivity
  have e : ∀ i ∈ range (20 * N), K ^ j * K * ((rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i) * ‖γ‖)
      = (K ^ j * K * ‖γ‖) * (rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i) := by
    intro i _; ring
  rw [Finset.sum_congr rfl e, ← Finset.mul_sum, Finset.sum_range_sub (fun i => rSub u β xa xb n0 i)]
  have h0 : rSub u β xa xb n0 0 = pClamp u β xa xb n0 0 := by
    unfold rSub; simp
  have hN : rSub u β xa xb n0 (20 * N) = pClamp u β xa xb n0 N := by
    unfold rSub
    have : 20 * N / 20 = N := by omega
    have h2 : 20 * N % 20 = 0 := by omega
    rw [this, h2]; simp
  rw [h0, hN]
  have a := pClamp_mem u β xa xb n0 0 hx
  have b := pClamp_mem u β xa xb n0 N hx
  have hg : 0 ≤ K ^ j * K * ‖γ‖ := by positivity
  calc K ^ j * K * ‖γ‖ * (pClamp u β xa xb n0 N - pClamp u β xa xb n0 0)
      ≤ K ^ j * K * ‖γ‖ * (xb - xa) := mul_le_mul_of_nonneg_left (by linarith [a.1, b.2]) hg
    _ = _ := by ring

theorem ktFloorA_le (t : KTd) (K xa xb : ℝ) (j : ℕ) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    ktFloorA t K xa xb j ≤ K ^ j * K * ((xb - xa) * ‖t.γ‖) := by
  unfold ktFloorA
  split_ifs with h1 h2
  · exact lvFloorA_le _ _ _ _ _ _ _ _ _ h1 hK hx
  · exact lvFloorA_le _ _ _ _ _ _ _ _ _ (by linarith) hK hx
  · exact le_rfl

/-- The floor coefficient of the whole remainder is at most `L` levels times the term sizes. -/
theorem schedFloorA_le (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (Γ : ℝ)
    (hK : 0 ≤ K) (hx : xa ≤ xb)
    (hΓ : ∀ l < L, ‖(lvTerm1 s0 n0 l).γ‖ ≤ Γ ∧ ‖(lvTerm2 s0 l).γ‖ ≤ Γ) :
    schedFloorA s0 n0 L K xa xb j ≤ L * (2 * (K ^ j * K * ((xb - xa) * Γ))) := by
  unfold schedFloorA
  have hc : 0 ≤ K ^ j * K * (xb - xa) := by
    have : 0 ≤ xb - xa := by linarith
    positivity
  calc _ ≤ ∑ _l ∈ Finset.range L, 2 * (K ^ j * K * ((xb - xa) * Γ)) := by
        apply Finset.sum_le_sum; intro l hl
        have h := hΓ l (Finset.mem_range.1 hl)
        have a := ktFloorA_le (lvTerm1 s0 n0 l) K xa xb j hK hx
        have b := ktFloorA_le (lvTerm2 s0 l) K xa xb j hK hx
        have a2 : K ^ j * K * ((xb - xa) * ‖(lvTerm1 s0 n0 l).γ‖) ≤ K ^ j * K * ((xb - xa) * Γ) := by
          have : K ^ j * K * ((xb - xa) * ‖(lvTerm1 s0 n0 l).γ‖) = K ^ j * K * (xb - xa) * ‖(lvTerm1 s0 n0 l).γ‖ := by ring
          have h2 : K ^ j * K * ((xb - xa) * Γ) = K ^ j * K * (xb - xa) * Γ := by ring
          rw [this, h2]; exact mul_le_mul_of_nonneg_left h.1 hc
        have b2 : K ^ j * K * ((xb - xa) * ‖(lvTerm2 s0 l).γ‖) ≤ K ^ j * K * ((xb - xa) * Γ) := by
          have : K ^ j * K * ((xb - xa) * ‖(lvTerm2 s0 l).γ‖) = K ^ j * K * (xb - xa) * ‖(lvTerm2 s0 l).γ‖ := by ring
          have h2 : K ^ j * K * ((xb - xa) * Γ) = K ^ j * K * (xb - xa) * Γ := by ring
          rw [this, h2]; exact mul_le_mul_of_nonneg_left h.2 hc
        linarith
    _ = _ := by simp

end ThreeTen
end DirichletDivisor
