import DirichletDivisor.Sladkey.SurvBlockRight

set_option linter.style.whitespace false

/-!
# Sladkey: where a spine ends (H2 in the form used by `lower_bound_reduction` Thm. 7)

* `stepCore_fallback_of_not_branch` : a non-terminal node (`C < w`, `C < h`) that is not a branch
  is a fallback leaf;
* `left_fallback_of_big`, `right_fallback_of_big` : a left (resp. right) child with
  `1000 · m ≤ D`, `400 ≤ D` and `n ≤ (25/4) D³` that is non-terminal is a fallback (the blocks
  `left_block_kappa`, `right_block_kappa`; `n ≤ (25/4) D³ < 14 D³`);
* `left_D_ratio`, `right_D_ratio` : along a spine with `400 · m ≤ M`, one spine step multiplies `D`
  by at most `28/25` (so the first node with `n ≤ (25/4) D³` has `D³ < (28/25)³ · 4n/25`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem stepCore_fallback_of_not_branch (n C : ℕ) (N2 : Node) (hwC : C < N2.w) (hhC : C < N2.h)
    (hnb : ¬ ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R) :
    ∃ (r : FallbackReason) (w : ℕ), stepCore n C N2 = .leaf (.fallback r) w := by
  unfold stepCore at hnb ⊢
  dsimp only at hnb ⊢
  split_ifs at hnb ⊢ <;>
    first
    | (exfalso; omega)
    | exact ⟨_, _, rfl⟩
    | exact (hnb ⟨_, _, _, rfl⟩).elim

/-- A left child that is non-terminal, with `1000 p ≤ D`, `400 ≤ D`, `n ≤ (25/4) D³` is a fallback. -/
theorem left_fallback_of_big (n C : ℕ) (N2 : Node) (hp : 0 < N2.F.p) (hq : 0 < N2.F.q)
    (hn : 0 < n) (hgw : gwOf n N2 ≤ 0) (h1000 : 1000 * N2.F.p ≤ N2.F.D)
    (h400 : 400 ≤ N2.F.D) (hbig : (n : ℝ) ≤ 25 / 4 * (N2.F.D : ℝ) ^ 3)
    (hwC : C < N2.w) (hhC : C < N2.h) :
    ∃ (r : FallbackReason) (w : ℕ), stepCore n C N2 = .leaf (.fallback r) w := by
  apply stepCore_fallback_of_not_branch n C N2 hwC hhC
  rintro ⟨w, L, R, hb⟩
  have h14 := left_block_kappa n C N2 L R w hp hq hn hgw h1000 h400 hb
  have hD : (0 : ℝ) < N2.F.D := by
    have : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
    exact_mod_cast this
  nlinarith [pow_pos hD 3]

/-- A right child (`g < ε₁ − 1`) that is non-terminal, with `1000 q ≤ D`, `400 ≤ D`,
`n ≤ (25/4) D³` is a fallback. -/
theorem right_fallback_of_big (n C : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (hq : 0 < N2.F.q) (hn : 0 < n) (hg : gOf n N2 < eps1 n N2 - 1)
    (h1000 : 1000 * N2.F.q ≤ N2.F.D) (h400 : 400 ≤ N2.F.D)
    (hbig : (n : ℝ) ≤ 25 / 4 * (N2.F.D : ℝ) ^ 3) (hwC : C < N2.w) (hhC : C < N2.h) :
    ∃ (r : FallbackReason) (w : ℕ), stepCore n C N2 = .leaf (.fallback r) w := by
  apply stepCore_fallback_of_not_branch n C N2 hwC hhC
  rintro ⟨w, L, R, hb⟩
  have h6 := right_block_kappa n C N2 L R w hI hp hq hn hg h1000 h400 hb
  linarith

/-- One left-spine step multiplies `D` by at most `28/25` once `q ≥ 400 p`. -/
theorem left_D_ratio (F : Farey) (hp : 0 < F.p) (h : 400 * F.p ≤ F.q) :
    25 * F.leftChild.D ≤ 28 * F.D := by
  rw [Farey.leftChild_D, Farey.D_eq]
  have hK := F.K_sq
  have hK1 := F.K_pos
  have hq : 0 < F.q := by omega
  have hpq : 1 ≤ F.p * F.q := Nat.mul_pos hp hq
  have h1 : 80 * F.K ^ 2 ≤ F.q ^ 2 := by
    nlinarith [Nat.mul_le_mul_right F.q h]
  by_contra h3
  push Not at h3
  have h4 : 141 * F.q < 1100 * F.K := by omega
  have h5 := Nat.mul_self_lt_mul_self h4
  nlinarith [h1, h5, pow_pos hK1 2]

/-- Mirror: one right-spine step multiplies `D` by at most `28/25` once `p ≥ 400 q`. -/
theorem right_D_ratio (F : Farey) (hq : 0 < F.q) (h : 400 * F.q ≤ F.p) :
    25 * F.rightChild.D ≤ 28 * F.D := by
  rw [Farey.rightChild_D, Farey.D_eq]
  have hK := F.K_sq
  have hK1 := F.K_pos
  have hp : 0 < F.p := by omega
  have hpq : 1 ≤ F.p * F.q := Nat.mul_pos hp hq
  have h1 : 80 * F.K ^ 2 ≤ F.p ^ 2 := by
    nlinarith [Nat.mul_le_mul_right F.p h]
  by_contra h3
  push Not at h3
  have h4 : 141 * F.p < 1100 * F.K := by omega
  have h5 := Nat.mul_self_lt_mul_self h4
  nlinarith [h1, h5, pow_pos hK1 2]

end Sladkey
end DirichletDivisor
