import DirichletDivisor.Sladkey.LineageDyn

set_option linter.style.whitespace false

/-!
# Sladkey: the right-lineage dynamics for `g_w`, root start  (right_chain_strips Theorem 10, root start)

Same pure-real setting as `LineageDyn` (`g, μ, ε, k, f, Rf`), but the start `N₀` is a root.
With `δ = δ' ∈ [0,1]` (`s − ⌊s⌋`, `s = √(n/a₂)`) and `X = (n/q³)^{1/4} ≥ 5` the start data are

* `g₀ = ε₀ − 1 − δ`            (Prop. 8),
* `X² (ε₀ − 1) ≤ 1.002 δ²`      (from `ε₀ ≤ 1 − fr₄ + 1.002 X⁻² δ²`, `fr₄ ≥ 0`),
* `μ₀ ≥ X √ε₀ − 2 − ε₀/2`        (Prop. 8, `K/(2q) = 1 + 1/(2a₂) ≤ 3/2`, `a₂ ≥ 1`).

Cases of the note, as one induction:

* `A(j)`  : no strip yet (`ε_j = ε₀`, `g_j = g₀ + j(ε₀−1)`, `μ_j = μ₀ − j`);
* `B(j)`  : first strip at `j₁ < j`.  `j₁ ≥ 1`: `μ_j > −1 + Rf ε₀ − k_j`  (Case B);
            `j₁ = 0`: `μ_j > −2.1 + Rf ε₀ − k_j`, with `ε₀ ≤ 0.1815` and `Rf ≥ 0.66 X`  (Case C).

`lineage_gw_le_root` : `g_j ≤ 0` for all `j ≤ M`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem e_hi_root (X δ e0 : ℝ) (hX : 5 ≤ X) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (h : X ^ 2 * (e0 - 1) ≤ 1002 / 1000 * δ ^ 2) : e0 ≤ 1041 / 1000 := by
  by_contra hc
  push Not at hc
  have hX2 : 25 ≤ X ^ 2 := by nlinarith
  have hδsq : δ ^ 2 ≤ 1 := by nlinarith
  have h1 := mul_le_mul_of_nonneg_right hX2 (by linarith : (0 : ℝ) ≤ e0 - 1)
  nlinarith [h1, h, hδsq]

/-- `(j+1)(ε₀−1) ≤ δ` for `0 ≤ j ≤ 0.1613 X`. -/
theorem gA_root (X δ e0 j : ℝ) (hX : 5 ≤ X) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (h : X ^ 2 * (e0 - 1) ≤ 1002 / 1000 * δ ^ 2) (hj0 : 0 ≤ j) (hj : j ≤ 1613 / 10000 * X) :
    (j + 1) * (e0 - 1) - δ ≤ 0 := by
  by_cases he : e0 ≤ 1
  · have : (j + 1) * (e0 - 1) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
    linarith
  · push Not at he
    by_contra hc
    push Not at hc
    have hX2 : 25 ≤ X ^ 2 := by nlinarith
    have hP : 0 ≤ (j + 1) * (e0 - 1) := mul_nonneg (by linarith) (by linarith)
    have h1 : X ^ 2 * ((j + 1) * (e0 - 1)) ≤ (j + 1) * (1002 / 1000 * δ ^ 2) := by
      have := mul_le_mul_of_nonneg_left h (by linarith : (0 : ℝ) ≤ j + 1)
      nlinarith [this]
    have hδsq : δ ^ 2 ≤ δ := by nlinarith
    have h2 : (j + 1) * (1002 / 1000 * δ ^ 2) ≤ 1002 / 1000 * (1 + 1613 / 10000 * X) * δ := by
      have a1 : (j + 1) * δ ^ 2 ≤ (1 + 1613 / 10000 * X) * δ := by
        have b1 : (j + 1) * δ ^ 2 ≤ (j + 1) * δ :=
          mul_le_mul_of_nonneg_left hδsq (by linarith)
        have b2 : (j + 1) * δ ≤ (1 + 1613 / 10000 * X) * δ :=
          mul_le_mul_of_nonneg_right (by linarith) hδ0
        linarith
      nlinarith [a1]
    have hc' : δ < (j + 1) * (e0 - 1) := by linarith
    have h3 : X ^ 2 * δ ≤ X ^ 2 * ((j + 1) * (e0 - 1)) :=
      mul_le_mul_of_nonneg_left hc'.le (by positivity)
    have h4 : 0 ≤ δ * (X ^ 2 - 1002 / 1000 * (1 + 1613 / 10000 * X)) :=
      mul_nonneg hδ0 (by nlinarith)
    have h5 : X ^ 2 * ((j + 1) * (e0 - 1)) ≤ 1002 / 1000 * (1 + 1613 / 10000 * X) * δ :=
      h1.trans h2
    have h6 : X ^ 2 * δ < X ^ 2 * ((j + 1) * (e0 - 1)) := by
      have := mul_lt_mul_of_pos_left hc' (by positivity : (0 : ℝ) < X ^ 2)
      exact this
    nlinarith [h4, h5, h6]

/-- `s₀ < 1`, `μ₀ ≤ 0` ⇒ `ε₀ ≤ 0.1815` and `μ₀ > −2.1`. -/
theorem s0_small_root (X s0 μ0 : ℝ) (hX : 5 ≤ X) (hs0 : 0 ≤ s0) (hs1 : s0 < 1)
    (hμ0 : X * s0 - 2 - s0 ^ 2 / 2 ≤ μ0) (hf : μ0 ≤ 0) :
    s0 ^ 2 ≤ 363 / 2000 ∧ -21 / 10 < μ0 := by
  have h5 : 5 * s0 ≤ X * s0 := mul_le_mul_of_nonneg_right hX hs0
  have h1 : s0 ≤ 426 / 1000 := by
    by_contra h
    push Not at h
    nlinarith [mul_nonneg (sub_nonneg.2 h.le) (sub_nonneg.2 hs1.le)]
  have h2 : s0 ^ 2 ≤ 363 / 2000 :=
    calc s0 ^ 2 ≤ (426 / 1000 : ℝ) ^ 2 := pow_le_pow_left₀ hs0 h1 2
      _ ≤ 363 / 2000 := by norm_num
  refine ⟨h2, ?_⟩
  have h3 : 0 ≤ X * s0 := mul_nonneg (by linarith) hs0
  linarith

/-- Case B/C bound: first strip at `j₁` (`μ₀ ≤ j₁`), `j₁ < j ≤ 0.1613 X`. -/
theorem gb_root (X s0 δ μ0 : ℝ) (j1 j : ℕ) (_hX : 5 ≤ X) (hs0 : 0 ≤ s0) (hs1 : s0 < 1)
    (hδ : 0 ≤ δ) (hμ0 : X * s0 - 2 - s0 ^ 2 / 2 ≤ μ0) (hf : μ0 ≤ j1) (hj1 : j1 < j)
    (hjL : (j : ℝ) ≤ 1613 / 10000 * X) :
    (s0 ^ 2 - 1 - δ) + j * s0 ^ 2 - j1 ≤ 0 := by
  have hj1j : (j1 : ℝ) + 1 ≤ j := by exact_mod_cast hj1
  have hj10 : (0 : ℝ) ≤ j1 := Nat.cast_nonneg _
  have hs2 : s0 ^ 2 ≤ 1 := by nlinarith
  have hXs : X * s0 ≤ j1 + 5 / 2 := by nlinarith
  have hs : s0 ≤ 4613 / 10000 := by
    by_contra hcon
    push Not at hcon
    have := mul_lt_mul_of_pos_left hcon (by linarith : (0 : ℝ) < X)
    nlinarith
  have hjs : ((j : ℝ) + 1) * s0 ≤ 4613 / 10000 + 1613 / 10000 * (j1 + 5 / 2) := by
    have h1 : ((j : ℝ) + 1) * s0 ≤ (1 + 1613 / 10000 * X) * s0 :=
      mul_le_mul_of_nonneg_right (by linarith) hs0
    nlinarith [h1]
  have hprod : ((j : ℝ) + 1) * s0 * s0 ≤
      (4613 / 10000 + 1613 / 10000 * (j1 + 5 / 2)) * (4613 / 10000) := by
    calc ((j : ℝ) + 1) * s0 * s0 ≤ (4613 / 10000 + 1613 / 10000 * (j1 + 5 / 2)) * s0 :=
          mul_le_mul_of_nonneg_right hjs hs0
      _ ≤ (4613 / 10000 + 1613 / 10000 * (j1 + 5 / 2)) * (4613 / 10000) :=
          mul_le_mul_of_nonneg_left hs (by linarith)
  nlinarith [hprod]

theorem lineage_gw_le_root (X δ e0 s0 μ0 : ℝ) (M : ℕ) (g μ ε k : ℕ → ℝ) (f : ℕ → Prop)
    (Rf : ℝ → ℝ)
    (hX : 5 ≤ X) (hs0 : 0 ≤ s0) (he0 : e0 = s0 ^ 2) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (he0hi : X ^ 2 * (e0 - 1) ≤ 1002 / 1000 * δ ^ 2)
    (hg0 : g 0 = e0 - 1 - δ) (hμ00 : μ 0 = μ0) (hε0 : ε 0 = e0)
    (hμ0 : X * s0 - 2 - e0 / 2 ≤ μ0)
    (hRf1 : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e)
    (hRf2 : ∀ e, 0 ≤ e → e ≤ 363 / 2000 → 66 / 100 * X ≤ Rf e)
    (hk : ∀ j : ℕ, k j = k 0 + j) (hk0 : 0 ≤ k 0)
    (hsurv : ∀ j : ℕ, 1 ≤ j → j ≤ M → k j ≤ 1613 / 10000 * X)
    (hfire : ∀ j, j < M → g j ≤ 0 → (f j ↔ μ j ≤ 0))
    (hεf : ∀ j, j < M → f j → ε (j + 1) = ε j + 1)
    (hεn : ∀ j, j < M → ¬ f j → ε (j + 1) = ε j)
    (hg : ∀ j, j < M → g (j + 1) = g j + ε (j + 1) - 1)
    (hμf : ∀ j, j < M → f j → μ (j + 1) = μ j + (Rf (ε j) - k j) - 1)
    (hμn : ∀ j, j < M → ¬ f j → μ (j + 1) = μ j - 1) :
    ∀ j, j ≤ M → g j ≤ 0 := by
  have he0le : e0 ≤ 1041 / 1000 := e_hi_root X δ e0 hX hδ0 hδ1 he0hi
  have hμ0' : X * s0 - 2 - s0 ^ 2 / 2 ≤ μ0 := by rw [← he0]; exact hμ0
  have hjbound : ∀ j : ℕ, j ≤ M → (j : ℝ) ≤ 1613 / 10000 * X := by
    intro j hj
    rcases Nat.eq_zero_or_pos j with h0 | h0
    · rw [h0]; push_cast; linarith
    · have h1 := hsurv j h0 hj
      have h2 := hk j
      linarith
  have key : ∀ j, j ≤ M → g j ≤ 0 ∧
      (((∀ i, i < j → ¬ f i) ∧ ε j = e0 ∧ g j = (e0 - 1 - δ) + j * (e0 - 1) ∧
          μ j = μ0 - j ∧ (1 ≤ j → -1 < μ j)) ∨
       ∃ j1 : ℕ, j1 < j ∧ μ0 ≤ j1 ∧ e0 < 1 ∧ ε j = e0 + 1 ∧
          g j = (e0 - 1 - δ) + j * e0 - j1 ∧
          ((j1 = 0 ∧ -21 / 10 + Rf e0 - k j < μ j) ∨
           (1 ≤ j1 ∧ -1 + Rf e0 - k j < μ j))) := by
    intro j
    induction j with
    | zero =>
      intro _
      have h := gA_root X δ e0 0 hX hδ0 hδ1 he0hi le_rfl (by linarith)
      refine ⟨by rw [hg0]; linarith, Or.inl ⟨fun i hi => absurd hi (by omega), hε0, ?_, ?_, ?_⟩⟩
      · rw [hg0]; simp
      · rw [hμ00]; simp
      · intro h1; omega
    | succ j ih =>
      intro hjM
      have hj : j < M := by omega
      obtain ⟨hgj, hcase⟩ := ih (by omega)
      have hjL' : ((j + 1 : ℕ) : ℝ) ≤ 1613 / 10000 * X := hjbound (j + 1) hjM
      have hjL : (j : ℝ) + 1 ≤ 1613 / 10000 * X := by push_cast at hjL'; exact hjL'
      have hk1 : k (j + 1) = k 0 + j + 1 := by rw [hk (j + 1)]; push_cast; ring
      have hkj := hk j
      rcases hcase with ⟨hnof, hεj, hgjeq, hμjeq, hμj1⟩ |
          ⟨j1, hj1, hμ0j1, he1, hεj, hgjeq, hBc⟩
      · by_cases hfj : f j
        · have hμle : μ j ≤ 0 := (hfire j hj hgj).1 hfj
          have hjLj : (j : ℝ) ≤ 1613 / 10000 * X := hjbound j (by omega)
          have he1 : e0 < 1 := by
            by_contra hcon
            push Not at hcon
            have hs1 : 1 ≤ s0 := by
              by_contra h; push Not at h; nlinarith
            have h3 : X ≤ X * s0 := by nlinarith
            rw [hμjeq] at hμle
            linarith
          have hs1 : s0 < 1 := by
            by_contra h; push Not at h; nlinarith
          have hε1 := hεf j hj hfj
          have hμ1 := hμf j hj hfj
          have hg1 := hg j hj
          have hμ0j : μ0 ≤ j := by rw [hμjeq] at hμle; linarith
          have hgeq : g (j + 1) = (e0 - 1 - δ) + ((j + 1 : ℕ) : ℝ) * e0 - j := by
            rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
          refine ⟨?_, Or.inr ⟨j, by omega, hμ0j, he1, by rw [hε1, hεj], hgeq, ?_⟩⟩
          · rw [hgeq, he0]
            exact gb_root X s0 δ μ0 j (j + 1) hX hs0 hs1 hδ0 hμ0' hμ0j (by omega) hjL'
          · rcases Nat.eq_zero_or_pos j with h0 | h0
            · left
              refine ⟨h0, ?_⟩
              have hμ00le : μ0 ≤ 0 := by rw [h0] at hμ0j; simpa using hμ0j
              have hsm := s0_small_root X s0 μ0 hX hs0 hs1 hμ0' hμ00le
              have hj0 : (j : ℝ) = 0 := by exact_mod_cast h0
              rw [hμ1, hεj, hμjeq]
              linarith [hsm.2, hk1, hkj, hj0]
            · right
              refine ⟨h0, ?_⟩
              have hμj1' := hμj1 h0
              rw [hμ1, hεj, hk1]
              linarith
        · have hε1 := hεn j hj hfj
          have hμ1 := hμn j hj hfj
          have hg1 := hg j hj
          have hμpos : 0 < μ j := by
            by_contra h; push Not at h
            exact hfj ((hfire j hj hgj).2 h)
          have hgeq : g (j + 1) = (e0 - 1 - δ) + ((j + 1 : ℕ) : ℝ) * (e0 - 1) := by
            rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
          refine ⟨?_, Or.inl ⟨?_, by rw [hε1, hεj], hgeq, ?_, ?_⟩⟩
          · rw [hgeq]
            have := gA_root X δ e0 ((j + 1 : ℕ) : ℝ) hX hδ0 hδ1 he0hi (Nat.cast_nonneg _) hjL'
            linarith
          · intro i hi
            rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | h
            · exact hnof i h
            · rw [h]; exact hfj
          · rw [hμ1, hμjeq]; push_cast; ring
          · intro _; rw [hμ1]; linarith
      · -- first strip at `j1 < j`: no second strip
        have hjpos : 1 ≤ j := by omega
        have hkjL := hsurv j hjpos (by omega)
        have hμpos : 0 < μ j := by
          rcases hBc with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · have hμ00le : μ0 ≤ 0 := by rw [h1] at hμ0j1; simpa using hμ0j1
            have hs1 : s0 < 1 := by
              by_contra h; push Not at h; nlinarith
            have hsm := s0_small_root X s0 μ0 hX hs0 hs1 hμ0' hμ00le
            have hR := hRf2 e0 (by rw [he0]; positivity) (by rw [he0]; exact hsm.1)
            linarith
          · have hR := hRf1 e0 (by rw [he0]; positivity) he1.le
            linarith
        have hfj : ¬ f j := fun h => by linarith [(hfire j hj hgj).1 h]
        have hε1 := hεn j hj hfj
        have hμ1 := hμn j hj hfj
        have hg1 := hg j hj
        have hs1 : s0 < 1 := by
          by_contra h; push Not at h; nlinarith
        have hgeq : g (j + 1) = (e0 - 1 - δ) + ((j + 1 : ℕ) : ℝ) * e0 - j1 := by
          rw [hg1, hε1, hgjeq, hεj]; push_cast; ring
        refine ⟨?_, Or.inr ⟨j1, by omega, hμ0j1, he1, by rw [hε1, hεj], hgeq, ?_⟩⟩
        · rw [hgeq, he0]
          exact gb_root X s0 δ μ0 j1 (j + 1) hX hs0 hs1 hδ0 hμ0' hμ0j1 (by omega) hjL'
        · rcases hBc with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · left; exact ⟨h1, by rw [hμ1]; linarith⟩
          · right; exact ⟨h1, by rw [hμ1]; linarith⟩
  exact fun j hj => (key j hj).1

end Sladkey
end DirichletDivisor
