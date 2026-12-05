import DirichletDivisor.Sladkey.Main
import DirichletDivisor.Sladkey.SpanLaw
import DirichletDivisor.Sladkey.TreeSpan3Root

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: `Θ(n^(1/3) log n)` with the span-law inputs proved

`sladkey_total_theta_root` is `sladkey_total_theta` with the cited hypotheses `hT` (`TreeBox`)
and `hSL` removed: both now come from `treeSpan_root` (`TreeSpan3Root`) via
`treeBox_of_treeSpan` and `hSL_one`.  The price is two size hypotheses on the root range:
`6 ≤ t` and `c' t + 1 ≤ t / 10⁴`, giving `s + 1 ≤ t/10⁴` for every root `s ≤ R`.
Still cited: (DL), the `φ`/`hwork` lower-bound inputs.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sladkey_total_theta_root (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (ht6 : 6 ≤ t) (hcR : c' * t + 1 ≤ t / 10000)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0, C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (W s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (H s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    -- cited: (DL)
    (hDL : ∀ s ∈ posRoots W H rs0, ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
      c * t < ((nodeF (s, l)).D : ℝ))
    -- cited: lower-bound inputs
    (X : ℕ) (hX256 : 256 ≤ X) (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool)
    (hφ : ∀ y ∈ Vc X, (φ y).1 ∈ posRoots W H rs0 ∧
      (φ y).2 ∈ fbP n C F (mkRoot (φ y).1 (W (φ y).1) (H (φ y).1) (C1 (φ y).1) (C2 (φ y).1)))
    (hφy : ∀ y ∈ Vc X, (spineIdx (nodeF (φ y))).1 = y)
    (hwork : ∀ y ∈ Vc X, κ₀ * Real.sqrt t * gI y ≤
      (nodeWork n C (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s)) (φ y) : ℝ)) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (4.8 / (c * Real.sqrt 7))) * t * Real.log n := by
  have hn0 : 0 < n := by omega
  -- size facts for a root `s ≤ R`
  have hst : ∀ s ∈ rs0, (s : ℝ) + 1 ≤ t / 10000 := by
    intro s hs
    have h1 : s ≤ R := (Finset.mem_Icc.mp (hrs hs)).2
    have h2 : (s : ℝ) ≤ R := by exact_mod_cast h1
    linarith
  have hn6 : ∀ s ∈ rs0, 1000000 ≤ n := by
    intro s hs
    have h1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs)).1
    have h2 : (1 : ℝ) ≤ s := by exact_mod_cast h1
    have h3 := hst s hs
    have h4 : (20000 : ℝ) ≤ t := by linarith
    have h5 : (20000 : ℝ) ^ 3 ≤ t ^ 3 := pow_le_pow_left₀ (by norm_num) h4 3
    have h6 : (1000000 : ℝ) ≤ n := by rw [hn]; norm_num at h5; linarith
    exact_mod_cast h6
  have hRD : ∀ s ∈ posRoots W H rs0,
      RootData n (mkRoot s (W s) (H s) (C1 s) (C2 s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have h1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs0)).1
    have h2 : (1 : ℝ) ≤ s := by exact_mod_cast h1
    have h3 := hst s hs0
    have h5 : (s : ℝ) * s * (s + 1) ≤ (n : ℝ) := by
      have ha : (s : ℝ) * s * (s + 1) ≤ ((s : ℝ) + 1) ^ 3 := by nlinarith
      have hb : ((s : ℝ) + 1) ^ 3 ≤ (t / 10000) ^ 3 :=
        pow_le_pow_left₀ (by positivity) h3 3
      have hc3 : (t / 10000) ^ 3 ≤ t ^ 3 :=
        pow_le_pow_left₀ (by positivity) (by linarith) 3
      rw [hn]; linarith
    refine ⟨s, W s, H s, C1 s, C2 s, Y5 s, X2 s, Y2 s, t, h1, ht6, hn, h3, hX2 s hs0,
      hX2pos s hs0, hY2 s hs0, hY5 s hs0, hC1 s hs0, hC2 s hs0, hW s hs0, hH s hs0, hW0, hH0,
      ?_, rfl⟩
    exact_mod_cast h5
  have hTS : ∀ s ∈ posRoots W H rs0,
      TreeSpan n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) := fun s hs =>
    treeSpan_root n C hC (hn6 s (Finset.mem_filter.mp hs).1) _ (hRD s hs) F
  have hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeBox n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) := fun s hs hw hh =>
    treeBox_of_treeSpan n C F _ (hTS s (Finset.mem_filter.mpr ⟨hs, hw, hh⟩))
  have hSL : ∀ s ∈ posRoots W H rs0, ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
      ∀ M, pathNode n C (mkRoot s (W s) (H s) (C1 s) (C2 s)) l = some M →
      (kpost l (postStrip n M) : ℝ) < mstar n (nodeF (s, l)) + 1 := by
    intro s hs
    obtain ⟨hI, -, -, hP⟩ := rootData_basic n _ (hRD s hs)
    exact hSL_one n C F hn0 s _ (mkRoot_F _ _ _ _ _) hI hP (hTS s hs)
  exact sladkey_total_theta n C F hC hF hF1 W H C1 C2 X2 Y2 Y5 rs0 R hrs Nn t c c' hn hn3 ht hc
    hR0 hRt hN hNn hNn2 hX2 hX2pos hY2 hY5 hC1 hC2 hW hH hT hDL hSL X hX256 c₀ κ₀ hc₀ hκ₀ hXt
    hXt2 φ hφ hφy hwork

end Sladkey
end DirichletDivisor
