import DirichletDivisor.Sladkey.Main
import DirichletDivisor.Sladkey.SpanLaw
import DirichletDivisor.Sladkey.TreeSpan3RootWide
import DirichletDivisor.Sladkey.SurvFinalSurvivalWide

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: wide-root assembly with the t/4000 survival certificate

This is the wide-root counterpart of `MainRoot.sladkey_total_theta_root`.
It derives `(DL)` from the t/4000 survival route rather than taking it as an
input. The separate `RootDataWide` / `treeSpan_root_wide` chain controls the
root range by `c' * t + 1 ≤ t / 10`; `t ≥ 4000` supplies the survival and
wide lineage-start hypotheses. The original wide and narrow interfaces remain untouched.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sladkey_total_theta_root_wide
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (ht4000 : 4000 ≤ t) (hcRwide : c' * t + 1 ≤ t / 10)
    (hc4000 : c ≤ 1 / 3700)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0, C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (W s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (H s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    -- cited: lower-bound inputs
    (X : ℕ) (hX256 : 256 ≤ X) (c₀ κ₀ : ℝ)
    (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool)
    (hφ : ∀ y ∈ Vc X,
      (φ y).1 ∈ posRoots W H rs0 ∧
      (φ y).2 ∈ fbP n C F
        (mkRoot (φ y).1 (W (φ y).1) (H (φ y).1) (C1 (φ y).1) (C2 (φ y).1)))
    (hφy : ∀ y ∈ Vc X, (spineIdx (nodeF (φ y))).1 = y)
    (hwork : ∀ y ∈ Vc X,
      κ₀ * Real.sqrt t * gI y ≤
        (nodeWork n C
          (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s)) (φ y) : ℝ)) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
      ∑ s ∈ rs0,
        ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ rs0,
      ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) *
        ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
  have hn0 : 0 < n := by omega

  -- Every root in rs0 lies in the wide head range s + 1 ≤ t/10.
  have hst : ∀ s ∈ rs0, (s : ℝ) + 1 ≤ t / 10 := by
    intro s hs
    have h1 : s ≤ R := (Finset.mem_Icc.mp (hrs hs)).2
    have h2 : (s : ℝ) ≤ R := by exact_mod_cast h1
    linarith

  -- The wide root data still includes the exact root-size hypothesis.
  have hRD : ∀ s ∈ posRoots W H rs0,
      RootDataWide n (mkRoot s (W s) (H s) (C1 s) (C2 s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have h1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs0)).1
    have h3 := hst s hs0
    have hsum : ((s + 1 : ℕ) : ℝ) = (s : ℝ) + 1 := by push_cast; ring
    have hCubeR : (((s + 1 : ℕ) : ℝ) ^ 3) ≤ (n : ℝ) := by
      rw [hsum, hn]
      calc
        ((s : ℝ) + 1) ^ 3 ≤ (t / 10) ^ 3 :=
          pow_le_pow_left₀ (by positivity) h3 3
        _ ≤ t ^ 3 :=
          pow_le_pow_left₀ (by positivity) (by linarith [ht]) 3
    have hCubeN : (s + 1) ^ 3 ≤ n := by exact_mod_cast hCubeR
    have hs_le : s ≤ s + 1 := by omega
    have hsq : s * s ≤ (s + 1) * (s + 1) :=
      Nat.mul_le_mul hs_le hs_le
    have hsn' : s * s * (s + 1) ≤ (s + 1) ^ 3 := by
      calc
        s * s * (s + 1) ≤ ((s + 1) * (s + 1)) * (s + 1) :=
          Nat.mul_le_mul_right (s + 1) hsq
        _ = (s + 1) ^ 3 := by ring
    have hsn : s * s * (s + 1) ≤ n := le_trans hsn' hCubeN
    refine ⟨s, W s, H s, C1 s, C2 s, Y5 s, X2 s, Y2 s, t,
      h1, (by linarith [ht4000] : 220 ≤ t), hn, h3, hX2 s hs0, hX2pos s hs0, hY2 s hs0,
      hY5 s hs0, hC1 s hs0, hC2 s hs0, hW s hs0, hH s hs0,
      hW0, hH0, hsn, rfl⟩

  -- The wide survival chain proves the determinant lower bound at the
  -- same cutoff, with no separately cited (DL) hypothesis.
  have hn6s : 1000000 ≤ n := by
    have ht1000 : (1000 : ℝ) ≤ t := by linarith
    have hcube : (1000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht1000 3
    rw [← hn] at hcube
    norm_num at hcube
    have hn9 : 1000000000 ≤ n := by
      exact_mod_cast hcube
    omega
  have hDL : ∀ s ∈ posRoots W H rs0,
      ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
        c * t < ((nodeF (s, l)).D : ℝ) :=
    hDL_of_roots_survival_wide n C hC
      (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s))
      (fun s => mkRoot_F _ _ _ _ _) (posRoots W H rs0) F
      (fun _ _ => hn6s) hRD t c ht ht4000 hn (le_of_lt hc) hc4000

  -- Wide tree-span gives the same TreeBox and fallback span-law inputs.
  have hTS : ∀ s ∈ posRoots W H rs0,
      TreeSpan n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) :=
    fun s hs => treeSpan_root_wide n C hC
      (mkRoot s (W s) (H s) (C1 s) (C2 s)) (hRD s hs) F

  have hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeBox n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) :=
    fun s hs hw hh =>
      treeBox_of_treeSpan n C F _
        (hTS s (Finset.mem_filter.mpr ⟨hs, hw, hh⟩))

  have hSL :
      ∀ s ∈ posRoots W H rs0,
        ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
          ∀ M, pathNode n C (mkRoot s (W s) (H s) (C1 s) (C2 s)) l = some M →
            (kpost l (postStrip n M) : ℝ) < mstar n (nodeF (s, l)) + 1 := by
    intro s hs
    obtain ⟨hI, -, -, hP⟩ :=
      rootDataWide_basic n _ (hRD s hs)
    exact hSL_one n C F hn0 s _
      (mkRoot_F _ _ _ _ _) hI hP (hTS s hs)

  exact sladkey_total_theta n C F hC hF hF1 W H C1 C2 X2 Y2 Y5 rs0 R hrs
    Nn t c c' hn hn3 ht hc hR0 hRt hN hNn hNn2 hX2 hX2pos hY2 hY5
    hC1 hC2 hW hH hT hDL hSL X hX256 c₀ κ₀ hc₀ hκ₀ hXt hXt2 φ
    hφ hφy hwork

end Sladkey
end DirichletDivisor
