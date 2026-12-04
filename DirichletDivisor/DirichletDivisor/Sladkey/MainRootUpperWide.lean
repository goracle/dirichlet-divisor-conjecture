import DirichletDivisor.Sladkey.Main
import DirichletDivisor.Sladkey.Fold
import DirichletDivisor.Sladkey.Box
import DirichletDivisor.Sladkey.SpanLaw
import DirichletDivisor.Sladkey.TreeSpan3RootWide

set_option linter.style.whitespace false

open Finset

/-!
# Wide-root upper bound for Sladkey total work

Unlike MainRootWide's two-sided theorem, this module only proves the upper
bound. It needs the cited determinant lower bound (DL) on fallback leaves,
but does not need the lower-bound injection phi or hwork estimates.

The root-start / tree-span part is supplied by RootDataWide. The fallback
work is bounded directly by run_fallback_bound. The endpoint smallness
constant c ≤ 1/10000 remains separate from the widened root cutoff.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sladkey_total_work_upper_root_wide
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (ht20000 : 20000 ≤ t) (hcRwide : c' * t + 1 ≤ t / 10)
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
    (hDL : ∀ s ∈ posRoots W H rs0,
      ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
    (∑ s ∈ rs0,
      ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) *
        ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
  have hn0 : 0 < n := by omega
  have hst : ∀ s ∈ rs0, (s : ℝ) + 1 ≤ t / 10 := by
    intro s hs
    have hsR : s ≤ R := (Finset.mem_Icc.mp (hrs hs)).2
    have hsR' : (s : ℝ) ≤ R := by exact_mod_cast hsR
    linarith

  have hRD : ∀ s ∈ posRoots W H rs0,
      RootDataWide n (mkRoot s (W s) (H s) (C1 s) (C2 s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have hs1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs0)).1
    have hst' := hst s hs0
    have hsum : ((s + 1 : ℕ) : ℝ) = (s : ℝ) + 1 := by push_cast; ring
    have hCubeR : ((s + 1 : ℕ) : ℝ) ^ 3 ≤ (n : ℝ) := by
      rw [hsum, hn]
      calc
        ((s : ℝ) + 1) ^ 3 ≤ (t / 10) ^ 3 :=
          pow_le_pow_left₀ (by positivity) hst' 3
        _ ≤ t ^ 3 :=
          pow_le_pow_left₀ (by positivity) (by linarith [ht]) 3
    have hCubeN : (s + 1) ^ 3 ≤ n := by exact_mod_cast hCubeR
    have hsle : s ≤ s + 1 := by omega
    have hsq : s * s ≤ (s + 1) * (s + 1) :=
      Nat.mul_le_mul hsle hsle
    have hsn' : s * s * (s + 1) ≤ (s + 1) ^ 3 := by
      calc
        s * s * (s + 1) ≤ ((s + 1) * (s + 1)) * (s + 1) :=
          Nat.mul_le_mul_right (s + 1) hsq
        _ = (s + 1) ^ 3 := by ring
    have hsn : s * s * (s + 1) ≤ n := hsn'.trans hCubeN
    exact ⟨s, W s, H s, C1 s, C2 s, Y5 s, X2 s, Y2 s, t,
      hs1, (by linarith [ht20000] : 220 ≤ t), hn, hst', hX2 s hs0, hX2pos s hs0, hY2 s hs0,
      hY5 s hs0, hC1 s hs0, hC2 s hs0, hW s hs0, hH s hs0,
      hW0, hH0, hsn, rfl⟩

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
    obtain ⟨hI, -, -, hP⟩ := rootDataWide_basic n _ (hRD s hs)
    exact hSL_one n C F hn0 s _ (mkRoot_F _ _ _ _ _) hI hP (hTS s hs)

  have hhrs : ∀ s ∈ posRoots W H rs0, 1 ≤ s := by
    intro s hs
    exact (Finset.mem_Icc.mp (hrs (Finset.mem_filter.mp hs).1)).1

  let U : ℝ := 9.6 / (c * Real.sqrt 7)
  have hU : 0 ≤ U := by positivity
  have hfbRaw :
      (∑ s ∈ posRoots W H rs0,
        (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤
        U * t * (1 + Real.log n / 6) := by
    dsimp [U]
    exact run_fallback_bound n C hC
      (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s))
      (posRoots W H rs0) F hhrs Nn t c hn ht hc hN hNn hNn2 hDL hSL

  have hlog : 1 ≤ Real.log n := by
    have h3 : (3 : ℝ) ≤ n := by exact_mod_cast hn3
    have he : Real.exp 1 ≤ 3 := by
      have hx := Real.exp_one_lt_d9
      linarith
    calc
      (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log n := Real.log_le_log (Real.exp_pos 1) (he.trans h3)

  have hfb :
      (∑ s ∈ posRoots W H rs0,
        (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤
        (7 / 6 * U) * t * Real.log n := by
    have hUt : 0 ≤ U * t := mul_nonneg hU ht.le
    have hL : 0 ≤ Real.log n - 1 := by linarith
    have hprod := mul_nonneg hUt hL
    nlinarith [hfbRaw, hprod]

  have hCpos : 1 ≤ C := by omega
  exact total_work_upper_final_box n C F hCpos hF hF1 W H C1 C2 X2 Y2 Y5
    rs0 R hrs t c' hn hn0 ht hR0 hRt
    hX2 hX2pos hY2 hY5 hC1 hC2 hW hH hT
    ((7 / 6 * U) * t * Real.log n) hfb

end Sladkey
end DirichletDivisor
