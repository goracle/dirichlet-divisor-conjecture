import DirichletDivisor.Sladkey.LowerAssemble
import DirichletDivisor.Sladkey.SurvHex

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: assemble `HexCtx` from the existing root data and root coverage

This is an assembly layer only.  It reuses `hbr_of_roots` and the `RootData`
construction already used in `SurvFinal`; the sole additional mathematical
input is `hcov`, coverage of every index in `[1, X]` by the positive roots.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The scale assumptions force the absolute lower threshold needed by `HexCtx`. -/
theorem hex_scale_thresholds (n X : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    800 ≤ t ∧ 1000000 ≤ n := by
  have hX0 : 0 ≤ (X : ℝ) := Nat.cast_nonneg X
  have hsq : (X : ℝ) ^ 2 ≤ ((9 : ℝ) / 10000000 * t) ^ 2 := by
    calc
      (X : ℝ) ^ 2 = (X : ℝ) * X := by ring
      _ ≤ (9 / 10000000 * t) * (9 / 10000000 * t) :=
        mul_self_le_mul_self hX0 hXsmall
      _ = (9 / 10000000 * t) ^ 2 := by ring
  have hkey : t ≤ ((9 : ℝ) / 10000000) ^ 2 * t ^ 2 := by
    calc
      t ≤ (X : ℝ) ^ 2 := hXt2
      _ ≤ ((9 : ℝ) / 10000000 * t) ^ 2 := hsq
      _ = ((9 : ℝ) / 10000000) ^ 2 * t ^ 2 := by ring
  have ht800 : 800 ≤ t := by
    by_contra hnot
    have htlt : t < 800 := lt_of_not_ge hnot
    have hsmall : ((9 : ℝ) / 10000000) ^ 2 * t < 1 := by
      calc
        ((9 : ℝ) / 10000000) ^ 2 * t ≤ ((9 : ℝ) / 10000000) ^ 2 * 800 :=
          mul_le_mul_of_nonneg_left htlt.le (sq_nonneg _)
        _ < 1 := by norm_num
    have hprod : ((9 : ℝ) / 10000000) ^ 2 * t ^ 2 < t := by
      have hmul := mul_lt_mul_of_pos_right hsmall ht
      nlinarith [hmul]
    linarith
  have h800cube : (800 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht800 3
  have hnR : (1000000 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    nlinarith [h800cube]
  exact ⟨ht800, by exact_mod_cast hnR⟩

/--
Build the exact `HexCtx` needed by `hex_of_ctx` for the concrete Sladkey roots.

`hcov` is deliberately exposed: it is the root-extension/coverage statement
proved in the accompanying `cuberoot` argument.  The branch condition is not
an additional assumption; it is discharged by `hbr_of_roots`.
-/
theorem hexCtx_of_posRoots
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht6 : 6 ≤ t)
    (hRt : (R : ℝ) ≤ c' * t) (hcR : c' * t + 1 ≤ t / 10000)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0, C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hcov : ∀ s, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0) :
    HexCtx n C F (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))
      (posRoots Wv Hv rs0) t X := by
  classical
  obtain ⟨ht800, hn6⟩ := hex_scale_thresholds n X t hn ht hXt2 hXsmall
  have hst : ∀ s ∈ rs0, (s : ℝ) + 1 ≤ t / 10000 := by
    intro s hs
    have hsR : s ≤ R := (Finset.mem_Icc.mp (hrs hs)).2
    have hsR' : (s : ℝ) ≤ (R : ℝ) := by exact_mod_cast hsR
    have hR' : (R : ℝ) + 1 ≤ t / 10000 := by linarith
    linarith
  have hRD : ∀ s ∈ posRoots Wv Hv rs0,
      RootData n (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have h1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs0)).1
    have h1R : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast h1
    have h3 := hst s hs0
    have h5 : (s : ℝ) * s * (s + 1) ≤ (n : ℝ) := by
      have ha : (s : ℝ) * s * (s + 1) ≤ ((s : ℝ) + 1) ^ 3 := by nlinarith
      have hb : ((s : ℝ) + 1) ^ 3 ≤ (t / 10000) ^ 3 :=
        pow_le_pow_left₀ (by positivity) h3 3
      have hc3 : (t / 10000) ^ 3 ≤ t ^ 3 :=
        pow_le_pow_left₀ (by positivity) (by linarith) 3
      rw [hn]
      linarith
    refine ⟨s, Wv s, Hv s, C1 s, C2 s, Y5 s, X2 s, Y2 s, t, h1, ht6, hn, h3,
      hX2 s hs0, hX2pos s hs0, hY2 s hs0, hY5 s hs0, hC1 s hs0, hC2 s hs0,
      hW s hs0, hH s hs0, hW0, hH0, ?_, rfl⟩
    exact_mod_cast h5
  have hroot : ∀ s, (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)).F = rootS s := by
    intro s
    exact mkRoot_F s (Wv s) (Hv s) (C1 s) (C2 s)
  have hn6rs : ∀ s ∈ posRoots Wv Hv rs0, 1000000 ≤ n := by
    intro s hs
    exact hn6
  have hc0 : (0 : ℝ) ≤ (9 : ℝ) / 10000000 := by norm_num
  have hc : (9 : ℝ) / 10000000 ≤ 1 / 10000 := by norm_num
  have hbrAll := hbr_of_roots n C hC
    (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))
    (posRoots Wv Hv rs0) hn6rs hRD t (9 / 10000000) ht hn hc0 hc
  refine ⟨hC, hF, hroot, hRD, hn, ht800, hn6, hXsmall, hcov, ?_⟩
  intro s hs l M hpath hsmall
  exact hbrAll s hs l M hpath (by simpa [SmallQ] using hsmall)

end Sladkey
end DirichletDivisor
