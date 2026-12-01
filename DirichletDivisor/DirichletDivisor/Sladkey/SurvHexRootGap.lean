import DirichletDivisor.Sladkey.SurvHexFinal

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: isolate the exact integer gap needed for positive roots

For a root index `s`, write

`d = X2 s - (sqrt (n/(s+1)) + 1)` and `e = Y5 s - Y2 s`.

The defining formulas give

`W s = (s+1) d - e`,   `H s = e - s d`.

Thus the two strict inequalities `s*d < e < (s+1)*d` are exactly the
positivity needed for `s ∈ posRoots W H rs0`.  This file packages that
algebra and separates it from the finite-set coverage statement.
-/

namespace DirichletDivisor
namespace Sladkey

/-- A full initial segment of root indices supplies the range part of `hcov`. -/
theorem rootRange_of_fullIcc (X R : ℕ) (rs0 : Finset ℕ)
    (hXR : X ≤ R) (hfull : Finset.Icc 1 R ⊆ rs0) :
    ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ rs0 := by
  intro s hs1 hsX
  apply hfull
  exact Finset.mem_Icc.mpr ⟨hs1, hsX.trans hXR⟩

/-- The strict floor-gap inequalities imply both root dimensions are positive. -/
theorem mem_posRoots_of_rootGap
    (n : ℕ) (Wv Hv X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (s : ℕ)
    (hs : s ∈ rs0)
    (hW : (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hGap :
      (s : ℤ) * ((X2 s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) <
          (Y5 s : ℤ) - (Y2 s : ℤ) ∧
      (Y5 s : ℤ) - (Y2 s : ℤ) <
          ((s : ℤ) + 1) * ((X2 s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1))) :
    s ∈ posRoots Wv Hv rs0 := by
  let x5 : ℤ := (Nat.sqrt (n / (s + 1)) : ℤ) + 1
  let d : ℤ := (X2 s : ℤ) - x5
  let e : ℤ := (Y5 s : ℤ) - (Y2 s : ℤ)
  have hGapLo : (s : ℤ) * d < e := by
    simpa [d, e, x5] using hGap.1
  have hGapHi : e < ((s : ℤ) + 1) * d := by
    simpa [d, e, x5] using hGap.2
  have hWposZ : (0 : ℤ) < (Wv s : ℤ) := by
    rw [hW]
    calc
      (0 : ℤ) < ((s : ℤ) + 1) * d - e := sub_pos.mpr hGapHi
      _ = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)) := by
        dsimp [d, e, x5]
        ring
  have hHposZ : (0 : ℤ) < (Hv s : ℤ) := by
    rw [hH]
    calc
      (0 : ℤ) < e - (s : ℤ) * d := sub_pos.mpr hGapLo
      _ = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
          ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)) := by
        dsimp [d, e, x5]
        ring
  have hWpos : 0 < Wv s := by exact_mod_cast hWposZ
  have hHpos : 0 < Hv s := by exact_mod_cast hHposZ
  exact Finset.mem_filter.mpr ⟨hs, hWpos, hHpos⟩

/--
Construct `hcov` from (i) initial-segment coverage by `rs0` and (ii) the exact
strict integer gap.  The remaining arithmetic task is isolated in `hGap`.
-/
theorem hexCov_of_rootGap
    (n X : ℕ) (Wv Hv X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ)
    (hRange : ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ rs0)
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hGap : ∀ s : ℕ, 1 ≤ s → s ≤ X →
      (s : ℤ) * ((X2 s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) <
          (Y5 s : ℤ) - (Y2 s : ℤ) ∧
      (Y5 s : ℤ) - (Y2 s : ℤ) <
          ((s : ℤ) + 1) * ((X2 s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1))) :
    ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0 := by
  intro s hs1 hsX
  have hs : s ∈ rs0 := hRange s hs1 hsX
  exact mem_posRoots_of_rootGap n Wv Hv X2 Y2 Y5 rs0 s hs
    (hW s hs) (hH s hs) (hGap s hs1 hsX)

end Sladkey
end DirichletDivisor
