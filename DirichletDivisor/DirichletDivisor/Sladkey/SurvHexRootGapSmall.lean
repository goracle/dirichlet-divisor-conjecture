import DirichletDivisor.Sladkey.SurvHexRootBounds
import DirichletDivisor.Sladkey.SurvHexRootGap

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor
namespace Sladkey

/--
The small-index square-root separation and floor bounds imply the exact
integer gap required for positive root dimensions.
-/
theorem rootGap_of_small
    (n s : ℕ) (t : ℝ) (X2 Y2 Y5 : ℕ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hX2 : X2 = Nat.sqrt (n / s))
    (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1)) :
    (s : ℤ) * ((X2 : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) <
        (Y5 : ℤ) - (Y2 : ℤ) ∧
      (Y5 : ℤ) - (Y2 : ℤ) <
        ((s : ℤ) + 1) * ((X2 : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) := by
  have hBounds := rootFloorBounds_of_small n s t hn ht hs hsSmall
  let x5 : ℕ := Nat.sqrt (n / (s + 1)) + 1
  have hx5 : 0 < x5 := by
    dsimp [x5]
    exact Nat.succ_pos _
  have hx5x2 : x5 < X2 := by
    simpa [x5, hX2] using hBounds.2.2.1
  have hSqLo : s * X2 * X2 ≤ n := by
    simpa [hX2] using hBounds.1
  have hSqHi : n < (s + 1) * x5 * x5 := by
    simpa [x5, Nat.mul_assoc] using hBounds.2.1
  have hDom : X2 < s * (X2 - x5) * (X2 - x5) := by
    simpa [x5, hX2, Nat.mul_assoc] using hBounds.2.2.2
  have hGap := rootGap_of_floor_dominance n s X2 x5 Y2 Y5
    (by omega) hx5 hx5x2 hY2 hY5 hSqLo hSqHi hDom
  simpa [x5, Nat.cast_add] using hGap

/--
Construct the positive-root coverage predicate from a full initial segment
of `rs0` and the concrete small-index root formulas.
-/
theorem hexCov_of_small
    (n X : ℕ) (t : ℝ)
    (Wv Hv X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ)
    (hRange : ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ rs0)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0 := by
  have hGap : ∀ s : ℕ, 1 ≤ s → s ≤ X →
      (s : ℤ) * ((X2 s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) <
          (Y5 s : ℤ) - (Y2 s : ℤ) ∧
      (Y5 s : ℤ) - (Y2 s : ℤ) <
          ((s : ℤ) + 1) * ((X2 s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) := by
    intro s hs1 hsX
    have hsrs : s ∈ rs0 := hRange s hs1 hsX
    have hsR : (s : ℝ) ≤ (X : ℝ) := by exact_mod_cast hsX
    have hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t := hsR.trans hXsmall
    exact rootGap_of_small n s t (X2 s) (Y2 s) (Y5 s) hn ht hs1 hsSmall
      (hX2 s hsrs) (hY2 s hsrs) (hY5 s hsrs)
  exact hexCov_of_rootGap n X Wv Hv X2 Y2 Y5 rs0 hRange hW hH hGap

/--
A convenient version of `hexCov_of_small` when initial-segment coverage is
provided as `Icc 1 R ⊆ rs0`.
-/
theorem hexCov_of_fullIcc
    (n X R : ℕ) (t : ℝ)
    (Wv Hv X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ)
    (hXR : X ≤ R) (hfull : Finset.Icc 1 R ⊆ rs0)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0 := by
  exact hexCov_of_small n X t Wv Hv X2 Y2 Y5 rs0
    (rootRange_of_fullIcc X R rs0 hXR hfull)
    hn ht hX2 hY2 hY5 hW hH hXsmall



/-- The root-gap lemma in the wider s ≤ t/3700 window. -/
theorem rootGap_of_small_wide
    (n s : ℕ) (t : ℝ) (X2 Y2 Y5 : ℕ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ t / 3700)
    (hX2 : X2 = Nat.sqrt (n / s))
    (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1)) :
    (s : ℤ) * ((X2 : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) <
        (Y5 : ℤ) - (Y2 : ℤ) ∧
      (Y5 : ℤ) - (Y2 : ℤ) <
        ((s : ℤ) + 1) * ((X2 : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) := by
  have hBounds := rootFloorBounds_of_small_wide n s t hn ht hs hsSmall
  let x5 : ℕ := Nat.sqrt (n / (s + 1)) + 1
  have hx5 : 0 < x5 := by
    dsimp [x5]
    exact Nat.succ_pos _
  have hx5x2 : x5 < X2 := by
    simpa [x5, hX2] using hBounds.2.2.1
  have hSqLo : s * X2 * X2 ≤ n := by
    simpa [hX2] using hBounds.1
  have hSqHi : n < (s + 1) * x5 * x5 := by
    simpa [x5, Nat.mul_assoc] using hBounds.2.1
  have hDom : X2 < s * (X2 - x5) * (X2 - x5) := by
    simpa [x5, hX2, Nat.mul_assoc] using hBounds.2.2.2
  have hGap := rootGap_of_floor_dominance n s X2 x5 Y2 Y5
    (by omega) hx5 hx5x2 hY2 hY5 hSqLo hSqHi hDom
  simpa [x5, Nat.cast_add] using hGap

/-- Positive-root coverage for the wide small-index range. -/
theorem hexCov_of_small_wide
    (n X : ℕ) (t : ℝ)
    (Wv Hv X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ)
    (hRange : ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ rs0)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) *
          ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hXsmall : (X : ℝ) ≤ t / 3700) :
    ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0 := by
  have hGap : ∀ s : ℕ, 1 ≤ s → s ≤ X →
      (s : ℤ) * ((X2 s : ℤ) -
        ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) <
          (Y5 s : ℤ) - (Y2 s : ℤ) ∧
      (Y5 s : ℤ) - (Y2 s : ℤ) <
        ((s : ℤ) + 1) * ((X2 s : ℤ) -
          ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) := by
    intro s hs1 hsX
    have hsrs : s ∈ rs0 := hRange s hs1 hsX
    have hsR : (s : ℝ) ≤ (X : ℝ) := by exact_mod_cast hsX
    have hsSmall : (s : ℝ) ≤ t / 3700 := hsR.trans hXsmall
    exact rootGap_of_small_wide n s t (X2 s) (Y2 s) (Y5 s)
      hn ht hs1 hsSmall (hX2 s hsrs) (hY2 s hsrs) (hY5 s hsrs)
  exact hexCov_of_rootGap n X Wv Hv X2 Y2 Y5 rs0 hRange hW hH hGap

/--
Positive-root coverage for a wide small-index interval when the actual root
family contains the full emitted prefix Icc 1 R.
-/
theorem hexCov_of_fullIcc_wide
    (n X R : ℕ) (t : ℝ)
    (Wv Hv X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ)
    (hXR : X ≤ R) (hfull : Finset.Icc 1 R ⊆ rs0)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) *
          ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hXsmall : (X : ℝ) ≤ t / 3700) :
    ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0 := by
  exact hexCov_of_small_wide n X t Wv Hv X2 Y2 Y5 rs0
    (rootRange_of_fullIcc X R rs0 hXR hfull)
    hn ht hX2 hY2 hY5 hW hH hXsmall

end Sladkey
end DirichletDivisor
