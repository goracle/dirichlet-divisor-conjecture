import DirichletDivisor.Sladkey.SurvHexFinal
import DirichletDivisor.Sladkey.SurvHexRootGapSmall

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: remove the explicit positive-root coverage hypothesis for an interval root family

The top-level loop starts with root index `1` and increments the index by one after
successfully emitting each root.  When the root family is represented by the full
interval `Icc 1 R`, the set-theoretic part of coverage is therefore immediate.
The remaining positivity statement is discharged by `hexCov_of_fullIcc`, using
the already-proved small-index floor-gap chain.

This is a wrapper around `sladkey_total_theta_root_surv_hex`; no survival, branch,
spine, or total-work argument is repeated here.
-/

namespace DirichletDivisor
namespace Sladkey

/--
Final theorem for the canonical contiguous family of top-level roots
`1, 2, ..., R`.  In contrast to `sladkey_total_theta_root_surv_hex`, this
version does not take `hcov`: it derives positive-root coverage from the
adjacent-floor gap and the interval identity.  The hypothesis `hXR` records
that the lower-bound index range lies inside the emitted root range.
-/
theorem sladkey_total_theta_root_surv_hex_Icc
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ) (R : ℕ)
    (Nn : ℕ) (t c c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t)
    (hc : 0 < c) (hc4 : c ≤ 1 / 10000)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (ht6 : 6 ≤ t) (hcR : c' * t + 1 ≤ t / 10000)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hX2 : ∀ s ∈ Finset.Icc 1 R, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ Finset.Icc 1 R, 0 < X2 s)
    (hY2 : ∀ s ∈ Finset.Icc 1 R, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ Finset.Icc 1 R,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ Finset.Icc 1 R,
      C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ Finset.Icc 1 R, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ Finset.Icc 1 R, (Wv s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ Finset.Icc 1 R, (Hv s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hX256 : 256 ≤ X) (hXR : X ≤ R)
    (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hκ₀le : κ₀ ≤ 3 / 10)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ 9 / 10000000 * t) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ Finset.Icc 1 R,
          ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ Finset.Icc 1 R,
        ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) *
          ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (4.8 / (c * Real.sqrt 7))) * t * Real.log n := by
  let rs0 : Finset ℕ := Finset.Icc 1 R
  have hrs : rs0 ⊆ Finset.Icc 1 R := by
    intro s hs
    simpa [rs0] using hs
  have hfull : Finset.Icc 1 R ⊆ rs0 := by
    intro s hs
    simpa [rs0] using hs
  have hcov : ∀ s : ℕ, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0 := by
    exact hexCov_of_fullIcc n X R t Wv Hv X2 Y2 Y5 rs0 hXR hfull hn ht
      (by intro s hs; exact hX2 s (by simpa [rs0] using hs))
      (by intro s hs; exact hY2 s (by simpa [rs0] using hs))
      (by intro s hs; exact hY5 s (by simpa [rs0] using hs))
      (by intro s hs; exact hW s (by simpa [rs0] using hs))
      (by intro s hs; exact hH s (by simpa [rs0] using hs))
      hXsmall
  simpa [rs0] using
    (sladkey_total_theta_root_surv_hex n C F hC hF hF1
      Wv Hv C1 C2 X2 Y2 Y5 rs0 R hrs Nn t c c'
      hn hn3 ht hc hc4 hR0 hRt ht6 hcR hN hNn hNn2
      (by intro s hs; exact hX2 s (by simpa [rs0] using hs))
      (by intro s hs; exact hX2pos s (by simpa [rs0] using hs))
      (by intro s hs; exact hY2 s (by simpa [rs0] using hs))
      (by intro s hs; exact hY5 s (by simpa [rs0] using hs))
      (by intro s hs; exact hC1 s (by simpa [rs0] using hs))
      (by intro s hs; exact hC2 s (by simpa [rs0] using hs))
      (by intro s hs; exact hW s (by simpa [rs0] using hs))
      (by intro s hs; exact hH s (by simpa [rs0] using hs))
      X hX256 c₀ κ₀ hc₀ hκ₀ hκ₀le hXt hXt2 hXsmall hcov)

end Sladkey
end DirichletDivisor
