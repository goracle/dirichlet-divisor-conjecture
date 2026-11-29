import DirichletDivisor.Sladkey.SizeArith

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: `hWH` from the top-level definitions of `w` and `h`

In `weighted_half_region`, for the root with `a₂ = s`, `a₁ = s + 1`:

* `x₂ = ⌊√(n/s)⌋`  (loop invariant: the previous `x₄`; for `s = 1` it is `⌊√n⌋ = ⌊√(n/1)⌋`),
* `x₄ = ⌊√(n/(s+1))⌋`,  `x₅ = x₄ + 1`,  `y₂ = ⌊n/x₂⌋`,  `y₅ = ⌊n/x₅⌋`,
* `c₂ = a₂ x₂ + y₂`,  `c₅ = a₁ x₅ + y₅`,
* `w = a₁ x₂ + y₂ − c₅`,  `h = a₂ x₅ + y₅ − c₂`.

Since `a₁ − a₂ = 1`, `w + h = x₂ − x₅`, which is `hWH`.  The values of `y₂, y₅` are irrelevant,
so they are arbitrary naturals here.  (The Python raises if `w` or `h` is negative; here that is
the hypothesis that `W`, `H` are the naturals with these integer values.)
-/

namespace DirichletDivisor
namespace Sladkey

theorem hWH_of_top (n s W H x2 y2 y5 : ℕ)
    (hx2 : x2 = Nat.sqrt (n / s))
    (hW : (W : ℤ) = ((s : ℤ) + 1) * (x2 : ℤ) + (y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (y5 : ℤ)))
    (hH : (H : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (y5 : ℤ) -
      ((s : ℤ) * (x2 : ℤ) + (y2 : ℤ))) :
    W + H + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s) := by
  rw [← hx2]
  have h : (W : ℤ) + (H : ℤ) + ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) = (x2 : ℤ) := by
    rw [hW, hH]; ring
  exact_mod_cast h

/-- **Total work upper bound**, with `hWH` replaced by the Python definitions of `w`, `h`. -/
theorem total_work_upper_final_top (n C F : ℕ) (hC : 1 ≤ C) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn0 : 0 < n) (ht : 0 < t)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hW : ∀ s ∈ rs0, (W s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (H s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeSize n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) + Ub :=
  total_work_upper_final'' n C F hC hF hF1 W H C1 C2 rs0 R hrs t c' hn hn0 ht hR0 hRt
    (fun s hs => hWH_of_top n s (W s) (H s) (X2 s) (Y2 s) (Y5 s) (hX2 s hs) (hW s hs) (hH s hs))
    hT Ub hfb

end Sladkey
end DirichletDivisor
