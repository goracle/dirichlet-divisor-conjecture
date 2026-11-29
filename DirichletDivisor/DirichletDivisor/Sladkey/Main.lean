import DirichletDivisor.Sladkey.Box
import DirichletDivisor.Sladkey.Theta

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the assembled `Θ(n^(1/3) log n)` statement for total work

`sladkey_total_theta` combines
* the **fallback lower bound** (`fallback_theta'.1`, via `coprime_gI_lower`),
* the **fallback upper bound** (`fallback_theta'.2`, via `run_fallback_bound`),
* the **total-work upper bound** `total_work_upper_final_box`
  (leaf count from the span budget; `hWH` and the radicals-real inequality are proved),

for the concrete root family `mkRoot s (W s) (H s) (C1 s) (C2 s)`, `t = n^(1/3)`, `n = t³`:

`A · t · ln n ≤ ∑_s work ≤ (1 + C) t (1 + ln c' + ln n / 3) + (7/6) U t ln n`.

**Cited inputs** (hypotheses, not proved here): (DL), (SL) for the fallback upper bound; the
`φ` / `hwork` lower-bound inputs; `TreeBox` (span law `q(w+c₁)² ≤ nK²` at every branch; implies the branch is decreasing at `t+1`); the root
data `X2, Y2, Y5, C1, C2` (the Python's `x₂, y₂, y₅, c₅, c₂`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- Roots with positive dimensions (the others have work `0`). -/
def posRoots (W H : ℕ → ℕ) (rs0 : Finset ℕ) : Finset ℕ :=
  rs0.filter (fun s => 0 < W s ∧ 0 < H s)

theorem sladkey_total_theta (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    -- root data (Python `weighted_half_region`)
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
    -- cited: span-law box invariant g_w ≤ 0 at every branch (right_chain_strips Thm 11)
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeBox n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    -- cited: (DL), (SL)
    (hDL : ∀ s ∈ posRoots W H rs0, ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
      c * t < ((nodeF (s, l)).D : ℝ))
    (hSL : ∀ s ∈ posRoots W H rs0, ∀ l ∈ fbP n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)),
      ∀ M, pathNode n C (mkRoot s (W s) (H s) (C1 s) (C2 s)) l = some M →
      (kpost l (postStrip n M) : ℝ) < mstar n (nodeF (s, l)) + 1)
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
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
  have hC1' : 1 ≤ C := by omega
  have hn0 : 0 < n := by omega
  have hrs' : ∀ s ∈ posRoots W H rs0, 1 ≤ s := fun s hs =>
    (Finset.mem_Icc.mp (hrs (Finset.mem_filter.mp hs).1)).1
  have hth := fallback_theta' n C hC (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s))
    (posRoots W H rs0) F hrs' Nn t c hn hn3 ht hc hN hNn hNn2 hDL hSL
    X hX256 c₀ κ₀ hc₀ hκ₀ hXt hXt2 φ hφ hφy hwork
  refine ⟨?_, ?_⟩
  · exact (total_work_lower n C F (fun s => mkRoot s (W s) (H s) (C1 s) (C2 s))
      (posRoots W H rs0) _ hth.1).trans
      (Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
        (fun _ _ _ => Nat.cast_nonneg _))
  · exact total_work_upper_final_box n C F hC1' hF hF1 W H C1 C2 X2 Y2 Y5 rs0 R hrs t c' hn hn0 ht
      hR0 hRt hX2 hX2pos hY2 hY5 hC1 hC2 hW hH hT _ hth.2

end Sladkey
end DirichletDivisor
