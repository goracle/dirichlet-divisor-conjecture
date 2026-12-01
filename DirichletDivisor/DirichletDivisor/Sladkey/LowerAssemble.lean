import DirichletDivisor.Sladkey.SurvFinal

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the lower-bound inputs `φ`, `hφ`, `hφy`, `hwork` collapsed to one per-vector existence

`sladkey_total_theta_root_surv_ex` is `sladkey_total_theta_root_surv` with the four lower-bound
hypotheses `φ`, `hφ`, `hφy`, `hwork` replaced by the single statement `hex`: every primitive
`y ∈ Vc X` has a fallback node `x` of the real tree (root in `posRoots`, path in `fbP`) on its
spine (`spineIdx (nodeF x)).1 = y`) with work `≥ κ₀ √t · gI y`.  The choice of `φ` is `choose!`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sladkey_total_theta_root_surv_ex (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c) (hc4 : c ≤ 1 / 10000)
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
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hX256 : 256 ≤ X) (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hex : ∀ y ∈ Vc X, ∃ x : ℕ × List Bool, x.1 ∈ posRoots Wv Hv rs0 ∧
      x.2 ∈ fbP n C F (mkRoot x.1 (Wv x.1) (Hv x.1) (C1 x.1) (C2 x.1)) ∧
      (spineIdx (nodeF x)).1 = y ∧ κ₀ * Real.sqrt t * gI y ≤
        (nodeWork n C (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)) x : ℝ))
    :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
  classical
  choose! φ hφ using hex
  exact sladkey_total_theta_root_surv n C F hC hF hF1 Wv Hv C1 C2 X2 Y2 Y5 rs0 R hrs Nn t c c' hn
    hn3 ht hc hc4 hR0 hRt ht6 hcR hN hNn hNn2 hX2 hX2pos hY2 hY5 hC1 hC2 hW hH X hX256 c₀ κ₀ hc₀
    hκ₀ hXt hXt2 φ (fun y hy => ⟨(hφ y hy).1, (hφ y hy).2.1⟩) (fun y hy => (hφ y hy).2.2.1)
    (fun y hy => (hφ y hy).2.2.2)

end Sladkey
end DirichletDivisor
