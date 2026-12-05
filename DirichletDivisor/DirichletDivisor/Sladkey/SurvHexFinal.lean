import DirichletDivisor.Sladkey.SurvHexAssembly

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: final theorem from positive-root coverage

This is the final assembly layer for the fallback witness construction.
It takes the explicit root-coverage statement `hcov`, builds `HexCtx` using
`hexCtx_of_posRoots`, obtains the per-vector fallback witnesses using
`hex_of_ctx`, and passes those witnesses to `sladkey_total_theta_root_surv_ex`.

No branch, spine, or lower-bound argument is reproved here.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sladkey_total_theta_root_surv_hex
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t)
    (hc : 0 < c) (hc4 : c ≤ 1 / 10000)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (ht6 : 6 ≤ t) (hcR : c' * t + 1 ≤ t / 10000)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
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
    (X : ℕ) (hX256 : 256 ≤ X)
    (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hκ₀le : κ₀ ≤ 3 / 10)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ 9 / 10000000 * t)
    (hcov : ∀ s, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (4.8 / (c * Real.sqrt 7))) * t * Real.log n := by
  let root : ℕ → Node := fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)
  let rs : Finset ℕ := posRoots Wv Hv rs0
  have hctx : HexCtx n C F root rs t X := by
    dsimp [root, rs]
    exact hexCtx_of_posRoots n C F hC hF Wv Hv C1 C2 X2 Y2 Y5 rs0 R hrs
      t c' hn ht ht6 hRt hcR hX2 hX2pos hY2 hY5 hC1 hC2 hW hH X hXt2 hXsmall hcov
  have hhex : ∀ y ∈ Vc X, ∃ x : ℕ × List Bool, x.1 ∈ rs ∧
      x.2 ∈ fbP n C F (root x.1) ∧ (spineIdx (nodeF x)).1 = y ∧
      κ₀ * Real.sqrt t * gI y ≤ (nodeWork n C root x : ℝ) := by
    exact hex_of_ctx n C F root rs t X hctx κ₀ hκ₀le
  dsimp [root, rs] at hhex ⊢
  exact sladkey_total_theta_root_surv_ex n C F hC hF hF1 Wv Hv C1 C2 X2 Y2 Y5 rs0 R hrs
    Nn t c c' hn hn3 ht hc hc4 hR0 hRt ht6 hcR hN hNn hNn2 hX2 hX2pos hY2 hY5 hC1 hC2 hW hH
    X hX256 c₀ κ₀ hc₀ hκ₀ hXt hXt2 hhex

end Sladkey
end DirichletDivisor
