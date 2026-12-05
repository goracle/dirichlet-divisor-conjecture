import DirichletDivisor.Sladkey.SurvHexWide
import DirichletDivisor.Sladkey.MainRootWide

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor
namespace Sladkey

/--
Final total-Theta assembly with the wide root and spine window.
The witness lower bound uses kappa <= 6/25, the coefficient certified
uniformly by the wide crossing estimates.
-/
theorem sladkey_total_theta_root_surv_hex_wide
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (Nn : ℕ) (t c c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t)
    (ht4000 : 4000 ≤ t)
    (hc : 0 < c) (hc4000 : c ≤ 1 / 3700)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hcRwide : c' * t + 1 ≤ t / 10)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0,
      C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) *
          ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hX256 : 256 ≤ X)
    (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hκ₀le : κ₀ ≤ 6 / 25)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXplus : (X : ℝ) + 1 ≤ t / 3700)
    (hcov : ∀ s, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ) ∧
    (∑ s ∈ rs0, ((run n C F (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) *
          ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) +
        (7 / 6 * (4.8 / (c * Real.sqrt 7))) * t * Real.log n := by
  classical
  let root : ℕ → Node := fun s =>
    mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)
  let rs : Finset ℕ := posRoots Wv Hv rs0
  have hctx : HexCtxWide n C F root rs t X := by
    dsimp [root, rs]
    exact hexCtxWide_of_posRoots n C F hC hF Wv Hv C1 C2 X2 Y2 Y5
      rs0 R hrs t c' hn ht ht4000 hRt hcRwide
      hX2 hX2pos hY2 hY5 hC1 hC2 hW hH X hXplus hcov
  have hhexWide := hex_of_ctx_survival_wide n C F root rs t X hctx
  have hhex :
      ∀ y ∈ Vc X, ∃ x : ℕ × List Bool, x.1 ∈ rs ∧
        x.2 ∈ fbP n C F (root x.1) ∧
        (spineIdx (nodeF x)).1 = y ∧
        κ₀ * Real.sqrt t * gI y ≤ (nodeWork n C root x : ℝ) := by
    intro y hy
    obtain ⟨x, hxrs, hxfb, hidx, hwork⟩ := hhexWide y hy
    have hg : 0 ≤ gI y := by
      unfold gI
      positivity
    have hs : 0 ≤ Real.sqrt t := Real.sqrt_nonneg _
    have hcoef : κ₀ * Real.sqrt t ≤ (6 / 25 : ℝ) * Real.sqrt t :=
      mul_le_mul_of_nonneg_right hκ₀le hs
    refine ⟨x, hxrs, hxfb, hidx, ?_⟩
    exact (mul_le_mul_of_nonneg_right hcoef hg).trans hwork
  dsimp [root, rs] at hhex ⊢
  choose! φ hφ using hhex
  exact sladkey_total_theta_root_wide n C F hC hF hF1
    Wv Hv C1 C2 X2 Y2 Y5 rs0 R hrs Nn t c c'
    hn hn3 ht hc hR0 hRt ht4000 hcRwide hc4000
    hN hNn hNn2
    hX2 hX2pos hY2 hY5 hC1 hC2 hW hH
    X hX256 c₀ κ₀ hc₀ hκ₀ hXt hXt2
    φ
    (fun y hy => ⟨(hφ y hy).1, (hφ y hy).2.1⟩)
    (fun y hy => (hφ y hy).2.2.1)
    (fun y hy => (hφ y hy).2.2.2)

end Sladkey
end DirichletDivisor
