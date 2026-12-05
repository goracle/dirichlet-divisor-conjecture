import DirichletDivisor.Sladkey.Final

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the two-sided `Θ(t · ln n)` form of `fallback_theta`

For `n ≥ 3` (so `ln n ≥ 1`), the upper bound `U·t·(1 + ln n/6)` is at most `(7/6)·U·t·ln n`,
so the fallback work is squeezed between `A · t · ln n` and `B · t · ln n` with `t = n^(1/3)`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem theta_squeeze (S t L A U : ℝ) (hL : 1 ≤ L) (hU : 0 ≤ U) (ht : 0 < t)
    (h : A * t * L ≤ S ∧ S ≤ U * t * (1 + L / 6)) :
    A * t * L ≤ S ∧ S ≤ (7 / 6 * U) * t * L := by
  refine ⟨h.1, h.2.trans ?_⟩
  have hUt : 0 ≤ U * t := mul_nonneg hU ht.le
  nlinarith [mul_le_mul_of_nonneg_left hL hUt]

theorem fallback_theta' (n C : ℕ) (hC : C = 10) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (hrs : ∀ s ∈ rs, 1 ≤ s)
    (Nn : ℕ) (t c : ℝ) (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t) (hc : 0 < c)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn) (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), c * t < ((nodeF (s, l)).D : ℝ))
    (hSL : ∀ s ∈ rs, ∀ l ∈ fbP n C F (root s), ∀ M, pathNode n C (root s) l = some M →
      (kpost l (postStrip n M) : ℝ) < mstar n (nodeF (s, l)) + 1)
    (X : ℕ) (hX256 : 256 ≤ X) (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hXt : c₀ * t ≤ (X : ℝ)) (hXt2 : t ≤ (X : ℝ) ^ 2)
    (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool)
    (hφ : ∀ y ∈ Vc X, (φ y).1 ∈ rs ∧ (φ y).2 ∈ fbP n C F (root (φ y).1))
    (hφy : ∀ y ∈ Vc X, (spineIdx (nodeF (φ y))).1 = y)
    (hwork : ∀ y ∈ Vc X, κ₀ * Real.sqrt t * gI y ≤ (nodeWork n C root (φ y) : ℝ)) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤ ∑ s ∈ rs, (runFb n C F (root s) : ℝ) ∧
    (∑ s ∈ rs, (runFb n C F (root s) : ℝ)) ≤
      (7 / 6 * (4.8 / (c * Real.sqrt 7))) * t * Real.log n := by
  have hL : (1 : ℝ) ≤ Real.log n := by
    have h3 : (3 : ℝ) ≤ n := by exact_mod_cast hn3
    have he : Real.exp 1 ≤ 3 := by
      have := Real.exp_one_lt_d9
      linarith
    calc (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log n := Real.log_le_log (Real.exp_pos 1) (he.trans h3)
  have hU : 0 ≤ 4.8 / (c * Real.sqrt 7) := by positivity
  exact theta_squeeze _ t _ _ _ hL hU ht
    (fallback_theta n C hC root rs F hrs Nn t c hn (by omega) ht hc hN hNn hNn2 hDL hSL
      X hX256 c₀ κ₀ hc₀ hκ₀ hXt hXt2 φ hφ hφy hwork)

end Sladkey
end DirichletDivisor
