import DirichletDivisor.Sladkey.Fold
import DirichletDivisor.Sladkey.Lower
import DirichletDivisor.Sladkey.Coprime
import DirichletDivisor.Sladkey.WeightedTopRunBridge

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: fallback work is `Θ(n^(1/3) · log n)` (cited-input form)

With `t = n^(1/3)` and `S = ∑_{s ∈ rs} runFb`:

* upper: `S ≤ 9.6/(c√7) · t · (1 + ln n / 6)`   (from `run_fallback_bound`, hypotheses (DL), (SL));
* lower: `S ≥ κ₀ √c₀ / 96 · t · ln n`             (from `run_fallback_lower'` and `coprime_gI_lower`),
  where `X = ⌊c₀ t⌋`-type size `X` satisfies `c₀ t ≤ X`, `t ≤ X²`, and every primitive `y ∈ Vc X`
  carries a fallback `φ y` with work `≥ κ₀ √t · (ab)^(-1/2)` (cited: `lower_bound_reduction`
  Thm 7, `h0_proved`, `right_block`, `h1_removed`).

Nothing here is unconditional: (DL), (SL) and the `φ`/`hwork` inputs are hypotheses.
-/

namespace DirichletDivisor
namespace Sladkey

theorem fallback_theta (n C : ℕ) (hC : C = 10) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (hrs : ∀ s ∈ rs, 1 ≤ s)
    (Nn : ℕ) (t c : ℝ) (hn : (n : ℝ) = t ^ 3) (hn1 : 1 ≤ n) (ht : 0 < t) (hc : 0 < c)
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
    κ₀ * Real.sqrt c₀ / 96 * t * Real.log n ≤ ∑ s ∈ rs, (runFb n C F (root s) : ℝ) ∧
    (∑ s ∈ rs, (runFb n C F (root s) : ℝ)) ≤
      9.6 / (c * Real.sqrt 7) * t * (1 + Real.log n / 6) := by
  refine ⟨?_, run_fallback_bound n C hC root rs F hrs Nn t c hn ht hc hN hNn hNn2 hDL hSL⟩
  have h := run_fallback_lower' n C root rs F (Vc X) φ hφ hφy (κ₀ * Real.sqrt t)
    (mul_nonneg hκ₀ (Real.sqrt_nonneg _)) hwork (1 / 16) (X : ℝ) (coprime_gI_lower X hX256)
  have hXpos : (0 : ℝ) < X := by
    have : (256 : ℝ) ≤ X := by exact_mod_cast hX256
    linarith
  have hs : Real.sqrt c₀ * Real.sqrt t ≤ Real.sqrt X := by
    rw [← Real.sqrt_mul hc₀.le]
    exact Real.sqrt_le_sqrt hXt
  have h1 : Real.log (n : ℝ) = 3 * Real.log t := by
    rw [hn, Real.log_pow]; norm_num
  have h2 : Real.log t ≤ 2 * Real.log X := by
    have := Real.log_le_log ht hXt2
    rw [Real.log_pow] at this
    push_cast at this
    linarith
  have hlogX : Real.log (n : ℝ) / 6 ≤ Real.log X := by linarith
  have hlogn0 : 0 ≤ Real.log (n : ℝ) := Real.log_nonneg (by exact_mod_cast hn1)
  have key : κ₀ * Real.sqrt c₀ / 96 * t * Real.log n =
      (κ₀ * (1 / 16) * (Real.sqrt c₀ * Real.sqrt t) * Real.sqrt t) * (Real.log n / 6) := by
    have hss := Real.mul_self_sqrt ht.le
    calc κ₀ * Real.sqrt c₀ / 96 * t * Real.log n
        = κ₀ * Real.sqrt c₀ / 96 * (Real.sqrt t * Real.sqrt t) * Real.log n := by rw [hss]
      _ = _ := by ring
  have hfirst : κ₀ * (1 / 16) * (Real.sqrt c₀ * Real.sqrt t) * Real.sqrt t ≤
      κ₀ * (1 / 16) * Real.sqrt X * Real.sqrt t := by
    gcongr
  calc κ₀ * Real.sqrt c₀ / 96 * t * Real.log n
      = (κ₀ * (1 / 16) * (Real.sqrt c₀ * Real.sqrt t) * Real.sqrt t) * (Real.log n / 6) := key
    _ ≤ (κ₀ * (1 / 16) * Real.sqrt X * Real.sqrt t) * Real.log X :=
        mul_le_mul hfirst hlogX (by positivity) (by positivity)
    _ = κ₀ * Real.sqrt t * (1 / 16 * Real.sqrt X * Real.log X) := by ring
    _ ≤ _ := h

end Sladkey
end DirichletDivisor
