import DirichletDivisor.Sladkey.Fold

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: lower bound for fallback work, from the spine injection

Each primitive spine vector `y = ⟨b, a⟩` that carries a fallback leaf `φ y` of the real tree
contributes that leaf's work; distinct vectors give distinct leaves (`spineIdx` is a function of
the node).  So `∑_y L y ≤ ∑ fallback work` whenever `L y ≤ work (φ y)`.

Cited inputs (hypotheses): the existence of `φ` with `work(φ y) ≥ K / √(ab)`
(`lower_bound_reduction` Thm 7 with `h0_proved`, `right_block`, `h1_removed`), and the counting
estimate `∑_{primitive (a,b), ab ≤ X} (ab)^(-1/2) ≥ c₁ √X ln X` (proved separately).
-/

namespace DirichletDivisor
namespace Sladkey

theorem lower_sum (S : Finset (ℕ × List Bool)) (V : Finset (Σ _ : ℕ, ℕ))
    (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool) (hφS : ∀ y ∈ V, φ y ∈ S)
    (hφy : ∀ y ∈ V, (spineIdx (nodeF (φ y))).1 = y)
    (work : ℕ × List Bool → ℕ) (L : (Σ _ : ℕ, ℕ) → ℝ)
    (hL : ∀ y ∈ V, L y ≤ (work (φ y) : ℝ)) :
    ∑ y ∈ V, L y ≤ ∑ x ∈ S, (work x : ℝ) := by
  have inj : Set.InjOn φ (V : Set (Σ _ : ℕ, ℕ)) := by
    intro y hy z hz h
    have hy' : y ∈ V := hy
    have hz' : z ∈ V := hz
    rw [← hφy y hy', ← hφy z hz', h]
  calc ∑ y ∈ V, L y ≤ ∑ y ∈ V, (work (φ y) : ℝ) := Finset.sum_le_sum hL
    _ = ∑ x ∈ V.image φ, (work x : ℝ) := (Finset.sum_image (f := fun x => (work x : ℝ)) inj).symm
    _ ≤ ∑ x ∈ S, (work x : ℝ) :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.image_subset_iff.2 hφS)
        (fun _ _ _ => Nat.cast_nonneg _)

/-- **Lower bound for the fallback work of the run**, from one fallback of work `≥ K · gI y`
on the spine of each `y ∈ V`. -/
theorem run_fallback_lower (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (V : Finset (Σ _ : ℕ, ℕ)) (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool)
    (hφ : ∀ y ∈ V, (φ y).1 ∈ rs ∧ (φ y).2 ∈ fbP n C F (root (φ y).1))
    (hφy : ∀ y ∈ V, (spineIdx (nodeF (φ y))).1 = y)
    (K : ℝ) (hwork : ∀ y ∈ V, K * gI y ≤ (nodeWork n C root (φ y) : ℝ)) :
    K * ∑ y ∈ V, gI y ≤ ∑ s ∈ rs, (runFb n C F (root s) : ℝ) := by
  have h := lower_sum (fbSet n C root rs F) V φ
    (fun y hy => (mem_fbSet n C root rs F (φ y)).2 (hφ y hy)) hφy
    (nodeWork n C root) (fun y => K * gI y) hwork
  rw [← Finset.mul_sum] at h
  have hcast : (∑ x ∈ fbSet n C root rs F, (nodeWork n C root x : ℝ)) =
      ∑ s ∈ rs, (runFb n C F (root s) : ℝ) := by
    exact_mod_cast sum_fbSet n C root rs F
  rw [hcast] at h
  exact h

/-- With the counting estimate `c₁ √X ln X ≤ ∑_V (ab)^(-1/2)`: the explicit `Ω(√X ln X)` shape. -/
theorem run_fallback_lower' (n C : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (F : ℕ)
    (V : Finset (Σ _ : ℕ, ℕ)) (φ : (Σ _ : ℕ, ℕ) → ℕ × List Bool)
    (hφ : ∀ y ∈ V, (φ y).1 ∈ rs ∧ (φ y).2 ∈ fbP n C F (root (φ y).1))
    (hφy : ∀ y ∈ V, (spineIdx (nodeF (φ y))).1 = y)
    (K : ℝ) (hK : 0 ≤ K) (hwork : ∀ y ∈ V, K * gI y ≤ (nodeWork n C root (φ y) : ℝ))
    (c1 X : ℝ) (hcount : c1 * Real.sqrt X * Real.log X ≤ ∑ y ∈ V, gI y) :
    K * (c1 * Real.sqrt X * Real.log X) ≤ ∑ s ∈ rs, (runFb n C F (root s) : ℝ) :=
  le_trans (mul_le_mul_of_nonneg_left hcount hK)
    (run_fallback_lower n C root rs F V φ hφ hφy K hwork)

end Sladkey
end DirichletDivisor
