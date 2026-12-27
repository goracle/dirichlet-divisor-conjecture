module

public import DirichletDivisor.FrequencyLocalized.QuadRemGood
public import DirichletDivisor.FrequencyLocalized.MordellKernelPoly

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell kernel (and its conjugate) is `GoodW` on windows with arguments in `[-1, 5/2]` (WP4 assembly)

Window 0 (`|u| ≤ 1/2`, `|β|·width ≤ 1/20`) from `mordellK_poly_exists`; other half-integer windows by the
step relation `K(u) + K(u+1) = A(u)` with `A` a quadratic unit phase; arbitrary windows by splitting.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem mordellK_eq_conj_moment (τ u : ℝ) :
    mordellK τ u = (starRingEnd ℂ) (mordellTheta * mordellMomentC (2 * τ) (u : ℂ)) := by
  have hM := mordellMomentC_eq_conj_K τ u
  have : mordellTheta * (starRingEnd ℂ) mordellTheta = 1 := by
    rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, norm_mordellTheta_one]; simp
  have h2 : mordellTheta * mordellMomentC (2 * τ) (u : ℂ) = (starRingEnd ℂ) (mordellK τ u) := by
    rw [hM, ← mul_assoc, this, one_mul]
  rw [h2, Complex.conj_conj]

theorem mordellK_continuous (τ : ℝ) (hτ : 0 < τ) : Continuous (mordellK τ) := by
  have hM : Differentiable ℂ (mordellMomentC (2 * τ)) :=
    fun z => differentiableAt_mordellMomentC (2 * τ) (by linarith) z
  have : mordellK τ = fun u : ℝ => (starRingEnd ℂ) (mordellTheta * mordellMomentC (2 * τ) (u : ℂ)) :=
    funext (mordellK_eq_conj_moment τ)
  rw [this]
  exact Complex.continuous_conj.comp
    (continuous_const.mul (hM.continuous.comp Complex.continuous_ofReal))

theorem goodW_kernel_window0 (τ u0 β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb)
    (hs : |β| * (xb - xa) ≤ 1 / 20) (hseg : ∀ x : ℝ, xa ≤ x → x ≤ xb → |u0 + β * x| ≤ 1 / 2) :
    GoodW xa xb (fun x => mordellK τ (u0 + β * x)) ∧
      GoodW xa xb (fun x => (starRingEnd ℂ) (mordellK τ (u0 + β * x))) := by
  have hcont : Continuous fun x : ℝ => mordellK τ (u0 + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  have hP : ∀ ε : ℝ, 0 < ε → ∃ (N : ℕ) (cf : ℕ → ℂ), ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖mordellK τ (u0 + β * x) - ∑ i ∈ range N, cf i * (x : ℂ) ^ i‖ ≤ ε := by
    intro ε hε
    obtain ⟨N, c, hc⟩ := mordellK_poly_exists τ (u0 + β * xa) β (xb - xa) ε hτ (sub_nonneg.2 hxab)
      hs (fun t ht0 ht1 => by
        have := hseg (xa + t) (by linarith) (by linarith)
        rwa [show u0 + β * xa + β * t = u0 + β * (xa + t) by ring]) hε
    obtain ⟨n, d, hd⟩ := poly_affine_recentre N c (-xa) 1
    refine ⟨n, d, fun x hx1 hx2 => ?_⟩
    have h1 := hc (x - xa) (by linarith) (by linarith)
    have h2 := hd x
    simp only [one_mul] at h2
    rw [show u0 + β * xa + β * (x - xa) = u0 + β * x by ring] at h1
    rw [← h2]
    simpa [sub_eq_add_neg, add_comm] using h1
  refine ⟨goodW_of_poly xa xb _ hcont hxab hP, goodW_of_poly xa xb _
    (Complex.continuous_conj.comp hcont) hxab (fun ε hε => ?_)⟩
  obtain ⟨N, cf, h⟩ := hP ε hε
  refine ⟨N, fun i => (starRingEnd ℂ) (cf i), fun x hx1 hx2 => ?_⟩
  have := h x hx1 hx2
  rw [← Complex.norm_conj, map_sub, map_sum] at this
  convert this using 3
  refine Finset.sum_congr rfl (fun i _ => ?_)
  simp [map_mul, map_pow, Complex.conj_ofReal]

end ThreeTen
end DirichletDivisor
