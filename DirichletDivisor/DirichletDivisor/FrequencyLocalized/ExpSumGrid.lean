import DirichletDivisor.FrequencyLocalized.ExpSumPerturb
import DirichletDivisor.FrequencyLocalized.CubicTableInterp
import DirichletDivisor.FrequencyLocalized.CubicTableGridCount

/-!
# WP9(b'): general-degree grid interpolation for `expPolySum` (Hiary §4.4)

The generic Taylor interpolation `polyInterpApprox` (any degree) applies to `expPolySum` at every
degree `S`: write `phasePoly S β = P₀ + Q` with `P₀` a grid polynomial and `Q` the small offset.
Only the table `l' ↦ polyExpSum (M+1) l' P₀` (`l' ≤ l + S (D−1)`) is needed: `S·D` rows per grid
point (not a `D^S` count), since the offsets enter through the single-variable powers `Q^n`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial

theorem expPolySum_gridApprox (M l S D : ℕ) (β : ℕ → ℝ) (P₀ : ℝ[X]) (ρ : ℝ)
    (hρ : ρ / (D.succ : ℝ) ≤ 1 / 2)
    (hQ : ∀ k ∈ Finset.range (M + 1), 2 * Real.pi * |(phasePoly S β - P₀).eval (k : ℝ)| ≤ ρ) :
    ‖expPolySum M l S β -
        ((M : ℂ) ^ l)⁻¹ * polyInterpApprox (M + 1) l D P₀ (phasePoly S β - P₀)‖ ≤
      ((M : ℝ) ^ l)⁻¹ * (((M + 1 : ℕ) : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2)) := by
  rw [expPolySum_eq_polyExpSum]
  have h := polyExpSum_interp_error (M + 1) l D P₀ (phasePoly S β - P₀) ρ hρ hQ
  rw [add_sub_cancel] at h
  rw [← mul_sub, norm_mul, norm_inv, norm_pow, Complex.norm_natCast]
  exact mul_le_mul_of_nonneg_left h (by positivity)

/-- Offsets bounded coefficientwise give the pointwise smallness hypothesis. -/
theorem offset_small (M S : ℕ) (β g : ℕ → ℝ) (h : ℕ → ℝ)
    (hoff : ∀ s ∈ Finset.Icc 1 S, |β s - g s| ≤ h s) (P₀ : ℝ[X]) (hP₀ : P₀ = phasePoly S g)
    (k : ℕ) (hk : k ≤ M) :
    |(phasePoly S β - P₀).eval (k : ℝ)| ≤ ∑ s ∈ Finset.Icc 1 S, h s * (M : ℝ) ^ s := by
  subst hP₀
  rw [eval_sub, phasePoly_eval, phasePoly_eval, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s hs => ?_)
  rw [← sub_mul, abs_mul, abs_pow, Nat.abs_cast]
  have hkM : (k : ℝ) ≤ M := by exact_mod_cast hk
  exact mul_le_mul (hoff s hs) (pow_le_pow_left₀ (Nat.cast_nonneg _) hkM s) (by positivity)
    ((abs_nonneg _).trans (hoff s hs))

/-- **General-degree grid query accuracy.** For any `β` in the box `|β_s| ≤ B_s` there is a grid index
vector `m` (`|m_s| ≤ ⌈B_s/h_s + 1/2⌉`) such that the Taylor-interpolation query at the grid polynomial
`P₀ = Σ_s m_s h_s X^s` with offset `Q = phasePoly β − P₀` approximates `expPolySum` to
`M^{-l} (M+1)^{l+1} · 2ρ^D/D!`, where `ρ = π Σ_s h_s M^s`. -/
theorem expPolySum_grid_query (M l S D : ℕ) (β B h : ℕ → ℝ) (hh : ∀ s ∈ Finset.Icc 1 S, 0 < h s)
    (hβ : ∀ s ∈ Finset.Icc 1 S, |β s| ≤ B s) (ρ : ℝ)
    (hρ : 2 * Real.pi * ∑ s ∈ Finset.Icc 1 S, (h s / 2) * (M : ℝ) ^ s ≤ ρ)
    (hρD : ρ / (D.succ : ℝ) ≤ 1 / 2) :
    ∃ m : ℕ → ℤ, (∀ s ∈ Finset.Icc 1 S, |m s| ≤ ((⌈B s / h s + 1 / 2⌉₊ : ℕ) : ℤ)) ∧
      ‖expPolySum M l S β -
          ((M : ℂ) ^ l)⁻¹ * polyInterpApprox (M + 1) l D (phasePoly S (fun s => (m s : ℝ) * h s))
            (phasePoly S β - phasePoly S (fun s => (m s : ℝ) * h s))‖ ≤
        ((M : ℝ) ^ l)⁻¹ * (((M + 1 : ℕ) : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2)) := by
  have hex : ∀ s : ℕ, ∃ m : ℤ, s ∈ Finset.Icc 1 S →
      |m| ≤ ((⌈B s / h s + 1 / 2⌉₊ : ℕ) : ℤ) ∧ |β s - (m : ℝ) * h s| ≤ h s / 2 := by
    intro s
    by_cases hs : s ∈ Finset.Icc 1 S
    · obtain ⟨m, h1, h2⟩ := exists_grid_round (h s) (B s) (β s) (hh s hs) (hβ s hs)
      exact ⟨m, fun _ => ⟨h1, h2⟩⟩
    · exact ⟨0, fun h' => absurd h' hs⟩
  choose m hm using hex
  refine ⟨m, fun s hs => (hm s hs).1, ?_⟩
  refine expPolySum_gridApprox M l S D β _ ρ hρD (fun k hk => ?_)
  have hkM : k ≤ M := Nat.lt_succ_iff.1 (Finset.mem_range.1 hk)
  have hb := offset_small M S β (fun s => (m s : ℝ) * h s) (fun s => h s / 2)
    (fun s hs => (hm s hs).2) _ rfl k hkM
  have : 2 * Real.pi * |(phasePoly S β - phasePoly S (fun s => (m s : ℝ) * h s)).eval (k : ℝ)| ≤
      2 * Real.pi * ∑ s ∈ Finset.Icc 1 S, (h s / 2) * (M : ℝ) ^ s :=
    mul_le_mul_of_nonneg_left hb (by positivity)
  linarith

end ThreeTen
end DirichletDivisor
