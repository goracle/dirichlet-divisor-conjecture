module

public import DirichletDivisor.FrequencyLocalized.MordellChebOracle

@[expose] public section

set_option linter.style.whitespace false

/-!
# ℓ¹ bound on monomial coefficients of the sampled Chebyshev polynomial

`Q = Σ_{k<n} chebSampleV n v k · chebP k` has `l1 m Q ≤ 15 M (Λ/2)^n + 3 δ Λ^n`, where the sampled
coefficients are within `8M 2^{-(2n-k)} + 2δ` of the true Chebyshev coefficients.
-/

open Finset Polynomial

namespace DirichletDivisor

theorem chebSampleV_norm_le (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ m, ‖c m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ m)
    (happ : ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
      ‖f (x : ℂ) - ∑ m ∈ Finset.range (d + 1),
          c m * (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d)
    (v : ℕ → ℂ) (δ : ℝ) (hv : ∀ j < n, ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ)
    (k : ℕ) (hk : k < n) :
    ‖chebSampleV n v k‖ ≤ 10 * M * (1 / 2 : ℝ) ^ k + 2 * δ := by
  have h1 := chebSample_sub_le n hn f c M hM hc happ k hk
  have h2 := chebSampleV_sub_le n hn f v δ hv k
  have h3 : (1 / 2 : ℝ) ^ (2 * n - k) ≤ (1 / 2 : ℝ) ^ k :=
    pow_le_pow_of_le_one (by norm_num) (by norm_num) (by omega)
  have h4 := hc k
  have e : chebSampleV n v k = (chebSampleV n v k - chebSample n f k) +
      ((chebSample n f k - c k) + c k) := by ring
  have h5 := norm_add_le (chebSampleV n v k - chebSample n f k)
    ((chebSample n f k - c k) + c k)
  have h6 := norm_add_le (chebSample n f k - c k) (c k)
  rw [← e] at h5
  nlinarith [mul_le_mul_of_nonneg_left h3 hM]

theorem chebSampleV_l1 (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ m, ‖c m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ m)
    (happ : ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
      ‖f (x : ℂ) - ∑ m ∈ Finset.range (d + 1),
          c m * (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d)
    (v : ℕ → ℂ) (δ : ℝ) (hv : ∀ j < n, ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ) (m : ℕ) :
    l1 m (∑ k ∈ range n, C (chebSampleV n v k) * chebP k) ≤
      15 * M * (lam / 2) ^ n + 3 * δ * lam ^ n := by
  obtain ⟨D, rfl⟩ : ∃ D, n = D + 1 := ⟨n - 1, by omega⟩
  have hδ : 0 ≤ δ := (norm_nonneg _).trans (hv 0 hn)
  have hr3 : 3 ≤ lam / 2 := by linarith [lam_ge_six]
  have hl3 : 3 ≤ lam := by linarith [lam_ge_six]
  refine (l1_cheb_sum (chebSampleV (D + 1) v) D m).trans ?_
  have hk : ∀ k ∈ range (D + 1), ‖chebSampleV (D + 1) v k‖ * l1 m (chebP k) ≤
      10 * M * (lam / 2) ^ k + 2 * δ * lam ^ k := by
    intro k hkm
    have hkn : k < D + 1 := Finset.mem_range.mp hkm
    have hpow : (1 / 2 : ℝ) ^ k * lam ^ k = (lam / 2) ^ k := by
      rw [← mul_pow]; congr 1; ring
    have hb := chebSampleV_norm_le (D + 1) hn f c M hM hc happ v δ hv k hkn
    calc ‖chebSampleV (D + 1) v k‖ * l1 m (chebP k)
        ≤ (10 * M * (1 / 2 : ℝ) ^ k + 2 * δ) * lam ^ k :=
          mul_le_mul hb ((chebP_l1 k).1 m) (l1_nonneg _ _) (by positivity)
      _ = 10 * M * ((1 / 2 : ℝ) ^ k * lam ^ k) + 2 * δ * lam ^ k := by ring
      _ = _ := by rw [hpow]
  refine (Finset.sum_le_sum hk).trans ?_
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  have g1 := geom_le (lam / 2) hr3 D
  have g2 := geom_le lam hl3 D
  have p1 : (lam / 2) ^ D ≤ (lam / 2) ^ (D + 1) :=
    pow_le_pow_right₀ (by linarith) (by omega)
  have p2 : lam ^ D ≤ lam ^ (D + 1) := pow_le_pow_right₀ (by linarith) (by omega)
  have q1 : 0 ≤ (lam / 2) ^ D := by positivity
  have q2 : 0 ≤ lam ^ D := by positivity
  nlinarith [mul_le_mul_of_nonneg_left g1 (by positivity : 0 ≤ 10 * M),
    mul_le_mul_of_nonneg_left g2 (by positivity : 0 ≤ 2 * δ),
    mul_le_mul_of_nonneg_left p1 hM, mul_le_mul_of_nonneg_left p2 hδ]

end DirichletDivisor
