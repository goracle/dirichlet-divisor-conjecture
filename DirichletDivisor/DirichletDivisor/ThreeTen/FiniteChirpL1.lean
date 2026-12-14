module

public import DirichletDivisor.ThreeTen.FiniteChirp
public import DirichletDivisor.ThreeTen.HadamardL1

set_option linter.style.whitespace false

@[expose] public section

/-!
# `L¹` control of the finite-interval chain (WP-B4, equation (4.9))

`chainF G n k = hadQ (k+1) (hadQ (k+3) (⋯ (G (k+2n))))` is a composition of weighted Hadamard
quotients, and `integral_norm_hadQ_le` gives `‖hadQ (i+1) f‖₁ ≤ (i+1)⁻¹ ‖f‖₁`.  Iterating,

  `∫ ‖chainF G n k‖ ≤ hadNorm n k · ∫ ‖G (k + 2n)‖`,  `hadNorm n k ≤ 1`,

with `hadNorm n 0 = ∏_{j<n} 1/(2j+1)` (the factor `∏ 1/(2j−1)` of the note).  Combined with
`norm_finite_remainder_le_L1` this is the whole-interval remainder bound

  `‖s^K ∫_a^b g_K E‖ ≤ (4π|λ|)^{-K} · hadNorm K 0 · ∫_ℝ ‖G^{(2K)}‖`
  (`finite_chirp_remainder_G_le`),

needing only that every derivative `G^{(k)}` is integrable.  No new Fubini argument.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-! ## Integrability of the chain -/

theorem integrable_nextF {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (k : ℕ) : Integrable (nextF G k) := by
  unfold nextF
  rw [Nat.add_comm 1 k]
  exact integrable_hadQ k (hG.continuous (2 + k)) (hi (2 + k))

theorem integrable_chainF {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (n : ℕ) : ∀ k, Integrable (chainF G n k) := by
  induction n with
  | zero => exact hi
  | succ n ih => exact integrable_nextF (isTower_chainF hG n) ih

/-! ## The contraction constants -/

/-- `hadNorm 0 k = 1`, `hadNorm (n+1) k = (k+1)⁻¹ · hadNorm n (k+2)`. -/
noncomputable def hadNorm : ℕ → ℕ → ℝ
  | 0, _ => 1
  | n + 1, k => (1 / ((k : ℝ) + 1)) * hadNorm n (2 + k)

theorem hadNorm_nonneg (n : ℕ) : ∀ k : ℕ, 0 ≤ hadNorm n k := by
  induction n with
  | zero => intro k; simp [hadNorm]
  | succ n ih =>
    intro k
    simp only [hadNorm]
    exact mul_nonneg (by positivity) (ih _)

theorem hadNorm_le_one (n : ℕ) : ∀ k : ℕ, hadNorm n k ≤ 1 := by
  induction n with
  | zero => intro k; simp [hadNorm]
  | succ n ih =>
    intro k
    simp only [hadNorm]
    have h1 : 1 / ((k : ℝ) + 1) ≤ 1 := by
      rw [div_le_one (by positivity)]
      linarith [(k.cast_nonneg : (0 : ℝ) ≤ k)]
    calc 1 / ((k : ℝ) + 1) * hadNorm n (2 + k) ≤ 1 * 1 :=
          mul_le_mul h1 (ih _) (hadNorm_nonneg n _) zero_le_one
      _ = 1 := one_mul 1

/-! ## The `L¹` bounds -/

theorem integral_norm_nextF_le {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (k : ℕ) :
    ∫ v : ℝ, ‖nextF G k v‖ ≤ (1 / ((k : ℝ) + 1)) * ∫ v : ℝ, ‖G (2 + k) v‖ := by
  show ∫ v : ℝ, ‖hadQ (1 + k) (G (2 + k)) v‖ ≤ _
  rw [Nat.add_comm 1 k]
  exact integral_norm_hadQ_le k (hG.continuous (2 + k)) (hi (2 + k))

/-- **Composition bound (4.9).**  `∫ ‖chainF G n k‖ ≤ hadNorm n k · ∫ ‖G (k + 2n)‖`. -/
theorem integral_norm_chainF_le {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (n : ℕ) :
    ∀ k : ℕ, ∫ v : ℝ, ‖chainF G n k v‖ ≤ hadNorm n k * ∫ v : ℝ, ‖G (k + 2 * n) v‖ := by
  induction n with
  | zero =>
    intro k
    simp [hadNorm, chainF]
  | succ n ih =>
    intro k
    have hT := isTower_chainF hG n
    have hI := integrable_chainF hG hi n
    calc ∫ v : ℝ, ‖nextF (chainF G n) k v‖
        ≤ (1 / ((k : ℝ) + 1)) * ∫ v : ℝ, ‖chainF G n (2 + k) v‖ :=
          integral_norm_nextF_le hT hI k
      _ ≤ (1 / ((k : ℝ) + 1)) * (hadNorm n (2 + k) * ∫ v : ℝ, ‖G (2 + k + 2 * n) v‖) :=
          mul_le_mul_of_nonneg_left (ih (2 + k)) (by positivity)
      _ = hadNorm (n + 1) k * ∫ v : ℝ, ‖G (k + 2 * (n + 1)) v‖ := by
          rw [show k + 2 * (n + 1) = 2 + k + 2 * n by omega]
          simp only [hadNorm]
          ring

/-- At `k = 0`: `∫ ‖g_K‖ ≤ hadNorm K 0 · ∫ ‖G^{(2K)}‖`. -/
theorem integral_norm_chainF_zero_le {G : ℕ → ℝ → ℂ} (hG : IsTower G)
    (hi : ∀ k, Integrable (G k)) (K : ℕ) :
    ∫ v : ℝ, ‖chainF G K 0 v‖ ≤ hadNorm K 0 * ∫ v : ℝ, ‖G (2 * K) v‖ := by
  simpa using integral_norm_chainF_le hG hi K 0

/-- **Whole-interval remainder in terms of `G^{(2K)}`.**  For every `a ≤ b` (no cutoff, no split
points): `‖s^K ∫_a^b g_K E‖ ≤ (4π|λ|)^{-K} · hadNorm K 0 · ∫_ℝ ‖G^{(2K)}‖`. -/
theorem finite_chirp_remainder_G_le (lam : ℝ) {G : ℕ → ℝ → ℂ} (hG : IsTower G)
    (hi : ∀ k, Integrable (G k)) (K : ℕ) {a b : ℝ} (hab : a ≤ b) :
    ‖stepFactor lam ^ K * ∫ v in a..b, chainF G K 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * (hadNorm K 0 * ∫ v : ℝ, ‖G (2 * K) v‖) := by
  refine (norm_finite_remainder_le_L1 lam G K (integrable_chainF hG hi K 0) hab).trans ?_
  exact mul_le_mul_of_nonneg_left (integral_norm_chainF_zero_le hG hi K) (by positivity)

end ThreeTen
end DirichletDivisor
