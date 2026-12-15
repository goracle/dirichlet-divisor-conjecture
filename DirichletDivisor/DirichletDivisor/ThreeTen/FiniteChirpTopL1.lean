module

public import DirichletDivisor.ThreeTen.FiniteChirpL1

set_option linter.style.whitespace false

@[expose] public section

/-!
# Top-derivative-only L¹ control for the finite chirp remainder

The K-fold peeled amplitude is a nested sequence of weighted Hadamard
quotients of G^(2K). Its L¹ control therefore requires only the top
derivative G^(2K) to be integrable. Requiring every derivative G^(j) to
be integrable is unnecessarily strong (and is false for amplitudes with
polynomial growth at infinity).

This module keeps the existing all-derivatives interface intact and adds
the sharper interface needed by the order-16 symbol estimate at K = 8.
-/ 

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-- Reindexing identity for one step of the peeled derivative chain. -/
private theorem peel_index_shift (n k : ℕ) :
    k + 2 * (n + 1) = 2 + k + 2 * n := by
  rw [Nat.mul_succ]
  ac_rfl

/-- Every peeled level is integrable if only the derivative at the top of
the finite chain is integrable. -/
theorem integrable_chainF_top {G : ℕ → ℝ → ℂ} (hG : IsTower G) :
    ∀ (n k : ℕ), Integrable (G (k + 2 * n)) → Integrable (chainF G n k) := by
  intro n
  induction n with
  | zero =>
      intro k hi
      simpa [chainF] using hi
  | succ n ih =>
      intro k hi
      change Integrable (nextF (chainF G n) k)
      unfold nextF
      rw [Nat.add_comm 1 k]
      apply integrable_hadQ k ((isTower_chainF hG n).continuous (2 + k))
      apply ih (2 + k)
      rw [peel_index_shift n k] at hi
      exact hi

/-- L¹ contraction for the peeled chain, assuming integrability only of its
top derivative G^(k+2n). -/
theorem integral_norm_chainF_top_le {G : ℕ → ℝ → ℂ} (hG : IsTower G) :
    ∀ (n k : ℕ), Integrable (G (k + 2 * n)) →
      ∫ v : ℝ, ‖chainF G n k v‖ ≤
        hadNorm n k * ∫ v : ℝ, ‖G (k + 2 * n) v‖ := by
  intro n
  induction n with
  | zero =>
      intro k hi
      simp [chainF, hadNorm]
  | succ n ih =>
      intro k hi
      have hi' : Integrable (G (2 + k + 2 * n)) := by
        rw [peel_index_shift n k] at hi
        exact hi
      have hInner : Integrable (chainF G n (2 + k)) :=
        integrable_chainF_top hG n (2 + k) hi'
      change ∫ v : ℝ, ‖hadQ (1 + k) (chainF G n (2 + k)) v‖ ≤ _
      rw [Nat.add_comm 1 k]
      calc
        ∫ v : ℝ, ‖hadQ (k + 1) (chainF G n (2 + k)) v‖
            ≤ (1 / ((k : ℝ) + 1)) *
                ∫ v : ℝ, ‖chainF G n (2 + k) v‖ :=
              integral_norm_hadQ_le k
                ((isTower_chainF hG n).continuous (2 + k)) hInner
        _ ≤ (1 / ((k : ℝ) + 1)) *
              (hadNorm n (2 + k) *
                ∫ v : ℝ, ‖G (2 + k + 2 * n) v‖) :=
              mul_le_mul_of_nonneg_left (ih (2 + k) hi') (by positivity)
        _ = hadNorm (n + 1) k *
              ∫ v : ℝ, ‖G (k + 2 * (n + 1)) v‖ := by
              rw [show k + 2 * (n + 1) = 2 + k + 2 * n by omega]
              simp [hadNorm]
              ring

/-- **Finite-chirp remainder using only the top derivative.** For K
peelings, it is enough to assume G^(2K) is integrable; no assumptions are
made on the integrability of G, G', ..., G^(2K-1). -/
theorem finite_chirp_remainder_G_top_le (lam : ℝ) {G : ℕ → ℝ → ℂ}
    (hG : IsTower G) (K : ℕ) (hi : Integrable (G (2 * K)))
    {a b : ℝ} (hab : a ≤ b) :
    ‖stepFactor lam ^ K * ∫ v in a..b, chainF G K 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K *
          (hadNorm K 0 * ∫ v : ℝ, ‖G (2 * K) v‖) := by
  have hchain : Integrable (chainF G K 0) :=
    integrable_chainF_top hG K 0 (by simpa using hi)
  have hnorm : ∫ v : ℝ, ‖chainF G K 0 v‖ ≤
      hadNorm K 0 * ∫ v : ℝ, ‖G (2 * K) v‖ := by
    simpa using integral_norm_chainF_top_le hG K 0 (by simpa using hi)
  exact (norm_finite_remainder_le_L1 lam G K hchain hab).trans
    (mul_le_mul_of_nonneg_left hnorm (by positivity))

end ThreeTen
end DirichletDivisor
