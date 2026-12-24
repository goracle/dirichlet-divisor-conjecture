module

public import DirichletDivisor.FrequencyLocalized.CubicEMClosed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Approximating a product

The `x`-integrand of the decoupled cubic sum is `quadSumF (K+1) a b x · cubicEMMain K j M x c` — a
product of two separately evaluated quantities, one from each band.  The `approx_*` family in this
development covers sums (`approx_add`, `approx_sum`, `approx_weighted_sum`) but not products, so
this file adds the missing piece.

Two approximations multiply with the expected error: from
`XY - vₓv_y = (X - vₓ)Y + vₓ(Y - v_y)` and `‖vₓ‖ ≤ ‖X‖ + dₓ`,

    ‖XY - vₓv_y‖ ≤ B_y·dₓ + (Bₓ + dₓ)·d_y

given magnitude bounds `‖X‖ ≤ Bₓ`, `‖Y‖ ≤ B_y`.  Both bands' error budgets therefore enter the
product scaled by the *other* factor's magnitude, which is what the ledger has to account for: the
quadratic sum's magnitude is up to `K+1`, so the cubic side's accuracy has to be `K+1` times finer
than the target — a `log` in the bit budget, not a new idea.

`quadSumF_norm_le` is the elementary magnitude bound on the quadratic factor; the magnitude of
`cubicEMMain` is left as a hypothesis here, since its sharp form belongs with the ledger
(`cubicIntegrand_iteratedDeriv_norm_le` is what will supply it).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- **Two approximations multiply.** -/
theorem approx_mul (X Y : ℂ) (dX dY BX BY : ℝ)
    (hX : ∃ v : ℂ, ‖X - v‖ ≤ dX) (hY : ∃ v : ℂ, ‖Y - v‖ ≤ dY)
    (hBX : ‖X‖ ≤ BX) (hBY : ‖Y‖ ≤ BY) (hdY : 0 ≤ dY) :
    ∃ v : ℂ, ‖X * Y - v‖ ≤ BY * dX + (BX + dX) * dY := by
  obtain ⟨vX, hvX⟩ := hX
  obtain ⟨vY, hvY⟩ := hY
  refine ⟨vX * vY, ?_⟩
  have hsplit : X * Y - vX * vY = (X - vX) * Y + vX * (Y - vY) := by ring
  rw [hsplit]
  have hdX0 : 0 ≤ dX := le_trans (norm_nonneg _) hvX
  have h1 : ‖(X - vX) * Y‖ ≤ BY * dX := by
    rw [norm_mul]
    have hY0 : (0:ℝ) ≤ ‖Y‖ := norm_nonneg _
    calc ‖X - vX‖ * ‖Y‖ ≤ dX * ‖Y‖ := mul_le_mul_of_nonneg_right hvX hY0
      _ ≤ dX * BY := mul_le_mul_of_nonneg_left hBY hdX0
      _ = BY * dX := by ring
  have hvXnorm : ‖vX‖ ≤ BX + dX := by
    have h := norm_sub_norm_le X vX
    have h2 : ‖X‖ - ‖vX‖ ≤ ‖X - vX‖ := h
    linarith
  have h2 : ‖vX * (Y - vY)‖ ≤ (BX + dX) * dY := by
    rw [norm_mul]
    have hv0 : (0:ℝ) ≤ ‖vX‖ := norm_nonneg _
    calc ‖vX‖ * ‖Y - vY‖ ≤ ‖vX‖ * dY := mul_le_mul_of_nonneg_left hvY hv0
      _ ≤ (BX + dX) * dY := mul_le_mul_of_nonneg_right hvXnorm hdY
  exact le_trans (norm_add_le _ _) (add_le_add h1 h2)

/-- The quadratic factor has magnitude at most the number of terms. -/
theorem quadSumF_norm_le (n : ℕ) (a b x : ℝ) : ‖quadSumF n a b x‖ ≤ (n : ℝ) := by
  unfold quadSumF
  calc ‖∑ m ∈ range n, unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)‖
      ≤ ∑ m ∈ range n, ‖unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)‖ := norm_sum_le _ _
    _ = ∑ m ∈ range n, (1:ℝ) :=
        Finset.sum_congr rfl (fun m _ => unitPhase_norm _)
    _ = (n : ℝ) := by simp

/-- **The decoupled `x`-integrand, evaluated pointwise.**

The quadratic band supplies `hQ` at accuracy `εQ`; the cubic side is
`cubicEMMain_approx_closed`.  The cubic accuracy enters multiplied by `n`, the quadratic side's
magnitude, and the quadratic accuracy multiplied by the cubic side's magnitude bound `BM`. -/
theorem decoupled_integrand_approx (K j M n : ℕ) (a b x c εQ εM BM : ℝ)
    (hK : 0 < K) (hεM : 0 < εM) (hεQ : 0 ≤ εQ)
    (hBM : ‖cubicEMMain K j M x c‖ ≤ BM)
    (hQ : ∃ v : ℂ, ‖quadSumF n a b x - v‖ ≤ εQ) :
    ∃ v : ℂ, ‖quadSumF n a b x * cubicEMMain K j M x c - v‖ ≤
      BM * εQ + ((n : ℝ) + εQ) * εM :=
  approx_mul _ _ εQ εM (n : ℝ) BM hQ (cubicEMMain_approx_closed K j M x c εM hK hεM)
    (quadSumF_norm_le n a b x) hBM hεM.le

end ThreeTen
end DirichletDivisor
