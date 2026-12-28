import DirichletDivisor.FrequencyLocalized.ExpSumTableSpec
import DirichletDivisor.FrequencyLocalized.QuadI2Cross

/-!
# WP9(b): Taylor query of the degree-`S` exponential-sum table

Around a grid point `β*` the sum at `β = β* + δ` is `M^{-l} Σ_k k^l e(P*(k)) e(Q_δ(k))` with
`Q_δ(k) = Σ_s δ_s k^s`.  Truncating the Taylor series of `e(Q_δ(k))` after `n` terms leaves a
polynomial in `δ` whose coefficients are grid-point moments `Σ_k k^r e(P*(k))`; the error is
`≤ 2 (M+1) r^n / n!` with `r = 2π Σ_s |δ_s| M^s`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Phase offset `Q_δ(k) = Σ_{s=1}^S δ_s k^s`. -/
noncomputable def offsetQ (S : ℕ) (δ : ℕ → ℝ) (k : ℕ) : ℝ := ∑ s ∈ Finset.Icc 1 S, δ s * (k : ℝ) ^ s

/-- Phase of the grid point: `P*(k) = Σ_s β*_s k^s`. -/
noncomputable def gridQ (S : ℕ) (β : ℕ → ℝ) (k : ℕ) : ℝ := ∑ s ∈ Finset.Icc 1 S, β s * (k : ℝ) ^ s

/-- The Taylor-truncated query value around the grid point `β`. -/
noncomputable def expPolyTaylor (M l S n : ℕ) (β δ : ℕ → ℝ) : ℂ :=
  ((M : ℂ) ^ l)⁻¹ * ∑ k ∈ Finset.range (M + 1), ((k : ℂ) ^ l) *
    Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)) *
    ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ)) ^ m / (m.factorial : ℂ)

theorem offsetQ_abs_le (M S : ℕ) (δ : ℕ → ℝ) (k : ℕ) (hk : k ≤ M) :
    |offsetQ S δ k| ≤ ∑ s ∈ Finset.Icc 1 S, |δ s| * (M : ℝ) ^ s := by
  unfold offsetQ
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s _ => ?_)
  rw [abs_mul, abs_pow, Nat.abs_cast]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Nat.cast_nonneg k) (by exact_mod_cast hk) s) (abs_nonneg _)

theorem expPolySum_split (M l S : ℕ) (β δ : ℕ → ℝ) :
    expPolySum M l S (fun s => β s + δ s) =
      ((M : ℂ) ^ l)⁻¹ * ∑ k ∈ Finset.range (M + 1), ((k : ℂ) ^ l) *
        Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)) *
        Complex.exp (2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ)) := by
  have hk : ∀ k : ℕ, (∑ s ∈ Finset.Icc 1 S, (((β s + δ s) * (k : ℝ) ^ s : ℝ) : ℂ)) =
      ((gridQ S β k : ℝ) : ℂ) + ((offsetQ S δ k : ℝ) : ℂ) := by
    intro k
    unfold gridQ offsetQ
    push_cast
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun s _ => by ring
  unfold expPolySum
  refine congrArg (fun z => ((M : ℂ) ^ l)⁻¹ * z) (Finset.sum_congr rfl fun k _ => ?_)
  have e := hk k
  simp only [e]
  have e2 : Complex.exp (2 * Real.pi * Complex.I * (((gridQ S β k : ℝ) : ℂ) + ((offsetQ S δ k : ℝ) : ℂ))) =
      Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)) * Complex.exp (2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ)) := by
    rw [← Complex.exp_add]; congr 1; ring
  rw [e2]; ring

/-- **Taylor query error.** -/
theorem expPolyTaylor_error (M l S n : ℕ) (hM : 0 < M) (β δ : ℕ → ℝ) (r : ℝ)
    (hr : 2 * Real.pi * (∑ s ∈ Finset.Icc 1 S, |δ s| * (M : ℝ) ^ s) ≤ r) (hn : 2 * r ≤ (n : ℝ) + 1) :
    ‖expPolySum M l S (fun s => β s + δ s) - expPolyTaylor M l S n β δ‖ ≤
      2 * ((M : ℝ) + 1) * r ^ n / (n.factorial : ℝ) := by
  rw [expPolySum_split]
  unfold expPolyTaylor
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  have hMl : ‖((M : ℂ) ^ l)⁻¹‖ * ((M : ℝ) ^ l) = 1 := by
    rw [norm_inv, norm_pow, Complex.norm_natCast]
    have : (0 : ℝ) < (M : ℝ) ^ l := by positivity
    field_simp
  rw [norm_mul]
  refine le_trans (mul_le_mul_of_nonneg_left (norm_sum_le _ _) (norm_nonneg _)) ?_
  have hterm : ∀ k ∈ Finset.range (M + 1),
      ‖((k : ℂ) ^ l) * Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)) *
          Complex.exp (2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ)) -
        ((k : ℂ) ^ l) * Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)) *
          ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ)) ^ m / (m.factorial : ℂ)‖ ≤
        (M : ℝ) ^ l * (2 * r ^ n / (n.factorial : ℝ)) := by
    intro k hk
    have hkM : k ≤ M := Nat.lt_succ_iff.1 (Finset.mem_range.1 hk)
    rw [← mul_sub, norm_mul, norm_mul, norm_pow, Complex.norm_natCast]
    have he : ‖Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ))‖ = 1 := by
      rw [show (2 * Real.pi * Complex.I * (gridQ S β k : ℝ) : ℂ) = ((2 * Real.pi * gridQ S β k : ℝ) : ℂ) * Complex.I by
        push_cast; ring]
      exact Complex.norm_exp_ofReal_mul_I _
    rw [he, mul_one]
    have hx : ‖(2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ) : ℂ)‖ ≤ r := by
      rw [norm_mul, norm_mul, Complex.norm_I, Complex.norm_real, Real.norm_eq_abs]
      simp only [mul_one, norm_mul, Complex.norm_ofNat, Complex.norm_real, Real.norm_eq_abs,
        abs_of_pos Real.pi_pos, Complex.norm_I]
      refine le_trans ?_ hr
      have := offsetQ_abs_le M S δ k hkM
      have hp := Real.pi_pos
      nlinarith
    have ht := cexp_taylor_tail _ r n hx hn
    exact mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg k) (by exact_mod_cast hkM) l) ht (norm_nonneg _) (by positivity)
  have hsum := Finset.sum_le_sum hterm
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hsum
  calc ‖((M : ℂ) ^ l)⁻¹‖ * ∑ k ∈ Finset.range (M + 1), _ ≤
      ‖((M : ℂ) ^ l)⁻¹‖ * (((M + 1 : ℕ) : ℝ) * ((M : ℝ) ^ l * (2 * r ^ n / (n.factorial : ℝ)))) :=
        mul_le_mul_of_nonneg_left hsum (norm_nonneg _)
    _ = ((M : ℝ) + 1) * (2 * r ^ n / (n.factorial : ℝ)) * (‖((M : ℂ) ^ l)⁻¹‖ * (M : ℝ) ^ l) := by
        push_cast; ring
    _ = 2 * ((M : ℝ) + 1) * r ^ n / (n.factorial : ℝ) := by rw [hMl]; ring

/-- The offset phase as a polynomial in `k`: `Σ_s δ_s X^s`. -/
noncomputable def offsetPoly (S : ℕ) (δ : ℕ → ℝ) : Polynomial ℝ :=
  ∑ s ∈ Finset.Icc 1 S, Polynomial.C (δ s) * Polynomial.X ^ s

theorem offsetPoly_eval (S : ℕ) (δ : ℕ → ℝ) (k : ℕ) :
    (offsetPoly S δ).eval (k : ℝ) = offsetQ S δ k := by
  unfold offsetPoly offsetQ
  simp [Polynomial.eval_finsetSum]

theorem offsetPoly_natDegree (S : ℕ) (δ : ℕ → ℝ) (m : ℕ) :
    ((offsetPoly S δ) ^ m).natDegree ≤ m * S := by
  refine (Polynomial.natDegree_pow_le).trans (Nat.mul_le_mul_left _ ?_)
  unfold offsetPoly
  refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun s hs => ?_
  have hs' := (Finset.mem_Icc.1 hs).2
  exact (Polynomial.natDegree_C_mul_le _ _).trans (by rw [Polynomial.natDegree_X_pow]; exact hs')

/-- Grid-point moment `Σ_k k^q e(P*(k))` (the stored table entries). -/
noncomputable def gridMoment (M S q : ℕ) (β : ℕ → ℝ) : ℂ :=
  ∑ k ∈ Finset.range (M + 1), ((k : ℂ) ^ q) * Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ))

/-- The query is a polynomial in `δ` with the stored moments as coefficients. -/
theorem expPolyTaylor_eq (M l S n : ℕ) (β δ : ℕ → ℝ) :
    expPolyTaylor M l S n β δ = ((M : ℂ) ^ l)⁻¹ * ∑ m ∈ Finset.range n,
      (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
        ∑ r ∈ Finset.range (m * S + 1),
          (((offsetPoly S δ) ^ m).coeff r : ℂ) * gridMoment M S (l + r) β := by
  unfold expPolyTaylor
  congr 1
  have hQ : ∀ (k m : ℕ), ((offsetQ S δ k : ℝ) : ℂ) ^ m =
      ∑ r ∈ Finset.range (m * S + 1), (((offsetPoly S δ) ^ m).coeff r : ℂ) * (k : ℂ) ^ r := by
    intro k m
    have h1 : (((offsetPoly S δ ^ m).eval (k : ℝ) : ℝ) : ℂ) = ((offsetQ S δ k : ℝ) : ℂ) ^ m := by
      rw [Polynomial.eval_pow, offsetPoly_eval]; push_cast; rfl
    rw [← h1, Polynomial.eval_eq_sum_range' (Nat.lt_succ_of_le (offsetPoly_natDegree S δ m))]
    push_cast; rfl
  have hL : ∀ k : ℕ, ((k : ℂ) ^ l) * Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)) *
      ∑ m ∈ Finset.range n, (2 * Real.pi * Complex.I * (offsetQ S δ k : ℝ)) ^ m / (m.factorial : ℂ) =
      ∑ m ∈ Finset.range n, ∑ r ∈ Finset.range (m * S + 1),
        (2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ) *
          ((((offsetPoly S δ) ^ m).coeff r : ℂ) *
            ((k : ℂ) ^ (l + r) * Complex.exp (2 * Real.pi * Complex.I * (gridQ S β k : ℝ)))) := by
    intro k
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [mul_pow, hQ k m]
    simp only [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [pow_add]; ring
  rw [Finset.sum_congr rfl fun k _ => hL k, Finset.sum_comm]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [Finset.sum_comm]
  unfold gridMoment
  simp only [Finset.mul_sum]

end ThreeTen
end DirichletDivisor
