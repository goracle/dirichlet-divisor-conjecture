module

public import DirichletDivisor.ThreeTen.ReciprocalMomentTable

@[expose] public section

set_option linter.style.whitespace false

/-!
# Grid-to-offgrid Taylor interpolation for polynomial exponential sums (WP C8)

Hiary's §4.4 table stores `∑ k^l e(β₁k + β₂k² + β₃k³ + …)` at grid parameters and uses a
multivariate Taylor expansion between grid points.  Because `e(P₀ + Q) = e(P₀) e(Q)` and `Q` is a
polynomial in `k`, the whole interpolation is the *one-variable* Taylor series of `e(Q(k))`:

`S_l(P₀ + Q) ≈ ∑_{n<D} (2πi)^n/n! ∑_r coeff_r(Qⁿ) · S_{l+r}(P₀)`,

with error at most `N^{l+1} · 2ρ^D/D!` whenever `2π|Q(k)| ≤ ρ` on `k < N` and `ρ ≤ (D+1)/2`.
No Cauchy estimates are needed.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The polynomial exponential sum `∑_{k<N} k^l e(P(k))`. -/
noncomputable def polyExpSum (N l : ℕ) (P : ℝ[X]) : ℂ :=
  ∑ k ∈ Finset.range N, (((k : ℝ) : ℂ)) ^ l * unitPhase (P.eval (k : ℝ))

/-- The interpolation approximant built from sums at the grid polynomial `P₀`. -/
noncomputable def polyInterpApprox (N l D : ℕ) (P₀ Q : ℝ[X]) : ℂ :=
  ∑ n ∈ Finset.range D,
    ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
      ∑ r ∈ Finset.range ((Q ^ n).natDegree + 1),
        (((Q ^ n).coeff r : ℝ) : ℂ) * polyExpSum N (l + r) P₀

theorem unitPhaseTaylor_poly (Q : ℝ[X]) (D : ℕ) (x : ℝ) :
    unitPhaseTaylor D (Q.eval x) =
      ∑ n ∈ Finset.range D,
        ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
          ∑ r ∈ Finset.range ((Q ^ n).natDegree + 1),
            (((Q ^ n).coeff r : ℝ) : ℂ) * (x : ℂ) ^ r := by
  unfold unitPhaseTaylor
  refine Finset.sum_congr rfl (fun n _ => ?_)
  have h1 : ((Q.eval x : ℝ) : ℂ) ^ n =
      ∑ r ∈ Finset.range ((Q ^ n).natDegree + 1), (((Q ^ n).coeff r : ℝ) : ℂ) * (x : ℂ) ^ r := by
    have h := Polynomial.eval_eq_sum_range (p := Q ^ n) x
    rw [Polynomial.eval_pow] at h
    have h2 := congrArg (fun t : ℝ => (t : ℂ)) h
    push_cast at h2
    exact h2
  rw [← h1]
  rw [mul_pow]
  ring

theorem polyInterpApprox_eq (N l D : ℕ) (P₀ Q : ℝ[X]) :
    polyInterpApprox N l D P₀ Q =
      ∑ k ∈ Finset.range N,
        ((((k : ℝ) : ℂ)) ^ l * unitPhase (P₀.eval (k : ℝ))) *
          unitPhaseTaylor D (Q.eval (k : ℝ)) := by
  calc polyInterpApprox N l D P₀ Q
      = ∑ n ∈ Finset.range D, ∑ r ∈ Finset.range ((Q ^ n).natDegree + 1),
          ∑ k ∈ Finset.range N,
            ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
              ((((Q ^ n).coeff r : ℝ) : ℂ) *
                ((((k : ℝ) : ℂ)) ^ (l + r) * unitPhase (P₀.eval (k : ℝ)))) := by
        unfold polyInterpApprox polyExpSum
        refine Finset.sum_congr rfl (fun n _ => ?_)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun r _ => ?_)
        rw [Finset.mul_sum, Finset.mul_sum]
    _ = ∑ n ∈ Finset.range D, ∑ k ∈ Finset.range N,
          ∑ r ∈ Finset.range ((Q ^ n).natDegree + 1),
            ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
              ((((Q ^ n).coeff r : ℝ) : ℂ) *
                ((((k : ℝ) : ℂ)) ^ (l + r) * unitPhase (P₀.eval (k : ℝ)))) :=
        Finset.sum_congr rfl (fun n _ => Finset.sum_comm)
    _ = ∑ k ∈ Finset.range N, ∑ n ∈ Finset.range D,
          ∑ r ∈ Finset.range ((Q ^ n).natDegree + 1),
            ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
              ((((Q ^ n).coeff r : ℝ) : ℂ) *
                ((((k : ℝ) : ℂ)) ^ (l + r) * unitPhase (P₀.eval (k : ℝ)))) :=
        Finset.sum_comm
    _ = _ := by
        refine Finset.sum_congr rfl (fun k _ => ?_)
        rw [unitPhaseTaylor_poly, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun n _ => ?_)
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun r _ => ?_)
        ring

theorem norm_twoPiI_real (x : ℝ) :
    ‖2 * (Real.pi : ℂ) * Complex.I * (x : ℂ)‖ = 2 * Real.pi * |x| := by
  first
    | (simp [norm_mul, abs_of_pos Real.pi_pos]; done)
    | (simp [norm_mul, abs_of_pos Real.pi_pos]; ring)

/-- **Interpolation error** for the grid-to-offgrid Taylor expansion. -/
theorem polyExpSum_interp_error (N l D : ℕ) (P₀ Q : ℝ[X]) (ρ : ℝ)
    (hρ : ρ / (D.succ : ℝ) ≤ 1 / 2)
    (hQ : ∀ k ∈ Finset.range N, 2 * Real.pi * |Q.eval (k : ℝ)| ≤ ρ) :
    ‖polyExpSum N l (P₀ + Q) - polyInterpApprox N l D P₀ Q‖ ≤
      (N : ℝ) ^ (l + 1) * (ρ ^ D / (D.factorial : ℝ) * 2) := by
  have hdiff : polyExpSum N l (P₀ + Q) - polyInterpApprox N l D P₀ Q =
      ∑ k ∈ Finset.range N,
        ((((k : ℝ) : ℂ)) ^ l * unitPhase (P₀.eval (k : ℝ))) *
          (unitPhase (Q.eval (k : ℝ)) - unitPhaseTaylor D (Q.eval (k : ℝ))) := by
    rw [polyInterpApprox_eq]
    unfold polyExpSum
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [Polynomial.eval_add, unitPhase_add]
    ring
  rw [hdiff]
  refine le_trans (norm_sum_le _ _) ?_
  have hterm : ∀ k ∈ Finset.range N,
      ‖((((k : ℝ) : ℂ)) ^ l * unitPhase (P₀.eval (k : ℝ))) *
          (unitPhase (Q.eval (k : ℝ)) - unitPhaseTaylor D (Q.eval (k : ℝ)))‖ ≤
        (N : ℝ) ^ l * (ρ ^ D / (D.factorial : ℝ) * 2) := by
    intro k hk
    rw [norm_mul, norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_real,
      Real.norm_eq_abs, abs_of_nonneg (Nat.cast_nonneg _)]
    have hx := hQ k hk
    have hx0 : 0 ≤ 2 * Real.pi * |Q.eval (k : ℝ)| := by positivity
    have hnorm := norm_twoPiI_real (Q.eval (k : ℝ))
    have hratio : ‖2 * (Real.pi : ℂ) * Complex.I * ((Q.eval (k : ℝ) : ℝ) : ℂ)‖ /
        (D.succ : ℝ) ≤ 1 / 2 := by
      rw [hnorm]
      exact le_trans (div_le_div_of_nonneg_right hx (by positivity)) hρ
    have htay := norm_unitPhase_sub_taylor_le D (Q.eval (k : ℝ)) hratio
    rw [hnorm] at htay
    have hpow : (2 * Real.pi * |Q.eval (k : ℝ)|) ^ D ≤ ρ ^ D := pow_le_pow_left₀ hx0 hx D
    have hbound : ‖unitPhase (Q.eval (k : ℝ)) - unitPhaseTaylor D (Q.eval (k : ℝ))‖ ≤
        ρ ^ D / (D.factorial : ℝ) * 2 :=
      le_trans htay (mul_le_mul_of_nonneg_right
        (div_le_div_of_nonneg_right hpow (by positivity)) (by norm_num))
    have hkN : (k : ℝ) ^ l ≤ (N : ℝ) ^ l :=
      pow_le_pow_left₀ (Nat.cast_nonneg _) (by exact_mod_cast (Finset.mem_range.mp hk).le) l
    exact mul_le_mul hkN hbound (norm_nonneg _) (by positivity)
  refine le_trans (Finset.sum_le_sum hterm) (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  ring

end ThreeTen
end DirichletDivisor
