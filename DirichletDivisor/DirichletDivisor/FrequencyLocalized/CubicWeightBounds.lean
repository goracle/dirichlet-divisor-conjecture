module

public import DirichletDivisor.FrequencyLocalized.CubicFarParamBounds

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed-form bound on the far weight, and closed `Λ` for Lemma 5.3

`‖farCoeff l i‖ ≤ l!`, hence `farWeightSum l w z ≤ 2 (l+1)! M^l` for `|w|, |z| ≤ M`, `M ≥ 1`.
This removes the `W_max` / `Λ` assumptions of `near_explicit_exists_bounded` and
`far_explicit_exists_bounded`: take `Λ = max 1 (...)` with `W = 1 + 2 (l+T+1)! M^{l+T}`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem norm_farCoeff_le (l i : ℕ) : ‖farCoeff l i‖ ≤ (l.factorial : ℝ) := by
  unfold farCoeff
  have hpi : (0 : ℝ) < 2 * Real.pi := by positivity
  have hI : ‖(1 : ℂ) / (2 * (Real.pi : ℂ) * Complex.I)‖ ≤ 1 := by
    have h : (2 * (Real.pi : ℂ) * Complex.I) = ((2 * Real.pi : ℝ) : ℂ) * Complex.I := by
      push_cast; ring
    rw [h, norm_div, norm_one, norm_mul, Complex.norm_real, Complex.norm_I, mul_one,
      Real.norm_eq_abs, abs_of_pos hpi]
    rw [div_le_one hpi]
    linarith [Real.pi_gt_three]
  have h1 : ‖((-1 : ℂ) ^ (l - i) * ((l.factorial : ℕ) : ℂ) / ((i.factorial : ℕ) : ℂ))‖ ≤
      (l.factorial : ℝ) := by
    rw [norm_div, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul,
      Complex.norm_natCast, Complex.norm_natCast]
    have hi : (1 : ℝ) ≤ (i.factorial : ℝ) := by exact_mod_cast Nat.one_le_iff_ne_zero.2
      (Nat.factorial_ne_zero i)
    exact div_le_self (Nat.cast_nonneg _) hi
  rw [norm_mul, norm_pow]
  calc ‖((-1 : ℂ) ^ (l - i) * ((l.factorial : ℕ) : ℂ) / ((i.factorial : ℕ) : ℂ))‖ *
        ‖(1 : ℂ) / (2 * (Real.pi : ℂ) * Complex.I)‖ ^ (l - i + 1)
      ≤ (l.factorial : ℝ) * 1 := by
        refine mul_le_mul h1 ?_ (by positivity) (Nat.cast_nonneg _)
        exact pow_le_one₀ (norm_nonneg _) hI
    _ = (l.factorial : ℝ) := mul_one _

theorem farWeightSum_le (l : ℕ) (w z M : ℝ) (hM1 : 1 ≤ M) (hw : |w| ≤ M) (hz : |z| ≤ M) :
    farWeightSum l w z ≤ 2 * ((l + 1).factorial : ℝ) * M ^ l := by
  unfold farWeightSum
  have hM0 : 0 ≤ M := by linarith
  have hterm : ∀ i ∈ Finset.range (l + 1),
      ‖farCoeff l i‖ * (|z| ^ i + |w| ^ i) ≤ (l.factorial : ℝ) * (2 * M ^ l) := by
    intro i hi
    have hil : i ≤ l := Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)
    have hz' : |z| ^ i ≤ M ^ l :=
      (pow_le_pow_left₀ (abs_nonneg _) hz i).trans (pow_le_pow_right₀ hM1 hil)
    have hw' : |w| ^ i ≤ M ^ l :=
      (pow_le_pow_left₀ (abs_nonneg _) hw i).trans (pow_le_pow_right₀ hM1 hil)
    exact mul_le_mul (norm_farCoeff_le l i) (by linarith) (by positivity) (Nat.cast_nonneg _)
  refine (Finset.sum_le_sum hterm).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have hfac : ((l + 1).factorial : ℝ) = ((l : ℝ) + 1) * (l.factorial : ℝ) := by
    rw [Nat.factorial_succ]; push_cast; ring
  rw [hfac]
  push_cast
  apply le_of_eq
  ring

/-- Bound on the weight in every near piece. -/
theorem nearWeight_le (l T N : ℕ) (w z M : ℝ) (hwz : w ≤ z) (hN : 0 < N) (hM1 : 1 ≤ M)
    (hw : |w| ≤ M) (hz : |z| ≤ M) (k i : ℕ) (hk : k < N) (hi : i < T) :
    1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
        (w + ((k : ℝ) + 1) * ((z - w) / N)) ≤
      1 + 2 * ((l + T + 1).factorial : ℝ) * M ^ (l + T) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hh : 0 ≤ (z - w) / N := div_nonneg (sub_nonneg.2 hwz) hN'.le
  have hk' : (k : ℝ) + 1 ≤ N := by exact_mod_cast hk
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hNh : (N : ℝ) * ((z - w) / N) = z - w := by field_simp
  have hlow : w ≤ w + (k : ℝ) * ((z - w) / N) := by nlinarith
  have hhigh1 : w + (k : ℝ) * ((z - w) / N) ≤ z := by nlinarith
  have hhigh2 : w + ((k : ℝ) + 1) * ((z - w) / N) ≤ z := by nlinarith
  have hlow2 : w ≤ w + ((k : ℝ) + 1) * ((z - w) / N) := by nlinarith
  have hwM := abs_le.1 hw
  have hzM := abs_le.1 hz
  have hp1 : |w + (k : ℝ) * ((z - w) / N)| ≤ M := abs_le.2 ⟨by linarith, by linarith⟩
  have hp2 : |w + ((k : ℝ) + 1) * ((z - w) / N)| ≤ M := abs_le.2 ⟨by linarith, by linarith⟩
  have h := farWeightSum_le (l + i) _ _ M hM1 hp1 hp2
  have hfac : ((l + i + 1).factorial : ℝ) ≤ ((l + T + 1).factorial : ℝ) := by
    exact_mod_cast Nat.factorial_le (by omega)
  have hpow : M ^ (l + i) ≤ M ^ (l + T) := pow_le_pow_right₀ hM1 (by omega)
  have : 2 * ((l + i + 1).factorial : ℝ) * M ^ (l + i) ≤
      2 * ((l + T + 1).factorial : ℝ) * M ^ (l + T) :=
    mul_le_mul (by linarith) hpow (by positivity) (by positivity)
  linarith

/-- The closed `Λ` for the near range. -/
noncomputable def nearLam (l T N : ℕ) (η M : ℝ) : ℝ :=
  max 1 (2 * N * Real.exp (26 * ((l : ℝ) + 1)) *
    (1 + 2 * ((l + T + 1).factorial : ℝ) * M ^ (l + T)) / η)

/-- The closed `Λ` for the far range. -/
noncomputable def farLam (l : ℕ) (η M : ℝ) : ℝ :=
  max 1 ((1 + 2 * ((l + 1).factorial : ℝ) * M ^ l) / η)

theorem nearLam_ok (l T N : ℕ) (t w z R η M : ℝ) (hη : 0 < η) (hN : 0 < N)
    (hwz : w ≤ z) (hM1 : 1 ≤ M) (hw : |w| ≤ M) (hz : |z| ≤ M)
    (ht : |t| ≤ 2 * l + 2) (hR0 : 0 ≤ R) (hR1 : R ≤ 1) :
    ∀ k < N, ∀ i < T, 1 / nearEta l t w z R η N k i ≤ nearLam l T N η M := by
  intro k hk i hi
  refine (nearEta_inv_le l t w z R η hη N k i hN ht hR0 hR1 _
    (nearWeight_le l T N w z M hwz hN hM1 hw hz k i hk hi)).trans (le_max_right _ _)

theorem farLam_ok (l : ℕ) (w z η M : ℝ) (hη : 0 < η) (hM1 : 1 ≤ M)
    (hw : |w| ≤ M) (hz : |z| ≤ M) :
    (1 + farWeightSum l w z) / η ≤ farLam l η M := by
  refine le_trans ?_ (le_max_right _ _)
  rw [div_eq_mul_inv, div_eq_mul_inv]
  refine mul_le_mul_of_nonneg_right ?_ (inv_nonneg.2 hη.le)
  linarith [farWeightSum_le l w z M hM1 hw hz]

end ThreeTen
end DirichletDivisor
