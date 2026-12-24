module

public import DirichletDivisor.FrequencyLocalized.MordellQuadApprox

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Taylor remainder term tends to zero, with an explicit two-step ratio

`T_n = C_n · c^n / n!`, with `C_n = ∫ mordellDom n` in closed form, satisfies

  `T_{n+2} = (K/(n+2)) · T_n`,   `K = (2π c)² / (2b)`,   `b = πσ/2`.

Hence for every `η > 0` there is `n` with `T_n ≤ η` (for `c ≥ 0`).  This is the step that turns the
Taylor remainder bound into a choice of the number of terms from the target accuracy.
-/

open MeasureTheory Real

namespace DirichletDivisor
namespace ThreeTen

/-- The remainder term `T_n = C_n c^n / n!`. -/
noncomputable def mordellTerm (σ U c : ℝ) (n : ℕ) : ℝ :=
  (∫ y : ℝ, mordellDom n σ U y) * c ^ n / (n.factorial : ℝ)

theorem mordellTerm_closed (σ U c : ℝ) (hσ : 0 < σ) (n : ℕ) :
    mordellTerm σ U c n =
      (2 * Real.pi) ^ n * Real.exp ((Real.pi * U) ^ 2 / (Real.pi * σ / 2)) *
        ((Real.pi * σ / 2) ^ (-((n : ℝ) + 1) / 2) * Real.Gamma (((n : ℝ) + 1) / 2)) *
        c ^ n / (n.factorial : ℝ) := by
  unfold mordellTerm
  rw [integral_mordellDom n σ U hσ, integral_abs_pow_mul_exp_neg n (Real.pi * σ / 2)
    (div_pos (mul_pos Real.pi_pos hσ) two_pos)]

/-- The two-step ratio. -/
theorem mordellTerm_add_two (σ U c : ℝ) (hσ : 0 < σ) (n : ℕ) :
    mordellTerm σ U c (n + 2) =
      ((2 * Real.pi * c) ^ 2 / (2 * (Real.pi * σ / 2))) / ((n : ℝ) + 2) * mordellTerm σ U c n := by
  have hb : 0 < Real.pi * σ / 2 := div_pos (mul_pos Real.pi_pos hσ) two_pos
  rw [mordellTerm_closed σ U c hσ, mordellTerm_closed σ U c hσ]
  -- Gamma recurrence at x = (n+1)/2
  have hx : (((n : ℝ) + 1) / 2) ≠ 0 := by positivity
  have hG : Real.Gamma ((((n + 2 : ℕ) : ℝ) + 1) / 2) = ((n : ℝ) + 1) / 2 *
      Real.Gamma (((n : ℝ) + 1) / 2) := by
    have : ((((n + 2 : ℕ) : ℝ) + 1) / 2) = ((n : ℝ) + 1) / 2 + 1 := by push_cast; ring
    rw [this, Real.Gamma_add_one hx]
  have hpow : (Real.pi * σ / 2) ^ (-((((n + 2 : ℕ) : ℝ)) + 1) / 2) =
      (Real.pi * σ / 2) ^ (-((n : ℝ) + 1) / 2) * (Real.pi * σ / 2)⁻¹ := by
    have : -((((n + 2 : ℕ) : ℝ)) + 1) / 2 = -((n : ℝ) + 1) / 2 + (-1) := by push_cast; ring
    rw [this, Real.rpow_add hb, Real.rpow_neg_one]
  have hfac : ((n + 2).factorial : ℝ) = ((n : ℝ) + 2) * ((n : ℝ) + 1) * (n.factorial : ℝ) := by
    rw [Nat.factorial_succ, Nat.factorial_succ]; push_cast; ring
  rw [hG, hpow, hfac]
  have hf : (n.factorial : ℝ) ≠ 0 := by positivity
  field_simp
  ring

/-- **Decay:** for `c ≥ 0` the remainder terms tend to zero, so each `η > 0` has an `n` with `T_n ≤ η`. -/
theorem exists_mordellTerm_le (σ U c : ℝ) (hσ : 0 < σ) (hc : 0 ≤ c) (η : ℝ) (hη : 0 < η) :
    ∃ n : ℕ, mordellTerm σ U c n ≤ η := by
  set K : ℝ := (2 * Real.pi * c) ^ 2 / (2 * (Real.pi * σ / 2)) with hK
  have hK0 : 0 ≤ K := by
    rw [hK]; have hb : 0 < 2 * (Real.pi * σ / 2) := by positivity
    exact div_nonneg (sq_nonneg _) hb.le
  -- choose N0 with K/(m+2) ≤ 1/2 for all m ≥ N0
  obtain ⟨N0, hN0⟩ := exists_nat_gt (2 * K)
  have hnonneg : ∀ n : ℕ, 0 ≤ mordellTerm σ U c n := by
    intro n
    unfold mordellTerm
    refine div_nonneg (mul_nonneg ?_ (pow_nonneg hc n)) (Nat.cast_nonneg _)
    exact MeasureTheory.integral_nonneg fun y => by unfold mordellDom; positivity
  have hratio : ∀ m : ℕ, N0 ≤ m → K / ((m : ℝ) + 2) ≤ 1 / 2 := by
    intro m hm
    rw [div_le_iff₀ (by positivity)]
    have : (N0 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  -- geometric decay along the even-step sequence from N0
  have hgeom : ∀ j : ℕ, mordellTerm σ U c (N0 + 2 * j) ≤
      (1 / 2) ^ j * mordellTerm σ U c N0 := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
      have hstep : N0 + 2 * (j + 1) = (N0 + 2 * j) + 2 := by ring
      rw [hstep, mordellTerm_add_two σ U c hσ]
      have hm : N0 ≤ N0 + 2 * j := Nat.le_add_right _ _
      have hr := hratio (N0 + 2 * j) hm
      have hq : K / (((N0 + 2 * j : ℕ) : ℝ) + 2) ≤ 1 / 2 := by exact_mod_cast hr
      have hK' : (2 * Real.pi * c) ^ 2 / (2 * (Real.pi * σ / 2)) = K := hK.symm
      rw [hK'] at *
      calc K / (((N0 + 2 * j : ℕ) : ℝ) + 2) * mordellTerm σ U c (N0 + 2 * j)
          ≤ (1 / 2) * mordellTerm σ U c (N0 + 2 * j) :=
            mul_le_mul_of_nonneg_right hq (hnonneg _)
        _ ≤ (1 / 2) * ((1 / 2) ^ j * mordellTerm σ U c N0) :=
            mul_le_mul_of_nonneg_left ih (by norm_num)
        _ = (1 / 2) ^ (j + 1) * mordellTerm σ U c N0 := by ring
  -- pick j large enough
  have hT0 := hnonneg N0
  have hT1 : 0 < mordellTerm σ U c N0 + 1 := by linarith
  obtain ⟨j, hj⟩ := exists_pow_lt_of_lt_one (div_pos hη hT1) (by norm_num : (1 / 2 : ℝ) < 1)
  refine ⟨N0 + 2 * j, ?_⟩
  have hpowpos : 0 ≤ (1 / 2 : ℝ) ^ j := by positivity
  calc mordellTerm σ U c (N0 + 2 * j) ≤ (1 / 2) ^ j * mordellTerm σ U c N0 := hgeom j
    _ ≤ (1 / 2) ^ j * (mordellTerm σ U c N0 + 1) := by
        exact mul_le_mul_of_nonneg_left (by linarith) hpowpos
    _ ≤ η := by
        have := (lt_div_iff₀ hT1).mp hj
        linarith

end ThreeTen
end DirichletDivisor
