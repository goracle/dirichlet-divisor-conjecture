module

public import DirichletDivisor.ThreeTen.RhoDerivNumerators

set_option linter.style.whitespace false

@[expose] public section

/-!
# Large-rho decay of the rho-derivative coefficients

For `j < m` the numerator `rhoDerivNumerator m j` has degree at most
`3*m + j - 2`, one more than the crude bound `3*m + j - 1` allows, because the
leading terms cancel exactly in the step from the diagonal.  Dividing by
`(1 + rho^2)^(2*m) ≥ rho^(4*m)` gives the decay `rho^{-(m-j+2)}` for `rho ≥ 1`.
The diagonal coefficient is `rhoA^m ≤ 1`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem natDegree_one_add_X_sq_le :
    ((1 : Polynomial ℝ) + Polynomial.X ^ 2).natDegree ≤ 2 :=
  (Polynomial.natDegree_add_le _ _).trans
    (max_le (by simp) (Polynomial.natDegree_X_pow_le 2))

/-- Crude degree bound for one step of the numerator recurrence. -/
theorem natDegree_rec_le (N M : Polynomial ℝ) (c : ℝ) (a b : ℕ)
    (ha : 1 ≤ a) (hN : N.natDegree ≤ a) (hM : M.natDegree ≤ b) :
    (Polynomial.X ^ 2 *
      ((1 + Polynomial.X ^ 2) * N.derivative -
        Polynomial.C c * Polynomial.X * N +
        (1 + Polynomial.X ^ 2) * M)).natDegree ≤ max (a + 3) (b + 4) := by
  have hX2 : ((Polynomial.X : Polynomial ℝ) ^ 2).natDegree ≤ 2 :=
    Polynomial.natDegree_X_pow_le 2
  have h1X2 := natDegree_one_add_X_sq_le
  have hd : N.derivative.natDegree ≤ a - 1 :=
    (Polynomial.natDegree_derivative_le (p := N)).trans (by omega)
  have hT1 : ((1 + Polynomial.X ^ 2) * N.derivative).natDegree ≤ 2 + (a - 1) :=
    (Polynomial.natDegree_mul_le).trans (Nat.add_le_add h1X2 hd)
  have hCX : (Polynomial.C c * Polynomial.X : Polynomial ℝ).natDegree ≤ 1 := by
    refine (Polynomial.natDegree_mul_le).trans ?_
    rw [Polynomial.natDegree_C, zero_add]
    exact Polynomial.natDegree_X_le
  have hT2 : (Polynomial.C c * Polynomial.X * N).natDegree ≤ 1 + a :=
    (Polynomial.natDegree_mul_le).trans (Nat.add_le_add hCX hN)
  have hT3 : ((1 + Polynomial.X ^ 2) * M).natDegree ≤ 2 + b :=
    (Polynomial.natDegree_mul_le).trans (Nat.add_le_add h1X2 hM)
  have hs1 := Polynomial.natDegree_sub_le
    (p := (1 + Polynomial.X ^ 2) * N.derivative)
    (q := Polynomial.C c * Polynomial.X * N)
  have hs2 := Polynomial.natDegree_add_le
    (p := (1 + Polynomial.X ^ 2) * N.derivative -
      Polynomial.C c * Polynomial.X * N)
    (q := (1 + Polynomial.X ^ 2) * M)
  have hout := Polynomial.natDegree_mul_le
    (p := (Polynomial.X : Polynomial ℝ) ^ 2)
    (q := (1 + Polynomial.X ^ 2) * N.derivative -
      Polynomial.C c * Polynomial.X * N + (1 + Polynomial.X ^ 2) * M)
  omega

/-- The exact leading-term cancellation at the diagonal. -/
theorem diag_combo (j : ℕ) :
    (1 + Polynomial.X ^ 2) *
        (Polynomial.X ^ (2 * j + 1 + 1) *
          (1 + Polynomial.X ^ 2) ^ (j + 1) : Polynomial ℝ).derivative -
      Polynomial.C (4 * ((j + 1 : ℕ) : ℝ)) * Polynomial.X *
        (Polynomial.X ^ (2 * j + 1 + 1) * (1 + Polynomial.X ^ 2) ^ (j + 1)) =
    Polynomial.C (2 * ((j + 1 : ℕ) : ℝ)) * Polynomial.X ^ (2 * j + 1) *
      (1 + Polynomial.X ^ 2) ^ (j + 1) := by
  apply Polynomial.funext
  intro x
  simp only [Polynomial.derivative_mul, Polynomial.derivative_pow,
    Polynomial.derivative_add,
    Polynomial.derivative_one, Polynomial.derivative_X,
    Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_add,
    Polynomial.eval_pow, Polynomial.eval_C, Polynomial.eval_X,
    Polynomial.eval_one, Polynomial.eval_zero, Nat.add_sub_cancel,
    Nat.reduceSub]
  push_cast
  ring

theorem natDegree_X_sq_mul_add_le (K L : Polynomial ℝ) (a : ℕ)
    (hK : K.natDegree ≤ a) (hL : L.natDegree ≤ a) :
    (Polynomial.X ^ 2 * (K + L)).natDegree ≤ a + 2 := by
  have h1 := Polynomial.natDegree_mul_le
    (p := (Polynomial.X : Polynomial ℝ) ^ 2) (q := K + L)
  have h2 := Polynomial.natDegree_add_le (p := K) (q := L)
  have h3 : ((Polynomial.X : Polynomial ℝ) ^ 2).natDegree ≤ 2 :=
    Polynomial.natDegree_X_pow_le 2
  omega

/-- The diagonal step: the recurrence output has degree `≤ 4j+5`. -/
theorem natDegree_rec_diag_le (j : ℕ) (M : Polynomial ℝ)
    (hM : M.natDegree ≤ 4 * j + 1) :
    (Polynomial.X ^ 2 *
      ((1 + Polynomial.X ^ 2) *
          (((Polynomial.X : Polynomial ℝ) ^ (2 * (j + 1)) *
            ((1 : Polynomial ℝ) + Polynomial.X ^ 2) ^ (j + 1) :
              Polynomial ℝ)).derivative -
        Polynomial.C (4 * ((j + 1 : ℕ) : ℝ)) * Polynomial.X *
          (Polynomial.X ^ (2 * (j + 1)) * (1 + Polynomial.X ^ 2) ^ (j + 1)) +
        (1 + Polynomial.X ^ 2) * M)).natDegree ≤ 4 * j + 5 := by
  have hc := diag_combo j
  have hpow : ((1 + Polynomial.X ^ 2 : Polynomial ℝ) ^ (j + 1)).natDegree
      ≤ 2 * j + 2 := by
    calc ((1 + Polynomial.X ^ 2 : Polynomial ℝ) ^ (j + 1)).natDegree
        ≤ (j + 1) * (1 + Polynomial.X ^ 2 : Polynomial ℝ).natDegree :=
          Polynomial.natDegree_pow_le
      _ ≤ (j + 1) * 2 := Nat.mul_le_mul_left (j + 1) natDegree_one_add_X_sq_le
      _ = 2 * j + 2 := by ring
  have hK : (Polynomial.C (2 * ((j + 1 : ℕ) : ℝ)) * Polynomial.X ^ (2 * j + 1) *
      (1 + Polynomial.X ^ 2) ^ (j + 1)).natDegree ≤ 4 * j + 3 :=
    (Polynomial.natDegree_mul_le).trans
      (by
        have := Polynomial.natDegree_C_mul_X_pow_le
          (2 * ((j + 1 : ℕ) : ℝ)) (2 * j + 1)
        omega)
  have hL : ((1 + Polynomial.X ^ 2) * M).natDegree ≤ 4 * j + 3 :=
    (Polynomial.natDegree_mul_le).trans
      (by have := natDegree_one_add_X_sq_le; omega)
  calc _ = (Polynomial.X ^ 2 *
        (Polynomial.C (2 * ((j + 1 : ℕ) : ℝ)) * Polynomial.X ^ (2 * j + 1) *
            (1 + Polynomial.X ^ 2) ^ (j + 1) +
          (1 + Polynomial.X ^ 2) * M)).natDegree := by
        rw [show 2 * (j + 1) = 2 * j + 1 + 1 from by ring, ← hc]
    _ ≤ 4 * j + 3 + 2 := natDegree_X_sq_mul_add_le _ _ _ hK hL
    _ = 4 * j + 5 := by ring

theorem natDegree_rhoDerivNumerator_diag_le (m : ℕ) :
    (rhoDerivNumerator m m).natDegree ≤ 4 * m := by
  rw [rhoDerivNumerator_diag]
  have h1 := Polynomial.natDegree_mul_le
    (p := (Polynomial.X : Polynomial ℝ) ^ (2 * m))
    (q := (1 + Polynomial.X ^ 2) ^ m)
  have h2 : ((Polynomial.X : Polynomial ℝ) ^ (2 * m)).natDegree ≤ 2 * m :=
    Polynomial.natDegree_X_pow_le _
  have h3 : ((1 + Polynomial.X ^ 2 : Polynomial ℝ) ^ m).natDegree ≤
      m * (1 + Polynomial.X ^ 2 : Polynomial ℝ).natDegree :=
    Polynomial.natDegree_pow_le
  have h4 : m * (1 + Polynomial.X ^ 2 : Polynomial ℝ).natDegree ≤ m * 2 :=
    Nat.mul_le_mul_left m natDegree_one_add_X_sq_le
  omega

/-- Off the diagonal the numerator has degree `≤ 3m + j - 2`. -/
theorem natDegree_rhoDerivNumerator_off (m j : ℕ) (h : j < m) :
    (rhoDerivNumerator m j).natDegree + 2 ≤ 3 * m + j := by
  induction m generalizing j with
  | zero => omega
  | succ m ih =>
      cases j with
      | zero =>
          have h0 : rhoDerivNumerator (m + 1) 0 = 0 := rfl
          rw [h0, Polynomial.natDegree_zero]
          omega
      | succ j =>
          have hjm : j < m := by omega
          have hb := ih j hjm
          by_cases hlt : j + 1 < m
          · have ha := ih (j + 1) hlt
            rw [rhoDerivNumerator_succ]
            have key := natDegree_rec_le (rhoDerivNumerator m (j + 1))
              (rhoDerivNumerator m j) (4 * (m : ℝ)) (3 * m + j - 1)
              (3 * m + j - 2) (by omega) (by omega) (by omega)
            exact (Nat.add_le_add_right key 2).trans (by omega)
          · have hm : m = j + 1 := by omega
            subst hm
            rw [rhoDerivNumerator_succ, rhoDerivNumerator_diag]
            have key := natDegree_rec_diag_le j (rhoDerivNumerator (j + 1) j)
              (by omega)
            exact (Nat.add_le_add_right key 2).trans (by omega)

/-- Polynomial values at `x ≥ 1` are controlled by the degree. -/
theorem abs_eval_le_of_one_le (p : Polynomial ℝ) (x : ℝ) (hx : 1 ≤ x) :
    |p.eval x| ≤
      (∑ i ∈ Finset.range (p.natDegree + 1), |p.coeff i|) * x ^ p.natDegree := by
  rw [Polynomial.eval_eq_sum_range, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [abs_mul, abs_pow, abs_of_nonneg (by linarith : (0 : ℝ) ≤ x)]
  have hi' : i ≤ p.natDegree := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
  exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hx hi') (abs_nonneg _)

/-- Bound (4), off the diagonal: decay `rho^{-(m-j+2)}` for `rho ≥ 1`. -/
theorem rhoDerivCoeff_large_off (m j : ℕ) (h : j < m) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ rho : ℝ, 1 ≤ rho →
      |rhoDerivCoeff m j rho| ≤ C / rho ^ (m - j + 2) := by
  have hd := natDegree_rhoDerivNumerator_off m j h
  have hB : 0 ≤ ∑ i ∈ Finset.range ((rhoDerivNumerator m j).natDegree + 1),
      |(rhoDerivNumerator m j).coeff i| :=
    Finset.sum_nonneg (fun i _ => abs_nonneg _)
  refine ⟨_, hB, fun rho hrho => ?_⟩
  have hr0 : 0 < rho := by linarith
  have hbound := abs_eval_le_of_one_le (rhoDerivNumerator m j) rho hrho
  have hden : rho ^ (4 * m) ≤ (1 + rho ^ 2) ^ (2 * m) := by
    calc rho ^ (4 * m) = (rho ^ 2) ^ (2 * m) := by ring
      _ ≤ (1 + rho ^ 2) ^ (2 * m) :=
        pow_le_pow_left₀ (by positivity) (by linarith) _
  rw [rhoDerivCoeff_eq_eval_div, abs_div,
    abs_of_nonneg (by positivity : (0 : ℝ) ≤ (1 + rho ^ 2) ^ (2 * m))]
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  calc |(rhoDerivNumerator m j).eval rho| * rho ^ (m - j + 2)
      ≤ ((∑ i ∈ Finset.range ((rhoDerivNumerator m j).natDegree + 1),
            |(rhoDerivNumerator m j).coeff i|) *
          rho ^ (rhoDerivNumerator m j).natDegree) * rho ^ (m - j + 2) :=
        mul_le_mul_of_nonneg_right hbound (by positivity)
    _ = (∑ i ∈ Finset.range ((rhoDerivNumerator m j).natDegree + 1),
            |(rhoDerivNumerator m j).coeff i|) *
          rho ^ ((rhoDerivNumerator m j).natDegree + (m - j + 2)) := by ring
    _ ≤ (∑ i ∈ Finset.range ((rhoDerivNumerator m j).natDegree + 1),
            |(rhoDerivNumerator m j).coeff i|) * rho ^ (4 * m) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hrho (by omega)) hB
    _ ≤ (∑ i ∈ Finset.range ((rhoDerivNumerator m j).natDegree + 1),
            |(rhoDerivNumerator m j).coeff i|) * (1 + rho ^ 2) ^ (2 * m) :=
        mul_le_mul_of_nonneg_left hden hB

/-- The diagonal coefficient is at most one everywhere. -/
theorem rhoDerivCoeff_diag_le_one (m : ℕ) (rho : ℝ) :
    |rhoDerivCoeff m m rho| ≤ 1 := by
  rw [rhoDerivCoeff_diag, abs_of_nonneg (pow_nonneg (rhoA_mem_Icc rho).1 _)]
  exact pow_le_one₀ (rhoA_mem_Icc rho).1 (rhoA_mem_Icc rho).2

end ThreeTen
end DirichletDivisor
