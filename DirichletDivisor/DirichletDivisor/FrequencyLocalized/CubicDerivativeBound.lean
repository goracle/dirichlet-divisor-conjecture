module

public import DirichletDivisor.FrequencyLocalized.CubicEulerMaclaurin

@[expose] public section

set_option linter.style.whitespace false

/-!
# Derivative bound for the weighted cubic phase (Hiary Lemma 5.2, WP C3, part 2)

`f(y) = (y/K)^j e(c y³ + x y)` has `f^{(m)}(y) = P_m(y) e(c y³ + x y)` where
`P_0 = (X/K)^j` and `P_{m+1} = 2πi (x + 3c X²) P_m + P_m'` (Hiary's recursion (5.4)).

We prove, for `K ≥ 1`, real `x c`, and `|y| ≤ K`,

  `‖f^{(m)}(y)‖ ≤ (2π(|x| + 3|c|K²) + (2m+j)/K)^m`.

With `|x| ≤ 3/4` and `c ≥ 0` the base is `6π c K² + 3π/2 + (2m+j)/K`, exactly Hiary's (5.3).
The proof uses the weighted coefficient norm `cubW κ d P = ∑_{l ≤ d} ‖coeff P l‖ κ^l`, which
dominates `‖P(y)‖` on `|y| ≤ κ`, is subadditive, scales under `C a *`, multiplies by `κ²` under
`X² *`, and is multiplied by at most `d/κ` under differentiation.  The step `m → m+1` therefore
multiplies the bound by `2π(|x|+3|c|κ²) + (2m+j)/κ`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Polynomial

/-- Hiary's polynomial `P_m`, recursion (5.4). -/
noncomputable def cubicP (K j : ℕ) (x c : ℝ) : ℕ → ℂ[X]
  | 0 => C (((K : ℂ)⁻¹) ^ j) * X ^ j
  | m + 1 => C (2 * (Real.pi : ℂ) * Complex.I) *
        (C (x : ℂ) * cubicP K j x c m + C (3 * (c : ℂ)) * (X ^ 2 * cubicP K j x c m)) +
      derivative (cubicP K j x c m)

theorem iteratedDeriv_cubicIntegrand (K j : ℕ) (x c : ℝ) (m : ℕ) :
    iteratedDeriv m (cubicIntegrand K j x c) =
      fun y : ℝ => (cubicP K j x c m).eval (y : ℂ) * unitPhase (c * y ^ 3 + x * y) := by
  induction m with
  | zero =>
    rw [iteratedDeriv_zero]
    funext y
    simp only [cubicIntegrand, cubicP, eval_mul, eval_C, eval_pow, eval_X]
    push_cast
    rw [div_eq_inv_mul, mul_pow]
  | succ m ih =>
    rw [iteratedDeriv_succ, ih]
    funext y
    apply HasDerivAt.deriv
    have hP : HasDerivAt (fun t : ℝ => (cubicP K j x c m).eval (t : ℂ))
        ((derivative (cubicP K j x c m)).eval (y : ℂ)) y :=
      ((cubicP K j x c m).hasDerivAt (y : ℂ)).comp_ofReal
    have hq : HasDerivAt (fun t : ℝ => c * t ^ 3 + x * t) (3 * c * y ^ 2 + x) y := by
      have h := ((hasDerivAt_pow 3 y).const_mul c).add ((hasDerivAt_id y).const_mul x)
      exact h.congr_deriv (by norm_num <;> ring)
    have hin : HasDerivAt
        (fun t : ℝ => 2 * (Real.pi : ℂ) * Complex.I * ((c * t ^ 3 + x * t : ℝ) : ℂ))
        (2 * (Real.pi : ℂ) * Complex.I * ((3 * c * y ^ 2 + x : ℝ) : ℂ)) y :=
      hq.ofReal_comp.const_mul _
    have hph := hin.cexp
    have hprod := hP.mul hph
    refine hprod.congr_deriv ?_
    simp only [cubicP, unitPhase, eval_add, eval_mul, eval_C, eval_pow, eval_X]
    push_cast
    ring

/-- Weighted coefficient norm. -/
noncomputable def cubW (κ : ℝ) (d : ℕ) (P : ℂ[X]) : ℝ :=
  ∑ l ∈ range (d + 1), ‖P.coeff l‖ * κ ^ l

theorem cubW_nonneg {κ : ℝ} (hκ : 0 ≤ κ) (d : ℕ) (P : ℂ[X]) : 0 ≤ cubW κ d P :=
  sum_nonneg fun l _ => by positivity

theorem cubW_eval_le {κ : ℝ} (hκ : 0 ≤ κ) {y : ℂ} (hy : ‖y‖ ≤ κ) {d : ℕ} {P : ℂ[X]}
    (hd : P.natDegree ≤ d) : ‖P.eval y‖ ≤ cubW κ d P := by
  rw [eval_eq_sum_range' (n := d + 1) (by omega) y]
  refine (norm_sum_le _ _).trans (sum_le_sum fun l _ => ?_)
  rw [norm_mul, norm_pow]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hy l) (norm_nonneg _)

theorem cubW_C_mul (κ : ℝ) (d : ℕ) (a : ℂ) (P : ℂ[X]) :
    cubW κ d (C a * P) = ‖a‖ * cubW κ d P := by
  unfold cubW
  rw [mul_sum]
  refine sum_congr rfl fun l _ => ?_
  rw [coeff_C_mul, norm_mul]
  ring

theorem cubW_add_le (κ : ℝ) (hκ : 0 ≤ κ) (d : ℕ) (P Q : ℂ[X]) :
    cubW κ d (P + Q) ≤ cubW κ d P + cubW κ d Q := by
  unfold cubW
  rw [← sum_add_distrib]
  refine sum_le_sum fun l _ => ?_
  rw [coeff_add, ← add_mul]
  exact mul_le_mul_of_nonneg_right (norm_add_le _ _) (by positivity)

theorem cubW_X_sq_mul (κ : ℝ) (d : ℕ) (P : ℂ[X]) :
    cubW κ (d + 2) (X ^ 2 * P) = κ ^ 2 * cubW κ d P := by
  have h2 : ∀ l, (X ^ 2 * P).coeff (l + 1 + 1) = P.coeff l := fun l => by
    have := coeff_X_pow_mul P 2 l
    simpa using this
  have h0 : (X ^ 2 * P).coeff 0 = 0 := by simp [coeff_X_pow_mul']
  have h1 : (X ^ 2 * P).coeff 1 = 0 := by simp [coeff_X_pow_mul']
  unfold cubW
  rw [show d + 2 + 1 = (d + 1) + 1 + 1 by ring, sum_range_succ', sum_range_succ']
  simp only [h2, h0, h1, norm_zero, zero_mul, add_zero, zero_add, mul_sum]
  refine sum_congr rfl fun l _ => ?_
  ring

theorem cubW_eq_of_natDegree_le (κ : ℝ) {d d' : ℕ} {P : ℂ[X]} (hd : P.natDegree ≤ d)
    (hdd : d ≤ d') : cubW κ d' P = cubW κ d P := by
  unfold cubW
  symm
  apply Finset.sum_subset (Finset.range_mono (by omega))
  intro l _ hn
  have hl : d < l := by
    simp only [Finset.mem_range, not_lt] at hn
    omega
  rw [coeff_eq_zero_of_natDegree_lt (by omega)]
  simp

theorem cubW_derivative_le {κ : ℝ} (hκ : 0 < κ) {d : ℕ} {P : ℂ[X]} (hd : P.natDegree ≤ d) :
    cubW κ d (derivative P) ≤ ((d : ℝ) / κ) * cubW κ d P := by
  set g : ℕ → ℝ := fun l => ‖P.coeff l‖ * κ ^ l with hg
  have key : ∑ l ∈ range (d + 1), g (l + 1) ≤ ∑ l ∈ range (d + 1), g l := by
    have e1 := sum_range_succ' g (d + 1)
    have e2 := sum_range_succ g (d + 1)
    have hz : g (d + 1) = 0 := by
      simp [hg, coeff_eq_zero_of_natDegree_lt (show P.natDegree < d + 1 by omega)]
    have h0 : 0 ≤ g 0 := by simp only [hg]; positivity
    linarith
  have hterm : ∀ l ∈ range (d + 1),
      ‖(derivative P).coeff l‖ * κ ^ l ≤ ((d : ℝ) / κ) * g (l + 1) := by
    intro l _
    rw [coeff_derivative, norm_mul]
    have hn : ‖((l : ℂ) + 1)‖ = (l : ℝ) + 1 := by
      have e : ((l : ℂ) + 1) = (((l : ℝ) + 1 : ℝ) : ℂ) := by push_cast; ring
      rw [e, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    rw [hn]
    by_cases h : P.coeff (l + 1) = 0
    · simp [hg, h]
    · have hl : l + 1 ≤ d := le_of_not_gt fun hlt =>
        h (coeff_eq_zero_of_natDegree_lt (by omega))
      have hl' : ((l : ℝ) + 1) ≤ d := by exact_mod_cast hl
      calc ‖P.coeff (l + 1)‖ * ((l : ℝ) + 1) * κ ^ l
          = ‖P.coeff (l + 1)‖ * κ ^ l * ((l : ℝ) + 1) := by ring
        _ ≤ ‖P.coeff (l + 1)‖ * κ ^ l * d :=
            mul_le_mul_of_nonneg_left hl' (by positivity)
        _ = ((d : ℝ) / κ) * g (l + 1) := by
            simp only [hg]
            field_simp
            ring
  calc cubW κ d (derivative P)
      ≤ ∑ l ∈ range (d + 1), ((d : ℝ) / κ) * g (l + 1) := sum_le_sum hterm
    _ = ((d : ℝ) / κ) * ∑ l ∈ range (d + 1), g (l + 1) := by rw [mul_sum]
    _ ≤ ((d : ℝ) / κ) * ∑ l ∈ range (d + 1), g l :=
        mul_le_mul_of_nonneg_left key (by positivity)
    _ = ((d : ℝ) / κ) * cubW κ d P := rfl

theorem cubicP_natDegree_le (K j : ℕ) (x c : ℝ) (m : ℕ) :
    (cubicP K j x c m).natDegree ≤ 2 * m + j := by
  induction m with
  | zero =>
    simp only [cubicP, Nat.mul_zero, Nat.zero_add]
    exact (natDegree_C_mul_le _ _).trans (natDegree_X_pow_le j)
  | succ m ih =>
    have hX : (X ^ 2 * cubicP K j x c m).natDegree ≤ 2 * (m + 1) + j := by
      refine (natDegree_mul_le).trans ?_
      have : (X ^ 2 : ℂ[X]).natDegree ≤ 2 := natDegree_X_pow_le 2
      omega
    have hP : (cubicP K j x c m).natDegree ≤ 2 * (m + 1) + j := by omega
    have hD : (derivative (cubicP K j x c m)).natDegree ≤ 2 * (m + 1) + j :=
      (natDegree_derivative_le _).trans (by omega)
    simp only [cubicP]
    refine (natDegree_add_le _ _).trans (max_le ?_ hD)
    refine (natDegree_C_mul_le _ _).trans ?_
    refine (natDegree_add_le _ _).trans (max_le ?_ ?_)
    · exact (natDegree_C_mul_le _ _).trans hP
    · exact (natDegree_C_mul_le _ _).trans hX

/-- The coefficient-norm bound as a product. -/
theorem cubicP_cubW_le (K j : ℕ) (hK : 0 < K) (x c : ℝ) (m : ℕ) :
    cubW (K : ℝ) (2 * m + j) (cubicP K j x c m) ≤
      ∏ i ∈ range m, (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * i + j) / (K : ℝ)) := by
  have hκ : (0 : ℝ) < K := by exact_mod_cast hK
  induction m with
  | zero =>
    simp only [cubicP, Nat.mul_zero, Nat.zero_add, range_zero, prod_empty]
    unfold cubW
    rw [Finset.sum_eq_single j]
    · simp [coeff_C_mul, coeff_X_pow, hκ.ne']
    · intro l _ hl
      simp [coeff_C_mul, coeff_X_pow, hl]
    · intro h
      exact absurd (mem_range.2 (by omega)) h
  | succ m ih =>
    set d := 2 * m + j with hd
    have hdeg := cubicP_natDegree_le K j x c m
    have hdeg' : (cubicP K j x c m).natDegree ≤ d := hdeg
    have hd2 : 2 * (m + 1) + j = d + 2 := by omega
    rw [hd2, prod_range_succ]
    have hpi : ‖(2 * (Real.pi : ℂ) * Complex.I)‖ = 2 * Real.pi := by
      rw [norm_mul, norm_mul, Complex.norm_I]
      simp [abs_of_pos Real.pi_pos]
    have hx : ‖(x : ℂ)‖ = |x| := by simp
    have h3c : ‖(3 * (c : ℂ))‖ = 3 * |c| := by
      rw [norm_mul]; simp
    have hEq : cubW (K : ℝ) (d + 2) (cubicP K j x c m) = cubW (K : ℝ) d (cubicP K j x c m) :=
      cubW_eq_of_natDegree_le _ hdeg' (by omega)
    have hDeriv : cubW (K : ℝ) (d + 2) (derivative (cubicP K j x c m)) ≤
        ((d : ℝ) / K) * cubW (K : ℝ) d (cubicP K j x c m) := by
      rw [cubW_eq_of_natDegree_le _ ((natDegree_derivative_le _).trans (by omega) : _ ≤ d)
        (by omega)]
      exact cubW_derivative_le hκ hdeg'
    have hW0 := cubW_nonneg hκ.le d (cubicP K j x c m)
    simp only [cubicP]
    calc _ ≤ cubW (K : ℝ) (d + 2) (C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (x : ℂ) * cubicP K j x c m + C (3 * (c : ℂ)) * (X ^ 2 * cubicP K j x c m)))
          + cubW (K : ℝ) (d + 2) (derivative (cubicP K j x c m)) := cubW_add_le _ hκ.le _ _ _
      _ ≤ (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2)) *
            cubW (K : ℝ) d (cubicP K j x c m)
          + ((d : ℝ) / K) * cubW (K : ℝ) d (cubicP K j x c m) := by
        refine add_le_add ?_ hDeriv
        rw [cubW_C_mul, hpi]
        have hsum := cubW_add_le (K : ℝ) hκ.le (d + 2) (C (x : ℂ) * cubicP K j x c m)
          (C (3 * (c : ℂ)) * (X ^ 2 * cubicP K j x c m))
        rw [cubW_C_mul, cubW_C_mul, cubW_X_sq_mul, hEq, hx, h3c] at hsum
        calc 2 * Real.pi * _ ≤ 2 * Real.pi *
              (|x| * cubW (K : ℝ) d (cubicP K j x c m) +
                3 * |c| * ((K : ℝ) ^ 2 * cubW (K : ℝ) d (cubicP K j x c m))) :=
              mul_le_mul_of_nonneg_left hsum (by positivity)
          _ = _ := by ring
      _ ≤ _ := by
        have h := mul_le_mul_of_nonneg_left ih
          (show 0 ≤ 2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (d : ℝ) / K by positivity)
        have hd' : (d : ℝ) = 2 * m + j := by rw [hd]; push_cast; ring
        calc _ = (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (d : ℝ) / K) *
              cubW (K : ℝ) d (cubicP K j x c m) := by ring
          _ ≤ _ := by
            rw [hd'] at h ⊢
            exact h.trans (le_of_eq (mul_comm _ _))

/-- **Hiary Lemma 5.2 (derivative bound)** in general form. -/
theorem cubicIntegrand_iteratedDeriv_norm_le (K j : ℕ) (hK : 0 < K) (x c : ℝ) (m : ℕ)
    {y : ℝ} (hy : |y| ≤ K) :
    ‖iteratedDeriv m (cubicIntegrand K j x c) y‖ ≤
      (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * m + j) / (K : ℝ)) ^ m := by
  have hκ : (0 : ℝ) < K := by exact_mod_cast hK
  rw [iteratedDeriv_cubicIntegrand, norm_mul, unitPhase_norm, mul_one]
  have h1 : ‖(cubicP K j x c m).eval (y : ℂ)‖ ≤ cubW (K : ℝ) (2 * m + j) (cubicP K j x c m) :=
    cubW_eval_le hκ.le (by rw [Complex.norm_real, Real.norm_eq_abs]; exact hy)
      (cubicP_natDegree_le K j x c m)
  refine h1.trans ((cubicP_cubW_le K j hK x c m).trans ?_)
  calc ∏ i ∈ range m, (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * i + j) / (K : ℝ))
      ≤ ∏ i ∈ range m, (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * m + j) / (K : ℝ)) := by
        gcongr with i hi
        have hi' : i ≤ m := (mem_range.1 hi).le
        first
          | exact hi'
          | exact_mod_cast hi'
          | (have h1 : (i : ℝ) ≤ m := by exact_mod_cast hi'
             have h2 : (2 * (i : ℝ) + j) / K ≤ (2 * m + j) / K :=
               div_le_div_of_nonneg_right (by linarith) hκ.le
             linarith)
    _ = _ := by rw [prod_const, card_range]

end ThreeTen
end DirichletDivisor
