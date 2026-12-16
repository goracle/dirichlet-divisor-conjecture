module
public import DirichletDivisor.GaussLegendre
public import DirichletDivisor.Schedule

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset Polynomial

/-! # Monomial coefficient norm of the Chebyshev truncation (eqs. (18), (20) of §5)

Let `p_j(t) = T_j(2t-1)`.  The recurrence `p_{j+1} = (4t-2) p_j - p_{j-1}` gives
`‖p_{j+1}‖₁ ≤ 6 ‖p_j‖₁ + ‖p_{j-1}‖₁`, hence `‖p_j‖₁ ≤ Λ^j` with `Λ = 3 + √10`
(`Λ² = 6Λ + 1`).  Combined with the Chebyshev coefficient decay `|c_k| ≤ 2M 2^{-k}` of
`chebyshev_approx_E2`, the degree-`D` truncation, written in monomials, has
`∑_r |c_r| ≤ 3 M (Λ/2)^D`, with uniform error `2 M 2^{-D}` on `[0,1]`.

`‖·‖₁` is formalised through partial sums `l1 n p = ∑_{i<n} ‖coeff i‖` (bounds uniform in `n`).
-/

/-- ℓ¹ norm of the first `n` coefficients. -/
noncomputable def l1 (n : ℕ) (p : ℂ[X]) : ℝ := ∑ i ∈ range n, ‖p.coeff i‖

theorem l1_nonneg (n : ℕ) (p : ℂ[X]) : 0 ≤ l1 n p :=
  Finset.sum_nonneg fun _ _ => norm_nonneg _

theorem l1_sub (n : ℕ) (p q : ℂ[X]) : l1 n (p - q) ≤ l1 n p + l1 n q := by
  unfold l1
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Polynomial.coeff_sub]
  exact norm_sub_le _ _

theorem l1_one (n : ℕ) : l1 n (1 : ℂ[X]) ≤ 1 := by
  cases n with
  | zero => simp [l1]
  | succ m =>
    unfold l1
    rw [Finset.sum_range_succ']
    simp [Polynomial.coeff_one]

theorem lin_coeff_zero (c d : ℂ) (p : ℂ[X]) :
    ((C c * X + C d) * p).coeff 0 = d * p.coeff 0 := by
  have h : (C c * X + C d) * p = C c * (X * p) + C d * p := by ring
  rw [h, coeff_add, coeff_C_mul, coeff_C_mul, coeff_X_mul_zero]
  ring

theorem lin_coeff_succ (c d : ℂ) (p : ℂ[X]) (i : ℕ) :
    ((C c * X + C d) * p).coeff (i + 1) = c * p.coeff i + d * p.coeff (i + 1) := by
  have h : (C c * X + C d) * p = C c * (X * p) + C d * p := by ring
  rw [h, coeff_add, coeff_C_mul, coeff_C_mul, coeff_X_mul]

/-- Multiplication by `c t + d` multiplies the ℓ¹ norm by at most `‖c‖ + ‖d‖`. -/
theorem l1_lin (c d : ℂ) (p : ℂ[X]) (n : ℕ) :
    l1 n ((C c * X + C d) * p) ≤ (‖c‖ + ‖d‖) * l1 n p := by
  cases n with
  | zero => simp [l1]
  | succ m =>
    have h1 : ∑ i ∈ range (m + 1), ‖((C c * X + C d) * p).coeff i‖
        = ∑ i ∈ range m, ‖c * p.coeff i + d * p.coeff (i + 1)‖ + ‖d * p.coeff 0‖ := by
      rw [Finset.sum_range_succ']
      simp only [lin_coeff_succ, lin_coeff_zero]
    have h2 : ∑ i ∈ range (m + 1), ‖p.coeff i‖
        = ∑ i ∈ range m, ‖p.coeff (i + 1)‖ + ‖p.coeff 0‖ := Finset.sum_range_succ' _ _
    have h3 : ∑ i ∈ range m, ‖c * p.coeff i + d * p.coeff (i + 1)‖
        ≤ ‖c‖ * ∑ i ∈ range m, ‖p.coeff i‖ + ‖d‖ * ∑ i ∈ range m, ‖p.coeff (i + 1)‖ := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      calc ‖c * p.coeff i + d * p.coeff (i + 1)‖
          ≤ ‖c * p.coeff i‖ + ‖d * p.coeff (i + 1)‖ := norm_add_le _ _
        _ = ‖c‖ * ‖p.coeff i‖ + ‖d‖ * ‖p.coeff (i + 1)‖ := by rw [norm_mul, norm_mul]
    have h4 : ∑ i ∈ range m, ‖p.coeff i‖ ≤ ∑ i ∈ range (m + 1), ‖p.coeff i‖ := by
      rw [Finset.sum_range_succ]
      linarith [norm_nonneg (p.coeff m)]
    have h5 := mul_le_mul_of_nonneg_left h4 (norm_nonneg c)
    have hd0 : ‖d * p.coeff 0‖ = ‖d‖ * ‖p.coeff 0‖ := norm_mul _ _
    have key : (‖c‖ + ‖d‖) * ∑ i ∈ range (m + 1), ‖p.coeff i‖
        = ‖c‖ * ∑ i ∈ range (m + 1), ‖p.coeff i‖
          + ‖d‖ * (∑ i ∈ range m, ‖p.coeff (i + 1)‖ + ‖p.coeff 0‖) := by
      rw [h2]
      ring
    unfold l1
    rw [h1, key, ← h2]
    rw [hd0]
    nlinarith [h3, h5]

/-! ## The polynomials `p_j(t) = T_j(2t-1)` -/

/-- `p_j(t) = T_j(2t - 1)`. -/
noncomputable def chebP (j : ℕ) : ℂ[X] :=
  (Polynomial.Chebyshev.T ℂ (j : ℤ)).comp (2 * X - 1)

theorem chebP_eval (j : ℕ) (t : ℂ) :
    (chebP j).eval t = (Polynomial.Chebyshev.T ℂ (j : ℤ)).eval (2 * t - 1) := by
  simp [chebP, Polynomial.eval_comp]

theorem chebP_zero : chebP 0 = 1 := by
  simp [chebP]

theorem C_two_eq : (C (2 : ℂ) : ℂ[X]) = 2 := by
  first
    | exact map_ofNat C 2
    | simp
    | norm_num

theorem C_four_eq : (C (4 : ℂ) : ℂ[X]) = 4 := by
  first
    | exact map_ofNat C 4
    | simp
    | norm_num

theorem comp_two (q : ℂ[X]) : (2 : ℂ[X]).comp q = 2 := by
  have h : (C (2 : ℂ)).comp q = C 2 := Polynomial.C_comp
  rwa [C_two_eq] at h

theorem chebP_one : chebP 1 = (C 2 * X + C (-1)) * chebP 0 := by
  have h : chebP 1 = 2 * X - 1 := by
    first
      | (unfold chebP
         rw [Nat.cast_one, Polynomial.Chebyshev.T_one, Polynomial.X_comp])
      | simp [chebP]
  rw [chebP_zero, h, map_neg, map_one, C_two_eq]
  ring

theorem chebP_succ_succ (j : ℕ) :
    chebP (j + 1 + 1) = (C 4 * X + C (-2)) * chebP (j + 1) - chebP j := by
  unfold chebP
  rw [show ((j + 1 + 1 : ℕ) : ℤ) = (j : ℤ) + 2 by push_cast; ring,
    show ((j + 1 : ℕ) : ℤ) = (j : ℤ) + 1 by push_cast; ring,
    Polynomial.Chebyshev.T_add_two]
  simp only [Polynomial.sub_comp, Polynomial.mul_comp, Polynomial.X_comp, comp_two]
  simp only [map_neg, C_two_eq, C_four_eq]
  ring

theorem lam_ge_six : 6 ≤ lam := by
  unfold lam
  have h : (3 : ℝ) ≤ Real.sqrt 10 := by
    by_contra hle
    have hlt : Real.sqrt 10 < 3 := not_le.mp hle
    nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 10 by norm_num), Real.sqrt_nonneg 10,
      mul_pos (sub_pos.2 hlt) (show (0 : ℝ) < 3 + Real.sqrt 10 by positivity)]
  linarith

theorem norm_two_add_one : ‖(2 : ℂ)‖ + ‖(-1 : ℂ)‖ = 3 := by
  first
    | (norm_num; done)
    | (simp; norm_num)
    | simp

theorem norm_four_add_two : ‖(4 : ℂ)‖ + ‖(-2 : ℂ)‖ = 6 := by
  first
    | (norm_num; done)
    | (simp; norm_num)
    | simp

/-- `‖p_j‖₁ ≤ Λ^j` (partial sums, uniformly in `n`), proved for two consecutive indices. -/
theorem chebP_l1 (j : ℕ) :
    (∀ n, l1 n (chebP j) ≤ lam ^ j) ∧ (∀ n, l1 n (chebP (j + 1)) ≤ lam ^ (j + 1)) := by
  induction j with
  | zero =>
    refine ⟨fun n => ?_, fun n => ?_⟩
    · rw [chebP_zero, pow_zero]
      exact l1_one n
    · have h0 : l1 n (chebP 0) ≤ 1 := by
        rw [chebP_zero]
        exact l1_one n
      have h := l1_lin 2 (-1) (chebP 0) n
      rw [← chebP_one, norm_two_add_one] at h
      show l1 n (chebP 1) ≤ lam ^ 1
      rw [pow_one]
      linarith [lam_ge_six]
  | succ j ih =>
    refine ⟨ih.2, fun n => ?_⟩
    rw [chebP_succ_succ]
    have h1 := l1_sub n ((C 4 * X + C (-2)) * chebP (j + 1)) (chebP j)
    have h2 := l1_lin 4 (-2) (chebP (j + 1)) n
    rw [norm_four_add_two] at h2
    have h3 := ih.2 n
    have h4 := ih.1 n
    have h5 : lam ^ (j + 1 + 1) = 6 * lam ^ (j + 1) + lam ^ j := by
      calc lam ^ (j + 1 + 1) = lam ^ j * lam ^ 2 := by ring
        _ = lam ^ j * (6 * lam + 1) := by rw [lam_sq]
        _ = 6 * lam ^ (j + 1) + lam ^ j := by ring
    rw [h5]
    linarith

/-! ## Geometric sum and the coefficient bound -/

theorem geom_le (r : ℝ) (hr : 3 ≤ r) (D : ℕ) :
    ∑ k ∈ range (D + 1), r ^ k ≤ 3 / 2 * r ^ D := by
  induction D with
  | zero => norm_num
  | succ D ih =>
    rw [Finset.sum_range_succ]
    have hp : 0 < r ^ D := pow_pos (by linarith) D
    have : r ^ (D + 1) = r * r ^ D := by ring
    rw [this]
    nlinarith [mul_le_mul_of_nonneg_right hr hp.le]

theorem coeff_sum_chebP (c : ℕ → ℂ) (D i : ℕ) :
    (∑ k ∈ range (D + 1), C (c k) * chebP k).coeff i
      = ∑ k ∈ range (D + 1), (C (c k) * chebP k).coeff i := by
  first
    | exact Polynomial.finsetSum_coeff _ _ _
    | exact Polynomial.finset_sum_coeff _ _ _
    | simpa using map_sum (Polynomial.lcoeff ℂ i) (fun k => C (c k) * chebP k) (range (D + 1))

theorem l1_cheb_sum (c : ℕ → ℂ) (D n : ℕ) :
    l1 n (∑ k ∈ range (D + 1), C (c k) * chebP k)
      ≤ ∑ k ∈ range (D + 1), ‖c k‖ * l1 n (chebP k) := by
  unfold l1
  calc ∑ i ∈ range n, ‖(∑ k ∈ range (D + 1), C (c k) * chebP k).coeff i‖
      ≤ ∑ i ∈ range n, ∑ k ∈ range (D + 1), ‖c k‖ * ‖(chebP k).coeff i‖ := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [coeff_sum_chebP]
        refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => ?_)
        rw [Polynomial.coeff_C_mul, norm_mul]
    _ = ∑ k ∈ range (D + 1), ∑ i ∈ range n, ‖c k‖ * ‖(chebP k).coeff i‖ := Finset.sum_comm
    _ = ∑ k ∈ range (D + 1), ‖c k‖ * ∑ i ∈ range n, ‖(chebP k).coeff i‖ :=
        Finset.sum_congr rfl fun k _ => by rw [Finset.mul_sum]

/-- **Coefficient norm (eq. (18)/(20)).** If `‖c_k‖ ≤ 2 M 2^{-k}` then the degree-`D` partial sum
`∑ c_k p_k`, written in monomials, has `ℓ¹` coefficient norm at most `3 M (Λ/2)^D`. -/
theorem cheb_coeff_l1 (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ k, ‖c k‖ ≤ 2 * M * (1 / 2 : ℝ) ^ k) (D n : ℕ) :
    l1 n (∑ k ∈ range (D + 1), C (c k) * chebP k) ≤ 3 * M * (lam / 2) ^ D := by
  refine (l1_cheb_sum c D n).trans ?_
  have hr3 : 3 ≤ lam / 2 := by linarith [lam_ge_six]
  have hk : ∀ k ∈ range (D + 1), ‖c k‖ * l1 n (chebP k) ≤ 2 * M * (lam / 2) ^ k := by
    intro k _
    have hpow : (1 / 2 : ℝ) ^ k * lam ^ k = (lam / 2) ^ k := by
      rw [← mul_pow]
      congr 1
      ring
    calc ‖c k‖ * l1 n (chebP k) ≤ (2 * M * (1 / 2 : ℝ) ^ k) * lam ^ k :=
          mul_le_mul (hc k) ((chebP_l1 k).1 n) (l1_nonneg _ _)
            (mul_nonneg (mul_nonneg (by norm_num) hM) (by positivity))
      _ = 2 * M * ((1 / 2 : ℝ) ^ k * lam ^ k) := by ring
      _ = 2 * M * (lam / 2) ^ k := by rw [hpow]
  calc ∑ k ∈ range (D + 1), ‖c k‖ * l1 n (chebP k)
      ≤ ∑ k ∈ range (D + 1), 2 * M * (lam / 2) ^ k := Finset.sum_le_sum hk
    _ = 2 * M * ∑ k ∈ range (D + 1), (lam / 2) ^ k := by rw [Finset.mul_sum]
    _ ≤ 2 * M * (3 / 2 * (lam / 2) ^ D) :=
        mul_le_mul_of_nonneg_left (geom_le _ hr3 D) (by linarith)
    _ = 3 * M * (lam / 2) ^ D := by ring

/-- **Block polynomial approximation (eqs. (18), (20)).**
For `f` holomorphic on an open `U ⊇ E₂` and bounded by `M ≥ 0` on `E₂`, the degree-`D`
Chebyshev truncation, as a polynomial in `t`, approximates `f` uniformly on `[0,1]` within
`2 M 2^{-D}` and has monomial coefficient norm at most `3 M (Λ/2)^D`. -/
theorem chebyshev_poly_approx (f : ℂ → ℂ) (U : Set ℂ) (hU : IsOpen U)
    (hf : DifferentiableOn ℂ f U) (hsub : filledE2 ⊆ U) (M : ℝ)
    (hM : ∀ t ∈ filledE2, ‖f t‖ ≤ M) (hM0 : 0 ≤ M) (D : ℕ) :
    ∃ P : ℂ[X],
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 → ‖f (x : ℂ) - P.eval (x : ℂ)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ D) ∧
      ∀ n, l1 n P ≤ 3 * M * (lam / 2) ^ D := by
  obtain ⟨c, hc, happ⟩ := chebyshev_approx_E2 f U hU hf hsub M hM
  refine ⟨∑ k ∈ range (D + 1), C (c k) * chebP k, fun x h0 h1 => ?_,
    fun n => cheb_coeff_l1 c M hM0 hc D n⟩
  have hs : (∑ k ∈ range (D + 1), C (c k) * chebP k).eval (x : ℂ)
      = ∑ k ∈ range (D + 1), (C (c k) * chebP k).eval (x : ℂ) := by
    first
      | exact Polynomial.eval_finsetSum _ _ _
      | exact Polynomial.eval_finset_sum _ _ _
      | simpa using map_sum (Polynomial.evalRingHom (x : ℂ)) (fun k => C (c k) * chebP k)
          (range (D + 1))
  have h : (∑ k ∈ range (D + 1), C (c k) * chebP k).eval (x : ℂ)
      = ∑ k ∈ range (D + 1),
          c k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1) := by
    rw [hs]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval_mul, Polynomial.eval_C, chebP_eval]
  rw [h]
  exact happ D x h0 h1

end DirichletDivisor
