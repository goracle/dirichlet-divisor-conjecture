module

public import DirichletDivisor.FrequencyLocalized.CubicDerivativeBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Expanding Hiary's derivative polynomial in powers of `x` (WP C9)

`iteratedDeriv m (cubicIntegrand K j x c) y = (cubicP K j x c m).eval y * e(c y³ + x y)`, and the
recursion (5.4)

  `P_{m+1} = 2πi (x P_m + 3c X² P_m) + P_m'`

multiplies by `x` at most once per step, so `P_m` is a polynomial in `x` of degree `≤ m` whose
coefficients `cubicPX K j c m l` do **not** depend on `x`:

  `cubicP K j x c m = ∑_{l ≤ m} x^l · cubicPX K j c m l`.

This is what turns every Euler–Maclaurin endpoint term into a finite combination of Lemma 5.3
integrands: the `m`-th endpoint term paired against `F` is

  `∫ F(x) · (cubicP K j x c m).eval y · e(c y³ + x y) dx
      = ∑_{l ≤ m} (cubicPX K j c m l).eval y · e(c y³) · ∫ F(x) · x^l · e(x y) dx`,

and each `∫ F(x) x^l e(x y) dx` is exactly the object `lemma53_closed` evaluates (with `t = y`).
Without this expansion the `x` sits inside the polynomial's coefficients and the integral is not of
Lemma 5.3's form.

Main results:
* `cubicPX` — the `x`-free coefficient polynomials, with the recursion read off from (5.4);
* `cubicPX_eq_zero_of_lt` — `cubicPX K j c m l = 0` for `m < l` (degree `≤ m` in `x`);
* `cubicP_eq_sum_x_pow` — the expansion itself;
* `iteratedDeriv_cubicIntegrand_x_expand` — the expansion at the level of the derivative;
* `cubicPX_natDegree_le`, `cubicPX_cubW_le` — degree and coefficient-size bounds, the latter being
  `cubicP_cubW_le` with `|x|` replaced by `1` (the `x` having been pulled out front).
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial Finset

/-- The `x`-free coefficient polynomials of `cubicP`: `cubicPX K j c m l` is the coefficient of
`x^l` in `cubicP K j x c m`.  Substituting `P_m = ∑_l x^l Q_{m,l}` into (5.4) gives

  `Q_{m+1,l} = 2πi Q_{m,l-1} + 2πi·3c·X²·Q_{m,l} + Q_{m,l}'`,

with `Q_{m,-1} = 0`; the two branches below are `l = 0` and `l + 1`. -/
noncomputable def cubicPX (K j : ℕ) (c : ℝ) : ℕ → ℕ → ℂ[X]
  | 0, 0 => C (((K : ℂ)⁻¹) ^ j) * X ^ j
  | 0, _ + 1 => 0
  | m + 1, 0 =>
      C (2 * (Real.pi : ℂ) * Complex.I) *
          (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m 0)) +
        derivative (cubicPX K j c m 0)
  | m + 1, l + 1 =>
      C (2 * (Real.pi : ℂ) * Complex.I) * cubicPX K j c m l +
        (C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m (l + 1))) +
          derivative (cubicPX K j c m (l + 1)))

/-- `cubicP K j x c m` has degree `≤ m` in `x`: the coefficients above `m` vanish. -/
theorem cubicPX_eq_zero_of_lt (K j : ℕ) (c : ℝ) (m : ℕ) :
    ∀ l : ℕ, m < l → cubicPX K j c m l = 0 := by
  induction m with
  | zero =>
    intro l hl
    match l with
    | 0 => exact absurd hl (lt_irrefl 0)
    | l + 1 => first | rfl | simp [cubicPX]
  | succ m ih =>
    intro l hl
    match l with
    | 0 => exact absurd hl (Nat.not_lt_zero _)
    | l + 1 =>
      have h1 : m < l := Nat.lt_of_succ_lt_succ hl
      have h2 : m < l + 1 := Nat.lt_succ_of_lt h1
      simp [cubicPX, ih l h1, ih (l + 1) h2]

/-- **Expansion of Hiary's derivative polynomial in powers of `x`.** -/
theorem cubicP_eq_sum_x_pow (K j : ℕ) (x c : ℝ) (m : ℕ) :
    cubicP K j x c m = ∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) * cubicPX K j c m l := by
  induction m with
  | zero => simp [cubicP, cubicPX]
  | succ m ih =>
    have hz : cubicPX K j c m (m + 1) = 0 :=
      cubicPX_eq_zero_of_lt K j c m (m + 1) (Nat.lt_succ_self m)
    -- the `x`-shifted part reassembles `2πi · x · P_m`
    have hA : ∑ l ∈ range (m + 1),
          C ((x : ℂ) ^ (l + 1)) * (C (2 * (Real.pi : ℂ) * Complex.I) * cubicPX K j c m l)
        = C (2 * (Real.pi : ℂ) * Complex.I) * (C (x : ℂ) * cubicP K j x c m) := by
      rw [ih]
      simp only [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [pow_succ]
      rw [show C ((x : ℂ) ^ l * (x : ℂ)) = C ((x : ℂ) ^ l) * C (x : ℂ) by
        first | exact Polynomial.C_mul | exact map_mul _ _ _]
      ring
    -- the unshifted part reassembles `2πi·3c·X²·P_m + P_m'`
    have hBsum : ∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) *
          (C (2 * (Real.pi : ℂ) * Complex.I) *
              (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l)) +
            derivative (cubicPX K j c m l))
        = C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (3 * (c : ℂ)) * (X ^ 2 * cubicP K j x c m)) +
          derivative (cubicP K j x c m) := by
      have h1 : ∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) *
            (C (2 * (Real.pi : ℂ) * Complex.I) *
              (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l)))
          = C (2 * (Real.pi : ℂ) * Complex.I) *
              (C (3 * (c : ℂ)) * (X ^ 2 * cubicP K j x c m)) := by
        rw [ih]
        simp only [Finset.mul_sum]
        exact Finset.sum_congr rfl fun l _ => by ring
      have h2 : ∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) * derivative (cubicPX K j c m l)
          = derivative (cubicP K j x c m) := by
        rw [ih, Polynomial.derivative_sum]
        exact Finset.sum_congr rfl fun l _ => (Polynomial.derivative_C_mul _ _).symm
      calc ∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) *
              (C (2 * (Real.pi : ℂ) * Complex.I) *
                  (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l)) +
                derivative (cubicPX K j c m l))
          = (∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) *
                (C (2 * (Real.pi : ℂ) * Complex.I) *
                  (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l))))
            + ∑ l ∈ range (m + 1), C ((x : ℂ) ^ l) * derivative (cubicPX K j c m l) := by
            rw [← Finset.sum_add_distrib]
            exact Finset.sum_congr rfl fun l _ => by ring
        _ = _ := by rw [h1, h2]
    -- the same unshifted sum, one term longer, is unchanged because `Q_{m,m+1} = 0`
    have hBtop : ∑ l ∈ range (m + 1 + 1), C ((x : ℂ) ^ l) *
          (C (2 * (Real.pi : ℂ) * Complex.I) *
              (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l)) +
            derivative (cubicPX K j c m l))
        = C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (3 * (c : ℂ)) * (X ^ 2 * cubicP K j x c m)) +
          derivative (cubicP K j x c m) := by
      rw [Finset.sum_range_succ, hz]
      simp only [mul_zero, derivative_zero, add_zero, mul_zero, zero_add]
      exact hBsum
    -- peel the `l = 0` term off the target, unfold the recursion, and match
    rw [Finset.sum_range_succ' (fun l => C ((x : ℂ) ^ l) * cubicPX K j c (m + 1) l) (m + 1)]
    simp only [cubicPX]
    have hsplit : ∑ l ∈ range (m + 1), C ((x : ℂ) ^ (l + 1)) *
          (C (2 * (Real.pi : ℂ) * Complex.I) * cubicPX K j c m l +
            (C (2 * (Real.pi : ℂ) * Complex.I) *
                (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m (l + 1))) +
              derivative (cubicPX K j c m (l + 1))))
        = (∑ l ∈ range (m + 1), C ((x : ℂ) ^ (l + 1)) *
              (C (2 * (Real.pi : ℂ) * Complex.I) * cubicPX K j c m l))
          + ∑ l ∈ range (m + 1), C ((x : ℂ) ^ (l + 1)) *
              (C (2 * (Real.pi : ℂ) * Complex.I) *
                  (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m (l + 1))) +
                derivative (cubicPX K j c m (l + 1))) := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsplit, hA, add_assoc,
      show (∑ l ∈ range (m + 1), C ((x : ℂ) ^ (l + 1)) *
              (C (2 * (Real.pi : ℂ) * Complex.I) *
                  (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m (l + 1))) +
                derivative (cubicPX K j c m (l + 1))))
            + C ((x : ℂ) ^ 0) *
              (C (2 * (Real.pi : ℂ) * Complex.I) *
                  (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m 0)) +
                derivative (cubicPX K j c m 0))
          = ∑ l ∈ range (m + 1 + 1), C ((x : ℂ) ^ l) *
              (C (2 * (Real.pi : ℂ) * Complex.I) *
                  (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l)) +
                derivative (cubicPX K j c m l)) from
        (Finset.sum_range_succ' (fun l => C ((x : ℂ) ^ l) *
          (C (2 * (Real.pi : ℂ) * Complex.I) *
              (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m l)) +
            derivative (cubicPX K j c m l))) (m + 1)).symm,
      hBtop]
    simp only [cubicP]
    ring

/-- The expansion at the level of the derivative itself: the `x`-dependence of
`iteratedDeriv m (cubicIntegrand K j x c)` is a polynomial of degree `≤ m`, with `x`-free
coefficient functions `y ↦ (cubicPX K j c m l).eval y`. -/
theorem iteratedDeriv_cubicIntegrand_x_expand (K j : ℕ) (x c : ℝ) (m : ℕ) (y : ℝ) :
    iteratedDeriv m (cubicIntegrand K j x c) y =
      ∑ l ∈ range (m + 1), (x : ℂ) ^ l *
        ((cubicPX K j c m l).eval (y : ℂ) * unitPhase (c * y ^ 3 + x * y)) := by
  -- `congrFun` plus the stated type beta-reduces the pointwise form, so the later rewrites see
  -- `eval ↑y (…)` with no bound variable
  have h : iteratedDeriv m (cubicIntegrand K j x c) y =
      (cubicP K j x c m).eval (y : ℂ) * unitPhase (c * y ^ 3 + x * y) :=
    congrFun (iteratedDeriv_cubicIntegrand K j x c m) y
  rw [h, cubicP_eq_sum_x_pow K j x c m, Polynomial.eval_finsetSum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Polynomial.eval_mul, Polynomial.eval_C]
  ring

/-- Degree bound for the coefficients, the same as for `cubicP` itself. -/
theorem cubicPX_natDegree_le (K j : ℕ) (c : ℝ) (m : ℕ) :
    ∀ l : ℕ, (cubicPX K j c m l).natDegree ≤ 2 * m + j := by
  induction m with
  | zero =>
    intro l
    match l with
    | 0 =>
      simp only [cubicPX, Nat.mul_zero, Nat.zero_add]
      exact (natDegree_C_mul_le _ _).trans (natDegree_X_pow_le j)
    | l + 1 =>
      simp only [cubicPX, natDegree_zero]
      exact Nat.zero_le _
  | succ m ih =>
    intro l
    have hX : ∀ i : ℕ, (X ^ 2 * cubicPX K j c m i).natDegree ≤ 2 * (m + 1) + j := by
      intro i
      refine natDegree_mul_le.trans ?_
      have h1 := natDegree_X_pow_le (R := ℂ) 2
      have h2 := ih i
      omega
    have hD : ∀ i : ℕ, (derivative (cubicPX K j c m i)).natDegree ≤ 2 * (m + 1) + j := by
      intro i
      -- `natDegree_derivative_le : natDegree (derivative p) ≤ natDegree p - 1`
      have h1 := natDegree_derivative_le (cubicPX K j c m i)
      have h2 := ih i
      omega
    match l with
    | 0 =>
      simp only [cubicPX]
      refine natDegree_add_le_of_degree_le ?_ (hD 0)
      exact (natDegree_C_mul_le _ _).trans ((natDegree_C_mul_le _ _).trans (hX 0))
    | l + 1 =>
      simp only [cubicPX]
      refine natDegree_add_le_of_degree_le ?_ ?_
      · exact (natDegree_C_mul_le _ _).trans (by have := ih l; omega)
      · refine natDegree_add_le_of_degree_le ?_ (hD (l + 1))
        exact (natDegree_C_mul_le _ _).trans ((natDegree_C_mul_le _ _).trans (hX (l + 1)))

/-- **Coefficient-size bound.**  `cubicP_cubW_le` with `|x|` replaced by `1`: pulling `x^l` out
front removes the `|x|` from the growth factor, uniformly in `l`. -/
theorem cubicPX_cubW_le (K j : ℕ) (hK : 0 < K) (c : ℝ) (m : ℕ) :
    ∀ l : ℕ, cubW (K : ℝ) (2 * m + j) (cubicPX K j c m l) ≤
      ∏ i ∈ range m, (2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) + (2 * i + j) / (K : ℝ)) := by
  have hκ : (0 : ℝ) < K := by exact_mod_cast hK
  have hpi : ‖(2 * (Real.pi : ℂ) * Complex.I)‖ = 2 * Real.pi := by
    rw [norm_mul, norm_mul, Complex.norm_I]
    simp [abs_of_pos Real.pi_pos]
  have h3c : ‖(3 * (c : ℂ))‖ = 3 * |c| := by
    rw [norm_mul]; simp
  induction m with
  | zero =>
    intro l
    simp only [range_zero, prod_empty]
    match l with
    | 0 =>
      simp only [cubicPX, Nat.mul_zero, Nat.zero_add]
      unfold cubW
      rw [Finset.sum_eq_single j]
      · simp [coeff_C_mul, coeff_X_pow, hκ.ne']
      · intro l _ hl
        simp [coeff_C_mul, coeff_X_pow, hl]
      · intro h
        exact absurd (mem_range.2 (by omega)) h
    | l + 1 =>
      simp only [cubicPX]
      unfold cubW
      simp
  | succ m ih =>
    intro l
    set d := 2 * m + j with hd
    set B := ∏ i ∈ range m, (2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) + (2 * i + j) / (K : ℝ))
      with hB
    have hB0 : 0 ≤ B := by
      rw [hB]
      refine Finset.prod_nonneg fun i _ => ?_
      positivity
    have hd2 : 2 * (m + 1) + j = d + 2 := by omega
    have hfac0 : 0 ≤ 2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) + (d : ℝ) / K := by positivity
    -- degree facts, stated against the `set` variable `d` so that no atom is `2 * m + j`
    have hdegP : ∀ i : ℕ, (cubicPX K j c m i).natDegree ≤ d := fun i =>
      cubicPX_natDegree_le K j c m i
    have hdegD : ∀ i : ℕ, (derivative (cubicPX K j c m i)).natDegree ≤ d := by
      intro i
      have h1 := natDegree_derivative_le (cubicPX K j c m i)
      have h2 := hdegP i
      omega
    have hdd : d ≤ d + 2 := by omega
    -- the two structural pieces common to both branches
    have hXpart : ∀ i : ℕ, cubW (K : ℝ) (d + 2)
        (C (2 * (Real.pi : ℂ) * Complex.I) *
          (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m i)))
        ≤ 2 * Real.pi * (3 * |c| * (K : ℝ) ^ 2) * B := by
      intro i
      have e : cubW (K : ℝ) (d + 2)
          (C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m i)))
          = 2 * Real.pi * (3 * |c| * ((K : ℝ) ^ 2 * cubW (K : ℝ) d (cubicPX K j c m i))) := by
        rw [cubW_C_mul, cubW_C_mul, cubW_X_sq_mul, hpi, h3c]
      refine e.trans_le ?_
      have h0 : 0 ≤ 2 * Real.pi * (3 * |c|) := by positivity
      calc 2 * Real.pi * (3 * |c| * ((K : ℝ) ^ 2 * cubW (K : ℝ) d (cubicPX K j c m i)))
          = (2 * Real.pi * (3 * |c|)) * ((K : ℝ) ^ 2 * cubW (K : ℝ) d (cubicPX K j c m i)) := by
            ring
        _ ≤ (2 * Real.pi * (3 * |c|)) * ((K : ℝ) ^ 2 * B) :=
            mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_left (ih i) (sq_nonneg (K : ℝ))) h0
        _ = 2 * Real.pi * (3 * |c| * (K : ℝ) ^ 2) * B := by ring
    have hDpart : ∀ i : ℕ, cubW (K : ℝ) (d + 2) (derivative (cubicPX K j c m i))
        ≤ ((d : ℝ) / K) * B := by
      intro i
      rw [cubW_eq_of_natDegree_le (K : ℝ) (hdegD i) hdd]
      refine (cubW_derivative_le hκ (hdegP i)).trans ?_
      exact mul_le_mul_of_nonneg_left (ih i) (by positivity)
    have hCpart : ∀ i : ℕ, cubW (K : ℝ) (d + 2)
        (C (2 * (Real.pi : ℂ) * Complex.I) * cubicPX K j c m i) ≤ 2 * Real.pi * B := by
      intro i
      rw [cubW_C_mul, hpi, cubW_eq_of_natDegree_le (K : ℝ) (hdegP i) hdd]
      exact mul_le_mul_of_nonneg_left (ih i) (by positivity)
    rw [hd2, prod_range_succ, ← hB]
    have hgoal : B * (2 * Real.pi * (1 + 3 * |c| * (K : ℝ) ^ 2) + (2 * (m : ℝ) + j) / (K : ℝ))
        = 2 * Real.pi * B + 2 * Real.pi * (3 * |c| * (K : ℝ) ^ 2) * B + ((d : ℝ) / K) * B := by
      have hd' : (d : ℝ) = 2 * m + j := by rw [hd]; push_cast; ring
      rw [hd']
      ring
    match l with
    | 0 =>
      simp only [cubicPX]
      refine le_trans (cubW_add_le _ hκ.le _ _ _) ?_
      rw [hgoal]
      have h1 := hXpart 0
      have h2 := hDpart 0
      have h3 : (0 : ℝ) ≤ 2 * Real.pi * B := by positivity
      linarith
    | l + 1 =>
      simp only [cubicPX]
      -- split the three summands with two explicit `cubW_add_le` instances (no unifier search)
      have hs1 := cubW_add_le (K : ℝ) hκ.le (d + 2)
        (C (2 * (Real.pi : ℂ) * Complex.I) * cubicPX K j c m l)
        (C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m (l + 1))) +
          derivative (cubicPX K j c m (l + 1)))
      have hs2 := cubW_add_le (K : ℝ) hκ.le (d + 2)
        (C (2 * (Real.pi : ℂ) * Complex.I) *
            (C (3 * (c : ℂ)) * (X ^ 2 * cubicPX K j c m (l + 1))))
        (derivative (cubicPX K j c m (l + 1)))
      rw [hgoal]
      have h1 := hCpart l
      have h2 := hXpart (l + 1)
      have h3 := hDpart (l + 1)
      linarith

end ThreeTen
end DirichletDivisor
