module

public import DirichletDivisor.FrequencyLocalized.CubicPolyPowCoeff
public import DirichletDivisor.FrequencyLocalized.CubicWeightedPhaseRecursion

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed form of the far-part boundary integral (Hiary (5.12), WP C5)

With `c = 2π i s` define the polynomial-in-`x`, polynomial-in-`1/c` coefficient
`G_0 = 1/c`, `G_{l+1}(x) = x^{l+1}/c - ((l+1)/c) G_l(x)`.  Then, for `s ≠ 0`,

  `∫_w^z x^l e(s x) dx = G_l(z) e(s z) - G_l(w) e(s w)`,

and therefore, if `t - m ≠ 0` for all `m < n`,

  `∫_w^z F(n; a-x, b) x^l e(t x) dx
      = ∑_{m<n} e(a m + b m²) (G_l(z; c_m) e((t-m) z) - G_l(w; c_m) e((t-m) w))`, `c_m = 2π i (t-m)`.

Each `G_l(x; c_m)` is a finite combination of `x^i / (t-m)^{l-i+1}`, so the right side is a finite
combination of the pole sums handled by `pole_pow_sum_eval_error`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- The explicit antiderivative coefficient. -/
noncomputable def Gcoef (c : ℂ) : ℕ → ℂ → ℂ
  | 0, _ => 1 / c
  | l + 1, x => x ^ (l + 1) / c - (((l + 1 : ℕ) : ℂ) / c) * Gcoef c l x

theorem wExpIntegral_pow_closed {s : ℝ} (hs : s ≠ 0) (l : ℕ) (w z : ℝ) :
    wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ l) s w z =
      Gcoef (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ)) l (z : ℂ) * unitPhase (s * z) -
        Gcoef (2 * (Real.pi : ℂ) * Complex.I * (s : ℂ)) l (w : ℂ) * unitPhase (s * w) := by
  induction l with
  | zero =>
    have h0 : wExpIntegral (fun x : ℝ => ((x : ℂ)) ^ 0) s w z = expIntegral s w z := by
      unfold wExpIntegral expIntegral
      simp
    rw [h0, expIntegral_of_ne hs]
    simp only [Gcoef]
    ring
  | succ l ih =>
    rw [wExpIntegral_pow_succ hs, ih]
    simp only [Gcoef]
    ring

/-- Explicit expansion of `Gcoef`: `G_l(x) = ∑_{i ≤ l} (-1)^{l-i} (l!/i!) x^i / c^{l-i+1}`. -/
theorem Gcoef_expand (c : ℂ) (hc : c ≠ 0) (l : ℕ) (x : ℂ) :
    Gcoef c l x = ∑ i ∈ range (l + 1),
      ((-1 : ℂ) ^ (l - i) * ((l.factorial : ℕ) : ℂ) / ((i.factorial : ℕ) : ℂ)) * x ^ i /
        c ^ (l - i + 1) := by
  induction l with
  | zero => simp [Gcoef]
  | succ l ih =>
    rw [Gcoef, ih, Finset.mul_sum, sum_range_succ _ (l + 1)]
    have hterm : ∀ i ∈ range (l + 1),
        -((((l + 1 : ℕ) : ℂ) / c) * (((-1 : ℂ) ^ (l - i) * ((l.factorial : ℕ) : ℂ) /
            ((i.factorial : ℕ) : ℂ)) * x ^ i / c ^ (l - i + 1))) =
          ((-1 : ℂ) ^ (l + 1 - i) * (((l + 1).factorial : ℕ) : ℂ) / ((i.factorial : ℕ) : ℂ)) *
            x ^ i / c ^ (l + 1 - i + 1) := by
      intro i hi
      have hi' : i < l + 1 := mem_range.mp hi
      have e1 : l + 1 - i = (l - i) + 1 := by omega
      have hf : ((i.factorial : ℕ) : ℂ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero i
      rw [e1, Nat.factorial_succ]
      push_cast
      field_simp
      ring
    have htop : ((-1 : ℂ) ^ (l + 1 - (l + 1)) * (((l + 1).factorial : ℕ) : ℂ) /
        (((l + 1).factorial : ℕ) : ℂ)) * x ^ (l + 1) / c ^ (l + 1 - (l + 1) + 1) =
        x ^ (l + 1) / c := by
      have hf : (((l + 1).factorial : ℕ) : ℂ) ≠ 0 := by
        exact_mod_cast Nat.factorial_ne_zero _
      rw [Nat.sub_self]
      field_simp
      simp
    rw [htop, sub_eq_add_neg, add_comm, ← Finset.sum_neg_distrib]
    congr 1
    exact sum_congr rfl hterm

/-- **Closed form of the far-part boundary integral against the quadratic sum.** -/
theorem far_integral_closed (n l : ℕ) (a b t w z : ℝ) (hnz : ∀ m < n, t - (m : ℝ) ≠ 0) :
    ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) =
      ∑ m ∈ range n, unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
        (Gcoef (2 * (Real.pi : ℂ) * Complex.I * ((t - (m : ℝ) : ℝ) : ℂ)) l (z : ℂ) *
            unitPhase ((t - (m : ℝ)) * z) -
          Gcoef (2 * (Real.pi : ℂ) * Complex.I * ((t - (m : ℝ) : ℝ) : ℂ)) l (w : ℂ) *
            unitPhase ((t - (m : ℝ)) * w)) := by
  rw [integral_quadSumF_mul_pow_phase]
  refine sum_congr rfl fun m hm => ?_
  rw [wExpIntegral_pow_closed (hnz m (mem_range.mp hm))]

/-- The pole sum `∑_{m<n} (1/(τ - m))^r e(a m + b m²)`. -/
noncomputable def poleSum (n r : ℕ) (τ : ℂ) (a b : ℝ) : ℂ :=
  ∑ m ∈ range n, (1 / (τ - (m : ℂ))) ^ r * unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2)

/-- Coefficient `Γ_{l,i} = (-1)^{l-i} (l!/i!) / (2π i)^{l-i+1}` of the `i`-th pole order. -/
noncomputable def farCoeff (l i : ℕ) : ℂ :=
  ((-1 : ℂ) ^ (l - i) * ((l.factorial : ℕ) : ℂ) / ((i.factorial : ℕ) : ℂ)) *
    (1 / (2 * (Real.pi : ℂ) * Complex.I)) ^ (l - i + 1)

/-- **The far-part boundary integral as a finite combination of pole sums.** -/
theorem far_integral_poleSums (n l : ℕ) (a b t w z : ℝ) (hnz : ∀ m < n, t - (m : ℝ) ≠ 0) :
    ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) =
      ∑ i ∈ range (l + 1), farCoeff l i *
        ((z : ℂ) ^ i * unitPhase (t * z) * poleSum n (l - i + 1) (t : ℂ) (a - z) b -
          (w : ℂ) ^ i * unitPhase (t * w) * poleSum n (l - i + 1) (t : ℂ) (a - w) b) := by
  rw [far_integral_closed n l a b t w z hnz]
  have hP : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by
    simp [Real.pi_ne_zero, Complex.I_ne_zero]
  have hterm : ∀ m ∈ range n,
      unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
        (Gcoef (2 * (Real.pi : ℂ) * Complex.I * ((t - (m : ℝ) : ℝ) : ℂ)) l (z : ℂ) *
            unitPhase ((t - (m : ℝ)) * z) -
          Gcoef (2 * (Real.pi : ℂ) * Complex.I * ((t - (m : ℝ) : ℝ) : ℂ)) l (w : ℂ) *
            unitPhase ((t - (m : ℝ)) * w)) =
        ∑ i ∈ range (l + 1), farCoeff l i *
          ((z : ℂ) ^ i * unitPhase (t * z) *
              ((1 / ((t : ℂ) - (m : ℂ))) ^ (l - i + 1) *
                unitPhase ((a - z) * (m : ℝ) + b * (m : ℝ) ^ 2)) -
            (w : ℂ) ^ i * unitPhase (t * w) *
              ((1 / ((t : ℂ) - (m : ℂ))) ^ (l - i + 1) *
                unitPhase ((a - w) * (m : ℝ) + b * (m : ℝ) ^ 2))) := by
    intro m hm
    have hmr : t - (m : ℝ) ≠ 0 := hnz m (mem_range.mp hm)
    have hq : (t : ℂ) - (m : ℂ) ≠ 0 := by
      intro h
      apply hmr
      exact_mod_cast h
    have hc : 2 * (Real.pi : ℂ) * Complex.I * ((t - (m : ℝ) : ℝ) : ℂ) ≠ 0 :=
      mul_ne_zero hP (by exact_mod_cast hmr)
    rw [Gcoef_expand _ hc l (z : ℂ), Gcoef_expand _ hc l (w : ℂ), Finset.sum_mul, Finset.sum_mul,
      ← sum_sub_distrib, Finset.mul_sum]
    refine sum_congr rfl fun i hi => ?_
    have hz1 : unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * z) =
        unitPhase (t * z) * unitPhase ((a - z) * (m : ℝ) + b * (m : ℝ) ^ 2) := by
      rw [← unitPhase_add, ← unitPhase_add]
      congr 1
      ring
    have hw1 : unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) * unitPhase ((t - (m : ℝ)) * w) =
        unitPhase (t * w) * unitPhase ((a - w) * (m : ℝ) + b * (m : ℝ) ^ 2) := by
      rw [← unitPhase_add, ← unitPhase_add]
      congr 1
      ring
    unfold farCoeff
    push_cast
    have hEz := hz1
    have hEw := hw1
    calc _ = ((-1 : ℂ) ^ (l - i) * ((l.factorial : ℕ) : ℂ) / ((i.factorial : ℕ) : ℂ)) /
          (2 * (Real.pi : ℂ) * Complex.I * ((t : ℂ) - (m : ℂ))) ^ (l - i + 1) *
        ((z : ℂ) ^ i * (unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
            unitPhase ((t - (m : ℝ)) * z)) -
          (w : ℂ) ^ i * (unitPhase (a * (m : ℝ) + b * (m : ℝ) ^ 2) *
            unitPhase ((t - (m : ℝ)) * w))) := by
          push_cast
          ring
      _ = _ := by
          rw [hEz, hEw]
          rw [mul_pow, one_div_pow, one_div_pow]
          field_simp
          try ring
  rw [sum_congr rfl hterm, sum_comm]
  refine sum_congr rfl fun i _ => ?_
  unfold poleSum
  rw [← Finset.mul_sum]
  congr 1
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]

/-- **Transfer of evaluator accuracy through the far-part identity.** -/
theorem far_eval_error_of_pole_bounds (n l : ℕ) (t w z : ℝ) (Ez Ew : ℕ → ℂ) (εz εw : ℕ → ℝ)
    (a b : ℝ)
    (hz : ∀ i ∈ range (l + 1),
      ‖poleSum n (l - i + 1) (t : ℂ) (a - z) b - Ez i‖ ≤ εz i)
    (hw : ∀ i ∈ range (l + 1),
      ‖poleSum n (l - i + 1) (t : ℂ) (a - w) b - Ew i‖ ≤ εw i) :
    ‖∑ i ∈ range (l + 1), farCoeff l i *
        ((z : ℂ) ^ i * unitPhase (t * z) * poleSum n (l - i + 1) (t : ℂ) (a - z) b -
          (w : ℂ) ^ i * unitPhase (t * w) * poleSum n (l - i + 1) (t : ℂ) (a - w) b) -
      ∑ i ∈ range (l + 1), farCoeff l i *
        ((z : ℂ) ^ i * unitPhase (t * z) * Ez i - (w : ℂ) ^ i * unitPhase (t * w) * Ew i)‖ ≤
      ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (|z| ^ i * εz i + |w| ^ i * εw i) := by
  rw [← sum_sub_distrib]
  refine (norm_sum_le _ _).trans (sum_le_sum fun i hi => ?_)
  have e : farCoeff l i *
        ((z : ℂ) ^ i * unitPhase (t * z) * poleSum n (l - i + 1) (t : ℂ) (a - z) b -
          (w : ℂ) ^ i * unitPhase (t * w) * poleSum n (l - i + 1) (t : ℂ) (a - w) b) -
      farCoeff l i *
        ((z : ℂ) ^ i * unitPhase (t * z) * Ez i - (w : ℂ) ^ i * unitPhase (t * w) * Ew i) =
      farCoeff l i * ((z : ℂ) ^ i * unitPhase (t * z) *
          (poleSum n (l - i + 1) (t : ℂ) (a - z) b - Ez i) -
        (w : ℂ) ^ i * unitPhase (t * w) *
          (poleSum n (l - i + 1) (t : ℂ) (a - w) b - Ew i)) := by ring
  rw [e, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_mul, norm_mul, unitPhase_norm, norm_pow, Complex.norm_real, Real.norm_eq_abs, mul_one]
    exact mul_le_mul_of_nonneg_left (hz i hi) (by positivity)
  · rw [norm_mul, norm_mul, unitPhase_norm, norm_pow, Complex.norm_real, Real.norm_eq_abs, mul_one]
    exact mul_le_mul_of_nonneg_left (hw i hi) (by positivity)

end ThreeTen
end DirichletDivisor
