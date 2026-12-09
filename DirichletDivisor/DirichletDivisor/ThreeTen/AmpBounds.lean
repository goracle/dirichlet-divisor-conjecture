import DirichletDivisor.ThreeTen.RowSplit
import DirichletDivisor.ThreeTen.FmRowBound

set_option linter.style.whitespace false

/-!
# The row amplitude `A(t) = t · sinc(x)^r`, `x = 2π(n/t)h`, and the non-stationary half-rows

* `abs_ampR_le` : `|A(t)| ≤ t`;
* `hasDerivAt_ampR` : `A'(t) = S^r − r S^{r−1}(cos x − S)` with `S = sin x / x`
  (because `t · dx/dt = −x`);
* `abs_ampD_le` : `|A'| ≤ 1 + 2r`  (from `|S| ≤ 1` and `|cos x − S| ≤ 2`);
* `fm_row_ampR` : the non-stationary half of every Poisson row (`RowSplit`) is
  `≤ 2Y/(2πk) + (Y − m)((1+2r)/k + Y · 2nN/(m³k²))/(2π)`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real Complex

theorem abs_sinc_le_one {x : ℝ} (hx : x ≠ 0) : |Real.sin x / x| ≤ 1 := by
  rw [abs_div, div_le_one (abs_pos.mpr hx)]
  exact Real.abs_sin_le_abs

theorem abs_cos_sub_sinc_le {x : ℝ} (hx : x ≠ 0) : |Real.cos x - Real.sin x / x| ≤ 2 := by
  calc |Real.cos x - Real.sin x / x| = |Real.cos x + -(Real.sin x / x)| := by
        rw [sub_eq_add_neg]
    _ ≤ |Real.cos x| + |-(Real.sin x / x)| := abs_add_le _ _
    _ ≤ 1 + 1 := by
        rw [abs_neg]
        exact add_le_add (Real.abs_cos_le_one _) (abs_sinc_le_one hx)
    _ = 2 := by norm_num

/-- The derivative of the row amplitude. -/
noncomputable def ampD (h : ℝ) (r n : ℕ) (t : ℝ) : ℝ :=
  (Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h)) ^ r
    - r * (Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h)) ^ (r - 1)
      * (Real.cos (2 * π * (n / t) * h)
        - Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h))

theorem xarg_pos {h : ℝ} (hh : 0 < h) {n : ℕ} (hn : 1 ≤ n) {t : ℝ} (ht : 0 < t) :
    0 < 2 * π * ((n : ℝ) / t) * h := by
  have hn0 : (0 : ℝ) < n := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  exact mul_pos (mul_pos (mul_pos two_pos Real.pi_pos) (div_pos hn0 ht)) hh

theorem abs_ampR_le {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) {t : ℝ} (ht : 0 < t) :
    |ampR h r n t| ≤ t := by
  have hx := (xarg_pos hh hn ht).ne'
  unfold ampR
  rw [abs_mul, abs_of_pos ht, abs_pow]
  calc t * |Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h)| ^ r ≤ t * 1 :=
        mul_le_mul_of_nonneg_left (pow_le_one₀ (abs_nonneg _) (abs_sinc_le_one hx)) ht.le
    _ = t := mul_one t

theorem abs_ampD_le {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) {t : ℝ} (ht : 0 < t) :
    |ampD h r n t| ≤ 1 + 2 * r := by
  have hx := (xarg_pos hh hn ht).ne'
  have hS := abs_sinc_le_one hx
  have hC := abs_cos_sub_sinc_le hx
  set S := Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h) with hSdef
  set C := Real.cos (2 * π * (n / t) * h) - S with hCdef
  have h1 : |S ^ r| ≤ 1 := by
    rw [abs_pow]
    exact pow_le_one₀ (abs_nonneg _) hS
  have h2 : |(r : ℝ) * S ^ (r - 1) * C| ≤ 2 * r := by
    rw [abs_mul, abs_mul, abs_pow, Nat.abs_cast]
    calc (r : ℝ) * |S| ^ (r - 1) * |C| ≤ (r : ℝ) * 1 * 2 :=
          mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_one₀ (abs_nonneg _) hS)
            (Nat.cast_nonneg _)) hC (abs_nonneg _) (by positivity)
      _ = 2 * r := by ring
  show |S ^ r - (r : ℝ) * S ^ (r - 1) * C| ≤ 1 + 2 * r
  calc |S ^ r - (r : ℝ) * S ^ (r - 1) * C| = |S ^ r + -((r : ℝ) * S ^ (r - 1) * C)| := by
        rw [sub_eq_add_neg]
    _ ≤ |S ^ r| + |-((r : ℝ) * S ^ (r - 1) * C)| := abs_add_le _ _
    _ ≤ 1 + 2 * r := by
        rw [abs_neg]
        exact add_le_add h1 h2

theorem hasDerivAt_ampR {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) {t : ℝ}
    (ht : 0 < t) : HasDerivAt (ampR h r n) (ampD h r n t) t := by
  have ht0 : t ≠ 0 := ht.ne'
  have hn0 : (n : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ n := by exact_mod_cast hn
    linarith
  have hh0 : h ≠ 0 := hh.ne'
  have hπ0 : π ≠ 0 := Real.pi_ne_zero
  have hX := (xarg_pos hh hn ht).ne'
  -- the inner argument
  have hx : HasDerivAt (fun y : ℝ => 2 * π * (n / y) * h)
      (2 * π * ((n : ℝ) * -(t ^ 2)⁻¹) * h) t := by
    have e : (fun y : ℝ => 2 * π * (n / y) * h) = fun y : ℝ => 2 * π * ((n : ℝ) * y⁻¹) * h := by
      funext y
      rw [div_eq_mul_inv]
    rw [e]
    exact (((hasDerivAt_inv ht0).const_mul (n : ℝ)).const_mul (2 * π)).mul_const h
  -- sinc
  have hS : HasDerivAt (fun X : ℝ => Real.sin X / X)
      ((Real.cos (2 * π * (n / t) * h) * (2 * π * (n / t) * h)
        - Real.sin (2 * π * (n / t) * h) * 1) / (2 * π * (n / t) * h) ^ 2)
      (2 * π * (n / t) * h) :=
    (Real.hasDerivAt_sin _).div (hasDerivAt_id' _) hX
  have hSx := hS.comp t hx
  have hpow := hSx.fun_pow r
  have hprod := (hasDerivAt_id' t).mul hpow
  refine hprod.congr_deriv ?_
  unfold ampD
  simp only [Function.comp_apply]
  first
    | (field_simp; ring)
    | field_simp
    | ring

theorem continuousOn_ampD {h : ℝ} (hh : 0 < h) (r : ℕ) {n : ℕ} (hn : 1 ≤ n) :
    ContinuousOn (ampD h r n) (Set.Ioi 0) := by
  have hne : ∀ t ∈ Set.Ioi (0 : ℝ), t ≠ 0 := fun t ht => (Set.mem_Ioi.mp ht).ne'
  have hx : ContinuousOn (fun t : ℝ => 2 * π * (n / t) * h) (Set.Ioi 0) :=
    (continuousOn_const.mul (continuousOn_const.div continuousOn_id hne)).mul continuousOn_const
  have hxne : ∀ t ∈ Set.Ioi (0 : ℝ), 2 * π * (n / t) * h ≠ 0 :=
    fun t ht => (xarg_pos hh hn (Set.mem_Ioi.mp ht)).ne'
  have hs : ContinuousOn (fun t : ℝ => Real.sin (2 * π * (n / t) * h) / (2 * π * (n / t) * h))
      (Set.Ioi 0) :=
    (Real.continuous_sin.comp_continuousOn hx).div hx hxne
  have hc : ContinuousOn (fun t : ℝ => Real.cos (2 * π * (n / t) * h)) (Set.Ioi 0) :=
    Real.continuous_cos.comp_continuousOn hx
  exact (hs.pow r).sub ((continuousOn_const.mul (hs.pow (r - 1))).mul (hc.sub hs))

/-- **Non-stationary half-row.**  For `n, k ≥ 1`, `1 ≤ m ≤ Y`, `N ≥ 0`. -/
theorem fm_row_ampR {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (hN : 0 ≤ N) {n : ℕ} (hn : 1 ≤ n)
    {k : ℕ} (hk : 1 ≤ k) (m Y : ℕ) (hm : 1 ≤ m) (hmY : m ≤ Y) :
    |∫ t in (m : ℝ)..Y, ampR h r n t * Real.cos (2 * π * FmR (n * N) k t)|
      ≤ 2 * (Y : ℝ) / (2 * Real.pi * k)
        + ((Y : ℝ) - m) * (((1 + 2 * r) / k + (Y : ℝ) * (2 * (n * N) / (m : ℝ) ^ 3) / (k : ℝ) ^ 2)
          / (2 * Real.pi)) := by
  have hm0 : (0 : ℝ) < m := by
    have : (1 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  have hk0 : (0 : ℝ) < k := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast hk
    linarith
  have hmY' : (m : ℝ) ≤ Y := by exact_mod_cast hmY
  have hpos : ∀ t ∈ Set.Icc (m : ℝ) Y, 0 < t := fun t ht => lt_of_lt_of_le hm0 ht.1
  have hsub : Set.Icc (m : ℝ) Y ⊆ Set.Ioi 0 := fun t ht => hpos t ht
  have hc : 0 ≤ (n : ℝ) * N := mul_nonneg (Nat.cast_nonneg _) hN
  rw [integral_mul_cos_eq_re (ampR h r n) (FmR ((n : ℝ) * N) (k : ℝ)) m Y hmY'
    ((continuousOn_ampR hh r hn).mono hsub) ((continuousOn_FmR _ _).mono hsub)]
  refine (Complex.abs_re_le_norm _).trans ?_
  show ‖∫ t in (m : ℝ)..Y, (ampR h r n t : ℂ) * eF (phaseM ((n : ℝ) * N) (k : ℝ)) t‖ ≤ _
  exact fm_row_bound (ampR h r n) (ampD h r n) ((n : ℝ) * N) (k : ℝ) m Y Y (1 + 2 * r)
    hc hk0 hm0 hmY'
    (fun t ht => hasDerivAt_ampR hh r hn (hpos t ht))
    ((continuousOn_ampD hh r hn).mono hsub)
    (fun t ht => (abs_ampR_le hh r hn (hpos t ht)).trans ht.2)
    (fun t ht => abs_ampD_le hh r hn (hpos t ht))

end ThreeTen
end DirichletDivisor
