import DirichletDivisor.Sladkey.SurvSpineIter2

set_option linter.style.whitespace false

/-!
# Sladkey: real-number size facts for `hex`

* `lam_work_lower` : for `1 ≤ m, o`, `m ≤ 9·10⁻⁷ t`, `D ≤ 0.62 t`, `t ≥ 800`:
  `0.3 · √t/√m ≤ Λ − 19/2`.
* `work_real_ge` : `Λ − 21/2 < w, h` gives `Λ − 19/2 ≤ 1 + min w h`.
* `D_lt_fuel` : `D ≤ 0.62 t`, `t ≥ 800`, `√n ≤ F` give `D < F`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem lam_work_lower (n : ℕ) (m o D t : ℝ) (ht800 : 800 ≤ t) (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o) (hmt : m ≤ 9 / 10000000 * t) (hD : 0 < D)
    (hDt : D ≤ 62 / 100 * t) :
    3 / 10 * (Real.sqrt t / Real.sqrt m) ≤ LamOf n m o D - 19 / 2 := by
  have ht : 0 < t := by linarith
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hμ0 : Real.sqrt m ≠ 0 := hμ.ne'
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]; nlinarith [hσ2]
    rw [this, Real.sqrt_sq (by positivity)]
  have hμle : Real.sqrt m ≤ Real.sqrt t / 1000 := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    have h1 : (Real.sqrt t / 1000) ^ 2 = t / 1000000 := by
      rw [div_pow, Real.sq_sqrt ht.le]; norm_num
    rw [h1]; linarith
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have hσu : Real.sqrt t = u * Real.sqrt m := by
    rw [hu]; field_simp
  have hu1000 : 1000 ≤ u := by
    rw [hu, le_div_iff₀ hμ]; linarith
  have hu0 : 0 < u := by linarith
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith)
    linarith
  have hγ0 : 0 ≤ 1 + 1 / (4 * m * o) := by positivity
  have hLam : 10 / 31 * u ≤ LamOf n m o D := by
    unfold LamOf
    rw [hsn, le_div_iff₀ (by positivity)]
    have key : (1 + 1 / (4 * m * o)) * D ≤ (5 / 4) * (62 / 100 * t) :=
      mul_le_mul hγ hDt hD.le (by norm_num)
    have h2 := mul_le_mul_of_nonneg_left key (mul_pos hu0 hμ).le
    have h3 : t * Real.sqrt t = t * (u * Real.sqrt m) := by rw [← hσu]
    rw [h3]
    nlinarith [h2]
  rw [← hu]
  linarith



/--
The work lower bound in the wider root window, using the product-50
certificate at the terminal spine node. The improved bound on gamma is
what lets the smaller cutoff m ≤ t/10000 retain the same 3/10 constant.
-/
theorem lam_work_lower_wide
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 4000)
    (hmo : 50 ≤ m * o)
    (hD : 0 < D) (hDt : D ≤ 61 / 100 * t) :
    (1 / 4 : ℝ) * (Real.sqrt t / Real.sqrt m) ≤
      LamOf n m o D - 19 / 2 := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    have hm0 : 0 < m := by linarith
    have hmt0 : m ≤ t / 4000 := hmt
    linarith
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hσ2 : Real.sqrt t * Real.sqrt t = t :=
    Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have hsq : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [hsq, Real.sqrt_sq (by positivity)]
  have hμle : Real.sqrt m ≤ Real.sqrt t / 63 := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    have h1 : (Real.sqrt t / 63) ^ 2 = t / 3969 := by
      rw [div_pow, Real.sq_sqrt ht.le]
      norm_num
    rw [h1]
    have hbound : t / 4000 ≤ t / 3969 := by nlinarith [ht]
    exact le_trans hmt hbound
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have hσu : Real.sqrt t = u * Real.sqrt m := by
    rw [hu]
    field_simp
  have hu63 : 63 ≤ u := by
    rw [hu, le_div_iff₀ hμ]
    nlinarith [hμle]
  have hγ : 1 + 1 / (4 * m * o) ≤ 201 / 200 := by
    have hsmall : 1 / (4 * m * o) ≤ 1 / 200 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith [hmo])
    linarith
  have hγD :
      (1 + 1 / (4 * m * o)) * D ≤
        (201 / 200) * (61 / 100 * t) :=
    mul_le_mul hγ hDt hD.le (by norm_num)
  have hcoefD :
      4 * (5000 / 12261) * ((1 + 1 / (4 * m * o)) * D) ≤ t := by
    calc
      4 * (5000 / 12261) * ((1 + 1 / (4 * m * o)) * D)
          ≤ 4 * (5000 / 12261) * ((201 / 200) * (61 / 100 * t)) :=
            mul_le_mul_of_nonneg_left hγD (by positivity)
      _ = t := by norm_num; ring
  have hLam :
      (5000 / 12261 : ℝ) * u ≤ LamOf n m o D := by
    unfold LamOf
    rw [hsn, le_div_iff₀ (by positivity)]
    have hmul :=
      mul_le_mul_of_nonneg_right hcoefD (mul_nonneg (le_of_lt (by linarith : 0 < u)) hμ.le)
    calc
      (5000 / 12261 : ℝ) * u *
          (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m)
          = (4 * (5000 / 12261) *
              ((1 + 1 / (4 * m * o)) * D)) * (u * Real.sqrt m) := by ring
      _ ≤ t * (u * Real.sqrt m) := hmul
      _ = t * Real.sqrt t := by rw [← hσu]
  have hmarginCoeff : (1 / 4 : ℝ) + 19 / 126 ≤ 5000 / 12261 := by
    norm_num
  have hmargin : (19 / 2 : ℝ) ≤ (19 / 126) * u := by
    nlinarith [hu63]
  have htarget :
      (1 / 4 : ℝ) * u + 19 / 2 ≤ (5000 / 12261) * u := by
    calc
      (1 / 4 : ℝ) * u + 19 / 2
          ≤ (1 / 4 : ℝ) * u + (19 / 126) * u := by linarith [hmargin]
      _ = ((1 / 4 : ℝ) + 19 / 126) * u := by ring
      _ ≤ (5000 / 12261) * u :=
        mul_le_mul_of_nonneg_right hmarginCoeff (by positivity)
  rw [← hu]
  linarith [hLam, htarget]



/--
Before the product-50 crossing, the stronger determinant bound D ≤ 1000m
compensates for the weaker bound on the gamma factor. It still gives the
same 1/4 work coefficient required by the wide hex route.
-/
theorem lam_work_lower_early_wide
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 4000)
    (hD : 0 < D) (hDm : D ≤ 1000 * m) :
    (1 / 4 : ℝ) * (Real.sqrt t / Real.sqrt m) ≤
      LamOf n m o D - 19 / 2 := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    have hm0 : 0 < m := by linarith
    linarith
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hσ2 : Real.sqrt t * Real.sqrt t = t :=
    Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have hsq : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [hsq, Real.sqrt_sq (by positivity)]
  have hμle : Real.sqrt m ≤ Real.sqrt t / 63 := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    have h1 : (Real.sqrt t / 63) ^ 2 = t / 3969 := by
      rw [div_pow, Real.sq_sqrt ht.le]
      norm_num
    rw [h1]
    have hbound : t / 4000 ≤ t / 3969 := by nlinarith [ht]
    exact le_trans hmt hbound
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have hσu : Real.sqrt t = u * Real.sqrt m := by
    rw [hu]
    field_simp
  have hu63 : 63 ≤ u := by
    rw [hu, le_div_iff₀ hμ]
    nlinarith [hμle]
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have hsmall : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith [hmo])
    linarith
  have hγD :
      4 * (1 + 1 / (4 * m * o)) * D ≤ 5000 * m := by
    have hmul : (1 + 1 / (4 * m * o)) * D ≤
        (5 / 4 : ℝ) * (1000 * m) :=
      mul_le_mul hγ hDm hD.le (by norm_num)
    nlinarith [hmul]
  have huIdentity : u ^ 3 * m * Real.sqrt m = t * Real.sqrt t := by
    have huSq : u ^ 2 * m = t := by
      calc
        u ^ 2 * m = (u * Real.sqrt m) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt hm0.le]
        _ = (Real.sqrt t) ^ 2 := by rw [hσu]
        _ = t := by rw [Real.sq_sqrt ht.le]
    calc
      u ^ 3 * m * Real.sqrt m = u * (u ^ 2 * m) * Real.sqrt m := by ring
      _ = u * t * Real.sqrt m := by rw [huSq]
      _ = t * (u * Real.sqrt m) := by ring
      _ = t * Real.sqrt t := by rw [hσu]
  have hden : 4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m ≤
      5000 * m * Real.sqrt m := by
    have hmul := mul_le_mul_of_nonneg_right hγD hμ.le
    nlinarith [hmul]
  have huPos : 0 < u := by linarith [hu63]
  have hLam : u ^ 3 / 5000 ≤ LamOf n m o D := by
    unfold LamOf
    rw [hsn, le_div_iff₀ (by positivity)]
    have hfactor : 0 ≤ u ^ 3 / 5000 := by positivity
    have hmul := mul_le_mul_of_nonneg_left hden hfactor
    calc
      (u ^ 3 / 5000) *
          (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m)
          ≤ (u ^ 3 / 5000) * (5000 * m * Real.sqrt m) := hmul
      _ = u ^ 3 * m * Real.sqrt m := by ring
      _ = t * Real.sqrt t := huIdentity
  have huSqLower : (63 : ℝ) ^ 2 ≤ u ^ 2 := by nlinarith [hu63]
  have hcubeLower : (63 : ℝ) ^ 2 * u ≤ u ^ 3 := by
    exact mul_le_mul_of_nonneg_right huSqLower (by linarith [hu63])
  have hmargin : (19 / 2 : ℝ) ≤ (19 / 126) * u := by
    nlinarith [hu63]
  have hmarginCoeff : (1 / 4 : ℝ) + 19 / 126 ≤ 3969 / 5000 := by
    norm_num
  have htarget :
      (1 / 4 : ℝ) * u + 19 / 2 ≤ u ^ 3 / 5000 := by
    have hlin :
        (1 / 4 : ℝ) * u + 19 / 2 ≤ (3969 / 5000 : ℝ) * u := by
      calc
        (1 / 4 : ℝ) * u + 19 / 2
            ≤ (1 / 4 : ℝ) * u + (19 / 126) * u :=
              by nlinarith [hmargin]
        _ = ((1 / 4 : ℝ) + 19 / 126) * u := by ring
        _ ≤ (3969 / 5000 : ℝ) * u :=
          mul_le_mul_of_nonneg_right hmarginCoeff (by positivity)
    calc
      (1 / 4 : ℝ) * u + 19 / 2 ≤ (3969 / 5000 : ℝ) * u := hlin
      _ ≤ (63 : ℝ) ^ 2 * u / 5000 := by ring_nf; exact le_rfl
      _ ≤ u ^ 3 / 5000 := by nlinarith [hcubeLower]
  rw [← hu]
  linarith [hLam, htarget]


/--
In the t/4000 window, a pre-crossing node with D ≤ 1000m already has
Λ > 40. This handles the early segment before the product-50 crossing.
-/
theorem lam_gt_forty_of_D_le_1000m_wide
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 4000)
    (hD : 0 < D) (hDm : D ≤ 1000 * m) :
    40 < LamOf n m o D := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    linarith
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hσ2 : Real.sqrt t * Real.sqrt t = t :=
    Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have hsq : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [hsq, Real.sqrt_sq (by positivity)]
  have hμle : Real.sqrt m ≤ Real.sqrt t / 63 := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    have h1 : (Real.sqrt t / 63) ^ 2 = t / 3969 := by
      rw [div_pow, Real.sq_sqrt ht.le]
      norm_num
    rw [h1]
    have hbound : t / 4000 ≤ t / 3969 := by nlinarith [ht]
    exact le_trans hmt hbound
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have hσu : Real.sqrt t = u * Real.sqrt m := by
    rw [hu]
    field_simp
  have hu63 : 63 ≤ u := by
    rw [hu, le_div_iff₀ hμ]
    nlinarith [hμle]
  have huCube : 200000 < u ^ 3 := by
    have hconst : (200000 : ℝ) < (63 : ℝ) ^ 3 := by norm_num
    have h63 : (63 : ℝ) ^ 3 ≤ u ^ 3 :=
      pow_le_pow_left₀ (by norm_num) hu63 3
    exact lt_of_lt_of_le hconst h63
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have hsmall : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith [hmo])
    linarith
  have hγD :
      4 * (1 + 1 / (4 * m * o)) * D ≤ 5000 * m := by
    have hmul : (1 + 1 / (4 * m * o)) * D ≤ (5 / 4 : ℝ) * (1000 * m) :=
      mul_le_mul hγ hDm hD.le (by norm_num)
    nlinarith [hmul]
  have huIdentity : u ^ 3 * m * Real.sqrt m = t * Real.sqrt t := by
    have huSq : u ^ 2 * m = t := by
      calc
        u ^ 2 * m = (u * Real.sqrt m) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt hm0.le]
        _ = (Real.sqrt t) ^ 2 := by rw [hσu]
        _ = t := by rw [Real.sq_sqrt ht.le]
    calc
      u ^ 3 * m * Real.sqrt m = u * (u ^ 2 * m) * Real.sqrt m := by ring
      _ = u * t * Real.sqrt m := by rw [huSq]
      _ = t * (u * Real.sqrt m) := by ring
      _ = t * Real.sqrt t := by rw [hσu]
  have hleft :
      40 * (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m) ≤
        200000 * m * Real.sqrt m := by
    have hmul := mul_le_mul_of_nonneg_right hγD hμ.le
    nlinarith [hmul]
  have hright :
      200000 * m * Real.sqrt m < u ^ 3 * m * Real.sqrt m := by
    calc
      200000 * m * Real.sqrt m = 200000 * (m * Real.sqrt m) := by ring
      _ < u ^ 3 * (m * Real.sqrt m) :=
        mul_lt_mul_of_pos_right huCube (mul_pos hm0 hμ)
      _ = u ^ 3 * m * Real.sqrt m := by ring
  have hprod :
      40 * (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m) <
        t * Real.sqrt t :=
    hleft.trans_lt (hright.trans_eq huIdentity)
  unfold LamOf
  rw [hsn, lt_div_iff₀ (by positivity)]
  exact hprod




/--
The product-50 work estimate already forces the endpoint lambda above 23
throughout the t/4000 window. This is the threshold needed by the wide
cross-dimension theorem.
-/
theorem lam_ge_23_of_wide_bounds
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 4000)
    (hmo : 50 ≤ m * o)
    (hD : 0 < D) (hDt : D ≤ 61 / 100 * t) :
    23 ≤ LamOf n m o D := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    linarith
  have hm0 : 0 < m := by linarith
  have hμle : Real.sqrt m ≤ Real.sqrt t / 63 := by
    apply Real.sqrt_le_iff.mpr
    refine ⟨by positivity, ?_⟩
    have hsq : (Real.sqrt t / 63) ^ 2 = t / 3969 := by
      rw [div_pow, Real.sq_sqrt ht.le]
      norm_num
    rw [hsq]
    have hbound : t / 4000 ≤ t / 3969 := by nlinarith [ht]
    exact hmt.trans hbound
  have hu : 63 ≤ Real.sqrt t / Real.sqrt m := by
    apply (le_div_iff₀ (Real.sqrt_pos.2 hm0)).2
    nlinarith [hμle]
  have hwork := lam_work_lower_wide n m o D t ht3 hm ho hmt hmo hD hDt
  nlinarith [hwork, hu]




/-- A scale estimate for the widened t/3500 window. -/
private theorem sqrtRatio_ge_59_of_le_t_div_3500
    (m t : ℝ) (ht : 0 < t) (hm : 1 ≤ m)
    (hmt : m ≤ t / 3500) :
    59 ≤ Real.sqrt t / Real.sqrt m := by
  have hm0 : 0 < m := by linarith
  have hmu : Real.sqrt m ≤ Real.sqrt t / 59 := by
    apply Real.sqrt_le_iff.mpr
    refine ⟨by positivity, ?_⟩
    rw [div_pow, Real.sq_sqrt ht.le]
    have hscale : t / 3500 ≤ t / 3481 := by
      nlinarith [ht]
    nlinarith [hmt, hscale]
  apply (le_div_iff₀ (Real.sqrt_pos.2 hm0)).2
  nlinarith [hmu]

/--
The terminal work estimate accepts m ≤ t/3700 by converting to the
slightly weaker t/3500 ratio estimate. The product-50 margin and D ≤ 61t/100 are unchanged.
-/
theorem lam_work_lower_wide_3700
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 3700)
    (hmo : 50 ≤ m * o)
    (hD : 0 < D) (hDt : D ≤ 61 / 100 * t) :
    (6 / 25 : ℝ) * (Real.sqrt t / Real.sqrt m) ≤
      LamOf n m o D - 19 / 2 := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    linarith
  have hmt3500 : m ≤ t / 3500 := by nlinarith [ht, hmt]
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hσ2 : Real.sqrt t * Real.sqrt t = t :=
    Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have hsq : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [hsq, Real.sqrt_sq (by positivity)]
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have hσu : Real.sqrt t = u * Real.sqrt m := by
    rw [hu]
    field_simp
  have hu59 : 59 ≤ u := by
    simpa [hu] using sqrtRatio_ge_59_of_le_t_div_3500 m t ht hm hmt3500
  have hγ : 1 + 1 / (4 * m * o) ≤ 201 / 200 := by
    have hsmall : 1 / (4 * m * o) ≤ 1 / 200 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith [hmo])
    linarith
  have hγD :
      (1 + 1 / (4 * m * o)) * D ≤
        (201 / 200) * (61 / 100 * t) :=
    mul_le_mul hγ hDt hD.le (by norm_num)
  have hcoefD :
      4 * (5000 / 12261) * ((1 + 1 / (4 * m * o)) * D) ≤ t := by
    calc
      4 * (5000 / 12261) * ((1 + 1 / (4 * m * o)) * D)
          ≤ 4 * (5000 / 12261) * ((201 / 200) * (61 / 100 * t)) :=
            mul_le_mul_of_nonneg_left hγD (by positivity)
      _ = t := by norm_num; ring
  have hLam :
      (5000 / 12261 : ℝ) * u ≤ LamOf n m o D := by
    unfold LamOf
    rw [hsn, le_div_iff₀ (by positivity)]
    have hmul :=
      mul_le_mul_of_nonneg_right hcoefD
        (mul_nonneg (le_of_lt (by linarith : 0 < u)) hμ.le)
    calc
      (5000 / 12261 : ℝ) * u *
          (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m)
          = (4 * (5000 / 12261) *
              ((1 + 1 / (4 * m * o)) * D)) * (u * Real.sqrt m) := by ring
      _ ≤ t * (u * Real.sqrt m) := hmul
      _ = t * Real.sqrt t := by rw [← hσu]
  have hmargin : (19 / 2 : ℝ) ≤ (1677 / 10000) * u := by
    have hnum : (19 / 2 : ℝ) ≤ (1677 / 10000) * 59 := by norm_num
    exact hnum.trans (mul_le_mul_of_nonneg_left hu59 (by norm_num))
  have hmarginCoeff :
      (6 / 25 : ℝ) + 1677 / 10000 ≤ 5000 / 12261 := by
    norm_num
  have htarget :
      (6 / 25 : ℝ) * u + 19 / 2 ≤ (5000 / 12261) * u := by
    calc
      (6 / 25 : ℝ) * u + 19 / 2
          ≤ (6 / 25 : ℝ) * u + (1677 / 10000) * u := by linarith [hmargin]
      _ = ((6 / 25 : ℝ) + 1677 / 10000) * u := by ring
      _ ≤ (5000 / 12261) * u :=
        mul_le_mul_of_nonneg_right hmarginCoeff (by positivity)
  rw [← hu]
  linarith [hLam, htarget]

/--
Before the product-50 crossing, D ≤ 1000m gives the early-segment
work estimate in the t/3700 window, again with coefficient 6/25.
-/
theorem lam_work_lower_early_wide_3700
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 3700)
    (hD : 0 < D) (hDm : D ≤ 1000 * m) :
    (6 / 25 : ℝ) * (Real.sqrt t / Real.sqrt m) ≤
      LamOf n m o D - 19 / 2 := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    linarith
  have hmt3500 : m ≤ t / 3500 := by nlinarith [ht, hmt]
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hσ2 : Real.sqrt t * Real.sqrt t = t :=
    Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have hsq : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [hsq, Real.sqrt_sq (by positivity)]
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have hσu : Real.sqrt t = u * Real.sqrt m := by
    rw [hu]
    field_simp
  have hu59 : 59 ≤ u := by
    simpa [hu] using sqrtRatio_ge_59_of_le_t_div_3500 m t ht hm hmt3500
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have hsmall : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith [hmo])
    linarith
  have hγD :
      4 * (1 + 1 / (4 * m * o)) * D ≤ 5000 * m := by
    have hmul : (1 + 1 / (4 * m * o)) * D ≤
        (5 / 4 : ℝ) * (1000 * m) :=
      mul_le_mul hγ hDm hD.le (by norm_num)
    nlinarith [hmul]
  have huIdentity : u ^ 3 * m * Real.sqrt m = t * Real.sqrt t := by
    have huSq : u ^ 2 * m = t := by
      calc
        u ^ 2 * m = (u * Real.sqrt m) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt hm0.le]
        _ = (Real.sqrt t) ^ 2 := by rw [hσu]
        _ = t := by rw [Real.sq_sqrt ht.le]
    calc
      u ^ 3 * m * Real.sqrt m = u * (u ^ 2 * m) * Real.sqrt m := by ring
      _ = u * t * Real.sqrt m := by rw [huSq]
      _ = t * (u * Real.sqrt m) := by ring
      _ = t * Real.sqrt t := by rw [hσu]
  have hden :
      4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m ≤
        5000 * m * Real.sqrt m := by
    have hmul := mul_le_mul_of_nonneg_right hγD hμ.le
    nlinarith [hmul]
  have huPos : 0 < u := by linarith [hu59]
  have hLam : u ^ 3 / 5000 ≤ LamOf n m o D := by
    unfold LamOf
    rw [hsn, le_div_iff₀ (by positivity)]
    have hfactor : 0 ≤ u ^ 3 / 5000 := by positivity
    have hmul := mul_le_mul_of_nonneg_left hden hfactor
    calc
      (u ^ 3 / 5000) *
          (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m)
          ≤ (u ^ 3 / 5000) * (5000 * m * Real.sqrt m) := hmul
      _ = u ^ 3 * m * Real.sqrt m := by ring
      _ = t * Real.sqrt t := huIdentity
  have huSqLower : (59 : ℝ) ^ 2 ≤ u ^ 2 := by nlinarith [hu59]
  have hcubeLower : (59 : ℝ) ^ 2 * u ≤ u ^ 3 := by
    exact mul_le_mul_of_nonneg_right huSqLower (by linarith [hu59])
  have hmargin : (19 / 2 : ℝ) ≤ (1 / 6) * u := by
    have hnum : (19 / 2 : ℝ) ≤ (1 / 6) * 59 := by norm_num
    exact hnum.trans (mul_le_mul_of_nonneg_left hu59 (by norm_num))
  have hmarginCoeff :
      (6 / 25 : ℝ) + 1 / 6 ≤ (59 : ℝ) ^ 2 / 5000 := by
    norm_num
  have htarget :
      (6 / 25 : ℝ) * u + 19 / 2 ≤ u ^ 3 / 5000 := by
    calc
      (6 / 25 : ℝ) * u + 19 / 2
          ≤ (6 / 25 : ℝ) * u + (1 / 6) * u := by linarith [hmargin]
      _ = ((6 / 25 : ℝ) + 1 / 6) * u := by ring
      _ ≤ ((59 : ℝ) ^ 2 / 5000) * u :=
        mul_le_mul_of_nonneg_right hmarginCoeff (by positivity)
      _ ≤ u ^ 3 / 5000 := by
        have hu0 : 0 ≤ u := by linarith [hu59]
        nlinarith [hcubeLower]
  rw [← hu]
  linarith [hLam, htarget]

/--
The pre-crossing lambda remains strictly above 40 through the
m ≤ t/3700 window; this preserves the early-entry HKA threshold.
-/
theorem lam_gt_forty_of_D_le_1000m_wide_3700
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 3700)
    (hD : 0 < D) (hDm : D ≤ 1000 * m) :
    40 < LamOf n m o D := by
  have ht : 0 < t := by
    by_contra h
    have ht0 : t ≤ 0 := le_of_not_gt h
    linarith
  have hmt3500 : m ≤ t / 3500 := by nlinarith [ht, hmt]
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hμ : 0 < Real.sqrt m := Real.sqrt_pos.2 hm0
  have hσ2 : Real.sqrt t * Real.sqrt t = t :=
    Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have hsq : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [hsq, Real.sqrt_sq (by positivity)]
  obtain ⟨u, hu⟩ : ∃ u : ℝ, u = Real.sqrt t / Real.sqrt m := ⟨_, rfl⟩
  have huPos : 0 < u := by rw [hu]; positivity
  have hu59 : 59 ≤ u := by
    simpa [hu] using sqrtRatio_ge_59_of_le_t_div_3500 m t ht hm hmt3500
  have huCube : 200000 < u ^ 3 := by
    have hconst : (200000 : ℝ) < (59 : ℝ) ^ 3 := by norm_num
    have h59 : (59 : ℝ) ^ 3 ≤ u ^ 3 :=
      pow_le_pow_left₀ (by norm_num) hu59 3
    exact lt_of_lt_of_le hconst h59
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have hsmall : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith [hmo])
    linarith
  have hγD :
      4 * (1 + 1 / (4 * m * o)) * D ≤ 5000 * m := by
    have hmul : (1 + 1 / (4 * m * o)) * D ≤
        (5 / 4 : ℝ) * (1000 * m) :=
      mul_le_mul hγ hDm hD.le (by norm_num)
    nlinarith [hmul]
  have huMul : u * Real.sqrt m = Real.sqrt t := by
    rw [hu]
    field_simp [ne_of_gt hμ]
  have huIdentity : u ^ 3 * m * Real.sqrt m = t * Real.sqrt t := by
    have huSq : u ^ 2 * m = t := by
      calc
        u ^ 2 * m = (u * Real.sqrt m) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt hm0.le]
        _ = (Real.sqrt t) ^ 2 := by rw [huMul]
        _ = t := by rw [Real.sq_sqrt ht.le]
    calc
      u ^ 3 * m * Real.sqrt m = u * (u ^ 2 * m) * Real.sqrt m := by ring
      _ = u * t * Real.sqrt m := by rw [huSq]
      _ = t * (u * Real.sqrt m) := by ring
      _ = t * Real.sqrt t := by rw [huMul]
  have hleft :
      40 * (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m) ≤
        200000 * m * Real.sqrt m := by
    have hmul := mul_le_mul_of_nonneg_right hγD hμ.le
    nlinarith [hmul]
  have hright :
      200000 * m * Real.sqrt m < u ^ 3 * m * Real.sqrt m := by
    calc
      200000 * m * Real.sqrt m = 200000 * (m * Real.sqrt m) := by ring
      _ < u ^ 3 * (m * Real.sqrt m) :=
        mul_lt_mul_of_pos_right huCube (mul_pos hm0 hμ)
      _ = u ^ 3 * m * Real.sqrt m := by ring
  have hprod :
      40 * (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m) <
        t * Real.sqrt t :=
    hleft.trans_lt (hright.trans_eq huIdentity)
  unfold LamOf
  rw [hsn, lt_div_iff₀ (by positivity)]
  exact hprod

/-- The crossing lambda still exceeds 23 on the wider m ≤ t/3700 interval. -/
theorem lam_ge_23_of_wide_bounds_3700
    (n : ℕ) (m o D t : ℝ)
    (ht3 : (n : ℝ) = t ^ 3)
    (hm : 1 ≤ m) (ho : 1 ≤ o)
    (hmt : m ≤ t / 3700)
    (hmo : 50 ≤ m * o)
    (hD : 0 < D) (hDt : D ≤ 61 / 100 * t) :
    23 ≤ LamOf n m o D := by
  have ht : 0 < t := by nlinarith [hm, hmt]
  have hmt3500 : m ≤ t / 3500 := by nlinarith [ht, hmt]
  have hwork := lam_work_lower_wide_3700 n m o D t ht3
    hm ho hmt hmo hD hDt
  have hu := sqrtRatio_ge_59_of_le_t_div_3500 m t ht
    hm hmt3500
  nlinarith [hwork, hu]


theorem work_real_ge (Λ : ℝ) (w h : ℕ) (hw : Λ - 21 / 2 < (w : ℝ)) (hh : Λ - 21 / 2 < (h : ℝ)) :
    Λ - 19 / 2 ≤ ((1 + min w h : ℕ) : ℝ) := by
  rcases le_total w h with hle | hle
  · rw [min_eq_left hle]
    push_cast
    linarith
  · rw [min_eq_right hle]
    push_cast
    linarith

theorem D_lt_fuel (n F D : ℕ) (t : ℝ) (ht3 : (n : ℝ) = t ^ 3) (ht800 : 800 ≤ t)
    (hF : Nat.sqrt n ≤ F) (hD : (D : ℝ) ≤ 62 / 100 * t) : D < F := by
  by_contra hcon
  have hFD : F ≤ D := by omega
  have hsD : Nat.sqrt n ≤ D := hF.trans hFD
  have h1 : n < (Nat.sqrt n + 1) * (Nat.sqrt n + 1) := Nat.lt_succ_sqrt n
  have h2 : (Nat.sqrt n + 1) * (Nat.sqrt n + 1) ≤ (D + 1) * (D + 1) :=
    Nat.mul_le_mul (by omega) (by omega)
  have h3 : n < (D + 1) * (D + 1) := lt_of_lt_of_le h1 h2
  have h4 : (n : ℝ) < ((D : ℝ) + 1) * ((D : ℝ) + 1) := by exact_mod_cast h3
  have ht : 0 < t := by linarith
  have h5 : (D : ℝ) + 1 ≤ 63 / 100 * t := by linarith
  have h6 : ((D : ℝ) + 1) * ((D : ℝ) + 1) ≤ (63 / 100 * t) * (63 / 100 * t) :=
    mul_le_mul h5 h5 (by positivity) (by positivity)
  have h7 : (63 / 100 * t) * (63 / 100 * t) ≤ t ^ 3 := by
    nlinarith [mul_nonneg (sq_nonneg t) (by linarith : (0 : ℝ) ≤ t - 1)]
  rw [ht3] at h4
  linarith

end Sladkey
end DirichletDivisor
