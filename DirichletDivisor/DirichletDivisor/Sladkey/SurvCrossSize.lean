import DirichletDivisor.Sladkey.LamBound
import DirichletDivisor.Sladkey.SurvSpineCross

set_option linter.style.whitespace false

/-!
# Sladkey: size of `Λ` at the crossing endpoint (step 4 of the `hex` plan, numerics)

At the first spine node with `n ≤ 6 D³` we only know `93750 · D³ < 21952 · n`
(`left_spine_cross`, `right_spine_cross`), i.e. `D ≤ 0.62 t` (`t³ = n`).  This is slightly weaker
than the `κ ≤ 12/25` of `lam_gt_forty` (`D ≤ 0.6132 t`), so `Λ` is bounded directly:

* `D_le_of_cross`      : `93750 D³ < 21952 n`, `n = t³` ⟹ `D ≤ (62/100) t`;
* `lam_lower_cross`    : `m·o ≥ 50`, `D ≤ 0.62 t` ⟹ `(2/5)·√t ≤ Λ·√m`;
* `lam_ge_forty_cross` : if moreover `m ≤ t/10⁴` then `40 ≤ Λ`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem D_le_of_cross (n D : ℕ) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (h : 93750 * D ^ 3 < 21952 * n) : (D : ℝ) ≤ 62 / 100 * t := by
  by_contra hc
  have hc' : 62 / 100 * t < (D : ℝ) := not_le.1 hc
  have hR : (93750 : ℝ) * (D : ℝ) ^ 3 < 21952 * (n : ℝ) := by exact_mod_cast h
  have h3 : (62 / 100 * t) ^ 3 < (D : ℝ) ^ 3 :=
    pow_lt_pow_left₀ hc' (by positivity) (by norm_num)
  have e : (62 / 100 * t) ^ 3 = 238328 / 1000000 * t ^ 3 := by ring
  rw [e] at h3
  rw [ht3] at hR
  nlinarith [pow_pos ht 3]

theorem lam_lower_cross (n : ℕ) (m o D t : ℝ) (hm : 0 < m) (ho : 0 < o) (hD : 0 < D)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmo : 50 ≤ m * o) (hDt : D ≤ 62 / 100 * t) :
    2 / 5 * Real.sqrt t ≤ LamOf n m o D * Real.sqrt m := by
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hσm : 0 < Real.sqrt m := Real.sqrt_pos.2 hm
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]; nlinarith [hσ2]
    rw [this, Real.sqrt_sq (by positivity)]
  have hγ : 1 + 1 / (4 * m * o) ≤ 1005 / 1000 := by
    have : 1 / (4 * m * o) ≤ 1 / 200 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith)
    linarith
  have hγ0 : 0 ≤ 1 + 1 / (4 * m * o) := by positivity
  have key : (1 + 1 / (4 * m * o)) * D ≤ 1005 / 1000 * (62 / 100 * t) :=
    mul_le_mul hγ hDt hD.le (by norm_num)
  have hP : 0 ≤ Real.sqrt t * Real.sqrt m := by positivity
  have key2 := mul_le_mul_of_nonneg_right key hP
  have htP : 0 < t * Real.sqrt t * Real.sqrt m := by positivity
  unfold LamOf
  rw [hsn, div_mul_eq_mul_div (t * Real.sqrt t), le_div_iff₀ (by positivity)]
  nlinarith [key2, htP]

theorem lam_ge_forty_cross (n : ℕ) (m o D t : ℝ) (hm : 0 < m) (ho : 0 < o) (hD : 0 < D)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmo : 50 ≤ m * o) (hDt : D ≤ 62 / 100 * t)
    (hmt : m ≤ 1 / 10000 * t) : 40 ≤ LamOf n m o D := by
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hσm : 0 < Real.sqrt m := Real.sqrt_pos.2 hm
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hsm : Real.sqrt m ≤ 1 / 100 * Real.sqrt t := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    nlinarith [hσ2]
  have hmain := lam_lower_cross n m o D t hm ho hD ht ht3 hmo hDt
  by_contra hc
  have hc' : LamOf n m o D < 40 := not_le.1 hc
  have h1 := mul_lt_mul_of_pos_right hc' hσm
  nlinarith [h1, hmain, hsm]

end Sladkey
end DirichletDivisor
