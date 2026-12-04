import DirichletDivisor.Sladkey.LamBound
import DirichletDivisor.Sladkey.Prop6Big
import DirichletDivisor.Sladkey.SurvSpineCross

set_option linter.style.whitespace false

/-!
# Sladkey: size of `Λ` at the crossing endpoint (step 4 of the `hex` plan, numerics)

At the first spine node with `4 n ≤ 25 D³` we know `390625 · D³ < 87808 · n`
(`left_spine_cross`, `right_spine_cross`), i.e. `D³ < 0.2248 n`, `D ≤ 0.6082 t` (`t³ = n`).  Here
`κ ≤ 12/25` holds (`625 D³ ≤ 144 n`), so `lam_gt_forty` applies directly; the lemmas below give the
quantitative bound `Λ √m ≥ (2/5) √t` that `hwork` needs:

* `D_le_of_cross`      : `390625 D³ < 87808 n`, `n = t³` ⟹ `D ≤ (62/100) t`;
* `hk_of_cross`        : the same ⟹ `D ≤ (12/25) √(n/D)` (the hypothesis of `lam_gt_forty`);
* `lam_lower_cross`    : `m·o ≥ 50`, `D ≤ 0.62 t` ⟹ `(2/5)·√t ≤ Λ·√m`;
* `lam_ge_forty_cross` : if moreover `m ≤ t/10⁴` then `40 ≤ Λ`.
-/

namespace DirichletDivisor
namespace Sladkey

/--
The crossing condition on the Farey determinant gives the complementary
lower bound: once 25 D^3 reaches 4 n, the determinant is at least t/2
when n=t^3.  This is the quantitative input needed to export the
determinant scale of the first fallback on an initialized spine.
-/
theorem D_ge_of_cross_threshold (n D : ℕ) (t : ℝ)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (h : 4 * n ≤ 25 * D ^ 3) :
    t / 2 ≤ (D : ℝ) := by
  by_contra hc
  have hc' : (D : ℝ) < t / 2 := not_le.mp hc
  have hR : (4 : ℝ) * (n : ℝ) ≤ 25 * (D : ℝ) ^ 3 := by
    exact_mod_cast h
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have h3 : (D : ℝ) ^ 3 < (t / 2) ^ 3 :=
    pow_lt_pow_left₀ hc' hD0 (by norm_num : (3 : ℕ) ≠ 0)
  rw [show (t / 2 : ℝ) ^ 3 = t ^ 3 / 8 by ring] at h3
  rw [ht3] at hR
  nlinarith [pow_pos ht 3]

theorem D_le_of_cross (n D : ℕ) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (h : 390625 * D ^ 3 < 87808 * n) : (D : ℝ) ≤ 62 / 100 * t := by
  by_contra hc
  have hc' : 62 / 100 * t < (D : ℝ) := not_le.1 hc
  have hR : (390625 : ℝ) * (D : ℝ) ^ 3 < 87808 * (n : ℝ) := by exact_mod_cast h
  have h3 : (62 / 100 * t) ^ 3 < (D : ℝ) ^ 3 :=
    pow_lt_pow_left₀ hc' (by positivity) (by norm_num)
  have e : (62 / 100 * t) ^ 3 = 238328 / 1000000 * t ^ 3 := by ring
  rw [e] at h3
  rw [ht3] at hR
  nlinarith [pow_pos ht 3]



/-- The exact first-crossing certificate also yields the sharper
D ≤ 61/100 t bound used by the t/4000 work estimate. -/
theorem D_le_61_of_cross (n D : ℕ) (t : ℝ)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (h : 390625 * D ^ 3 < 87808 * n) :
    (D : ℝ) ≤ 61 / 100 * t := by
  by_contra hc
  have hc' : 61 / 100 * t < (D : ℝ) := not_le.1 hc
  have hR : (390625 : ℝ) * (D : ℝ) ^ 3 <
      87808 * (n : ℝ) := by exact_mod_cast h
  have h3 : (61 / 100 * t) ^ 3 < (D : ℝ) ^ 3 :=
    pow_lt_pow_left₀ hc' (by positivity) (by norm_num)
  have h3' : (226981 / 1000000 : ℝ) * t ^ 3 < (D : ℝ) ^ 3 := by
    calc
      (226981 / 1000000 : ℝ) * t ^ 3 = (61 / 100 * t) ^ 3 := by ring
      _ < (D : ℝ) ^ 3 := h3
  rw [ht3] at hR
  have hratio : (87808 : ℝ) <
      390625 * (226981 / 1000000 : ℝ) := by norm_num
  have hratio' := mul_lt_mul_of_pos_right hratio (pow_pos ht 3)
  have hlow :
      (390625 : ℝ) * ((226981 / 1000000 : ℝ) * t ^ 3) <
        (390625 : ℝ) * (D : ℝ) ^ 3 :=
    mul_lt_mul_of_pos_left h3' (by norm_num)
  linarith [hratio', hlow, hR]


theorem hk_of_cross (n D : ℕ) (hD : 0 < D) (hn : 0 < n)
    (h : 390625 * D ^ 3 < 87808 * n) : (D : ℝ) ≤ 12 / 25 * Real.sqrt ((n : ℝ) / (D : ℝ)) := by
  have hR : (390625 : ℝ) * (D : ℝ) ^ 3 < 87808 * (n : ℝ) := by exact_mod_cast h
  have hDR : (0 : ℝ) < D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  refine hk_of_cube _ _ _ hDR hnR (by norm_num) ?_
  nlinarith [pow_pos hDR 3]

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


/-- At a crossing endpoint the wider index range still gives a useful
uniform lower bound: m ≤ t/4000 implies Λ ≥ 23. -/
theorem lam_ge_23_cross (n : ℕ) (m o D t : ℝ) (hm : 0 < m) (ho : 0 < o)
    (hD : 0 < D) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hmo : 50 ≤ m * o) (hDt : D ≤ 62 / 100 * t)
    (hmt : m ≤ 1 / 4000 * t) : 23 ≤ LamOf n m o D := by
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hσm : 0 < Real.sqrt m := Real.sqrt_pos.2 hm
  have hmt' : m ≤ t / 4000 := by nlinarith
  have hsm : Real.sqrt m ≤ 1 / 60 * Real.sqrt t := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    nlinarith [hmt', hσ2]
  have hmain := lam_lower_cross n m o D t hm ho hD ht ht3 hmo hDt
  by_contra hc
  have hc' : LamOf n m o D < 23 := not_le.1 hc
  have h1 := mul_lt_mul_of_pos_right hc' hσm
  have h2 := mul_le_mul_of_nonneg_left hsm (by norm_num : (0 : ℝ) ≤ 23)
  have h3 : (23 / 60 : ℝ) * Real.sqrt t < 2 / 5 * Real.sqrt t := by
    nlinarith [hσ]
  nlinarith [hmain, h1, h2, h3]

end Sladkey
end DirichletDivisor
