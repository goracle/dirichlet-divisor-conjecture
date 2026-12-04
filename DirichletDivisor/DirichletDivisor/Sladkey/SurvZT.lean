import DirichletDivisor.Sladkey.SurvU4
import DirichletDivisor.Sladkey.EntryBounds

set_option linter.style.whitespace false

/-!
# Sladkey: `z_T ≥ 9000` for small `D`  (`h0_proved` Prop. 3, input to (a))

For `n = t³`, `D ≤ 9 c t` with `c ≤ 10⁻⁴`: `T − 2√(pn) ≥ 9000`, where `T = (K+2p)√(n/D)`.
Proof: `T² = (2√(pn))² + n/D`, `T ≤ 2D√(n/D)`, so `T − 2√(pn) ≥ √(n/D)/(4D) ≥ 9000`
since `n ≥ 36000² D³` (`36000² · 729 / 10¹² < 1`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem zT_core (p D k n y S : ℝ) (hD : 0 < D) (hk : 0 < k) (hkD : k ≤ 2 * D)
    (hk2 : k ^ 2 = 4 * p * D + 1) (hn : 0 < n) (hy0 : 0 < y) (hy2 : y ^ 2 = n / D)
    (hS0 : 0 ≤ S) (hS2 : S ^ 2 = 4 * p * n) (hy : 36000 * D ≤ y) :
    S + 9000 ≤ k * y := by
  have hT2 : (k * y) ^ 2 = S ^ 2 + y ^ 2 := by
    rw [mul_pow, hk2, hy2, hS2]
    field_simp
  have hky0 : 0 < k * y := mul_pos hk hy0
  have hSle : S ≤ k * y := by
    by_contra h
    push Not at h
    nlinarith [mul_pos (sub_pos.2 h) (add_pos_of_nonneg_of_pos hS0 hky0),
      sq_pos_of_pos hy0]
  have hky : k * y ≤ 2 * D * y := mul_le_mul_of_nonneg_right hkD hy0.le
  have hprod : (k * y - S) * (k * y + S) = y ^ 2 := by linear_combination hT2
  have hmain : y ^ 2 ≤ (k * y - S) * (4 * D * y) := by
    rw [← hprod]
    apply mul_le_mul_of_nonneg_left _ (by linarith)
    nlinarith [hSle, hky]
  have h1 : y ≤ (k * y - S) * (4 * D) := by
    have h2 : y * y ≤ ((k * y - S) * (4 * D)) * y := by
      calc y * y = y ^ 2 := by ring
        _ ≤ (k * y - S) * (4 * D * y) := hmain
        _ = ((k * y - S) * (4 * D)) * y := by ring
    exact le_of_mul_le_mul_right h2 hy0
  by_contra h
  push Not at h
  have h3 : k * y - S < 9000 := by linarith
  have h4 := mul_lt_mul_of_pos_right h3 (by linarith : (0 : ℝ) < 4 * D)
  linarith

theorem zT_ge_9000 (F : Farey) (n : ℕ) (t c : ℝ) (hp : 0 < F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((F.p : ℝ) * n) + 9000 ≤
      ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hT : ((F.K : ℝ) + 2 * (F.p : ℝ)) ^ 2 = 4 * (F.p : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hk0 : (0 : ℝ) < (F.K : ℝ) + 2 * (F.p : ℝ) := by positivity
  have hkD := tang_le_two_D F
  have hy0 : 0 < Real.sqrt ((n : ℝ) / (F.D : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hDpos)
  have hy2 : Real.sqrt ((n : ℝ) / (F.D : ℝ)) ^ 2 = (n : ℝ) / (F.D : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hS2 : (2 * Real.sqrt ((F.p : ℝ) * n)) ^ 2 = 4 * (F.p : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have h9 : 9 * c * t ≤ 9 / 10000 * t := by
    have := mul_le_mul_of_nonneg_right hc ht.le
    linarith
  have hD3 : (F.D : ℝ) ^ 3 ≤ (9 / 10000 * t) ^ 3 :=
    pow_le_pow_left₀ hDpos.le (hD.trans h9) 3
  have hn36 : (36000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤ n := by
    have e : (36000 : ℝ) ^ 2 * (9 / 10000 * t) ^ 3 = (944784 / 1000000) * t ^ 3 := by ring
    have h1 : (36000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤ (36000 : ℝ) ^ 2 * (9 / 10000 * t) ^ 3 :=
      mul_le_mul_of_nonneg_left hD3 (by positivity)
    rw [ht3]
    nlinarith [pow_pos ht 3]
  have hy : 36000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
    by_contra h
    push Not at h
    have ha : 0 < 36000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos hy0 ha)
    have h6 : (36000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.D : ℝ) := by
      rw [le_div_iff₀ hDpos]
      nlinarith [hn36]
    nlinarith [hy2, h5, h6]
  exact zT_core (F.p : ℝ) (F.D : ℝ) ((F.K : ℝ) + 2 * (F.p : ℝ)) n _ _ hDpos hk0 hkD hT hnpos
    hy0 hy2 (by positivity) hS2 hy

/-- Test (a) for a small-`D` node: the code's `u₄ ≤ 0` fallback does not fire. -/
theorem not_u4Left_of_small (n : ℕ) (N2 : Node) (t c : ℝ) (hp : 0 < N2.F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he : eps1 n N2 ≤ 15 / 2) :
    ¬ ((N2.u4Raw n : ℤ) - N2.c1 ≤ 0) :=
  not_u4Left n N2 (lt_of_lt_of_le hp N2.F.p_lt_D.le) he (zT_ge_9000 N2.F n t c hp ht ht3 hc hD)


theorem zT_core_wide (p D k n y S : ℝ) (hD : 0 < D) (hk : 0 < k) (hkD : k ≤ 2 * D)
    (hk2 : k ^ 2 = 4 * p * D + 1) (hn : 0 < n) (hy0 : 0 < y) (hy2 : y ^ 2 = n / D)
    (hS0 : 0 ≤ S) (hS2 : S ^ 2 = 4 * p * n) (hy : 8000 * D ≤ y) :
    S + 2000 ≤ k * y := by
  have hT2 : (k * y) ^ 2 = S ^ 2 + y ^ 2 := by
    rw [mul_pow, hk2, hy2, hS2]
    field_simp
  have hky0 : 0 < k * y := mul_pos hk hy0
  have hSle : S ≤ k * y := by
    by_contra h
    push Not at h
    nlinarith [mul_pos (sub_pos.2 h) (add_pos_of_nonneg_of_pos hS0 hky0),
      sq_pos_of_pos hy0]
  have hky : k * y ≤ 2 * D * y := mul_le_mul_of_nonneg_right hkD hy0.le
  have hprod : (k * y - S) * (k * y + S) = y ^ 2 := by linear_combination hT2
  have hmain : y ^ 2 ≤ (k * y - S) * (4 * D * y) := by
    rw [← hprod]
    apply mul_le_mul_of_nonneg_left _ (by linarith)
    nlinarith [hSle, hky]
  have h1 : y ≤ (k * y - S) * (4 * D) := by
    have h2 : y * y ≤ ((k * y - S) * (4 * D)) * y := by
      calc y * y = y ^ 2 := by ring
        _ ≤ (k * y - S) * (4 * D * y) := hmain
        _ = ((k * y - S) * (4 * D)) * y := by ring
    exact le_of_mul_le_mul_right h2 hy0
  by_contra h
  push Not at h
  have h3 : k * y - S < 2000 := by linarith
  have h4 := mul_lt_mul_of_pos_right h3 (by linarith : (0 : ℝ) < 4 * D)
  linarith

theorem zT_ge_2000_wide (F : Farey) (n : ℕ) (t c : ℝ) (hp : 0 < F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((F.p : ℝ) * n) + 2000 ≤
      ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hT : ((F.K : ℝ) + 2 * (F.p : ℝ)) ^ 2 = 4 * (F.p : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hk0 : (0 : ℝ) < (F.K : ℝ) + 2 * (F.p : ℝ) := by positivity
  have hkD := tang_le_two_D F
  have hy0 : 0 < Real.sqrt ((n : ℝ) / (F.D : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hDpos)
  have hy2 : Real.sqrt ((n : ℝ) / (F.D : ℝ)) ^ 2 = (n : ℝ) / (F.D : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hS2 : (2 * Real.sqrt ((F.p : ℝ) * n)) ^ 2 = 4 * (F.p : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have h9 : 9 * c * t ≤ 9 / 3700 * t := by
    have := mul_le_mul_of_nonneg_right hc ht.le
    linarith
  have hD3 : (F.D : ℝ) ^ 3 ≤ (9 / 3700 * t) ^ 3 :=
    pow_le_pow_left₀ hDpos.le (hD.trans h9) 3
  have hn36 : (8000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤ n := by
    have e : (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 =
        (46656 / 50653 : ℝ) * t ^ 3 := by ring
    have hcoef : (46656 / 50653 : ℝ) ≤ 1 := by norm_num
    have h1 : (8000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤
        (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 :=
      mul_le_mul_of_nonneg_left hD3 (by positivity)
    have hscale : (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 ≤ t ^ 3 := by
      rw [e]
      simpa only [one_mul] using
        (mul_le_mul_of_nonneg_right hcoef (by positivity : 0 ≤ t ^ 3))
    rw [ht3]
    exact h1.trans hscale
  have hy : 8000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
    by_contra h
    push Not at h
    have ha : 0 < 8000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos hy0 ha)
    have h6 : (8000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.D : ℝ) := by
      rw [le_div_iff₀ hDpos]
      nlinarith [hn36]
    nlinarith [hy2, h5, h6]
  exact zT_core_wide (F.p : ℝ) (F.D : ℝ) ((F.K : ℝ) + 2 * (F.p : ℝ)) n _ _ hDpos hk0 hkD hT hnpos
    hy0 hy2 (by positivity) hS2 hy

end Sladkey
end DirichletDivisor
