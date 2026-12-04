import DirichletDivisor.Sladkey.SurvW

set_option linter.style.whitespace false

/-!
# Sladkey: survival test (d'), `v₆ < h` at a right child or root  (`h0_proved` Prop. 3 (d'))

For `N2` with `g > −2` (a right child, or a root):

`v₆ = u₄ + v₄ ≤ 4 + 2√(nD) − c₁ − c₂`   (`vfloor_spec`, `E⁻ ≤ 4` by `Eminus_num`),
`h = g − c₂ + K√(n/p)`,  `2√(pn) < c₁ + 1` (`OffInv`),

so `h − v₆ > 9000 − 7` from `gap_p_ge_9000 : (K+2p)√(n/p) ≥ 2√(nD) + 9000`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem gap_p_ge_9000 (F : Farey) (n : ℕ) (t c : ℝ) (hp : 0 < F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((n : ℝ) * (F.D : ℝ)) + 9000 ≤
      ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt ((n : ℝ) / (F.p : ℝ)) := by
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
  have hpD : (F.p : ℝ) ≤ (F.D : ℝ) := by exact_mod_cast F.p_lt_D.le
  have ha0 : 0 < Real.sqrt ((n : ℝ) / (F.p : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hpR)
  have ha2 : Real.sqrt ((n : ℝ) / (F.p : ℝ)) ^ 2 = (n : ℝ) / (F.p : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hZ2 : (2 * Real.sqrt ((n : ℝ) * (F.D : ℝ))) ^ 2 = 4 * (F.D : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have hn36 := n36_of_small (F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have ha : 36000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.p : ℝ)) := by
    by_contra h
    push Not at h
    have haP : 0 < 36000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos ha0 haP)
    have h6 : (36000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.p : ℝ) := by
      rw [le_div_iff₀ hpR]
      have := mul_le_mul_of_nonneg_left hpD (sq_nonneg (F.D : ℝ))
      nlinarith [this, hn36]
    nlinarith [ha2, h5, h6]
  exact gap_core (F.D : ℝ) (F.p : ℝ) ((F.K : ℝ) + 2 * (F.p : ℝ)) n _ _ hpR hDpos hk0 hkD hT
    hnpos ha0 ha2 (by positivity) hZ2 ha

theorem h_gt_v6_right (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (hg : -2 < gOf n N2)
    (u4 v4 : ℕ) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4) :
    u4 + v4 < N2.h := by
  have hDpos : (0 : ℝ) < N2.F.D := by
    have : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
    exact_mod_cast this
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hn : 0 < n := by exact_mod_cast hnpos
  have hu := u4_ge_one n N2 hD0 he1 (zT_ge_9000 N2.F n t c hp ht ht3 hc hD)
  have hn36 := n36_of_small (N2.F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have hk : (N2.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    apply hk_of_cube _ _ _ hDpos hnpos (by norm_num)
    nlinarith [hn36, pow_pos hDpos 3, hnpos]
  have hEm := Eminus_num n N2 hI hp hn hu (2 / 5) 2 hk (tang_le_two_D N2.F) (by norm_num)
    (by norm_num)
  have e4 : (2 : ℝ) * (2 / 5) / (1 - 2 * (2 / 5)) = 4 := by norm_num
  rw [e4] at hEm
  have hd : 4 * N2.F.p * n < (u4 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  obtain ⟨h1, -⟩ := vfloor_spec n N2 hp u4 v4 hd hv4
  have hc4 : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  rw [hc4] at h1
  unfold Eof at hEm
  have hpnlt : 4 * (N2.F.p : ℝ) * n < ((N2.c1 : ℝ) + 1) ^ 2 := by
    have := hI.1
    exact_mod_cast this
  have hs := Real.sq_sqrt (show 0 ≤ (N2.F.p : ℝ) * n by positivity)
  have hs0 := Real.sqrt_nonneg ((N2.F.p : ℝ) * n)
  have hc1 : 2 * Real.sqrt ((N2.F.p : ℝ) * n) < (N2.c1 : ℝ) + 1 := by
    by_contra h
    push Not at h
    have := mul_self_le_mul_self (by positivity : (0 : ℝ) ≤ (N2.c1 : ℝ) + 1) h
    nlinarith [hpnlt, hs, this]
  have hB := gap_p_ge_9000 N2.F n t c hp ht ht3 hc hD
  have hpR : (0 : ℝ) < N2.F.p := by exact_mod_cast hp
  have hpn : Real.sqrt ((N2.F.p : ℝ) * n) = (N2.F.p : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)) :=
    (mul_sqrt_div (N2.F.p : ℝ) n hpR).symm
  unfold gOf at hg
  have key : (u4 : ℝ) + v4 < N2.h := by
    rw [hpn] at hc1
    linarith [h1, hEm, hc1, hg, hB, hc4]
  exact_mod_cast key


theorem gap_p_ge_2000_wide (F : Farey) (n : ℕ) (t c : ℝ) (hp : 0 < F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((n : ℝ) * (F.D : ℝ)) + 2000 ≤
      ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt ((n : ℝ) / (F.p : ℝ)) := by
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
  have hpD : (F.p : ℝ) ≤ (F.D : ℝ) := by exact_mod_cast F.p_lt_D.le
  have ha0 : 0 < Real.sqrt ((n : ℝ) / (F.p : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hpR)
  have ha2 : Real.sqrt ((n : ℝ) / (F.p : ℝ)) ^ 2 = (n : ℝ) / (F.p : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hZ2 : (2 * Real.sqrt ((n : ℝ) * (F.D : ℝ))) ^ 2 = 4 * (F.D : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have hn36 := n36_of_small_wide (F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have ha : 8000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.p : ℝ)) := by
    by_contra h
    push Not at h
    have haP : 0 < 8000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos ha0 haP)
    have h6 : (8000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.p : ℝ) := by
      rw [le_div_iff₀ hpR]
      have := mul_le_mul_of_nonneg_left hpD (sq_nonneg (F.D : ℝ))
      nlinarith [this, hn36]
    nlinarith [ha2, h5, h6]
  exact gap_core_wide (F.D : ℝ) (F.p : ℝ) ((F.K : ℝ) + 2 * (F.p : ℝ)) n _ _ hpR hDpos hk0 hkD hT
    hnpos ha0 ha2 (by positivity) hZ2 ha

private theorem det_le_two_fifths_sqrt_of_cube
    (D n : ℝ) (hD : 0 < D) (hn : 0 < n)
    (hCube : (8000 : ℝ) ^ 2 * D ^ 3 ≤ n) :
    D ≤ (2 / 5 : ℝ) * Real.sqrt (n / D) := by
  have hD3 : 0 ≤ D ^ 3 := by positivity
  have hsmall : (25 / 4 : ℝ) * D ^ 3 ≤ n := by
    have hcoef : (25 / 4 : ℝ) ≤ (8000 : ℝ) ^ 2 := by norm_num
    calc
      (25 / 4 : ℝ) * D ^ 3 ≤ (8000 : ℝ) ^ 2 * D ^ 3 :=
        mul_le_mul_of_nonneg_right hcoef hD3
      _ ≤ n := hCube
  have hsq : D ^ 2 ≤ ((2 / 5 : ℝ) * Real.sqrt (n / D)) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    field_simp [ne_of_gt hD]
    nlinarith [hsmall]
  exact (sq_le_sq₀ hD.le (by positivity)).1 hsq

theorem h_gt_v6_right_wide (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 3700) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (hg : -2 < gOf n N2)
    (u4 v4 : ℕ) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4) :
    u4 + v4 < N2.h := by
  have hDpos : (0 : ℝ) < N2.F.D := by
    have : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
    exact_mod_cast this
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hn : 0 < n := by exact_mod_cast hnpos
  have hu := u4_ge_one_wide n N2 hD0 he1 (zT_ge_2000_wide N2.F n t c hp ht ht3 hc hD)
  have hn36 := n36_of_small_wide (N2.F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have hk := det_le_two_fifths_sqrt_of_cube
    (N2.F.D : ℝ) (n : ℝ) hDpos hnpos hn36
  have hEm := Eminus_num n N2 hI hp hn hu (2 / 5) 2 hk (tang_le_two_D N2.F) (by norm_num)
    (by norm_num)
  have e4 : (2 : ℝ) * (2 / 5) / (1 - 2 * (2 / 5)) = 4 := by norm_num
  rw [e4] at hEm
  have hd : 4 * N2.F.p * n < (u4 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  obtain ⟨h1, -⟩ := vfloor_spec n N2 hp u4 v4 hd hv4
  have hc4 : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  rw [hc4] at h1
  unfold Eof at hEm
  have hpnlt : 4 * (N2.F.p : ℝ) * n < ((N2.c1 : ℝ) + 1) ^ 2 := by
    have := hI.1
    exact_mod_cast this
  have hs := Real.sq_sqrt (show 0 ≤ (N2.F.p : ℝ) * n by positivity)
  have hs0 := Real.sqrt_nonneg ((N2.F.p : ℝ) * n)
  have hc1 : 2 * Real.sqrt ((N2.F.p : ℝ) * n) < (N2.c1 : ℝ) + 1 := by
    by_contra h
    push Not at h
    have := mul_self_le_mul_self (by positivity : (0 : ℝ) ≤ (N2.c1 : ℝ) + 1) h
    nlinarith [hpnlt, hs, this]
  have hB := gap_p_ge_2000_wide N2.F n t c hp ht ht3 hc hD
  have hpR : (0 : ℝ) < N2.F.p := by exact_mod_cast hp
  have hpn : Real.sqrt ((N2.F.p : ℝ) * n) = (N2.F.p : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)) :=
    (mul_sqrt_div (N2.F.p : ℝ) n hpR).symm
  unfold gOf at hg
  have key : (u4 : ℝ) + v4 < N2.h := by
    rw [hpn] at hc1
    linarith [h1, hEm, hc1, hg, hB, hc4]
  exact_mod_cast key

end Sladkey
end DirichletDivisor
