import DirichletDivisor.Sladkey.SurvV
import DirichletDivisor.Sladkey.EntryBounds
import DirichletDivisor.Sladkey.Prop6Big

set_option linter.style.whitespace false

/-!
# Sladkey: survival test (c), `u₇ < w` at a left child  (`h0_proved` Prop. 3 (c))

For `N2` a left child (`−1 < g_w`):

`w − u₇ = g_w + K√(n/q) − 2√(nD) − E⁺ + (c₂ + f(t₅) − v₅ − c₂) − …`, and the arithmetic reduces to
`(K+2q)√(n/q) − 2√(nD) ≥ 9000` (`gap_q_ge_9000`: `X² − Z² = n/q`, `X ≤ 2D√(n/q)`), with `E⁺ ≤ 4`
(`Eplus_num`) and `ε₂ > 0` (from `OffInv`).

* `n36_of_small`     : `36000² D³ ≤ n` for `D ≤ 9ct`;
* `gap_core`, `gap_q_ge_9000`;
* `w_gt_u7_left`     : `u₄ + 1 + v₅ < w`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem n36_of_small (D t c n : ℝ) (hD0 : 0 ≤ D) (ht : 0 < t) (ht3 : n = t ^ 3)
    (hc : c ≤ 1 / 10000) (hD : D ≤ 9 * c * t) : (36000 : ℝ) ^ 2 * D ^ 3 ≤ n := by
  have h9 : 9 * c * t ≤ 9 / 10000 * t := by
    have := mul_le_mul_of_nonneg_right hc ht.le
    linarith
  have hD3 : D ^ 3 ≤ (9 / 10000 * t) ^ 3 := pow_le_pow_left₀ hD0 (hD.trans h9) 3
  have e : (36000 : ℝ) ^ 2 * (9 / 10000 * t) ^ 3 = (944784 / 1000000) * t ^ 3 := by ring
  have h1 : (36000 : ℝ) ^ 2 * D ^ 3 ≤ (36000 : ℝ) ^ 2 * (9 / 10000 * t) ^ 3 :=
    mul_le_mul_of_nonneg_left hD3 (by positivity)
  rw [ht3]
  nlinarith [pow_pos ht 3]

theorem gap_core (D q k n a Z : ℝ) (hq : 0 < q) (hD : 0 < D) (hk : 0 < k) (hkD : k ≤ 2 * D)
    (hk2 : k ^ 2 = 4 * q * D + 1) (hn : 0 < n) (ha0 : 0 < a) (ha2 : a ^ 2 = n / q)
    (hZ0 : 0 ≤ Z) (hZ2 : Z ^ 2 = 4 * D * n) (ha : 36000 * D ≤ a) :
    Z + 9000 ≤ k * a := by
  have hT2 : (k * a) ^ 2 = Z ^ 2 + a ^ 2 := by
    rw [mul_pow, hk2, ha2, hZ2]
    field_simp
  have hka0 : 0 < k * a := mul_pos hk ha0
  have hZle : Z ≤ k * a := by
    by_contra h
    push Not at h
    nlinarith [mul_pos (sub_pos.2 h) (add_pos_of_nonneg_of_pos hZ0 hka0),
      sq_pos_of_pos ha0]
  have hka : k * a ≤ 2 * D * a := mul_le_mul_of_nonneg_right hkD ha0.le
  have hprod : (k * a - Z) * (k * a + Z) = a ^ 2 := by linear_combination hT2
  have hmain : a ^ 2 ≤ (k * a - Z) * (4 * D * a) := by
    rw [← hprod]
    apply mul_le_mul_of_nonneg_left _ (by linarith)
    nlinarith [hZle, hka]
  have h1 : a ≤ (k * a - Z) * (4 * D) := by
    have h2 : a * a ≤ ((k * a - Z) * (4 * D)) * a := by
      calc a * a = a ^ 2 := by ring
        _ ≤ (k * a - Z) * (4 * D * a) := hmain
        _ = ((k * a - Z) * (4 * D)) * a := by ring
    exact le_of_mul_le_mul_right h2 ha0
  by_contra h
  push Not at h
  have h3 : k * a - Z < 9000 := by linarith
  have h4 := mul_lt_mul_of_pos_right h3 (by linarith : (0 : ℝ) < 4 * D)
  linarith

theorem gap_q_ge_9000 (F : Farey) (n : ℕ) (t c : ℝ) (hq : 0 < F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((n : ℝ) * (F.D : ℝ)) + 9000 ≤
      ((F.K : ℝ) + 2 * (F.q : ℝ)) * Real.sqrt ((n : ℝ) / (F.q : ℝ)) := by
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hq F.q_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hT : ((F.K : ℝ) + 2 * (F.q : ℝ)) ^ 2 = 4 * (F.q : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hk0 : (0 : ℝ) < (F.K : ℝ) + 2 * (F.q : ℝ) := by positivity
  have hkD : (F.K : ℝ) + 2 * (F.q : ℝ) ≤ 2 * (F.D : ℝ) := by
    have h : F.K + 2 * F.q ≤ 2 * F.D := by rw [F.D_eq]; omega
    exact_mod_cast h
  have hqD : (F.q : ℝ) ≤ (F.D : ℝ) := by exact_mod_cast F.q_lt_D.le
  have ha0 : 0 < Real.sqrt ((n : ℝ) / (F.q : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hqR)
  have ha2 : Real.sqrt ((n : ℝ) / (F.q : ℝ)) ^ 2 = (n : ℝ) / (F.q : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hZ2 : (2 * Real.sqrt ((n : ℝ) * (F.D : ℝ))) ^ 2 = 4 * (F.D : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have hn36 := n36_of_small (F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have ha : 36000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.q : ℝ)) := by
    by_contra h
    push Not at h
    have haP : 0 < 36000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos ha0 haP)
    have h6 : (36000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.q : ℝ) := by
      rw [le_div_iff₀ hqR]
      have := mul_le_mul_of_nonneg_left hqD (sq_nonneg (F.D : ℝ))
      nlinarith [this, hn36]
    nlinarith [ha2, h5, h6]
  exact gap_core (F.D : ℝ) (F.q : ℝ) ((F.K : ℝ) + 2 * (F.q : ℝ)) n _ _ hqR hDpos hk0 hkD hT
    hnpos ha0 ha2 (by positivity) hZ2 ha

theorem w_gt_u7_left (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (hgw : -1 < gwOf n N2)
    (u4 v5 : ℕ) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    u4 + 1 + v5 < N2.w := by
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
  have hE5 := Eplus_num n N2 hI hp hn hu (2 / 5) 2 hk (tang_le_two_D N2.F) (by norm_num)
    (by norm_num)
  have e4 : (2 : ℝ) * (2 / 5) / (1 - 2 * (2 / 5)) = 4 := by norm_num
  rw [e4] at hE5
  have hd : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  have hd' : 4 * N2.F.p * n < ((u4 + 1) + N2.c1) ^ 2 := hd
  have hv5' : ((v5 : ℕ) : ℤ) = N2.Vfloor n (u4 + 1) := hv5
  obtain ⟨h1, -⟩ := vfloor_spec n N2 hp (u4 + 1) v5 hd' hv5'
  push_cast at h1
  have hc4 : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have ht5 : ((u4 : ℝ) + 1) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) + 1 := by linarith
  rw [ht5] at h1
  unfold Eof at hE5
  -- `ε₂ > 0` from the offset invariant
  have hqnlt : 4 * (N2.F.q : ℝ) * n < ((N2.c2 : ℝ) + 1) ^ 2 := by
    have := hI.2
    exact_mod_cast this
  have hs := Real.sq_sqrt (show 0 ≤ (N2.F.q : ℝ) * n by positivity)
  have hs0 := Real.sqrt_nonneg ((N2.F.q : ℝ) * n)
  have hc2 : 2 * Real.sqrt ((N2.F.q : ℝ) * n) < (N2.c2 : ℝ) + 1 := by
    by_contra h
    push Not at h
    have := mul_self_le_mul_self (by positivity : (0 : ℝ) ≤ (N2.c2 : ℝ) + 1) h
    nlinarith [hqnlt, hs, this]
  have hB := gap_q_ge_9000 N2.F n t c hq ht ht3 hc hD
  have hqR : (0 : ℝ) < N2.F.q := by exact_mod_cast hq
  have hqn : Real.sqrt ((N2.F.q : ℝ) * n) = (N2.F.q : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)) :=
    (mul_sqrt_div (N2.F.q : ℝ) n hqR).symm
  unfold gwOf at hgw
  have key : (u4 : ℝ) + 1 + v5 < N2.w := by
    rw [hqn] at hc2
    linarith [h1, hE5, hc2, hgw, hB, hc4]
  exact_mod_cast key


theorem n36_of_small_wide (D t c n : ℝ) (hD0 : 0 ≤ D) (ht : 0 < t) (ht3 : n = t ^ 3)
    (hc : c ≤ 1 / 3700) (hD : D ≤ 9 * c * t) : (8000 : ℝ) ^ 2 * D ^ 3 ≤ n := by
  have h9 : 9 * c * t ≤ 9 / 3700 * t := by
    have := mul_le_mul_of_nonneg_right hc ht.le
    linarith
  have hD3 : D ^ 3 ≤ (9 / 3700 * t) ^ 3 := pow_le_pow_left₀ hD0 (hD.trans h9) 3
  have e : (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 =
      (46656 / 50653) * t ^ 3 := by ring
  have h1 : (8000 : ℝ) ^ 2 * D ^ 3 ≤ (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 :=
    mul_le_mul_of_nonneg_left hD3 (by positivity)
  have hcoef : (46656 / 50653 : ℝ) ≤ 1 := by norm_num
  have hbound : (46656 / 50653 : ℝ) * t ^ 3 ≤ t ^ 3 := by
    calc
      (46656 / 50653 : ℝ) * t ^ 3 ≤ 1 * t ^ 3 :=
        mul_le_mul_of_nonneg_right hcoef (le_of_lt (pow_pos ht 3))
      _ = t ^ 3 := by ring
  calc
    (8000 : ℝ) ^ 2 * D ^ 3 ≤ (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 := h1
    _ = (46656 / 50653 : ℝ) * t ^ 3 := e
    _ ≤ (n : ℝ) := by rw [ht3]; exact hbound

theorem gap_core_wide (D q k n a Z : ℝ) (hq : 0 < q) (hD : 0 < D) (hk : 0 < k) (hkD : k ≤ 2 * D)
    (hk2 : k ^ 2 = 4 * q * D + 1) (hn : 0 < n) (ha0 : 0 < a) (ha2 : a ^ 2 = n / q)
    (hZ0 : 0 ≤ Z) (hZ2 : Z ^ 2 = 4 * D * n) (ha : 8000 * D ≤ a) :
    Z + 2000 ≤ k * a := by
  have hT2 : (k * a) ^ 2 = Z ^ 2 + a ^ 2 := by
    rw [mul_pow, hk2, ha2, hZ2]
    field_simp
  have hka0 : 0 < k * a := mul_pos hk ha0
  have hZle : Z ≤ k * a := by
    by_contra h
    push Not at h
    nlinarith [mul_pos (sub_pos.2 h) (add_pos_of_nonneg_of_pos hZ0 hka0),
      sq_pos_of_pos ha0]
  have hka : k * a ≤ 2 * D * a := mul_le_mul_of_nonneg_right hkD ha0.le
  have hprod : (k * a - Z) * (k * a + Z) = a ^ 2 := by linear_combination hT2
  have hmain : a ^ 2 ≤ (k * a - Z) * (4 * D * a) := by
    rw [← hprod]
    apply mul_le_mul_of_nonneg_left _ (by linarith)
    nlinarith [hZle, hka]
  have h1 : a ≤ (k * a - Z) * (4 * D) := by
    have h2 : a * a ≤ ((k * a - Z) * (4 * D)) * a := by
      calc a * a = a ^ 2 := by ring
        _ ≤ (k * a - Z) * (4 * D * a) := hmain
        _ = ((k * a - Z) * (4 * D)) * a := by ring
    exact le_of_mul_le_mul_right h2 ha0
  by_contra h
  push Not at h
  have h3 : k * a - Z < 2000 := by linarith
  have h4 := mul_lt_mul_of_pos_right h3 (by linarith : (0 : ℝ) < 4 * D)
  linarith

theorem gap_q_ge_2000_wide (F : Farey) (n : ℕ) (t c : ℝ) (hq : 0 < F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((n : ℝ) * (F.D : ℝ)) + 2000 ≤
      ((F.K : ℝ) + 2 * (F.q : ℝ)) * Real.sqrt ((n : ℝ) / (F.q : ℝ)) := by
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hq F.q_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hT : ((F.K : ℝ) + 2 * (F.q : ℝ)) ^ 2 = 4 * (F.q : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hk0 : (0 : ℝ) < (F.K : ℝ) + 2 * (F.q : ℝ) := by positivity
  have hkD : (F.K : ℝ) + 2 * (F.q : ℝ) ≤ 2 * (F.D : ℝ) := by
    have h : F.K + 2 * F.q ≤ 2 * F.D := by rw [F.D_eq]; omega
    exact_mod_cast h
  have hqD : (F.q : ℝ) ≤ (F.D : ℝ) := by exact_mod_cast F.q_lt_D.le
  have ha0 : 0 < Real.sqrt ((n : ℝ) / (F.q : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hqR)
  have ha2 : Real.sqrt ((n : ℝ) / (F.q : ℝ)) ^ 2 = (n : ℝ) / (F.q : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hZ2 : (2 * Real.sqrt ((n : ℝ) * (F.D : ℝ))) ^ 2 = 4 * (F.D : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have hn36 := n36_of_small_wide (F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have ha : 8000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.q : ℝ)) := by
    by_contra h
    push Not at h
    have haP : 0 < 8000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos ha0 haP)
    have h6 : (8000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.q : ℝ) := by
      rw [le_div_iff₀ hqR]
      have := mul_le_mul_of_nonneg_left hqD (sq_nonneg (F.D : ℝ))
      nlinarith [this, hn36]
    nlinarith [ha2, h5, h6]
  exact gap_core_wide (F.D : ℝ) (F.q : ℝ) ((F.K : ℝ) + 2 * (F.q : ℝ)) n _ _ hqR hDpos hk0 hkD hT
    hnpos ha0 ha2 (by positivity) hZ2 ha

theorem w_gt_u7_left_wide (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 3700) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (hgw : -1 < gwOf n N2)
    (u4 v5 : ℕ) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    u4 + 1 + v5 < N2.w := by
  have hDpos : (0 : ℝ) < N2.F.D := by
    have : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
    exact_mod_cast this
  have hD0 : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hn : 0 < n := by exact_mod_cast hnpos
  have hu := u4_ge_one_wide n N2 hD0 he1 (zT_ge_2000_wide N2.F n t c hp ht ht3 hc hD)
  have hn36 := n36_of_small_wide (N2.F.D : ℝ) t c n hDpos.le ht ht3 hc hD
  have hk : (N2.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    apply hk_of_cube _ _ _ hDpos hnpos (by norm_num)
    nlinarith [hn36, pow_pos hDpos 3, hnpos]
  have hE5 := Eplus_num n N2 hI hp hn hu (2 / 5) 2 hk (tang_le_two_D N2.F) (by norm_num)
    (by norm_num)
  have e4 : (2 : ℝ) * (2 / 5) / (1 - 2 * (2 / 5)) = 4 := by norm_num
  rw [e4] at hE5
  have hd : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  have hd' : 4 * N2.F.p * n < ((u4 + 1) + N2.c1) ^ 2 := hd
  have hv5' : ((v5 : ℕ) : ℤ) = N2.Vfloor n (u4 + 1) := hv5
  obtain ⟨h1, -⟩ := vfloor_spec n N2 hp (u4 + 1) v5 hd' hv5'
  push_cast at h1
  have hc4 : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have ht5 : ((u4 : ℝ) + 1) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) + 1 := by linarith
  rw [ht5] at h1
  unfold Eof at hE5
  -- `ε₂ > 0` from the offset invariant
  have hqnlt : 4 * (N2.F.q : ℝ) * n < ((N2.c2 : ℝ) + 1) ^ 2 := by
    have := hI.2
    exact_mod_cast this
  have hs := Real.sq_sqrt (show 0 ≤ (N2.F.q : ℝ) * n by positivity)
  have hs0 := Real.sqrt_nonneg ((N2.F.q : ℝ) * n)
  have hc2 : 2 * Real.sqrt ((N2.F.q : ℝ) * n) < (N2.c2 : ℝ) + 1 := by
    by_contra h
    push Not at h
    have := mul_self_le_mul_self (by positivity : (0 : ℝ) ≤ (N2.c2 : ℝ) + 1) h
    nlinarith [hqnlt, hs, this]
  have hB := gap_q_ge_2000_wide N2.F n t c hq ht ht3 hc hD
  have hqR : (0 : ℝ) < N2.F.q := by exact_mod_cast hq
  have hqn : Real.sqrt ((N2.F.q : ℝ) * n) = (N2.F.q : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)) :=
    (mul_sqrt_div (N2.F.q : ℝ) n hqR).symm
  unfold gwOf at hgw
  have key : (u4 : ℝ) + 1 + v5 < N2.w := by
    rw [hqn] at hc2
    linarith [h1, hE5, hc2, hgw, hB, hc4]
  exact_mod_cast key

end Sladkey
end DirichletDivisor
