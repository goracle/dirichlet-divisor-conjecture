import DirichletDivisor.Sladkey.SurvH

set_option linter.style.whitespace false

/-!
# Sladkey: survival tests (c') and (d)  (`h0_proved` Prop. 3 (c'), (d))

The two "long-side" tests, mirror images of each other.

* (c') `u₇ < w` at a right child or root (`q < p`), with `g_w > −2 − j`, `j < m_w/Λ`;
* (d)  `v₆ < h` at a left child (`p < q`),            with `g   > −3 − j`, `j < m_h/Λ`.

Here `m_w = mwOf n N2` and `m_h = mhOf n N2`, so
`m_w (K + √(K²−1)) = √(n/q)` (resp. `p`).  The spine estimate `j Λ ≤ m_w` or `m_h`,
combined with `Λ > 40`, gives `40 j ≤ m` and `40 < m`.

The arithmetic: `a = √(n/P)`, `Z = 2√(nD)`, and `k = K+2P` satisfy
`(k a)² = Z² + a²`.  Since `K ≥ 2P+1` and `K ≥ 3`, the gap estimate gives
`(1/4) m + Z ≤ (K+2P) a`.  Thus the remaining margin is at least
`m/4 − j ≥ 9m/40 > 9`, which clears the constants in both survival inequalities.
-/

namespace DirichletDivisor
namespace Sladkey

private theorem det_le_two_fifths_sqrt_of_cube_mir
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

/-- `a ≤ 2k (k a − Z)`, from `(k a)² = Z² + a²` and `Z ≤ k a`. -/
theorem gap_sharp (D q k n a Z : ℝ) (hq : 0 < q) (hD : 0 < D) (hk : 0 < k)
    (hk2 : k ^ 2 = 4 * q * D + 1) (hn : 0 < n) (ha0 : 0 < a) (ha2 : a ^ 2 = n / q)
    (hZ0 : 0 ≤ Z) (hZ2 : Z ^ 2 = 4 * D * n) :
    a ≤ 2 * k * (k * a - Z) := by
  have hT2 : (k * a) ^ 2 = Z ^ 2 + a ^ 2 := by
    rw [mul_pow, hk2, ha2, hZ2]
    field_simp
  have hka0 : 0 < k * a := mul_pos hk ha0
  have hZle : Z ≤ k * a := by
    by_contra h
    push Not at h
    nlinarith [mul_pos (sub_pos.2 h) (add_pos_of_nonneg_of_pos hZ0 hka0),
      sq_pos_of_pos ha0]
  have hprod : (k * a - Z) * (k * a + Z) = a ^ 2 := by linear_combination hT2
  have hmain : a ^ 2 ≤ (k * a - Z) * (2 * k * a) := by
    rw [← hprod]
    apply mul_le_mul_of_nonneg_left _ (by linarith)
    linarith
  have h2 : a * a ≤ (2 * k * (k * a - Z)) * a := by
    calc a * a = a ^ 2 := by ring
      _ ≤ (k * a - Z) * (2 * k * a) := hmain
      _ = (2 * k * (k * a - Z)) * a := by ring
  exact le_of_mul_le_mul_right h2 ha0

/-- From `m (K + √(K²−1)) = a ≤ 2 k G`, `k ≤ 2K`, and `K ≥ 3`:
`G ≥ m/4`. -/
theorem gap_ge_mw (K k m a G : ℝ)
    (hK : 3 ≤ K) (hk : k ≤ 2 * K) (hm : 0 ≤ m)
    (ha : m * (K + Real.sqrt (K ^ 2 - 1)) = a)
    (hG0 : 0 ≤ G) (hG : a ≤ 2 * k * G) :
    (1 / 4 : ℝ) * m ≤ G := by
  have hK0 : 0 < K := by linarith
  have hma : K * m ≤ a := by
    rw [← ha]
    nlinarith [mul_nonneg hm (Real.sqrt_nonneg (K ^ 2 - 1))]
  have h1 : 2 * k * G ≤ 4 * K * G := by
    have hk0 : 0 ≤ 2 * K - k := by linarith
    nlinarith [mul_nonneg hk0 hG0]
  by_contra hlt
  push_neg at hlt
  have h2 : 4 * K * G < K * m := by
    have hlt' :=
      mul_lt_mul_of_pos_left hlt (by positivity : (0 : ℝ) < 4 * K)
    calc
      4 * K * G = (4 * K) * G := by ring
      _ < (4 * K) * ((1 / 4 : ℝ) * m) := hlt'
      _ = K * m := by ring
  linarith

/-- The shared real inequality with the `mwOf`/`mhOf` denominator. -/
theorem gap_mw (D P K mw n a Z : ℝ) (hP : 0 < P) (hD : 0 < D) (hn : 0 < n) (hK : 3 ≤ K)
    (h2P : 2 * P + 1 ≤ K) (hk2 : (K + 2 * P) ^ 2 = 4 * P * D + 1) (hmw0 : 0 ≤ mw)
    (hmw : mw * (K + Real.sqrt (K ^ 2 - 1)) = a) (ha0 : 0 < a) (ha2 : a ^ 2 = n / P)
    (hZ0 : 0 ≤ Z) (hZ2 : Z ^ 2 = 4 * D * n) :
    (1 / 4 : ℝ) * mw + Z ≤ (K + 2 * P) * a := by
  have hk0 : 0 < K + 2 * P := by linarith
  have hg := gap_sharp D P (K + 2 * P) n a Z hP hD hk0 hk2 hn ha0 ha2 hZ0 hZ2
  have hZle : Z ≤ (K + 2 * P) * a := by
    by_contra h
    push Not at h
    have hT2 : ((K + 2 * P) * a) ^ 2 = Z ^ 2 + a ^ 2 := by
      rw [mul_pow, hk2, ha2, hZ2]
      field_simp
    have hka0 : 0 < (K + 2 * P) * a := mul_pos hk0 ha0
    nlinarith [mul_pos (sub_pos.2 h) (add_pos_of_nonneg_of_pos hZ0 hka0),
      sq_pos_of_pos ha0]
  have hG0 : 0 ≤ (K + 2 * P) * a - Z := by linarith
  have hkK : K + 2 * P ≤ 2 * K := by linarith
  have hgap := gap_ge_mw K (K + 2 * P) mw a
    ((K + 2 * P) * a - Z) hK hkK hmw0 hmw hG0 hg
  linarith

/-- `K ≥ 2a + 1` when `K² = 4ab + 1` and `a < b`. -/
theorem nat_K_ge (K a b : ℕ) (h : K ^ 2 = 4 * a * b + 1) (hab : a < b) : 2 * a + 1 ≤ K := by
  by_contra hc
  push Not at hc
  have h1 : K ≤ 2 * a := by omega
  have h2 : K * K ≤ (2 * a) * (2 * a) := Nat.mul_le_mul h1 h1
  have hab' : a + 1 ≤ b := hab
  have h3 : a * (a + 1) ≤ a * b := Nat.mul_le_mul_left a hab'
  nlinarith [h, h2, h3]

/-- (c') numeric: `(1/4) m_w + 2√(nD) ≤ (K + 2q) √(n/q)` when `q < p`. -/
theorem gap_q_sharp (F : Farey) (n : ℕ) (hq : 0 < F.q) (hn : 0 < n) (hqp : F.q < F.p)
    (mw : ℝ) (hmw0 : 0 ≤ mw)
    (hmw : mw * ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (F.q : ℝ))) :
    (1 / 4 : ℝ) * mw + 2 * Real.sqrt ((n : ℝ) * (F.D : ℝ)) ≤
      ((F.K : ℝ) + 2 * (F.q : ℝ)) * Real.sqrt ((n : ℝ) / (F.q : ℝ)) := by
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hq F.q_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hT : ((F.K : ℝ) + 2 * (F.q : ℝ)) ^ 2 = 4 * (F.q : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hKnat : 2 * F.q + 1 ≤ F.K := by
    refine nat_K_ge F.K F.q F.p ?_ hqp
    rw [F.K_sq]; ring
  have h2P : 2 * (F.q : ℝ) + 1 ≤ (F.K : ℝ) := by exact_mod_cast hKnat
  have hK3 : (3 : ℝ) ≤ (F.K : ℝ) := by
    have : 3 ≤ F.K := by omega
    exact_mod_cast this
  have ha0 : 0 < Real.sqrt ((n : ℝ) / (F.q : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hqR)
  have ha2 : Real.sqrt ((n : ℝ) / (F.q : ℝ)) ^ 2 = (n : ℝ) / (F.q : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hZ2 : (2 * Real.sqrt ((n : ℝ) * (F.D : ℝ))) ^ 2 = 4 * (F.D : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  exact gap_mw (F.D : ℝ) (F.q : ℝ) (F.K : ℝ) mw n _ _ hqR hDpos hnpos hK3 h2P hT hmw0 hmw ha0
    ha2 (by positivity) hZ2

/-- (d) numeric: `(1/4) m_h + 2√(nD) ≤ (K + 2p) √(n/p)` when `p < q`. -/
theorem gap_p_sharp (F : Farey) (n : ℕ) (hp : 0 < F.p) (hn : 0 < n) (hpq : F.p < F.q)
    (mh : ℝ) (hmh0 : 0 ≤ mh)
    (hmh : mh * ((F.K : ℝ) + Real.sqrt ((F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (F.p : ℝ))) :
    (1 / 4 : ℝ) * mh + 2 * Real.sqrt ((n : ℝ) * (F.D : ℝ)) ≤
      ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt ((n : ℝ) / (F.p : ℝ)) := by
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hT : ((F.K : ℝ) + 2 * (F.p : ℝ)) ^ 2 = 4 * (F.p : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hKnat : 2 * F.p + 1 ≤ F.K := nat_K_ge F.K F.p F.q F.K_sq hpq
  have h2P : 2 * (F.p : ℝ) + 1 ≤ (F.K : ℝ) := by exact_mod_cast hKnat
  have hK3 : (3 : ℝ) ≤ (F.K : ℝ) := by
    have : 3 ≤ F.K := by omega
    exact_mod_cast this
  have ha0 : 0 < Real.sqrt ((n : ℝ) / (F.p : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hpR)
  have ha2 : Real.sqrt ((n : ℝ) / (F.p : ℝ)) ^ 2 = (n : ℝ) / (F.p : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hZ2 : (2 * Real.sqrt ((n : ℝ) * (F.D : ℝ))) ^ 2 = 4 * (F.D : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  exact gap_mw (F.D : ℝ) (F.p : ℝ) (F.K : ℝ) mh n _ _ hpR hDpos hnpos hK3 h2P hT hmh0 hmh ha0
    ha2 (by positivity) hZ2

/-- **(c')** `u₇ < w` at a right child or root (`q < p`), `g_w > −2 − j`, `40 j ≤ m_w`,
`40 < m_w`. -/
theorem w_gt_u7_right (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hqp : N2.F.q < N2.F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (j mw : ℝ) (hj : 40 * j ≤ mw) (hmw40 : 40 < mw)
    (hmw : mw * ((N2.F.K : ℝ) + Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)))
    (hgw : -2 - j < gwOf n N2)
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
  have hB := gap_q_sharp N2.F n hq hn hqp mw (by linarith) hmw
  have hqR : (0 : ℝ) < N2.F.q := by exact_mod_cast hq
  have hqn : Real.sqrt ((N2.F.q : ℝ) * n) = (N2.F.q : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)) :=
    (mul_sqrt_div (N2.F.q : ℝ) n hqR).symm
  unfold gwOf at hgw
  have key : (u4 : ℝ) + 1 + v5 < N2.w := by
    rw [hqn] at hc2
    linarith [h1, hE5, hc2, hgw, hB, hc4, hj, hmw40]
  exact_mod_cast key

/-- **(d)** `v₆ < h` at a left child (`p < q`), `g > −3 − j`, `40 j ≤ m_h`, `40 < m_h`. -/
theorem h_gt_v6_left (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hpq : N2.F.p < N2.F.q) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 10000) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (j mh : ℝ) (hj : 40 * j ≤ mh) (hmh40 : 40 < mh)
    (hmh : mh * ((N2.F.K : ℝ) + Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)))
    (hg : -3 - j < gOf n N2)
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
  have hB := gap_p_sharp N2.F n hp hn hpq mh (by linarith) hmh
  have hpR : (0 : ℝ) < N2.F.p := by exact_mod_cast hp
  have hpn : Real.sqrt ((N2.F.p : ℝ) * n) = (N2.F.p : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)) :=
    (mul_sqrt_div (N2.F.p : ℝ) n hpR).symm
  unfold gOf at hg
  have key : (u4 : ℝ) + v4 < N2.h := by
    rw [hpn] at hc1
    linarith [h1, hEm, hc1, hg, hB, hc4, hj, hmh40]
  exact_mod_cast key


theorem w_gt_u7_right_wide (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hqp : N2.F.q < N2.F.p) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (j mw : ℝ) (hj : 40 * j ≤ mw) (hmw40 : 40 < mw)
    (hmw : mw * ((N2.F.K : ℝ) + Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)))
    (hgw : -2 - j < gwOf n N2)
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
  have hk := det_le_two_fifths_sqrt_of_cube_mir
    (N2.F.D : ℝ) (n : ℝ) hDpos hnpos hn36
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
  have hB := gap_q_sharp N2.F n hq hn hqp mw (by linarith) hmw
  have hqR : (0 : ℝ) < N2.F.q := by exact_mod_cast hq
  have hqn : Real.sqrt ((N2.F.q : ℝ) * n) = (N2.F.q : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)) :=
    (mul_sqrt_div (N2.F.q : ℝ) n hqR).symm
  unfold gwOf at hgw
  have key : (u4 : ℝ) + 1 + v5 < N2.w := by
    rw [hqn] at hc2
    linarith [h1, hE5, hc2, hgw, hB, hc4, hj, hmw40]
  exact_mod_cast key

/-- **(d)** `v₆ < h` at a left child (`p < q`), `g > −3 − j`, `40 j ≤ m_h`, `40 < m_h`. -/

theorem h_gt_v6_left_wide (n : ℕ) (N2 : Node) (t c : ℝ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hpq : N2.F.p < N2.F.q) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 3700) (hD : (N2.F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n N2 ≤ 15 / 2) (j mh : ℝ) (hj : 40 * j ≤ mh) (hmh40 : 40 < mh)
    (hmh : mh * ((N2.F.K : ℝ) + Real.sqrt ((N2.F.K : ℝ) ^ 2 - 1)) =
      Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)))
    (hg : -3 - j < gOf n N2)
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
  have hk := det_le_two_fifths_sqrt_of_cube_mir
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
  have hB := gap_p_sharp N2.F n hp hn hpq mh (by linarith) hmh
  have hpR : (0 : ℝ) < N2.F.p := by exact_mod_cast hp
  have hpn : Real.sqrt ((N2.F.p : ℝ) * n) = (N2.F.p : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)) :=
    (mul_sqrt_div (N2.F.p : ℝ) n hpR).symm
  unfold gOf at hg
  have key : (u4 : ℝ) + v4 < N2.h := by
    rw [hpn] at hc1
    linarith [h1, hEm, hc1, hg, hB, hc4, hj, hmh40]
  exact_mod_cast key

end Sladkey
end DirichletDivisor
