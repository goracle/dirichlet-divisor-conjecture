import DirichletDivisor.Sladkey.SurvBranch
import DirichletDivisor.Sladkey.EMinus
import DirichletDivisor.Sladkey.GRec

set_option linter.style.whitespace false

/-!
# Sladkey: the left block (`left_block` Thm. 5, i.e. H2 for left children)

A left child `N2` (post-strip, `g_w ≤ 0`) that is a *branch* satisfies `Y > 2` where
`Y = K√(n/q) − T`, `T = (K+2p)√(n/D)`, and `Y ≤ √n / (2 q √D)` (Lemma 4).  Hence
`16 q² D < n`, and for `D ≥ 1000 p`, `D ≥ 400`: `14 D³ < n`, i.e. `κ² < 1/14` (`κ < 0.267`).

* `stepCore_branch_w` : the tests of a branch read off (`u₄ ≥ 1`, `v₅ ≥ 1`, `u₇ < w`);
* `blkL_Y_aux`, `blkL_Y_le` : Lemma 4, `Y ≤ √n/(2q√D)`;
* `left_block_node` : `16 q² D < n`;
* `blkL_arith`, `left_block_kappa` : `14 D³ < n` when `1000 p ≤ D`, `400 ≤ D`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The tests passed by a branch of `stepCore`. -/
theorem stepCore_branch_w (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ u4 v5 : ℕ, u4 + N2.c1 = N2.u4Raw n ∧ (v5 : ℤ) = N2.Vfloor n (u4 + 1) ∧ 1 ≤ v5 ∧
      u4 + 1 + v5 < N2.w ∧ 1 ≤ u4 := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine ⟨u4of n N2, (N2.Vfloor n (u4of n N2 + 1)).toNat, ?_, ?_, ?_, ?_, ?_⟩
  · unfold u4of
    omega
  · unfold u4of
    rw [Int.toNat_of_nonneg (by omega)]
  · unfold u4of
    omega
  · unfold u4of
    omega
  · unfold u4of
    omega

/-- Lemma 4 in the variables `a = √q`, `d = √D`, `x = √n`. -/
theorem blkL_Y_aux (p K a d x : ℝ) (ha : 0 < a) (hd : 0 < d) (hx : 0 ≤ x) (hp : 0 < p)
    (hK0 : 0 ≤ K) (hK : K ^ 2 = 4 * p * a ^ 2 + 1) (hdd : d ^ 2 = p + a ^ 2 + K) :
    K * (x / a) - (K + 2 * p) * (x / d) ≤ x / (2 * a ^ 2 * d) := by
  have hAB : (K * d) ^ 2 - ((K + 2 * p) * a) ^ 2 = K + p := by
    rw [mul_pow, mul_pow, hdd]
    linear_combination (K + p) * hK
  have hpos : 0 < K + p := by linarith
  have hda : a ≤ d := by
    by_contra h
    push Not at h
    nlinarith [sq_nonneg a, sq_nonneg d, mul_pos ha hd]
  have hKa : K * a ≤ K * d := mul_le_mul_of_nonneg_left hda hK0
  have hsum : 2 * (K + p) * a ≤ K * d + (K + 2 * p) * a := by nlinarith
  have hA0 : 0 ≤ K * d := mul_nonneg hK0 hd.le
  have hB0 : 0 ≤ (K + 2 * p) * a := mul_nonneg (by linarith) ha.le
  have hAm : 0 < K * d - (K + 2 * p) * a := by
    by_contra h
    push Not at h
    have h' : K * d ≤ (K + 2 * p) * a := by linarith
    have := pow_le_pow_left₀ hA0 h' 2
    linarith
  have h1 : (K * d - (K + 2 * p) * a) * (2 * (K + p) * a) ≤
      (K * d - (K + 2 * p) * a) * (K * d + (K + 2 * p) * a) :=
    mul_le_mul_of_nonneg_left hsum hAm.le
  have h2 : (K * d - (K + 2 * p) * a) * (K * d + (K + 2 * p) * a) = K + p := by
    linear_combination hAB
  have hkey : (K * d - (K + 2 * p) * a) * (2 * a) ≤ 1 := by
    by_contra h
    push Not at h
    have h3 := mul_lt_mul_of_pos_left h hpos
    nlinarith [h1, h2, h3]
  have e : x / (2 * a ^ 2 * d) - (K * (x / a) - (K + 2 * p) * (x / d)) =
      x * (1 - (K * d - (K + 2 * p) * a) * (2 * a)) / (2 * a ^ 2 * d) := by
    field_simp
  have hnn : 0 ≤ x * (1 - (K * d - (K + 2 * p) * a) * (2 * a)) / (2 * a ^ 2 * d) :=
    div_nonneg (mul_nonneg hx (by linarith)) (by positivity)
  linarith

theorem blkL_Y_le (F : Farey) (n : ℕ) (hp : 0 < F.p) (hq : 0 < F.q) (hn : 0 < n) :
    (F.K : ℝ) * Real.sqrt ((n : ℝ) / (F.q : ℝ)) -
        ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt ((n : ℝ) / (F.D : ℝ)) ≤
      Real.sqrt (n : ℝ) / (2 * (F.q : ℝ) * Real.sqrt (F.D : ℝ)) := by
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hDR : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hq F.q_lt_D.le
    exact_mod_cast this
  have haq : Real.sqrt (F.q : ℝ) ^ 2 = (F.q : ℝ) := Real.sq_sqrt hqR.le
  have hdD : Real.sqrt (F.D : ℝ) ^ 2 = (F.D : ℝ) := Real.sq_sqrt hDR.le
  have hnR : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hK : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * Real.sqrt (F.q : ℝ) ^ 2 + 1 := by
    rw [haq]
    exact_mod_cast F.K_sq
  have hdd : Real.sqrt (F.D : ℝ) ^ 2 =
      (F.p : ℝ) + Real.sqrt (F.q : ℝ) ^ 2 + (F.K : ℝ) := by
    rw [hdD, haq]
    exact_mod_cast F.D_eq
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have key := blkL_Y_aux (F.p : ℝ) (F.K : ℝ) (Real.sqrt (F.q : ℝ)) (Real.sqrt (F.D : ℝ))
    (Real.sqrt (n : ℝ)) (Real.sqrt_pos.2 hqR) (Real.sqrt_pos.2 hDR) (Real.sqrt_nonneg _) hpR
    (Nat.cast_nonneg _) hK hdd
  rw [haq] at key
  rw [Real.sqrt_div hnR, Real.sqrt_div hnR]
  exact key

theorem blkL_arith (p q K D n : ℝ) (hp : 0 < p) (hq : 0 < q) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K) (h1000 : 1000 * p ≤ D) (h400 : 400 ≤ D)
    (h16 : 16 * q ^ 2 * D < n) : 14 * D ^ 3 < n := by
  have hD0 : 0 < D := by linarith
  have hqD : q ≤ D := by linarith
  have hK2 : K ^ 2 ≤ 4 * p * D + 1 := by
    nlinarith [mul_nonneg hp.le (sub_nonneg.2 hqD)]
  have hpD : 4 * p * D ≤ D ^ 2 / 250 := by
    nlinarith [mul_le_mul_of_nonneg_right h1000 hD0.le]
  have hD2 : 160000 ≤ D ^ 2 := by nlinarith
  have hKD : K ≤ 633 / 10000 * D := by
    by_contra h
    push Not at h
    have h3 : (633 / 10000 * D) * (633 / 10000 * D) < K * K :=
      mul_self_lt_mul_self (by positivity) h
    nlinarith [h3, hK2, hpD, hD2]
  have hq' : 9357 / 10000 * D ≤ q := by linarith
  have hq2 : (9357 / 10000 * D) ^ 2 ≤ q ^ 2 := pow_le_pow_left₀ (by positivity) hq' 2
  nlinarith [mul_le_mul_of_nonneg_right hq2 hD0.le, pow_pos hD0 3]

/-- **Left block.**  A left child (`g_w ≤ 0`) of `stepCore` that is a branch has `16 q² D < n`. -/
theorem left_block_node (n C : ℕ) (N2 L R : Node) (w : ℕ) (hp : 0 < N2.F.p) (hq : 0 < N2.F.q)
    (hn : 0 < n) (hgw : gwOf n N2 ≤ 0) (h : stepCore n C N2 = .branch w L R) :
    16 * (N2.F.q : ℝ) ^ 2 * (N2.F.D : ℝ) < n := by
  obtain ⟨u4, v5, hu4, hv5e, hv5, hlt, hu1⟩ := stepCore_branch_w n C N2 L R w h
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hqR : (0 : ℝ) < N2.F.q := by exact_mod_cast hq
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have hlt0 : u4 + 1 + v5 + 1 ≤ N2.w := hlt
  have hlt' : (u4 : ℝ) + 1 + v5 + 1 ≤ N2.w := by exact_mod_cast hlt0
  have hv1 : (1 : ℝ) ≤ v5 := by exact_mod_cast hv5
  have hY : 2 < (N2.F.K : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.q : ℝ)) -
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    unfold gwOf at hgw
    linarith
  have hle := blkL_Y_le N2.F n hp hq hn
  have hlt2 := lt_of_lt_of_le hY hle
  have hsD : 0 < Real.sqrt (N2.F.D : ℝ) := Real.sqrt_pos.2 hDR
  have hden : 0 < 2 * (N2.F.q : ℝ) * Real.sqrt (N2.F.D : ℝ) :=
    mul_pos (mul_pos two_pos hqR) hsD
  have h3 : 2 * (2 * (N2.F.q : ℝ) * Real.sqrt (N2.F.D : ℝ)) < Real.sqrt (n : ℝ) :=
    (lt_div_iff₀ hden).1 hlt2
  have a0 : 0 ≤ 2 * (2 * (N2.F.q : ℝ) * Real.sqrt (N2.F.D : ℝ)) := by positivity
  have h2 := mul_self_lt_mul_self a0 h3
  have e1 : Real.sqrt (N2.F.D : ℝ) * Real.sqrt (N2.F.D : ℝ) = (N2.F.D : ℝ) :=
    Real.mul_self_sqrt hDR.le
  have e2 : Real.sqrt (n : ℝ) * Real.sqrt (n : ℝ) = (n : ℝ) :=
    Real.mul_self_sqrt (Nat.cast_nonneg n)
  have e3 : (2 * (2 * (N2.F.q : ℝ) * Real.sqrt (N2.F.D : ℝ))) *
      (2 * (2 * (N2.F.q : ℝ) * Real.sqrt (N2.F.D : ℝ))) =
      16 * (N2.F.q : ℝ) ^ 2 * (Real.sqrt (N2.F.D : ℝ) * Real.sqrt (N2.F.D : ℝ)) := by ring
  rw [e1] at e3
  linarith [h2, e2, e3]

/-- **Left block, quantitative**: for `1000 p ≤ D`, `400 ≤ D`, a left-child branch has
`14 D³ < n` (`κ < 0.267`). -/
theorem left_block_kappa (n C : ℕ) (N2 L R : Node) (w : ℕ) (hp : 0 < N2.F.p) (hq : 0 < N2.F.q)
    (hn : 0 < n) (hgw : gwOf n N2 ≤ 0) (h1000 : 1000 * N2.F.p ≤ N2.F.D) (h400 : 400 ≤ N2.F.D)
    (h : stepCore n C N2 = .branch w L R) : 14 * (N2.F.D : ℝ) ^ 3 < n := by
  have h16 := left_block_node n C N2 L R w hp hq hn hgw h
  have hK : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.q : ℝ) + 1 := by
    exact_mod_cast N2.F.K_sq
  have hD : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have h1000R : 1000 * (N2.F.p : ℝ) ≤ (N2.F.D : ℝ) := by exact_mod_cast h1000
  have h400R : (400 : ℝ) ≤ (N2.F.D : ℝ) := by exact_mod_cast h400
  exact blkL_arith _ _ _ _ _ (by exact_mod_cast hp) (by exact_mod_cast hq) (Nat.cast_nonneg _)
    hK hD h1000R h400R h16

end Sladkey
end DirichletDivisor
