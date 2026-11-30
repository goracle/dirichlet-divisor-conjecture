import DirichletDivisor.Sladkey.Crossing

set_option linter.style.whitespace false

/-!
# Sladkey: Prop. 6 with all numerics discharged  (`h1_removed` Prop. 6 + crossing)

`κ`-hypotheses are in the `hk` form `D ≤ k √(n/D)` (`⇔ D³ ≤ k² n`).  Parent `κ ≤ 2/5`, long product
`≥ 400·` short product, `m ≤ t/10000`, `m·o ≥ 50` give at the child
`κ ≤ 12/25` (`1.16 · 2/5 < 12/25`), `Λ > 40`, hence

* left spine height : `31 < h(postStrip N_{i+1})`,
* right spine width : `31 < w(postStrip N_{i+1})`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem cube_of_hk (D n k : ℝ) (hD : 0 < D) (hn : 0 < n)
    (hk : D ≤ k * Real.sqrt (n / D)) : D ^ 3 ≤ k ^ 2 * n := by
  have h1 : D ^ 2 ≤ (k * Real.sqrt (n / D)) ^ 2 := pow_le_pow_left₀ hD.le hk 2
  have h2 : (k * Real.sqrt (n / D)) ^ 2 = k ^ 2 * (n / D) := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  rw [h2] at h1
  have h3 := mul_le_mul_of_nonneg_right h1 hD.le
  have e : k ^ 2 * (n / D) * D = k ^ 2 * n := by field_simp
  nlinarith [h3, e]

theorem hk_of_cube (D n k : ℝ) (hD : 0 < D) (hn : 0 < n) (hk0 : 0 ≤ k)
    (h : D ^ 3 ≤ k ^ 2 * n) : D ≤ k * Real.sqrt (n / D) := by
  by_contra hc
  push_neg at hc
  have h0 : 0 ≤ k * Real.sqrt (n / D) := by positivity
  have h1 := mul_self_lt_mul_self h0 hc
  have h2 : (k * Real.sqrt (n / D)) * (k * Real.sqrt (n / D)) = k ^ 2 * (n / D) := by
    have := Real.mul_self_sqrt (show 0 ≤ n / D by positivity)
    calc (k * Real.sqrt (n / D)) * (k * Real.sqrt (n / D))
        = k ^ 2 * (Real.sqrt (n / D) * Real.sqrt (n / D)) := by ring
      _ = k ^ 2 * (n / D) := by rw [this]
  rw [h2] at h1
  have e : k ^ 2 * (n / D) * D = k ^ 2 * n := by field_simp
  have h3 := mul_lt_mul_of_pos_right h1 hD
  nlinarith [h3, e, h]

theorem cube_step (D D' n : ℝ) (hn : 0 < n) (h3 : D' ^ 3 ≤ (116 / 100 : ℝ) ^ 2 * D ^ 3)
    (hk : D ^ 3 ≤ (2 / 5 : ℝ) ^ 2 * n) : D' ^ 3 ≤ (12 / 25 : ℝ) ^ 2 * n := by
  have h4 := mul_le_mul_of_nonneg_left hk (by positivity : (0 : ℝ) ≤ (116 / 100 : ℝ) ^ 2)
  have h5 := mul_le_mul_of_nonneg_right
    (show (116 / 100 : ℝ) ^ 2 * (2 / 5 : ℝ) ^ 2 ≤ (12 / 25 : ℝ) ^ 2 by norm_num) hn.le
  linarith

theorem left_child_hk (F : Farey) (n : ℕ) (hn : 0 < n) (hp : 1 ≤ F.p) (hq : 400 * F.p ≤ F.q)
    (hk : (F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (F.D : ℝ))) :
    (F.leftChild.D : ℝ) ≤ (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / (F.leftChild.D : ℝ)) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hD : (0 : ℝ) < F.D := by
    have := F.p_lt_D; exact_mod_cast (by omega : 0 < F.D)
  have hD' : (0 : ℝ) < F.leftChild.D := by
    have := F.leftChild.p_lt_D; exact_mod_cast (by omega : 0 < F.leftChild.D)
  exact hk_of_cube _ _ _ hD' hnR (by norm_num)
    (cube_step _ _ _ hnR (leftChild_D_cube F hp hq) (cube_of_hk _ _ _ hD hnR hk))

theorem right_child_hk (F : Farey) (n : ℕ) (hn : 0 < n) (hq1 : 1 ≤ F.q) (hp : 400 * F.q ≤ F.p)
    (hk : (F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (F.D : ℝ))) :
    (F.rightChild.D : ℝ) ≤ (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / (F.rightChild.D : ℝ)) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hD : (0 : ℝ) < F.D := by
    have := F.p_lt_D; exact_mod_cast (by omega : 0 < F.D)
  have hD' : (0 : ℝ) < F.rightChild.D := by
    have := F.rightChild.p_lt_D; exact_mod_cast (by omega : 0 < F.rightChild.D)
  exact hk_of_cube _ _ _ hD' hnR (by norm_num)
    (cube_step _ _ _ hnR (rightChild_D_cube F hq1 hp) (cube_of_hk _ _ _ hD hnR hk))

/-- **Left spine, height, numerics discharged**: `31 < h`. -/
theorem left_height_big (n C : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (g0 : -3 < gOf n (N 0)) (i : ℕ) (hi : i + 1 ≤ m) (R : Node) (w : ℕ)
    (hs : step n C (N i) = .branch w (N (i + 1)) R)
    (hk : ((N i).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N i).F.D : ℝ)))
    (hp1 : 1 ≤ (N i).F.p) (h400 : 400 * (N i).F.p ≤ (N i).F.q)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmt : ((N i).F.p : ℝ) ≤ 1 / 10000 * t)
    (hmo : 50 ≤ ((N (i + 1)).F.p : ℝ) * ((N (i + 1)).F.q : ℝ))
    (hpq : (N (i + 1)).F.p ≤ (N (i + 1)).F.q) :
    31 < ((postStrip n (N (i + 1))).h : ℝ) := by
  have hFN : (N (i + 1)).F = (N i).F.leftChild := (step_branch_F n C (N i) _ R w hs).1
  have hpp : (N (i + 1)).F.p = (N i).F.p := by rw [hFN, Farey.leftChild_p]
  have hk' : ((N (i + 1)).F.D : ℝ) ≤
      (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / ((N (i + 1)).F.D : ℝ)) := by
    rw [hFN]; exact left_child_hk _ n hn hp1 h400 hk
  have hp0 : 0 < (N (i + 1)).F.p := by rw [hpp]; omega
  have hq0 : 0 < (N (i + 1)).F.q := lt_of_lt_of_le hp0 hpq
  have hD0 : 0 < (N (i + 1)).F.D := lt_of_lt_of_le hp0 (N (i + 1)).F.p_lt_D.le
  have hlam := lam_gt_forty n ((N (i + 1)).F.p : ℝ) ((N (i + 1)).F.q : ℝ) ((N (i + 1)).F.D : ℝ) t
    (by exact_mod_cast hp0) (by exact_mod_cast hq0) (by exact_mod_cast hD0) ht ht3
    (by rw [hpp]; exact hmt) hmo hk'
  have hfin := left_height_final n C hn N S g0 i hi R w hs hk hpq (by linarith)
  linarith

/-- **Right spine, width, numerics discharged**: `31 < w`. -/
theorem right_width_big (n C : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (g0 : -3 < gwOf n (N 0)) (i : ℕ) (hi : i + 1 ≤ m) (L : Node) (w : ℕ)
    (hs : step n C (N i) = .branch w L (N (i + 1)))
    (hk : ((N i).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N i).F.D : ℝ)))
    (hq1 : 1 ≤ (N i).F.q) (h400 : 400 * (N i).F.q ≤ (N i).F.p)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmt : ((N i).F.q : ℝ) ≤ 1 / 10000 * t)
    (hmo : 50 ≤ ((N (i + 1)).F.q : ℝ) * ((N (i + 1)).F.p : ℝ))
    (hqp : (N (i + 1)).F.q ≤ (N (i + 1)).F.p) :
    31 < ((postStrip n (N (i + 1))).w : ℝ) := by
  have hFN : (N (i + 1)).F = (N i).F.rightChild := (step_branch_F n C (N i) L _ w hs).2
  have hqq : (N (i + 1)).F.q = (N i).F.q := by rw [hFN, Farey.rightChild_q]
  have hk' : ((N (i + 1)).F.D : ℝ) ≤
      (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / ((N (i + 1)).F.D : ℝ)) := by
    rw [hFN]; exact right_child_hk _ n hn hq1 h400 hk
  have hq0 : 0 < (N (i + 1)).F.q := by rw [hqq]; omega
  have hp0 : 0 < (N (i + 1)).F.p := lt_of_lt_of_le hq0 hqp
  have hD0 : 0 < (N (i + 1)).F.D := lt_of_lt_of_le hp0 (N (i + 1)).F.p_lt_D.le
  have hlam := lam_gt_forty n ((N (i + 1)).F.q : ℝ) ((N (i + 1)).F.p : ℝ) ((N (i + 1)).F.D : ℝ) t
    (by exact_mod_cast hq0) (by exact_mod_cast hp0) (by exact_mod_cast hD0) ht ht3
    (by rw [hqq]; exact hmt) hmo hk'
  have hpi : 0 < (N i).F.p := by omega
  have hfin := right_width_final n C hn N S g0 i hi L w hs hpi hk hqp (by linarith)
  linarith

end Sladkey
end DirichletDivisor
