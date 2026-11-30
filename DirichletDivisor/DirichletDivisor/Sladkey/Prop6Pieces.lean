import DirichletDivisor.Sladkey.RightSpine

set_option linter.style.whitespace false

/-!
# Sladkey: pieces of the size lemma  (`h1_removed` Prop. 6, LBR Lemma 1)

* `mw_core`, `mh_core`   : `K√(n/q) − 2√(pn) = m_w`, `K√(n/p) − 2√(qn) = m_h`
  with `m_w = √(n/q)/(K + √(K²−1))`  (LBR Lemma 1(a));
* `w_identity`, `h_identity` : `w = m_w + 1 − ε₁ + g_w`, `h = m_h + 1 − ε₂ + g`  (LBR Lemma 1(b));
* `gw_left_child_range`  : `g_w(left child) ∈ (−1, 0]`   (`= −θ_par`);
* `g_right_child_gt`     : `g(right child) > −2`          (`= −(f − z) + E⁺ − (1 − θ)`);
* `size_core`            : the arithmetic of the height bound:
  `Λ < m`, `jΛ ≤ m`, `g > −3 − j`, `ε ≤ B` ⇒ `h > Λ − 3 − B`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem mw_core (p q K n : ℝ) (hp : 0 < p) (hq : 0 < q) (hn : 0 ≤ n) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * p * q + 1) :
    K * Real.sqrt (n / q) - 2 * Real.sqrt (p * n) =
      Real.sqrt (n / q) / (K + Real.sqrt (K ^ 2 - 1)) := by
  have hy : 0 ≤ Real.sqrt (n / q) := Real.sqrt_nonneg _
  have hpq : 0 ≤ p * q := by positivity
  have hpn : Real.sqrt (p * n) = Real.sqrt (p * q) * Real.sqrt (n / q) := by
    have : p * n = (p * q) * (n / q) := by field_simp
    rw [this, Real.sqrt_mul hpq]
  have hr0 : 0 ≤ Real.sqrt (p * q) := Real.sqrt_nonneg _
  have hr2 : Real.sqrt (p * q) ^ 2 = p * q := Real.sq_sqrt hpq
  have hs : Real.sqrt (K ^ 2 - 1) = 2 * Real.sqrt (p * q) := by
    have : K ^ 2 - 1 = (2 * Real.sqrt (p * q)) ^ 2 := by
      rw [hK2]; linear_combination (-4 : ℝ) * hr2
    rw [this, Real.sqrt_sq (by positivity)]
  rw [hs, hpn, eq_div_iff (by positivity)]
  have hK2r : K ^ 2 = 4 * Real.sqrt (p * q) ^ 2 + 1 := by rw [hr2]; linarith [hK2]
  linear_combination (Real.sqrt (n / q)) * hK2r

theorem mw_identity (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hq : 0 < N.F.q) :
    (N.F.K : ℝ) * Real.sqrt ((n : ℝ) / N.F.q) - 2 * Real.sqrt ((N.F.p : ℝ) * n) =
      Real.sqrt ((n : ℝ) / N.F.q) / ((N.F.K : ℝ) + Real.sqrt ((N.F.K : ℝ) ^ 2 - 1)) := by
  have hpR : (0 : ℝ) < N.F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hK : (0 : ℝ) < N.F.K := by exact_mod_cast N.F.K_pos
  have hK2 : (N.F.K : ℝ) ^ 2 = 4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by exact_mod_cast N.F.K_sq
  exact mw_core _ _ _ _ hpR hqR (Nat.cast_nonneg _) hK hK2

theorem mh_identity (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hq : 0 < N.F.q) :
    (N.F.K : ℝ) * Real.sqrt ((n : ℝ) / N.F.p) - 2 * Real.sqrt ((N.F.q : ℝ) * n) =
      Real.sqrt ((n : ℝ) / N.F.p) / ((N.F.K : ℝ) + Real.sqrt ((N.F.K : ℝ) ^ 2 - 1)) := by
  have hpR : (0 : ℝ) < N.F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hK : (0 : ℝ) < N.F.K := by exact_mod_cast N.F.K_pos
  have hK2 : (N.F.K : ℝ) ^ 2 = 4 * (N.F.q : ℝ) * (N.F.p : ℝ) + 1 := by
    have h : (N.F.K : ℝ) ^ 2 = 4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by exact_mod_cast N.F.K_sq
    linarith
  exact mw_core _ _ _ _ hqR hpR (Nat.cast_nonneg _) hK hK2

/-- `m_w = √(n/q)/(K + √(K²−1))`. -/
noncomputable def mwOf (n : ℕ) (N : Node) : ℝ :=
  Real.sqrt ((n : ℝ) / N.F.q) / ((N.F.K : ℝ) + Real.sqrt ((N.F.K : ℝ) ^ 2 - 1))

/-- `m_h = √(n/p)/(K + √(K²−1))`. -/
noncomputable def mhOf (n : ℕ) (N : Node) : ℝ :=
  Real.sqrt ((n : ℝ) / N.F.p) / ((N.F.K : ℝ) + Real.sqrt ((N.F.K : ℝ) ^ 2 - 1))

/-- LBR Lemma 1(b): `w = m_w + 1 − ε₁ + g_w`. -/
theorem w_identity (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hq : 0 < N.F.q) :
    (N.w : ℝ) = mwOf n N + 1 - eps1 n N + gwOf n N := by
  have := mw_identity n N hp hq
  unfold mwOf eps1 gwOf
  linarith

/-- LBR Lemma 1(b): `h = m_h + 1 − ε₂ + g`. -/
theorem h_identity (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hq : 0 < N.F.q) :
    (N.h : ℝ) = mhOf n N + 1 - eps2 n N + gOf n N := by
  have := mh_identity n N hp hq
  unfold mhOf eps2 gOf
  linarith

/-- `g_w` of a left child lies in `(−1, 0]`. -/
theorem gw_left_child_range (n : ℕ) (N2 : Node) (hp : 0 < N2.F.p) (u4 v6 : ℕ)
    (hu4 : u4 + N2.c1 = N2.u4Raw n) :
    -1 < gwOf n (N2.child1 u4 v6) ∧ gwOf n (N2.child1 u4 v6) ≤ 0 := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  unfold gwOf
  simp only [Node.child1, Farey.leftChild_K, Farey.leftChild_q]
  push_cast
  constructor <;> linarith

/-- `g` of a right child exceeds `−2`. -/
theorem g_right_child_gt (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v5 : ℕ) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    -2 < gOf n (N2.child2 (u4 + 1 + v5) v5) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have hd : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ (((u4 : ℝ) + 1) + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((u4 + 1 + N2.c1 : ℕ)) : ℝ) ^ 2 := by
      exact_mod_cast hd
    push_cast at this; linarith
  have hE := Eof_nonneg N2.F n _ hp (Nat.cast_nonneg _) (by positivity) hdR
  have hd' : 4 * N2.F.p * n < ((u4 + 1) + N2.c1) ^ 2 := hd
  have hv5' : ((v5 : ℕ) : ℤ) = N2.Vfloor n (u4 + 1) := hv5
  obtain ⟨h1, h2⟩ := vfloor_spec n N2 hp (u4 + 1) v5 hd' hv5'
  push_cast at h1 h2
  have hmul := mul_sqrt_div (N2.F.D : ℝ) n hDR
  have hsum : ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) +
      ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) =
      2 * Real.sqrt ((n : ℝ) * (N2.F.D : ℝ)) := by
    rw [mul_comm (n : ℝ) (N2.F.D : ℝ)]
    linear_combination (2 : ℝ) * hmul - 2 * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) * hDe
  unfold Eof at hE
  unfold gOf
  simp only [Node.child2, Farey.rightChild_K, Farey.rightChild_p]
  push_cast
  linarith

/-- Arithmetic of the height (or width) bound. -/
theorem size_core (m Λ j g ε h B : ℝ) (hΛ : 1 < Λ) (hm : Λ < m) (hjm : j * Λ ≤ m)
    (hh : h = m + 1 - ε + g) (hg : -3 - j < g) (hε : ε ≤ B) : Λ - 3 - B < h := by
  have h0 : 0 ≤ (m - j - (Λ - 1)) * Λ := by
    nlinarith [mul_nonneg (sub_nonneg.2 hm.le) (sub_nonneg.2 hΛ.le)]
  have h1 : 0 ≤ m - j - (Λ - 1) := by
    by_contra hneg
    push_neg at hneg
    have := mul_neg_of_neg_of_pos hneg (by linarith : (0 : ℝ) < Λ)
    linarith
  linarith

end Sladkey
end DirichletDivisor
