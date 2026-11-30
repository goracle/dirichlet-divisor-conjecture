import DirichletDivisor.Sladkey.Prop6Pieces

set_option linter.style.whitespace false

/-!
# Sladkey: the size lemma, left spine  (`h1_removed` Prop. 6, LBR Lemma 3)

`Λ = √n / (4 γ D √m)`, `γ = 1 + 1/(4pq)`, `m = min(p,q)`  (here `LamOf n m o D` with `m` the
smaller product).

* `short_side_pq` : `q < D` ⇒ `Λ < m_w`   (LBR Lemma 3, left spine, `m = p`);
* `mw_le_mh`      : `p ≤ q` ⇒ `m_w ≤ m_h`;
* `jbound_core`   : `2pj ≤ K`, `q ≤ D` ⇒ `j Λ ≤ m_h`;
* `left_K_ge`     : along a left spine `p_j = p₀`, `K_j = K₀ + 2 p j`, so `2 p j ≤ K_j`;
* `left_height`   : `h(postStrip N_j) > Λ − 3 − B`, given `1 < Λ`, `ε₂,post ≤ B`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem short_side_ab (a b K D n : ℝ) (ha : 0 < a) (hb : 0 < b) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * a ^ 2 * b ^ 2 + 1) (hD : b ^ 2 < D) (hn : 0 < n) :
    Real.sqrt n / (4 * (1 + 1 / (4 * a ^ 2 * b ^ 2)) * D * a) <
      Real.sqrt (n / b ^ 2) / (K + Real.sqrt (K ^ 2 - 1)) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn
  have hab : 0 < a * b := mul_pos ha hb
  have hr : Real.sqrt (K ^ 2 - 1) = 2 * (a * b) := by
    have : K ^ 2 - 1 = (2 * (a * b)) ^ 2 := by rw [hK2]; ring
    rw [this, Real.sqrt_sq (by positivity)]
  have hq : Real.sqrt (n / b ^ 2) = Real.sqrt n / b := by
    rw [Real.sqrt_div hn.le, Real.sqrt_sq hb.le]
  obtain ⟨t, ht_def⟩ : ∃ t : ℝ, t = 1 / (4 * (a * b)) := ⟨_, rfl⟩
  obtain ⟨v, hv_def⟩ : ∃ v : ℝ, v = 1 / (4 * a ^ 2 * b ^ 2) := ⟨_, rfl⟩
  have ht : t * (4 * (a * b)) = 1 := by rw [ht_def]; field_simp
  have htpos : 0 < t := by rw [ht_def]; positivity
  have hKle : K ≤ 2 * (a * b) + t := by
    by_contra h
    push_neg at h
    have hpos : 0 ≤ 2 * (a * b) + t := by positivity
    have h1 := mul_self_lt_mul_self hpos h
    have e : (2 * (a * b) + t) * (2 * (a * b) + t) = 4 * a ^ 2 * b ^ 2 + 1 + t ^ 2 := by
      linear_combination ht
    nlinarith [sq_nonneg t]
  have hbt : b * t ≤ 4 * v * D * a := by
    have e1 : b * t = 1 / (4 * a) := by rw [ht_def]; field_simp
    have e2 : 4 * v * D * a = D / (a * b ^ 2) := by
      rw [hv_def]
      first | (field_simp; ring) | field_simp
    rw [e1, e2, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_pos ha (sub_pos.2 hD), mul_pos ha hb]
  have h4 : 4 * a * b ^ 2 < 4 * a * D := by nlinarith [mul_pos ha (sub_pos.2 hD)]
  have hkey : b * (K + 2 * (a * b)) < 4 * (1 + v) * D * a := by
    have := mul_le_mul_of_nonneg_left hKle hb.le
    nlinarith [this, hbt, h4]
  have hDpos : 0 < D := lt_trans (by positivity) hD
  have hvpos : 0 < v := by rw [hv_def]; positivity
  rw [← hv_def, hr, hq, div_lt_div_iff₀ (by positivity) (by positivity)]
  have h5 : K + 2 * (a * b) < 4 * (1 + v) * D * a / b := by
    rw [lt_div_iff₀ hb]; linarith [hkey]
  calc Real.sqrt n * (K + 2 * (a * b)) < Real.sqrt n * (4 * (1 + v) * D * a / b) :=
        mul_lt_mul_of_pos_left h5 hs
    _ = Real.sqrt n / b * (4 * (1 + v) * D * a) := by ring

/-- `Λ = √n/(4γ D √m)` with `γ = 1 + 1/(4 m o)`. -/
noncomputable def LamOf (n : ℕ) (m o D : ℝ) : ℝ :=
  Real.sqrt (n : ℝ) / (4 * (1 + 1 / (4 * m * o)) * D * Real.sqrt m)

theorem short_side_pq (p q K D n : ℝ) (hp : 0 < p) (hq : 0 < q) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * p * q + 1) (hD : q < D) (hn : 0 < n) :
    Real.sqrt n / (4 * (1 + 1 / (4 * p * q)) * D * Real.sqrt p) <
      Real.sqrt (n / q) / (K + Real.sqrt (K ^ 2 - 1)) := by
  have := short_side_ab (Real.sqrt p) (Real.sqrt q) K D n (Real.sqrt_pos.2 hp)
    (Real.sqrt_pos.2 hq) hK (by rw [Real.sq_sqrt hp.le, Real.sq_sqrt hq.le]; exact hK2)
    (by rw [Real.sq_sqrt hq.le]; exact hD) hn
  rw [Real.sq_sqrt hp.le, Real.sq_sqrt hq.le] at this
  exact this

theorem jbound_core (p q K D n j : ℝ) (hp : 0 < p) (hq : 0 < q) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * p * q + 1) (hD : q ≤ D) (hj : 2 * p * j ≤ K) (hj0 : 0 ≤ j)
    (hn : 0 < n) :
    j * (Real.sqrt n / (4 * (1 + 1 / (4 * p * q)) * D * Real.sqrt p)) ≤
      Real.sqrt (n / p) / (K + Real.sqrt (K ^ 2 - 1)) := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn
  have ha : 0 < Real.sqrt p := Real.sqrt_pos.2 hp
  have hγ : 0 < 1 + 1 / (4 * p * q) := by positivity
  have hDpos : 0 < D := lt_of_lt_of_le hq hD
  have hroot : Real.sqrt (K ^ 2 - 1) ≤ K := by
    calc Real.sqrt (K ^ 2 - 1) ≤ Real.sqrt (K ^ 2) := Real.sqrt_le_sqrt (by linarith)
      _ = K := Real.sqrt_sq hK.le
  have hden : K + Real.sqrt (K ^ 2 - 1) ≤ 2 * K := by linarith
  have hge : Real.sqrt (n / p) / (2 * K) ≤ Real.sqrt (n / p) / (K + Real.sqrt (K ^ 2 - 1)) :=
    div_le_div_of_nonneg_left (Real.sqrt_nonneg _) (by positivity) hden
  refine le_trans ?_ hge
  have hγq : 4 * (1 + 1 / (4 * p * q)) * p * q = K ^ 2 := by
    have h14 : 1 / (4 * p * q) * (4 * p * q) = 1 := by field_simp
    linarith [h14, hK2]
  have h1 : K ^ 2 ≤ 4 * (1 + 1 / (4 * p * q)) * D * p := by
    have : 0 ≤ (1 + 1 / (4 * p * q)) * p * (D - q) :=
      mul_nonneg (mul_nonneg hγ.le hp.le) (sub_nonneg.2 hD)
    nlinarith [hγq, this]
  have h2 : 2 * K * j * p ≤ K ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left hj hK.le]
  have hkey : 2 * K * j ≤ 4 * (1 + 1 / (4 * p * q)) * D := by
    refine le_of_mul_le_mul_right ?_ hp
    nlinarith [h1, h2]
  rw [Real.sqrt_div hn.le, ← mul_div_assoc, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  have hsa : 0 ≤ Real.sqrt n * Real.sqrt p := by positivity
  nlinarith [mul_le_mul_of_nonneg_left hkey hsa]

theorem left_K_ge (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m) :
    ∀ j, j ≤ m → (N j).F.p = (N 0).F.p ∧ (N j).F.K = (N 0).F.K + 2 * (N 0).F.p * j := by
  intro j
  induction j with
  | zero => intro _; simp
  | succ j ih =>
    intro hj
    have ih := ih (by omega)
    obtain ⟨u, v, hv, hN⟩ := S.step j (by omega)
    have hF : (N (j + 1)).F = (N j).F.leftChild := by
      rw [hN]; simp only [Node.child1, postStrip_F]
    rw [hF, Farey.leftChild_p, Farey.leftChild_K, ih.1, ih.2]
    refine ⟨rfl, by ring⟩

theorem left_two_p_j_le (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m) (j : ℕ)
    (hj : j ≤ m) :
    2 * (N j).F.p * j ≤ (N j).F.K := by
  obtain ⟨h1, h2⟩ := left_K_ge n N S j hj
  rw [h1, h2]
  exact Nat.le_add_left _ _

theorem F_q_lt_D (F : Farey) (hp : 0 < F.p) : F.q < F.D := by
  have := F.K_pos
  rw [F.D_eq]; omega

/-- **Height bound on a left spine.** -/
theorem left_height (n : ℕ) (hn : 0 < n) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (g0 : -3 < gOf n (N 0)) (B : ℝ) (j : ℕ) (hj : j ≤ m)
    (hpq : (N j).F.p ≤ (N j).F.q)
    (hΛ : 1 < LamOf n ((N j).F.p : ℝ) ((N j).F.q : ℝ) ((N j).F.D : ℝ))
    (hB : eps2 n (postStrip n (N j)) ≤ B) :
    LamOf n ((N j).F.p : ℝ) ((N j).F.q : ℝ) ((N j).F.D : ℝ) - 3 - B <
      ((postStrip n (N j)).h : ℝ) := by
  have hp := S.hp j hj
  have hq : 0 < (N j).F.q := lt_of_lt_of_le hp hpq
  have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast hq
  have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
  have hK2 : ((N j).F.K : ℝ) ^ 2 = 4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
    exact_mod_cast (N j).F.K_sq
  have hqD : (((N j).F.q : ℕ) : ℝ) < ((N j).F.D : ℝ) := by exact_mod_cast F_q_lt_D _ hp
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hM : (postStrip n (N j)).F = (N j).F := postStrip_F n _
  -- width side: m_w, m_h of the post-strip node (same Farey data)
  have hs := short_side_pq _ _ _ _ _ hpR hqR hKR hK2 hqD hnR
  have hjK := jbound_core _ _ _ ((N j).F.D : ℝ) _ (j : ℝ) hpR hqR hKR hK2 hqD.le
    (by exact_mod_cast left_two_p_j_le n N S j hj) (Nat.cast_nonneg _) hnR
  have hmwh : mwOf n (postStrip n (N j)) ≤ mhOf n (postStrip n (N j)) := by
    unfold mwOf mhOf
    rw [hM]
    have hsq : Real.sqrt ((n : ℝ) / (N j).F.q) ≤ Real.sqrt ((n : ℝ) / (N j).F.p) :=
      Real.sqrt_le_sqrt (div_le_div_of_nonneg_left hnR.le hpR (by exact_mod_cast hpq))
    exact div_le_div_of_nonneg_right hsq (by positivity)
  have hmw : mwOf n (postStrip n (N j)) = Real.sqrt ((n : ℝ) / (N j).F.q) /
      (((N j).F.K : ℝ) + Real.sqrt (((N j).F.K : ℝ) ^ 2 - 1)) := by
    unfold mwOf; rw [hM]
  have hmh : mhOf n (postStrip n (N j)) = Real.sqrt ((n : ℝ) / (N j).F.p) /
      (((N j).F.K : ℝ) + Real.sqrt (((N j).F.K : ℝ) ^ 2 - 1)) := by
    unfold mhOf; rw [hM]
  unfold LamOf at hΛ ⊢
  have hid := h_identity n (postStrip n (N j)) (by rw [hM]; exact hp) (by rw [hM]; exact hq)
  rw [gOf_postStrip n _ (S.hpos j hj)] at hid
  have hg := left_g_lower n N S g0 j hj
  exact size_core (mhOf n (postStrip n (N j))) _ (j : ℝ) (gOf n (N j))
    (eps2 n (postStrip n (N j))) _ B hΛ (by rw [← hmw] at hs; linarith [hmwh, hs])
    (by rw [hmh]; exact hjK) hid hg hB

end Sladkey
end DirichletDivisor
