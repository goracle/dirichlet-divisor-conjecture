import DirichletDivisor.Sladkey.RowSlack
import DirichletDivisor.Sladkey.LineageDyn

set_option linter.style.whitespace false

/-!
# Sladkey: start data of a right lineage whose head is a left child
(right_chain_strips Prop. 5, Cor. 6, Cor. 7)

`N₀ = child1 u₄ (u₄+v₄)` of the post-strip node `N2`, with `κ_parent ≤ 1/25`
(`25 D ≤ σ`, `σ = √(n/D)`).  Here `q₀ = D`, `X = (n/q₀³)^{1/4} = √√(q₀ n)/q₀ ≥ 5`.

* `Phi_ge`          : `Φ_q(e) ≥ X√e − e` when `K ≤ 2q`  (Cor. 7, `φ_L(ε) ≥ X√ε − ε`);
* `gA_real`         : `j·E ≤ θ` for `j ≤ 0.1613 X`, `E (σ − aθ) ≤ 2Dθ²`  (Cor. 6, in the weaker
                      factor-2 form that `Eof_gap_le` provides; far inside the slack);
* `leftStart_data`  : `g₀ ∈ (−1,0]` (Prop. 5), `0 < e₀ ≤ 1.1`, `X ≥ 5`,
                      `μ₀ ≥ g₀ + X√e₀ − e₀`, and `hGA` of `lineage_gw_le`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `X = (n/q³)^{1/4}` written as `√√(q n)/q`. -/
noncomputable def Xof (n q : ℕ) : ℝ := Real.sqrt (Real.sqrt ((q : ℝ) * n)) / (q : ℝ)

theorem Phi_ge (n q K : ℕ) (hq : 0 < q) (hK : K ≤ 2 * q) (e : ℝ) (he : 0 ≤ e) :
    Real.sqrt (Real.sqrt ((q : ℝ) * n)) / q * Real.sqrt e - e ≤ Phi n q K e := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  have hKR : (K : ℝ) ≤ 2 * q := by exact_mod_cast hK
  have hr : 0 ≤ Real.sqrt ((q : ℝ) * n) := Real.sqrt_nonneg _
  have hy2 : Real.sqrt (Real.sqrt ((q : ℝ) * n)) ^ 2 = Real.sqrt ((q : ℝ) * n) := Real.sq_sqrt hr
  have hs2 : Real.sqrt e ^ 2 = e := Real.sq_sqrt he
  have hy0 := Real.sqrt_nonneg (Real.sqrt ((q : ℝ) * n))
  have hs0 := Real.sqrt_nonneg e
  have e1 : (2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e) ^ 2 =
      4 * Real.sqrt ((q : ℝ) * n) * e := by
    calc (2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e) ^ 2
        = 4 * (Real.sqrt (Real.sqrt ((q : ℝ) * n)) ^ 2) * (Real.sqrt e ^ 2) := by ring
      _ = 4 * Real.sqrt ((q : ℝ) * n) * e := by rw [hy2, hs2]
  have h1 : 2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e ≤
      Real.sqrt (4 * Real.sqrt ((q : ℝ) * n) * e + e ^ 2) := by
    calc 2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e
        = Real.sqrt ((2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt (4 * Real.sqrt ((q : ℝ) * n) * e + e ^ 2) :=
          Real.sqrt_le_sqrt (by rw [e1]; nlinarith [sq_nonneg e])
  unfold Phi
  rw [le_div_iff₀ (by positivity)]
  have h3 : (Real.sqrt (Real.sqrt ((q : ℝ) * n)) / q * Real.sqrt e - e) * (2 * q) =
      2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e - 2 * q * e := by
    field_simp <;> ring
  rw [h3]
  nlinarith [mul_le_mul_of_nonneg_right hKR he]

theorem gA_real (D a σ θ E X j : ℝ) (hD : 0 < D) (hσ : 25 * D ≤ σ) (ha0 : 0 ≤ a)
    (ha : a ≤ 2 * D) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hE0 : 0 ≤ E)
    (hE : E * (σ - a * θ) ≤ 2 * D * θ ^ 2) (hXD : X * D ≤ σ) (hj0 : 0 ≤ j)
    (hj : j ≤ 1613 / 10000 * X) : j * E ≤ θ := by
  have hσpos : 0 < σ := by linarith
  have haθ : a * θ ≤ a := by nlinarith
  have hs : 92 / 100 * σ ≤ σ - a * θ := by linarith
  have h1 : (92 / 100 * σ) * (j * E) ≤ (σ - a * θ) * (j * E) :=
    mul_le_mul_of_nonneg_right hs (mul_nonneg hj0 hE0)
  have h2 : (σ - a * θ) * (j * E) = j * (E * (σ - a * θ)) := by ring
  have h3 : j * (E * (σ - a * θ)) ≤ j * (2 * D * θ ^ 2) := mul_le_mul_of_nonneg_left hE hj0
  have hX0 : 0 ≤ 2 * D * θ ^ 2 := by positivity
  have h4 : j * (2 * D * θ ^ 2) ≤ (1613 / 10000 * X) * (2 * D * θ ^ 2) :=
    mul_le_mul_of_nonneg_right hj hX0
  have h5 : (1613 / 10000 * X) * (2 * D * θ ^ 2) = 3226 / 10000 * (X * D) * θ ^ 2 := by ring
  have h6 : (X * D) * θ ^ 2 ≤ σ * θ ^ 2 := mul_le_mul_of_nonneg_right hXD (sq_nonneg θ)
  have h7 : θ ^ 2 ≤ θ := by nlinarith
  have h8 : σ * θ ^ 2 ≤ σ * θ := mul_le_mul_of_nonneg_left h7 hσpos.le
  have h9 : σ * (92 / 100 * (j * E)) ≤ σ * (3226 / 10000 * θ) := by nlinarith
  have h10 := le_of_mul_le_mul_left h9 hσpos
  nlinarith

theorem leftStart_data (n : ℕ) (hn : 0 < n) (N2 : Node) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (u4 v4 : ℕ)
    (hu4 : u4 + N2.c1 = N2.u4Raw n) (hv4 : (v4 : ℤ) = N2.Vfloor n u4)
    (hκ : 25 * (N2.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    (-1 < gwOf n (N2.child1 u4 (u4 + v4)) ∧ gwOf n (N2.child1 u4 (u4 + v4)) ≤ 0) ∧
    (0 < eps2 n (N2.child1 u4 (u4 + v4)) ∧ eps2 n (N2.child1 u4 (u4 + v4)) ≤ 11 / 10) ∧
    5 ≤ Xof n (N2.child1 u4 (u4 + v4)).F.q ∧
    gwOf n (N2.child1 u4 (u4 + v4)) + Xof n (N2.child1 u4 (u4 + v4)).F.q *
        Real.sqrt (eps2 n (N2.child1 u4 (u4 + v4))) - eps2 n (N2.child1 u4 (u4 + v4)) ≤
      muW n (N2.child1 u4 (u4 + v4)) ∧
    (∀ j : ℕ, (j : ℝ) ≤ 1613 / 10000 * Xof n (N2.child1 u4 (u4 + v4)).F.q →
      gwOf n (N2.child1 u4 (u4 + v4)) +
        j * (eps2 n (N2.child1 u4 (u4 + v4)) - 1) ≤ 0) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨-, -, hnσ⟩ := sigma_facts N2.F (n : ℝ) hp hnR.le
  have hσpos : 0 < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := Real.sqrt_pos.mpr (div_pos hnR hDR)
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have hLq : (N2.child1 u4 (u4 + v4)).F.q = N2.F.D := Farey.leftChild_q N2.F
  have hq0 : 0 < (N2.child1 u4 (u4 + v4)).F.q := by rw [hLq]; exact hD
  have hKq : (N2.child1 u4 (u4 + v4)).F.K ≤ 2 * (N2.child1 u4 (u4 + v4)).F.q := by
    simp only [Node.child1, Farey.leftChild_K, Farey.leftChild_q]
    have := N2.F.D_eq
    omega
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have ha : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) ≤ 2 * (N2.F.D : ℝ) := by
    have : (0 : ℝ) ≤ N2.F.q := Nat.cast_nonneg _
    have : (0 : ℝ) ≤ N2.F.K := Nat.cast_nonneg _
    linarith
  -- σ-relations: `√(D n) = D σ`
  set σ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hDn : (N2.F.D : ℝ) * n = ((N2.F.D : ℝ) * σ) ^ 2 := by
    linear_combination (N2.F.D : ℝ) * hnσ
  have hy2 : Real.sqrt ((N2.F.D : ℝ) * n) = (N2.F.D : ℝ) * σ := by
    rw [hDn, Real.sqrt_sq (by positivity)]
  have hXe : Xof n (N2.child1 u4 (u4 + v4)).F.q = Real.sqrt ((N2.F.D : ℝ) * σ) / (N2.F.D : ℝ) := by
    unfold Xof
    rw [hLq, hy2]
  have hX5 : 5 ≤ Xof n (N2.child1 u4 (u4 + v4)).F.q := by
    rw [hXe, le_div_iff₀ hDR]
    calc 5 * (N2.F.D : ℝ) = Real.sqrt ((5 * (N2.F.D : ℝ)) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt ((N2.F.D : ℝ) * σ) := Real.sqrt_le_sqrt (by nlinarith)
  have hXD : Xof n (N2.child1 u4 (u4 + v4)).F.q * N2.F.D ≤ σ := by
    rw [hXe, div_mul_cancel₀ _ hDR.ne']
    exact Real.sqrt_le_iff.2 ⟨hσpos.le, by nlinarith⟩
  -- g₀
  have hg := gw_left_child_range n N2 hp u4 (u4 + v4) hu4
  have hg0 : gwOf n (N2.child1 u4 (u4 + v4)) =
      ((N2.u4Raw n : ℕ) : ℝ) - ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * σ := by
    unfold gwOf
    simp only [Node.child1, Farey.leftChild_K, Farey.leftChild_q]
    push_cast
    linarith
  -- ε₀
  obtain ⟨hb1, hb2, hb3, hb4⟩ := eps2_child1_bounds n N2 hI hp u4 v4 (by omega) hv4
  rw [hc] at hb2 hb3
  have hent := eps2_child1_entry n N2 hI hp hn u4 v4 hu hu4 hv4 (1 / 25) 2
    (by linarith) ha (by norm_num) (by norm_num)
  have hent' : eps2 n (N2.child1 u4 (u4 + v4)) ≤ 11 / 10 := by
    refine hent.trans ?_
    norm_num
  -- the E-bound
  have hdN : 4 * N2.F.p * n < (N2.u4Raw n) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left hu 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ ((N2.u4Raw n : ℕ) : ℝ) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((N2.u4Raw n) ^ 2 : ℕ) : ℝ) := by exact_mod_cast hdN
    push_cast at this; linarith
  set a : ℝ := (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) with hadef
  have ha0 : 0 ≤ a := by positivity
  have haσ : a < σ := by linarith
  set θ : ℝ := a * σ - ((N2.u4Raw n : ℕ) : ℝ) with hθdef
  have hθ0 : 0 ≤ θ := by linarith
  have hθ1 : θ ≤ 1 := by linarith
  have haθ : a * θ ≤ a := by nlinarith
  have hden : 0 < σ - a * θ := by linarith
  have hgap : a * θ < σ := by linarith
  have hEgap := Eof_gap_le N2.F (n : ℝ) ((N2.u4Raw n : ℕ) : ℝ) hp hnR (Nat.cast_nonneg _) hdR hgap
  have hE : Eof N2.F (n : ℝ) ((N2.u4Raw n : ℕ) : ℝ) * (σ - a * θ) ≤ 2 * (N2.F.D : ℝ) * θ ^ 2 :=
    (le_div_iff₀ hden).1 hEgap
  refine ⟨hg, ⟨hb4, hent'⟩, hX5, ?_, ?_⟩
  · rw [muW_eq n _ hq0]
    have hP := Phi_ge n (N2.child1 u4 (u4 + v4)).F.q (N2.child1 u4 (u4 + v4)).F.K hq0 hKq
      (eps2 n (N2.child1 u4 (u4 + v4))) hb4.le
    unfold Xof
    linarith
  · intro j hj
    have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
    have hjE : (j : ℝ) * Eof N2.F (n : ℝ) ((N2.u4Raw n : ℕ) : ℝ) ≤ θ :=
      gA_real (N2.F.D : ℝ) a σ θ _ _ j hDR hκ ha0 ha hθ0 hθ1 hb3 hE hXD hj0 hj
    have hm : (j : ℝ) * (eps2 n (N2.child1 u4 (u4 + v4)) - 1) ≤
        (j : ℝ) * Eof N2.F (n : ℝ) ((N2.u4Raw n : ℕ) : ℝ) :=
      mul_le_mul_of_nonneg_left (by linarith) hj0
    rw [hg0]
    linarith

end Sladkey
end DirichletDivisor
