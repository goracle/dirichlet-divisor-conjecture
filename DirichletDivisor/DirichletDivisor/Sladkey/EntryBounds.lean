import DirichletDivisor.Sladkey.EMinus

set_option linter.style.whitespace false

/-!
# Sladkey: numeric entry bounds  (`h1_removed` Lemma 3)

With `κ`-hypothesis `D ≤ k · √(n/D)` (this is `κ ≤ k`, since `σ = √(n/D) = D/κ`) and a
constant `c` with `K + 2p ≤ c · D` (`c = 1` when `p ≤ q`, `c = 2` always), `c k < 1`:

* `two_D_div_le`    : `a < σ` (the `hσa` hypothesis of `Eminus_le`) and `2D/(σ − a) ≤ 2k/(1 − c k)`;
* `Eminus_num`, `Eplus_num` : `E⁻, E⁺ ≤ 2k/(1 − c k)`;
* `eps2_child1_entry`, `eps1_child2_entry` : `ε' ≤ 1 + 2k/(1 − c k)` for the children;
* `eps_le_five_*`   : with `k = 2/5`, `c = 2`: pre-strip `ε' ≤ 5`, post-strip `≤ 6 < 6.5`;
* `postStrip_eps*`  : one round of strips adds at most `1` to each `ε`;
* `g_left_gt`, `gw_right_gt` : `g > −2 ⇒ g' > −3` (resp. `g_w`).

The bound is weaker than the note's (`≤ 2.5` on left, `≤ 6.5` on right) in the `p > q` case of
the left spine, but still within the `e₀ ≤ 6.5` used by Prop. 5.
-/

namespace DirichletDivisor
namespace Sladkey

theorem two_D_div_le (D a σ k c : ℝ) (hσ : 0 < σ) (hD0 : 0 ≤ D) (hk : D ≤ k * σ)
    (ha : a ≤ c * D) (hc0 : 0 ≤ c) (hck : c * k < 1) :
    a < σ ∧ 2 * D / (σ - a) ≤ 2 * k / (1 - c * k) := by
  have hk0 : 0 ≤ k := by
    by_contra h
    push_neg at h
    nlinarith [mul_neg_of_neg_of_pos h hσ, hD0, hk]
  have h1 : 0 < 1 - c * k := by linarith
  have h2 : c * D ≤ c * (k * σ) := mul_le_mul_of_nonneg_left hk hc0
  have h3 : σ * (1 - c * k) ≤ σ - a := by nlinarith
  have h4 : 0 < σ - a := lt_of_lt_of_le (mul_pos hσ h1) h3
  refine ⟨by linarith, ?_⟩
  rw [div_le_div_iff₀ h4 h1]
  have h5 : D * (1 - c * k) ≤ (k * σ) * (1 - c * k) := mul_le_mul_of_nonneg_right hk h1.le
  have h6 : k * (σ * (1 - c * k)) ≤ k * (σ - a) := mul_le_mul_of_nonneg_left h3 hk0
  nlinarith

theorem tang_le_two_D (F : Farey) : (F.K : ℝ) + 2 * (F.p : ℝ) ≤ 2 * (F.D : ℝ) := by
  have h : F.K + 2 * F.p ≤ 2 * F.D := by rw [F.D_eq]; omega
  exact_mod_cast h

theorem tang_le_D (F : Farey) (hpq : F.p ≤ F.q) : (F.K : ℝ) + 2 * (F.p : ℝ) ≤ 1 * (F.D : ℝ) := by
  have h : F.K + 2 * F.p ≤ F.D := by rw [F.D_eq]; omega
  have : ((F.K + 2 * F.p : ℕ) : ℝ) ≤ (F.D : ℝ) := by exact_mod_cast h
  push_cast at this
  linarith

/-- `E⁻ ≤ 2k/(1 − c k)`. -/
theorem Eminus_num (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (hu : N2.c1 + 1 ≤ N2.u4Raw n) (k c : ℝ)
    (hk : (N2.F.D : ℝ) ≤ k * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (ha : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) ≤ c * (N2.F.D : ℝ)) (hc0 : 0 ≤ c) (hck : c * k < 1) :
    Eof N2.F (n : ℝ) ((N2.u4Raw n : ℕ) : ℝ) ≤ 2 * k / (1 - c * k) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hσ : 0 < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := Real.sqrt_pos.mpr (div_pos hnR hDR)
  obtain ⟨hlt, hE⟩ := two_D_div_le _ _ _ k c hσ hDR.le hk ha hc0 hck
  exact (Eminus_le n N2 hI hp hn hu hlt).trans hE

/-- `E⁺ ≤ 2k/(1 − c k)`. -/
theorem Eplus_num (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (hu : N2.c1 + 1 ≤ N2.u4Raw n) (k c : ℝ)
    (hk : (N2.F.D : ℝ) ≤ k * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (ha : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) ≤ c * (N2.F.D : ℝ)) (hc0 : 0 ≤ c) (hck : c * k < 1) :
    Eof N2.F (n : ℝ) (((N2.u4Raw n : ℕ) : ℝ) + 1) ≤ 2 * k / (1 - c * k) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hσ : 0 < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := Real.sqrt_pos.mpr (div_pos hnR hDR)
  obtain ⟨hlt, hE⟩ := two_D_div_le _ _ _ k c hσ hDR.le hk ha hc0 hck
  exact (Eplus_le n N2 hI hp hn hu hlt).trans hE

/-- Left child: `ε₂' ≤ 1 + 2k/(1 − c k)`. -/
theorem eps2_child1_entry (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v4 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4) (k c : ℝ)
    (hk : (N2.F.D : ℝ) ≤ k * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (ha : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) ≤ c * (N2.F.D : ℝ)) (hc0 : 0 ≤ c) (hck : c * k < 1) :
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 1 + 2 * k / (1 - c * k) := by
  have hE := Eminus_num n N2 hI hp hn hu k c hk ha hc0 hck
  have hb := (eps2_child1_bounds n N2 hI hp u4 v4 (by omega) hv4).2.1
  have hcast : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  rw [hcast] at hb
  linarith

/-- Right child: `ε₁' ≤ 1 + 2k/(1 − c k)`. -/
theorem eps1_child2_entry (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v5 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) (k c : ℝ)
    (hk : (N2.F.D : ℝ) ≤ k * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)))
    (ha : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) ≤ c * (N2.F.D : ℝ)) (hc0 : 0 ≤ c) (hck : c * k < 1) :
    eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤ 1 + 2 * k / (1 - c * k) := by
  have hE := Eplus_num n N2 hI hp hn hu k c hk ha hc0 hck
  have hb := (eps1_child2_bounds n N2 hI hp u4 v5 (by omega) hv5).2.1
  have hcast : ((u4 : ℝ) + 1) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) + 1 := by
    have h : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
    linarith
  rw [hcast] at hb
  linarith

/-- `k = 2/5`, `c = 2` (no case split on `p ≤ q`): pre-strip `ε₂' ≤ 5` for the left child. -/
theorem eps2_child1_le_five (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v4 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4)
    (hk : (N2.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 5 := by
  have := eps2_child1_entry n N2 hI hp hn u4 v4 hu hu4 hv4 (2 / 5) 2 hk (tang_le_two_D N2.F)
    (by norm_num) (by norm_num)
  have e : (2 : ℝ) * (2 / 5) / (1 - 2 * (2 / 5)) = 4 := by norm_num
  linarith

/-- Right child, `k = 2/5`, `c = 2`: pre-strip `ε₁' ≤ 5`. -/
theorem eps1_child2_le_five (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v5 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hk : (N2.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤ 5 := by
  have := eps1_child2_entry n N2 hI hp hn u4 v5 hu hu4 hv5 (2 / 5) 2 hk (tang_le_two_D N2.F)
    (by norm_num) (by norm_num)
  have e : (2 : ℝ) * (2 / 5) / (1 - 2 * (2 / 5)) = 4 := by norm_num
  linarith

/-- Weakening: the standard `2/5` curvature implies the `5/12` curvature. -/
theorem curv_two_fifths_le_five_twelfths (D σ : ℝ) (hσ : 0 ≤ σ)
    (h : D ≤ (2 / 5 : ℝ) * σ) : D ≤ (5 / 12 : ℝ) * σ := by
  linarith

/-- `k = 5/12`, `c = 2`: pre-strip `ε₂' ≤ 6` for the left child (still `≤ 13/2`). -/
theorem eps2_child1_le_six (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v4 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4)
    (hk : (N2.F.D : ℝ) ≤ (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 6 := by
  have := eps2_child1_entry n N2 hI hp hn u4 v4 hu hu4 hv4 (5 / 12) 2 hk (tang_le_two_D N2.F)
    (by norm_num) (by norm_num)
  have e : (2 : ℝ) * (5 / 12) / (1 - 2 * (5 / 12)) = 5 := by norm_num
  linarith

/-- Right child, `k = 5/12`, `c = 2`: pre-strip `ε₁' ≤ 6` (still `≤ 13/2`). -/
theorem eps1_child2_le_six (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (u4 v5 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hk : (N2.F.D : ℝ) ≤ (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤ 6 := by
  have := eps1_child2_entry n N2 hI hp hn u4 v5 hu hu4 hv5 (5 / 12) 2 hk (tang_le_two_D N2.F)
    (by norm_num) (by norm_num)
  have e : (2 : ℝ) * (5 / 12) / (1 - 2 * (5 / 12)) = 5 := by norm_num
  linarith

/-- With `p ≤ q` (`c = 1`, `k = 2/5`): `ε₂' ≤ 1 + 4/3`. -/
theorem eps2_child1_le_pq (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (hpq : N2.F.p ≤ N2.F.q)
    (u4 v4 : ℕ) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4)
    (hk : (N2.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 7 / 3 := by
  have := eps2_child1_entry n N2 hI hp hn u4 v4 hu hu4 hv4 (2 / 5) 1 hk (tang_le_D N2.F hpq)
    (by norm_num) (by norm_num)
  have e : (2 : ℝ) * (2 / 5) / (1 - 1 * (2 / 5)) = 4 / 3 := by norm_num
  linarith

/-! ### One round of strips adds at most `1` -/

theorem eps2_strip1 (n : ℕ) (N : Node) :
    eps2 n N ≤ eps2 n (strip1 n N) ∧ eps2 n (strip1 n N) ≤ eps2 n N + 1 := by
  unfold strip1
  split_ifs
  · unfold eps2
    dsimp only
    push_cast
    constructor <;> linarith
  · exact ⟨le_refl _, by linarith⟩

theorem eps1_strip1 (n : ℕ) (N : Node) : eps1 n (strip1 n N) = eps1 n N := by
  unfold strip1
  split_ifs <;> rfl

theorem eps1_strip2 (n : ℕ) (N : Node) :
    eps1 n N ≤ eps1 n (strip2 n N) ∧ eps1 n (strip2 n N) ≤ eps1 n N + 1 := by
  unfold strip2
  split_ifs
  · unfold eps1
    dsimp only
    push_cast
    constructor <;> linarith
  · exact ⟨le_refl _, by linarith⟩

theorem eps2_strip2 (n : ℕ) (N : Node) : eps2 n (strip2 n N) = eps2 n N := by
  unfold strip2
  split_ifs <;> rfl

theorem postStrip_eps1 (n : ℕ) (N : Node) :
    eps1 n N ≤ eps1 n (postStrip n N) ∧ eps1 n (postStrip n N) ≤ eps1 n N + 1 := by
  unfold postStrip
  rw [← eps1_strip1 n N]
  exact eps1_strip2 n (strip1 n N)

theorem postStrip_eps2 (n : ℕ) (N : Node) :
    eps2 n N ≤ eps2 n (postStrip n N) ∧ eps2 n (postStrip n N) ≤ eps2 n N + 1 := by
  unfold postStrip
  rw [eps2_strip2 n (strip1 n N)]
  exact eps2_strip1 n N

/-! ### Entry values of `g`, `g_w` -/

/-- `g(P₀) > −2 ⇒ g(left child) > −3`. -/
theorem g_left_gt (n : ℕ) (N : Node) (u4 v6 : ℕ) (hv : v6 ≤ N.h) (hp : 0 < N.F.p)
    (hI : OffInv n N) (hg : -2 < gOf n N) : -3 < gOf n (N.child1 u4 v6) := by
  rw [g_left n N u4 v6 hv hp]
  have := (eps_pos_of_off n N hI).1
  linarith

/-- `g_w(P₀) > −2 ⇒ g_w(right child) > −3`. -/
theorem gw_right_gt (n : ℕ) (N : Node) (u7 v5 : ℕ) (hu : u7 ≤ N.w) (hq : 0 < N.F.q)
    (hI : OffInv n N) (hg : -2 < gwOf n N) : -3 < gwOf n (N.child2 u7 v5) := by
  rw [gw_right n N u7 v5 hu hq]
  have := (eps_pos_of_off n N hI).2
  linarith

end Sladkey
end DirichletDivisor
