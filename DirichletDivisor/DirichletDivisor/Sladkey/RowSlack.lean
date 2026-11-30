import DirichletDivisor.Sladkey.RightLineage

set_option linter.style.whitespace false

/-!
# Sladkey: the row slack `μ_w`  (right_chain_strips §1: Lemmas 1, 2, 3, Remark 4)

`s₁ = c₂ + 1`, `U(1) = (K s₁ − √(s₁² − 4qn))/(2q) − c₁`, `μ_w = w − U(1)`.

* `muW_eq`              : Lemma 1,  `μ_w = g_w + Φ_q(ε₂)`  (`Phi` of `StripCrit`);
* `muW_child2`          : Lemma 3,  `μ_{w,R} = μ_w − 1` at a right child (`ε₂,R`, `g_{w,R}` are
                          `eps2_right`, `gw_right`);
* `Phi_succ`, `muW_postStrip_*` : Lemma 2, a column strip leaves `μ_w` alone, a row strip adds
                          `(r_q(ε₂) − K)/(2q)`, `r_q(ε) = √(Q(ε+1)+(ε+1)²) − √(Qε+ε²)`, `Q = 4√(qn)`;
* `upperOKRow_of_gw_le` : Remark 4, `g_w ≤ 0` and `ε₂ > 0` give the upper-root exclusion `UpperOKRow`;
* `fireRow_iff_muW_le`  : Remark 4, `g_w ≤ 0` ⇒ (the row strip fires ⇔ `μ_w ≤ 0`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- `U(1) = (K s₁ − √(s₁² − 4qn))/(2q) − c₁`, `s₁ = c₂ + 1`. -/
noncomputable def Uone (n : ℕ) (N : Node) : ℝ :=
  ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) -
      Real.sqrt (((N.c2 : ℝ) + 1) ^ 2 - 4 * (N.F.q : ℝ) * n)) / (2 * (N.F.q : ℝ)) - N.c1

/-- The row slack `μ_w = w − U(1)`. -/
noncomputable def muW (n : ℕ) (N : Node) : ℝ := (N.w : ℝ) - Uone n N

/-- `r_q(ε) = √(Q(ε+1)+(ε+1)²) − √(Qε+ε²)`  (`Q = Q_q = 4√(qn)`). -/
noncomputable def Rq (Q e : ℝ) : ℝ :=
  Real.sqrt (Q * (e + 1) + (e + 1) ^ 2) - Real.sqrt (Q * e + e ^ 2)

/-- **Lemma 1** (row slack decomposition): `μ_w = g_w + Φ_q(ε₂)`. -/
theorem muW_eq (n : ℕ) (N : Node) (hq : 0 < N.F.q) :
    muW n N = gwOf n N + Phi n N.F.q N.F.K (eps2 n N) := by
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hq0 : (N.F.q : ℝ) ≠ 0 := hqR.ne'
  have hr := mul_sqrt_div (N.F.q : ℝ) n hqR
  have hr2 : Real.sqrt ((N.F.q : ℝ) * n) ^ 2 = (N.F.q : ℝ) * n :=
    Real.sq_sqrt (by positivity)
  have he : eps2 n N = (N.c2 : ℝ) + 1 - 2 * Real.sqrt ((N.F.q : ℝ) * n) := rfl
  have hd : ((N.c2 : ℝ) + 1) ^ 2 - 4 * (N.F.q : ℝ) * n =
      4 * Real.sqrt ((N.F.q : ℝ) * n) * eps2 n N + (eps2 n N) ^ 2 := by
    rw [he]
    linear_combination 4 * hr2
  have hs : Real.sqrt ((n : ℝ) / N.F.q) = Real.sqrt ((N.F.q : ℝ) * n) / N.F.q := by
    rw [eq_div_iff hq0, mul_comm]; exact hr
  unfold muW Uone gwOf Phi
  rw [hd, hs]
  linear_combination ((N.F.K : ℝ) / (2 * (N.F.q : ℝ))) * he

/-- **Lemma 3** (right child), the `μ_w` part: `μ_{w,R} = μ_w − 1`. -/
theorem muW_child2 (n : ℕ) (N : Node) (u7 v5 : ℕ) (hu : u7 ≤ N.w) (hq : 0 < N.F.q) :
    muW n (N.child2 u7 v5) = muW n N - 1 := by
  have hq0 : (N.F.q : ℝ) ≠ 0 := by exact_mod_cast hq.ne'
  unfold muW Uone
  simp only [Node.child2, Farey.rightChild_q, Farey.rightChild_K]
  push_cast [Nat.cast_sub hu]
  field_simp
  ring

/-- `Φ_q(ε + 1) = Φ_q(ε) + (r_q(ε) − K)/(2q)`. -/
theorem Phi_succ (n P K : ℕ) (e : ℝ) :
    Phi n P K (e + 1) =
      Phi n P K e + (Rq (4 * Real.sqrt ((P : ℝ) * n)) e - K) / (2 * (P : ℝ)) := by
  unfold Phi Rq
  ring

/-- Post-strip `μ_w` in terms of the pre-strip `g_w` and `ε₂` (strips leave `g_w` alone, and
`ε₂` goes up by one exactly when the row strip fires). -/
theorem muW_postStrip (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hw : 1 ≤ N.w) :
    muW n (postStrip n N) =
      gwOf n N + Phi n N.F.q N.F.K (eps2 n N + (if FireRow n N then 1 else 0)) := by
  have hq' : 0 < (postStrip n N).F.q := by rw [postStrip_F]; exact hq
  rw [muW_eq n _ hq', gwOf_postStrip n N hw, eps2_post_exact, postStrip_F]

/-- **Lemma 2** (no row strip): `μ_w` is unchanged by `postStrip`. -/
theorem muW_postStrip_nofire (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hw : 1 ≤ N.w)
    (hf : ¬ FireRow n N) : muW n (postStrip n N) = muW n N := by
  rw [muW_postStrip n N hq hw, if_neg hf, add_zero, muW_eq n N hq]

/-- **Lemma 2** (row strip fires): `μ_w ↦ μ_w + (r_q(ε₂) − K)/(2q)`, `ε₂ ↦ ε₂ + 1`. -/
theorem muW_postStrip_fire (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hw : 1 ≤ N.w)
    (hf : FireRow n N) :
    muW n (postStrip n N) = muW n N +
      (Rq (4 * Real.sqrt ((N.F.q : ℝ) * n)) (eps2 n N) - N.F.K) / (2 * (N.F.q : ℝ)) := by
  rw [muW_postStrip n N hq hw, if_pos hf, muW_eq n N hq, Phi_succ]
  ring

/-- **Remark 4** (upper-root exclusion): `g_w ≤ 0` and `ε₂ > 0` give `w + c₁ < t₊`.
Indeed `t₊ ≥ K s₁/(2q) > K√(n/q) ≥ w + c₁` since `s₁ = 2√(qn) + ε₂`. -/
theorem upperOKRow_of_gw_le (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hgw : gwOf n N ≤ 0)
    (he : 0 < eps2 n N) : UpperOKRow n N := by
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hK : (0 : ℝ) < N.F.K := by exact_mod_cast N.F.K_pos
  have hr := mul_sqrt_div (N.F.q : ℝ) n hqR
  have hd := Real.sqrt_nonneg (((N.c2 : ℝ) + 1) ^ 2 - 4 * (N.F.q : ℝ) * n)
  unfold UpperOKRow
  rw [lt_div_iff₀ (by positivity)]
  unfold gwOf at hgw
  unfold eps2 at he
  have h1 : (N.w : ℝ) + N.c1 ≤ N.F.K * Real.sqrt ((n : ℝ) / N.F.q) := by linarith
  have h2 := mul_le_mul_of_nonneg_right h1 (by positivity : (0 : ℝ) ≤ 2 * (N.F.q : ℝ))
  have h3 : (N.F.K : ℝ) * Real.sqrt ((n : ℝ) / N.F.q) * (2 * (N.F.q : ℝ)) =
      2 * N.F.K * Real.sqrt ((N.F.q : ℝ) * n) := by
    rw [← hr]; ring
  have h4 : 0 < (N.F.K : ℝ) * ((N.c2 : ℝ) + 1 - 2 * Real.sqrt ((N.F.q : ℝ) * n)) :=
    mul_pos hK he
  nlinarith [h2, h3, h4, hd]

/-- **Remark 4** (row strip ⇐ `μ_w ≤ 0`, unconditional given the offset invariant):
`H(w,1) ≤ n ⇔ t ≤ t₋ ∨ t ≥ t₊`, and `μ_w ≤ 0` says `t ≤ t₋`. -/
theorem fire_of_muW_le (n : ℕ) (N : Node) (hq : 0 < N.F.q)
    (hI2 : 4 * N.F.q * n < (N.c2 + 1) ^ 2) (hμ : muW n N ≤ 0) : FireRow n N := by
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hd0 : 4 * (N.F.q : ℝ) * n ≤ ((N.c2 : ℝ) + 1) ^ 2 := by
    have : (4 * (N.F.q : ℝ) * (n : ℝ)) < (((N.c2 + 1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast hI2
    push_cast at this; linarith
  have hK2 : (N.F.K : ℝ) ^ 2 = 4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by
    exact_mod_cast N.F.K_sq
  have h := hμ
  unfold muW Uone at h
  generalize hdd : Real.sqrt (((N.c2 : ℝ) + 1) ^ 2 - 4 * (N.F.q : ℝ) * n) = d at h
  have hd2 : d ^ 2 = ((N.c2 : ℝ) + 1) ^ 2 - 4 * (N.F.q : ℝ) * n := by
    rw [← hdd]; exact Real.sq_sqrt (by linarith)
  have hd : 0 ≤ d := by rw [← hdd]; exact Real.sqrt_nonneg _
  have h' : (N.w : ℝ) + N.c1 ≤ ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) - d) / (2 * (N.F.q : ℝ)) := by
    linarith
  rw [le_div_iff₀ (by positivity)] at h'
  have hX : d ≤ (N.F.K : ℝ) * ((N.c2 : ℝ) + 1) - 2 * N.F.q * ((N.w : ℝ) + N.c1) := by linarith
  have hX2 := pow_le_pow_left₀ hd hX 2
  have hmain : 4 * (N.F.q : ℝ) * ((n : ℝ) - ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) * ((N.w : ℝ) + N.c1)
        - (N.F.p : ℝ) * ((N.c2 : ℝ) + 1) ^ 2 - (N.F.q : ℝ) * ((N.w : ℝ) + N.c1) ^ 2)) =
      ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) - 2 * N.F.q * ((N.w : ℝ) + N.c1)) ^ 2 - d ^ 2 := by
    linear_combination (-(((N.c2 : ℝ) + 1) ^ 2)) * hK2 + hd2
  have hnn : 0 ≤ (n : ℝ) - ((N.F.K : ℝ) * ((N.c2 : ℝ) + 1) * ((N.w : ℝ) + N.c1)
        - (N.F.p : ℝ) * ((N.c2 : ℝ) + 1) ^ 2 - (N.F.q : ℝ) * ((N.w : ℝ) + N.c1) ^ 2) := by
    by_contra hneg
    push_neg at hneg
    have := mul_neg_of_pos_of_neg (by positivity : (0 : ℝ) < 4 * (N.F.q : ℝ)) hneg
    nlinarith [hmain, hX2, this]
  unfold FireRow
  have hR : ((N.F.b2 : ℝ) * ((N.w : ℝ) + N.c1) - (N.F.b1 : ℝ) * ((1 : ℝ) + N.c2)) *
      ((N.F.a1 : ℝ) * ((1 : ℝ) + N.c2) - (N.F.a2 : ℝ) * ((N.w : ℝ) + N.c1)) ≤ (n : ℝ) := by
    have key : ((N.F.b2 : ℝ) * ((N.w : ℝ) + N.c1) - (N.F.b1 : ℝ) * ((1 : ℝ) + N.c2)) *
        ((N.F.a1 : ℝ) * ((1 : ℝ) + N.c2) - (N.F.a2 : ℝ) * ((N.w : ℝ) + N.c1)) =
        (N.F.K : ℝ) * ((N.c2 : ℝ) + 1) * ((N.w : ℝ) + N.c1) -
          (N.F.p : ℝ) * ((N.c2 : ℝ) + 1) ^ 2 - (N.F.q : ℝ) * ((N.w : ℝ) + N.c1) ^ 2 := by
      simp only [Farey.K, Farey.p, Farey.q]
      push_cast
      ring
    rw [key]; linarith
  have hZ : ((N.H N.w 1 : ℤ) : ℝ) ≤ ((n : ℤ) : ℝ) := by
    unfold Node.H Node.tt Node.ss
    push_cast
    exact hR
  exact_mod_cast hZ

/-- **Remark 4** (row strip ⇒ `μ_w ≤ 0`, given `g_w ≤ 0`). -/
theorem muW_le_of_fire (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hI : OffInv n N)
    (hgw : gwOf n N ≤ 0) (hfire : FireRow n N) : muW n N ≤ 0 := by
  have hup := upperOKRow_of_gw_le n N hq hgw (eps_pos_of_off n N hI).2
  have h := strip1_gw_le n N hq hI.2 hfire hup
  rw [muW_eq n N hq]
  linarith

/-- **Remark 4**: with `g_w ≤ 0`, a row strip fires iff `μ_w ≤ 0`. -/
theorem fireRow_iff_muW_le (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hI : OffInv n N)
    (hgw : gwOf n N ≤ 0) : FireRow n N ↔ muW n N ≤ 0 :=
  ⟨muW_le_of_fire n N hq hI hgw, fire_of_muW_le n N hq hI.2⟩

end Sladkey
end DirichletDivisor
