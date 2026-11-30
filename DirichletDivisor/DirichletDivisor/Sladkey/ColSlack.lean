import DirichletDivisor.Sladkey.RowSlack

set_option linter.style.whitespace false

/-!
# Sladkey: the column slack `μ_h`  (mirror of `RowSlack`, for the left lineage)

`t₁ = c₁ + 1`, `V(1) = (K t₁ − √(t₁² − 4pn))/(2p) − c₂`, `μ_h = h − V(1)`.

* `muH_eq`              : `μ_h = g + Φ_p(ε₁)`;
* `muH_child1`          : `μ_{h,L} = μ_h − 1` at a left child (`ε₁,L = ε₁`, `g_L = g + ε₁ − 1`
                          are `eps1_left`, `g_left`);
* `muH_postStrip_*`     : a row strip leaves `μ_h` alone, a column strip adds
                          `(r_p(ε₁) − K)/(2p)` and `ε₁ ↦ ε₁ + 1`;
* `upperOK_of_g_le`     : `g ≤ 0` and `ε₁ > 0` give the upper-root exclusion `UpperOK`;
* `fireCol_iff_muH_le`  : with `g ≤ 0`, the column strip fires iff `μ_h ≤ 0`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `V(1) = (K t₁ − √(t₁² − 4pn))/(2p) − c₂`, `t₁ = c₁ + 1`. -/
noncomputable def Vone (n : ℕ) (N : Node) : ℝ :=
  ((N.F.K : ℝ) * ((N.c1 : ℝ) + 1) -
      Real.sqrt (((N.c1 : ℝ) + 1) ^ 2 - 4 * (N.F.p : ℝ) * n)) / (2 * (N.F.p : ℝ)) - N.c2

/-- The column slack `μ_h = h − V(1)`. -/
noncomputable def muH (n : ℕ) (N : Node) : ℝ := (N.h : ℝ) - Vone n N

/-- `μ_h = g + Φ_p(ε₁)`. -/
theorem muH_eq (n : ℕ) (N : Node) (hp : 0 < N.F.p) :
    muH n N = gOf n N + Phi n N.F.p N.F.K (eps1 n N) := by
  have hpR : (0 : ℝ) < N.F.p := by exact_mod_cast hp
  have hp0 : (N.F.p : ℝ) ≠ 0 := hpR.ne'
  have hr := mul_sqrt_div (N.F.p : ℝ) n hpR
  have hr2 : Real.sqrt ((N.F.p : ℝ) * n) ^ 2 = (N.F.p : ℝ) * n :=
    Real.sq_sqrt (by positivity)
  have he : eps1 n N = (N.c1 : ℝ) + 1 - 2 * Real.sqrt ((N.F.p : ℝ) * n) := rfl
  have hd : ((N.c1 : ℝ) + 1) ^ 2 - 4 * (N.F.p : ℝ) * n =
      4 * Real.sqrt ((N.F.p : ℝ) * n) * eps1 n N + (eps1 n N) ^ 2 := by
    rw [he]
    linear_combination 4 * hr2
  have hs : Real.sqrt ((n : ℝ) / N.F.p) = Real.sqrt ((N.F.p : ℝ) * n) / N.F.p := by
    rw [eq_div_iff hp0, mul_comm]; exact hr
  unfold muH Vone gOf Phi
  rw [hd, hs]
  linear_combination ((N.F.K : ℝ) / (2 * (N.F.p : ℝ))) * he

/-- Left child: `μ_{h,L} = μ_h − 1`. -/
theorem muH_child1 (n : ℕ) (N : Node) (u4 v6 : ℕ) (hv : v6 ≤ N.h) (hp : 0 < N.F.p) :
    muH n (N.child1 u4 v6) = muH n N - 1 := by
  have hp0 : (N.F.p : ℝ) ≠ 0 := by exact_mod_cast hp.ne'
  unfold muH Vone
  simp only [Node.child1, Farey.leftChild_p, Farey.leftChild_K]
  push_cast [Nat.cast_sub hv]
  field_simp
  ring

/-- Post-strip `μ_h` in terms of the pre-strip `g` and `ε₁` (strips leave `g` alone, and `ε₁`
goes up by one exactly when the column strip fires). -/
theorem muH_postStrip (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hh : 1 ≤ N.h) :
    muH n (postStrip n N) =
      gOf n N + Phi n N.F.p N.F.K (eps1 n N + (if FireCol n N then 1 else 0)) := by
  have hp' : 0 < (postStrip n N).F.p := by rw [postStrip_F]; exact hp
  rw [muH_eq n _ hp', gOf_postStrip n N hh, eps1_post_exact, postStrip_F]

/-- No column strip: `μ_h` is unchanged by `postStrip`. -/
theorem muH_postStrip_nofire (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hh : 1 ≤ N.h)
    (hf : ¬ FireCol n N) : muH n (postStrip n N) = muH n N := by
  rw [muH_postStrip n N hp hh, if_neg hf, add_zero, muH_eq n N hp]

/-- Column strip fires: `μ_h ↦ μ_h + (r_p(ε₁) − K)/(2p)`, `ε₁ ↦ ε₁ + 1`. -/
theorem muH_postStrip_fire (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hh : 1 ≤ N.h)
    (hf : FireCol n N) :
    muH n (postStrip n N) = muH n N +
      (Rq (4 * Real.sqrt ((N.F.p : ℝ) * n)) (eps1 n N) - N.F.K) / (2 * (N.F.p : ℝ)) := by
  rw [muH_postStrip n N hp hh, if_pos hf, muH_eq n N hp, Phi_succ]
  ring

/-- Upper-root exclusion from `g ≤ 0`, `ε₁ > 0`. -/
theorem upperOK_of_g_le (n : ℕ) (M : Node) (hp : 0 < M.F.p) (hg : gOf n M ≤ 0)
    (he : 0 < eps1 n M) : UpperOK n M := by
  have hpR : (0 : ℝ) < M.F.p := by exact_mod_cast hp
  have hK : (0 : ℝ) < M.F.K := by exact_mod_cast M.F.K_pos
  have hr := mul_sqrt_div (M.F.p : ℝ) n hpR
  have hd := Real.sqrt_nonneg (((M.c1 : ℝ) + 1) ^ 2 - 4 * (M.F.p : ℝ) * n)
  unfold UpperOK
  rw [lt_div_iff₀ (by positivity)]
  unfold gOf at hg
  unfold eps1 at he
  have h1 : (M.h : ℝ) + M.c2 ≤ M.F.K * Real.sqrt ((n : ℝ) / M.F.p) := by linarith
  have h2 := mul_le_mul_of_nonneg_right h1 (by positivity : (0 : ℝ) ≤ 2 * (M.F.p : ℝ))
  have h3 : (M.F.K : ℝ) * Real.sqrt ((n : ℝ) / M.F.p) * (2 * (M.F.p : ℝ)) =
      2 * M.F.K * Real.sqrt ((M.F.p : ℝ) * n) := by
    rw [← hr]; ring
  have h4 : 0 < (M.F.K : ℝ) * ((M.c1 : ℝ) + 1 - 2 * Real.sqrt ((M.F.p : ℝ) * n)) :=
    mul_pos hK he
  nlinarith [h2, h3, h4, hd]

/-- Column strip `⇐ μ_h ≤ 0` (given the offset invariant `4pn < (c₁+1)²`):
`H(1,h) ≤ n ⇔ s ≤ s₋ ∨ s ≥ s₊`, and `μ_h ≤ 0` says `s ≤ s₋`. -/
theorem fire_of_muH_le (n : ℕ) (M : Node) (hp : 0 < M.F.p)
    (hI1 : 4 * M.F.p * n < (M.c1 + 1) ^ 2) (hμ : muH n M ≤ 0) :
    M.H 1 M.h ≤ (n : ℤ) := by
  have hpR : (0 : ℝ) < M.F.p := by exact_mod_cast hp
  have hK2 : (M.F.K : ℝ) ^ 2 = 4 * (M.F.p : ℝ) * (M.F.q : ℝ) + 1 := by
    exact_mod_cast M.F.K_sq
  have hd0 : 4 * (M.F.p : ℝ) * (n : ℝ) ≤ ((M.c1 : ℝ) + 1) ^ 2 := by
    have : (4 * (M.F.p : ℝ) * (n : ℝ)) < (((M.c1 + 1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast hI1
    push_cast at this; linarith
  have h := hμ
  unfold muH Vone at h
  generalize hdd : Real.sqrt (((M.c1 : ℝ) + 1) ^ 2 - 4 * (M.F.p : ℝ) * n) = d at h
  have hd2 : d ^ 2 = ((M.c1 : ℝ) + 1) ^ 2 - 4 * (M.F.p : ℝ) * n := by
    rw [← hdd]; exact Real.sq_sqrt (by linarith)
  have hd : 0 ≤ d := by rw [← hdd]; exact Real.sqrt_nonneg _
  have h' : (M.h : ℝ) + M.c2 ≤ ((M.F.K : ℝ) * ((M.c1 : ℝ) + 1) - d) / (2 * (M.F.p : ℝ)) := by
    linarith
  rw [le_div_iff₀ (by positivity)] at h'
  have hX : d ≤ (M.F.K : ℝ) * ((M.c1 : ℝ) + 1) - 2 * M.F.p * ((M.h : ℝ) + M.c2) := by linarith
  have hX2 := pow_le_pow_left₀ hd hX 2
  have hmain : 4 * (M.F.p : ℝ) * ((n : ℝ) - ((M.F.K : ℝ) * ((M.c1 : ℝ) + 1) * ((M.h : ℝ) + M.c2)
        - (M.F.q : ℝ) * ((M.c1 : ℝ) + 1) ^ 2 - (M.F.p : ℝ) * ((M.h : ℝ) + M.c2) ^ 2)) =
      ((M.F.K : ℝ) * ((M.c1 : ℝ) + 1) - 2 * M.F.p * ((M.h : ℝ) + M.c2)) ^ 2 - d ^ 2 := by
    linear_combination (-(((M.c1 : ℝ) + 1) ^ 2)) * hK2 + hd2
  have hnn : 0 ≤ (n : ℝ) - ((M.F.K : ℝ) * ((M.c1 : ℝ) + 1) * ((M.h : ℝ) + M.c2)
        - (M.F.q : ℝ) * ((M.c1 : ℝ) + 1) ^ 2 - (M.F.p : ℝ) * ((M.h : ℝ) + M.c2) ^ 2) := by
    by_contra hneg
    push Not at hneg
    have := mul_neg_of_pos_of_neg (by positivity : (0 : ℝ) < 4 * (M.F.p : ℝ)) hneg
    nlinarith [hmain, hX2, this]
  have hR : ((M.F.b2 : ℝ) * ((1 : ℝ) + M.c1) - (M.F.b1 : ℝ) * ((M.h : ℝ) + M.c2)) *
      ((M.F.a1 : ℝ) * ((M.h : ℝ) + M.c2) - (M.F.a2 : ℝ) * ((1 : ℝ) + M.c1)) ≤ (n : ℝ) := by
    have key : ((M.F.b2 : ℝ) * ((1 : ℝ) + M.c1) - (M.F.b1 : ℝ) * ((M.h : ℝ) + M.c2)) *
        ((M.F.a1 : ℝ) * ((M.h : ℝ) + M.c2) - (M.F.a2 : ℝ) * ((1 : ℝ) + M.c1)) =
        (M.F.K : ℝ) * ((M.c1 : ℝ) + 1) * ((M.h : ℝ) + M.c2) -
          (M.F.q : ℝ) * ((M.c1 : ℝ) + 1) ^ 2 - (M.F.p : ℝ) * ((M.h : ℝ) + M.c2) ^ 2 := by
      simp only [Farey.K, Farey.p, Farey.q]
      push_cast
      ring
    rw [key]; linarith
  have hZ : ((M.H 1 M.h : ℤ) : ℝ) ≤ ((n : ℤ) : ℝ) := by
    unfold Node.H Node.tt Node.ss
    push_cast
    exact hR
  exact_mod_cast hZ

/-- Column strip `⇒ μ_h ≤ 0`, given `g ≤ 0` (the strip is applied after the row strip). -/
theorem muH_le_of_fire (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hI : OffInv n N) (hh : 1 ≤ N.h)
    (hg : gOf n N ≤ 0) (hf : FireCol n N) : muH n N ≤ 0 := by
  have hp1 : 0 < (strip1 n N).F.p := by rw [strip1_F]; exact hp
  have hg1 : gOf n (strip1 n N) ≤ 0 := by rw [gOf_strip1 n N hh]; exact hg
  have he1 : 0 < eps1 n (strip1 n N) := by
    rw [eps1_strip1]; exact (eps_pos_of_off n N hI).1
  have hup := upperOK_of_g_le n _ hp1 hg1 he1
  have hI1 := (strip1_inv n N hI).1
  have h := strip2_g_le n (strip1 n N) hp1 hI1 hf hup
  rw [gOf_strip1 n N hh, strip1_F, eps1_strip1] at h
  rw [muH_eq n N hp]
  linarith

/-- With `g ≤ 0`, the column strip fires iff `μ_h ≤ 0`. -/
theorem fireCol_iff_muH_le (n : ℕ) (N : Node) (hp : 0 < N.F.p) (hI : OffInv n N)
    (hh : 1 ≤ N.h) (hg : gOf n N ≤ 0) : FireCol n N ↔ muH n N ≤ 0 := by
  refine ⟨muH_le_of_fire n N hp hI hh hg, fun hμ => ?_⟩
  have hp1 : 0 < (strip1 n N).F.p := by rw [strip1_F]; exact hp
  have hI1 := (strip1_inv n N hI).1
  have hμ' : muH n (strip1 n N) ≤ 0 := by
    rw [muH_eq n _ hp1, gOf_strip1 n N hh, strip1_F, eps1_strip1, ← muH_eq n N hp]
    exact hμ
  exact fire_of_muH_le n (strip1 n N) hp1 hI1 hμ'

end Sladkey
end DirichletDivisor
