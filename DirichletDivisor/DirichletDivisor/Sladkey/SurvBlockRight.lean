import DirichletDivisor.Sladkey.SurvBlockLeft
import DirichletDivisor.Sladkey.EPlusMinus
import DirichletDivisor.Sladkey.Prop6Pieces

set_option linter.style.whitespace false

/-!
# Sladkey: the right block (`right_block` Thm. 2, i.e. H2 for right children)

A right child `N2` (post-strip) with `g < ε₁ − 1` that is a *branch* satisfies
`Y_R + z_T > 2`, where `Y_R = K√(n/p) − Q`, `Q = (K+2q)√(n/D)`, `z_T = T − 2√(pn)`.
Proof: `v₆ < h` and `v₄ > f(t₀) − c₂ − 1` give `h + c₂ > u₄ + f(t₀)`, `E⁻ ≥ 0` gives
`f(t₀) ≥ 2√(nD) − t₀`, and `g < ε₁ − 1` closes it (no `θ`, `f_r`, `E⁺` needed: they are inside
`g < ε₁ − 1`, `g_right_child_lt_eps1`).  Then `Y_R ≤ √n/(2pD^{1/2})`, `z_T ≤ √n/(4 D √p)`
(Lemma 4 mirror, `blkL_Y_aux` with `p ↔ q`; `blkR_zT_aux`), and for `1000 q ≤ D`, `400 ≤ D`:
`(25/4) D³ < n` (`κ < 0.3964`, `right_block` Thm. 2).

* `g_right_child_lt_eps1` : `g(child2) < ε₁(child2) − 1`;
* `stepCore_branch_h`     : `u₄ ≥ 1`, `u₄ + v₄ < h` read off a branch;
* `blkR_zT_aux`, `blkR_p_big`, `blkR_arith` : real arithmetic;
* `right_block_node`, `right_block_kappa` : the block.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `g` of a right child is `< ε₁ − 1` (`g = ε₁ − 1 − (t₅ − T)`). -/
theorem g_right_child_lt_eps1 (n : ℕ) (N2 : Node) (hp : 0 < N2.F.p) (u4 v5 : ℕ)
    (hu4 : u4 + N2.c1 = N2.u4Raw n) :
    gOf n (N2.child2 (u4 + 1 + v5) v5) < eps1 n (N2.child2 (u4 + 1 + v5) v5) - 1 := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have hmul := mul_sqrt_div (N2.F.D : ℝ) n hDR
  have hsum : ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) +
      ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) =
      2 * Real.sqrt ((n : ℝ) * (N2.F.D : ℝ)) := by
    rw [mul_comm (n : ℝ) (N2.F.D : ℝ)]
    linear_combination (2 : ℝ) * hmul - 2 * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) * hDe
  have hc' : Real.sqrt ((N2.F.D : ℝ) * (n : ℝ)) = Real.sqrt ((n : ℝ) * (N2.F.D : ℝ)) := by
    rw [mul_comm]
  unfold gOf eps1
  simp only [Node.child2, Farey.rightChild_K, Farey.rightChild_p]
  push_cast
  rw [hc']
  linarith

/-- The tests passed by a branch of `stepCore`, height side. -/
theorem stepCore_branch_h (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ u4 v4 : ℕ, u4 + N2.c1 = N2.u4Raw n ∧ (v4 : ℤ) = N2.Vfloor n u4 ∧ 1 ≤ u4 ∧
      u4 + v4 < N2.h := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine ⟨u4of n N2, (N2.Vfloor n (u4of n N2)).toNat, ?_, ?_, ?_, ?_⟩
  · unfold u4of
    omega
  · unfold u4of
    rw [Int.toNat_of_nonneg (by omega)]
  · unfold u4of
    omega
  · unfold u4of
    omega

/-- `z_T ≤ √n/(4 √p D)` in the variables `s = √p`, `d = √D`, `x = √n`
(`T² − 4pn = n/D`, so `z_T = (n/D)/(T + 2√(pn)) ≤ x/(4 s d²)`). -/
theorem blkR_zT_aux (p K s d x : ℝ) (hs : 0 < s) (hd : 0 < d) (hx : 0 ≤ x) (hs2 : s ^ 2 = p)
    (hT : (K + 2 * p) ^ 2 = 4 * p * d ^ 2 + 1) (hK0 : 0 ≤ K) :
    (K + 2 * p) * (x / d) - 2 * s * x ≤ x / (4 * s * d ^ 2) := by
  subst hs2
  have hs2p : 0 < s ^ 2 := pow_pos hs 2
  set c : ℝ := (K + 2 * s ^ 2) / d with hcdef
  have hcpos : 0 < c := div_pos (by linarith) hd
  have hc2 : c ^ 2 = 4 * s ^ 2 + 1 / d ^ 2 := by
    rw [hcdef, div_pow, hT]
    field_simp
  have hd2p : 0 < 1 / d ^ 2 := one_div_pos.2 (pow_pos hd 2)
  have hcs : 2 * s < c := by
    by_contra h
    push Not at h
    have := pow_le_pow_left₀ hcpos.le h 2
    nlinarith [this, hc2, hd2p]
  have hprod : (c - 2 * s) * (c + 2 * s) = 1 / d ^ 2 := by linear_combination hc2
  have hkey : (c - 2 * s) * (4 * s) ≤ 1 / d ^ 2 := by
    have h1 : (c - 2 * s) * (4 * s) ≤ (c - 2 * s) * (c + 2 * s) :=
      mul_le_mul_of_nonneg_left (by linarith) (by linarith)
    linarith [hprod]
  have hle : c - 2 * s ≤ 1 / (4 * s * d ^ 2) := by
    rw [le_div_iff₀ (by positivity)]
    have h1 := mul_le_mul_of_nonneg_right hkey (sq_nonneg d)
    have e : 1 / d ^ 2 * d ^ 2 = 1 := by field_simp
    nlinarith [h1, e]
  have e1 : (K + 2 * s ^ 2) * (x / d) - 2 * s * x = (c - 2 * s) * x := by
    rw [hcdef]
    ring
  rw [e1]
  calc (c - 2 * s) * x ≤ (1 / (4 * s * d ^ 2)) * x := mul_le_mul_of_nonneg_right hle hx
    _ = x / (4 * s * d ^ 2) := by ring

/-- The big side of a right-block node: `p ≥ 0.9357 D` when `1000 q ≤ D`, `400 ≤ D`. -/
theorem blkR_p_big (p q K D : ℝ) (hp : 0 < p) (hq : 0 < q) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K) (h1000 : 1000 * q ≤ D)
    (h400 : 400 ≤ D) : 9357 / 10000 * D ≤ p := by
  have hD0 : 0 < D := by linarith
  have hpD : p ≤ D := by linarith
  have hK2 : K ^ 2 ≤ 4 * q * D + 1 := by
    nlinarith [mul_nonneg hq.le (sub_nonneg.2 hpD)]
  have hqD : 4 * q * D ≤ D ^ 2 / 250 := by
    nlinarith [mul_le_mul_of_nonneg_right h1000 hD0.le]
  have hD2 : 160000 ≤ D ^ 2 := by nlinarith
  have hKD : K ≤ 633 / 10000 * D := by
    by_contra h
    push Not at h
    have h3 : (633 / 10000 * D) * (633 / 10000 * D) < K * K :=
      mul_self_lt_mul_self (by positivity) h
    nlinarith [h3, hK2, hqD, hD2]
  linarith

/-- The arithmetic of the right block (`right_block` Thm. 2, eq. (2)):
`2 < x/(2 s² d) + x/(4 s d²)` gives `(25/4) D³ < n`, i.e. `κ < 0.3964 < 0.4`.
With `ρ = s/d ≥ 0.967` the condition reads `8 ρ² d⁴ < x d (2 + ρ)`, so `x > 2.52 d³`. -/
theorem blkR_arith (p q K D n x s d : ℝ) (hs : 0 < s) (hd : 0 < d) (hx : 0 < x)
    (hs2 : s ^ 2 = p) (hd2 : d ^ 2 = D) (hx2 : x ^ 2 = n) (hq : 0 < q) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K) (h1000 : 1000 * q ≤ D)
    (h400 : 400 ≤ D) (h2 : 2 < x / (2 * s ^ 2 * d) + x / (4 * s * d ^ 2)) :
    25 / 4 * D ^ 3 < n := by
  have hp : 0 < p := by rw [← hs2]; positivity
  have hD0 : 0 < D := by linarith
  have hpD : p ≤ D := by linarith
  have hsd : s ≤ d := by
    by_contra h
    push Not at h
    nlinarith [mul_pos hs hd]
  have hpb := blkR_p_big p q K D hp hq hK0 hK hD h1000 h400
  have hs967 : 967 / 1000 * d ≤ s := by
    by_contra h
    push Not at h
    have h3 := mul_self_lt_mul_self hs.le h
    nlinarith [h3, hpb, hs2, hd2, sq_nonneg d]
  rw [div_add_div _ _ (by positivity) (by positivity), lt_div_iff₀ (by positivity)] at h2
  have key : 8 * s ^ 2 * d ^ 2 < x * (2 * d + s) := by
    by_contra hle
    push Not at hle
    have h3 := mul_le_mul_of_nonneg_left hle (by positivity : (0 : ℝ) ≤ 2 * s * d)
    nlinarith [h2, h3]
  have hin : 0 ≤ 8 * s ^ 2 - 252 / 100 * d * s - 504 / 100 * d ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.2 hs967) (sub_nonneg.2 hs967),
      mul_nonneg (sub_nonneg.2 hs967) hd.le, sq_nonneg d]
  have hpoly : 252 / 100 * d ^ 3 * (2 * d + s) ≤ 8 * s ^ 2 * d ^ 2 := by
    nlinarith [mul_nonneg (sq_nonneg d) hin]
  have h5 : 252 / 100 * d ^ 3 * (2 * d + s) < x * (2 * d + s) := lt_of_le_of_lt hpoly key
  have h6 : 252 / 100 * d ^ 3 < x := lt_of_mul_lt_mul_right h5 (by positivity)
  have h7 := mul_self_lt_mul_self (by positivity) h6
  rw [← hd2, ← hx2]
  nlinarith [h7, pow_pos hd 6]

/-- **Right block.**  A right child (`g < ε₁ − 1`) of `stepCore` that is a branch has
`Y_R + z_T > 2`. -/
theorem right_block_node (n C : ℕ) (N2 L R : Node) (w : ℕ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (_hn : 0 < n) (hg : gOf n N2 < eps1 n N2 - 1)
    (h : stepCore n C N2 = .branch w L R) :
    2 < ((N2.F.K : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.p : ℝ)) -
          ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) +
        (((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) -
          2 * Real.sqrt ((N2.F.p : ℝ) * n)) := by
  obtain ⟨u4, v4, hu4, hv4, hu1, hlt⟩ := stepCore_branch_h n C N2 L R w h
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have hd : 4 * N2.F.p * n < (u4 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left (by omega) 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ ((u4 : ℝ) + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((u4 + N2.c1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast hd
    push_cast at this
    linarith
  have hE := Eof_nonneg N2.F n _ hp (Nat.cast_nonneg _) (by positivity) hdR
  obtain ⟨h1, h2⟩ := vfloor_spec n N2 hp u4 v4 hd hv4
  have hlt0 : u4 + v4 + 1 ≤ N2.h := hlt
  have hlt' : (u4 : ℝ) + v4 + 1 ≤ N2.h := by exact_mod_cast hlt0
  have hu1' : (1 : ℝ) ≤ u4 := by exact_mod_cast hu1
  have hmul := mul_sqrt_div (N2.F.D : ℝ) n hDR
  have hsum : ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) +
      ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) =
      2 * Real.sqrt ((n : ℝ) * (N2.F.D : ℝ)) := by
    rw [mul_comm (n : ℝ) (N2.F.D : ℝ)]
    linear_combination (2 : ℝ) * hmul - 2 * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) * hDe
  unfold Eof at hE
  unfold gOf eps1 at hg
  linarith

/-- **Right block, quantitative**: for `1000 q ≤ D`, `400 ≤ D`, a right-child branch has
`(25/4) D³ < n` (`κ < 0.3964 < 0.4`, as in `right_block` Thm. 2). -/
theorem right_block_kappa (n C : ℕ) (N2 L R : Node) (w : ℕ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hn : 0 < n) (hg : gOf n N2 < eps1 n N2 - 1)
    (h1000 : 1000 * N2.F.q ≤ N2.F.D) (h400 : 400 ≤ N2.F.D)
    (h : stepCore n C N2 = .branch w L R) : 25 / 4 * (N2.F.D : ℝ) ^ 3 < n := by
  have hY := right_block_node n C N2 L R w hI hp hn hg h
  have hpR : (0 : ℝ) < N2.F.p := by exact_mod_cast hp
  have hqR : (0 : ℝ) < N2.F.q := by exact_mod_cast hq
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hK0 : (0 : ℝ) ≤ N2.F.K := Nat.cast_nonneg _
  have hKR : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.q : ℝ) + 1 := by
    exact_mod_cast N2.F.K_sq
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have hs2 : Real.sqrt (N2.F.p : ℝ) ^ 2 = (N2.F.p : ℝ) := Real.sq_sqrt hpR.le
  have hd2 : Real.sqrt (N2.F.D : ℝ) ^ 2 = (N2.F.D : ℝ) := Real.sq_sqrt hDR.le
  have hx2 : Real.sqrt (n : ℝ) ^ 2 = (n : ℝ) := Real.sq_sqrt hnR.le
  have hs : 0 < Real.sqrt (N2.F.p : ℝ) := Real.sqrt_pos.2 hpR
  have hd : 0 < Real.sqrt (N2.F.D : ℝ) := Real.sqrt_pos.2 hDR
  have hx : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 hnR
  rw [Real.sqrt_div hnR.le, Real.sqrt_div hnR.le, Real.sqrt_mul hpR.le] at hY
  have hK : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.q : ℝ) * Real.sqrt (N2.F.p : ℝ) ^ 2 + 1 := by
    rw [hs2]
    linarith
  have hdd : Real.sqrt (N2.F.D : ℝ) ^ 2 =
      (N2.F.q : ℝ) + Real.sqrt (N2.F.p : ℝ) ^ 2 + (N2.F.K : ℝ) := by
    rw [hd2, hs2]
    linarith
  have hT : ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) ^ 2 =
      4 * (N2.F.p : ℝ) * Real.sqrt (N2.F.D : ℝ) ^ 2 + 1 := by
    rw [hd2]
    linear_combination hKR - 4 * (N2.F.p : ℝ) * hDe
  have b1 := blkL_Y_aux (N2.F.q : ℝ) (N2.F.K : ℝ) (Real.sqrt (N2.F.p : ℝ))
    (Real.sqrt (N2.F.D : ℝ)) (Real.sqrt (n : ℝ)) hs hd hx.le hqR hK0 hK hdd
  have b2 := blkR_zT_aux (N2.F.p : ℝ) (N2.F.K : ℝ) (Real.sqrt (N2.F.p : ℝ))
    (Real.sqrt (N2.F.D : ℝ)) (Real.sqrt (n : ℝ)) hs hd hx.le hs2 hT hK0
  have h2 : 2 < Real.sqrt (n : ℝ) / (2 * Real.sqrt (N2.F.p : ℝ) ^ 2 * Real.sqrt (N2.F.D : ℝ)) +
      Real.sqrt (n : ℝ) / (4 * Real.sqrt (N2.F.p : ℝ) * Real.sqrt (N2.F.D : ℝ) ^ 2) := by
    linarith [hY, b1, b2]
  have h1000R : 1000 * (N2.F.q : ℝ) ≤ (N2.F.D : ℝ) := by exact_mod_cast h1000
  have h400R : (400 : ℝ) ≤ (N2.F.D : ℝ) := by exact_mod_cast h400
  exact blkR_arith (N2.F.p : ℝ) (N2.F.q : ℝ) (N2.F.K : ℝ) (N2.F.D : ℝ) (n : ℝ)
    (Real.sqrt (n : ℝ)) (Real.sqrt (N2.F.p : ℝ)) (Real.sqrt (N2.F.D : ℝ)) hs hd hx hs2 hd2 hx2
    hqR hK0 hKR hDe h1000R h400R h2

end Sladkey
end DirichletDivisor
