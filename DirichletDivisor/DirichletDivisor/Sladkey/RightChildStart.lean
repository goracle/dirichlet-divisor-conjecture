import DirichletDivisor.Sladkey.ColSlack
import DirichletDivisor.Sladkey.LeftStart
import DirichletDivisor.Sladkey.LineageDynLeft

set_option linter.style.whitespace false

/-!
# Sladkey: start data of a left lineage whose head is a right child
(span_law Prop. 2 / Thm 3(c), slack calculus Cor. 6, Cor. 7)

`R = child2 (u₄+1+v₅) v₅` of the post-strip node `N2`, with `κ_parent ≤ 1/25` (`25 D ≤ σ`,
`σ = √(n/D)`).  Here `p_R = D`, `K_R = K + 2q ≤ 2 p_R`, `X = Xof n p_R = √√(p_R n)/p_R ≥ 5`.

With `θ = t₅ − (K+2p)σ ∈ (0,1]` (`t₅ = u₄raw + 1`):

* `g_R = ε₁,R − 1 − θ`            (exact, from the definitions);
* `ε₁,R ≤ 1 + E(t₅) ≤ 1 + 2θ²/X²`  (`Eof_gap_le` at `d = −θ`; `X² = σ/D`);
* `μ_h(R) ≥ X √ε₁,R − 2`           (`μ_h = g + Φ_p(ε₁)`, `Φ_ge`, `θ ≤ 1`).

These are exactly the start hypotheses of `lineage_g_le`.
-/

namespace DirichletDivisor
namespace Sladkey

/--
The offset identity for a right-child start does not need the strong
curvature hypothesis used by the full lineage theorem.  It only uses the
floor bounds and the offset invariant.
-/
theorem rightStart_offsetBounds (n : ℕ) (hn : 0 < n) (N2 : Node)
    (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (hu : N2.c1 + 1 ≤ N2.u4Raw n) (u4 v5 : ℕ)
    (hu4 : u4 + N2.c1 = N2.u4Raw n)
    (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    ∃ θ : ℝ, 0 ≤ θ ∧ θ ≤ 1 ∧
      gOf n (N2.child2 (u4 + 1 + v5) v5) =
        eps1 n (N2.child2 (u4 + 1 + v5) v5) - 1 - θ ∧
      0 < eps1 n (N2.child2 (u4 + 1 + v5) v5) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨-, -, hnσ⟩ := sigma_facts N2.F (n : ℝ) hp hnR.le
  have hσpos : 0 < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) :=
    Real.sqrt_pos.mpr (div_pos hnR hDR)
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by
    exact_mod_cast hu4
  have hDe : (N2.F.D : ℝ) =
      (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  set σ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hDn : (N2.F.D : ℝ) * n = ((N2.F.D : ℝ) * σ) ^ 2 := by
    linear_combination (N2.F.D : ℝ) * hnσ
  have hy2 : Real.sqrt ((N2.F.D : ℝ) * n) = (N2.F.D : ℝ) * σ := by
    rw [hDn, Real.sqrt_sq (by positivity)]
  set a : ℝ := (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) with hadef
  have ha0 : 0 ≤ a := by positivity
  obtain ⟨θ, hθdef⟩ :
      ∃ θ : ℝ, θ = ((N2.u4Raw n : ℕ) : ℝ) + 1 - a * σ := ⟨_, rfl⟩
  have hθ0 : 0 ≤ θ := by rw [hθdef]; linarith
  have hθ1 : θ ≤ 1 := by rw [hθdef]; linarith
  have hgid : gOf n (N2.child2 (u4 + 1 + v5) v5) =
      eps1 n (N2.child2 (u4 + 1 + v5) v5) - 1 - θ := by
    unfold gOf eps1
    simp only [Node.child2, Farey.rightChild_p, Farey.rightChild_K]
    push_cast
    rw [← hσdef, hy2, hθdef, hadef]
    linear_combination (2 * σ) * hDe - hc
  obtain ⟨-, -, -, hεpos⟩ :=
    eps1_child2_bounds n N2 hI hp u4 v5 (by omega) hv5
  exact ⟨θ, hθ0, hθ1, hgid, hεpos⟩

theorem rightStart_data (n : ℕ) (hn : 0 < n) (N2 : Node) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hu : N2.c1 + 1 ≤ N2.u4Raw n) (u4 v5 : ℕ)
    (hu4 : u4 + N2.c1 = N2.u4Raw n) (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hκ : 25 * (N2.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    ∃ θ : ℝ, 0 ≤ θ ∧ θ ≤ 1 ∧
      gOf n (N2.child2 (u4 + 1 + v5) v5) = eps1 n (N2.child2 (u4 + 1 + v5) v5) - 1 - θ ∧
      eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤
        1 + 2 * θ ^ 2 / (Xof n (N2.child2 (u4 + 1 + v5) v5).F.p) ^ 2 ∧
      0 < eps1 n (N2.child2 (u4 + 1 + v5) v5) ∧
      5 ≤ Xof n (N2.child2 (u4 + 1 + v5) v5).F.p ∧
      Xof n (N2.child2 (u4 + 1 + v5) v5).F.p *
          Real.sqrt (eps1 n (N2.child2 (u4 + 1 + v5) v5)) - 2 ≤
        muH n (N2.child2 (u4 + 1 + v5) v5) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨-, -, hnσ⟩ := sigma_facts N2.F (n : ℝ) hp hnR.le
  have hσpos : 0 < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := Real.sqrt_pos.mpr (div_pos hnR hDR)
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hc : (u4 : ℝ) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) := by exact_mod_cast hu4
  have hRp : (N2.child2 (u4 + 1 + v5) v5).F.p = N2.F.D := Farey.rightChild_p N2.F
  have hRp0 : 0 < (N2.child2 (u4 + 1 + v5) v5).F.p := by rw [hRp]; exact hD
  have hKq : (N2.child2 (u4 + 1 + v5) v5).F.K ≤ 2 * (N2.child2 (u4 + 1 + v5) v5).F.p := by
    simp only [Node.child2, Farey.rightChild_K, Farey.rightChild_p]
    have := N2.F.D_eq
    omega
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  set σ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hDn : (N2.F.D : ℝ) * n = ((N2.F.D : ℝ) * σ) ^ 2 := by
    linear_combination (N2.F.D : ℝ) * hnσ
  have hy2 : Real.sqrt ((N2.F.D : ℝ) * n) = (N2.F.D : ℝ) * σ := by
    rw [hDn, Real.sqrt_sq (by positivity)]
  have hXe : Xof n (N2.child2 (u4 + 1 + v5) v5).F.p = Real.sqrt ((N2.F.D : ℝ) * σ) / (N2.F.D : ℝ) := by
    unfold Xof
    rw [hRp, hy2]
  have hX5 : 5 ≤ Xof n (N2.child2 (u4 + 1 + v5) v5).F.p := by
    rw [hXe, le_div_iff₀ hDR]
    calc 5 * (N2.F.D : ℝ) = Real.sqrt ((5 * (N2.F.D : ℝ)) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt ((N2.F.D : ℝ) * σ) := Real.sqrt_le_sqrt (by nlinarith)
  have hX2 : (Xof n (N2.child2 (u4 + 1 + v5) v5).F.p) ^ 2 = σ / (N2.F.D : ℝ) := by
    rw [hXe, div_pow, Real.sq_sqrt (by positivity)]
    field_simp
  -- θ
  set a : ℝ := (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) with hadef
  have ha0 : 0 ≤ a := by positivity
  obtain ⟨θ, hθdef⟩ : ∃ θ : ℝ, θ = ((N2.u4Raw n : ℕ) : ℝ) + 1 - a * σ := ⟨_, rfl⟩
  have hθ0 : 0 ≤ θ := by rw [hθdef]; linarith
  have hθ1 : θ ≤ 1 := by rw [hθdef]; linarith
  -- exact identity `g = ε − 1 − θ`
  have hgid : gOf n (N2.child2 (u4 + 1 + v5) v5) =
      eps1 n (N2.child2 (u4 + 1 + v5) v5) - 1 - θ := by
    unfold gOf eps1
    simp only [Node.child2, Farey.rightChild_p, Farey.rightChild_K]
    push_cast
    rw [← hσdef, hy2, hθdef, hadef]
    linear_combination (2 * σ) * hDe - hc
  -- `ε` bounds
  obtain ⟨hb1, hb2, hb3, hb4⟩ := eps1_child2_bounds n N2 hI hp u4 v5 (by omega) hv5
  have hcast : ((u4 : ℝ) + 1) + N2.c1 = ((N2.u4Raw n : ℕ) : ℝ) + 1 := by linarith
  rw [hcast] at hb2 hb3
  have hdN : 4 * N2.F.p * n < (N2.u4Raw n) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left hu 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ (((N2.u4Raw n : ℕ) : ℝ) + 1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((N2.u4Raw n) ^ 2 : ℕ) : ℝ) := by
      exact_mod_cast hdN
    push_cast at this
    nlinarith [Nat.cast_nonneg (α := ℝ) (N2.u4Raw n)]
  have hdθ : a * σ - (((N2.u4Raw n : ℕ) : ℝ) + 1) = -θ := by rw [hθdef]; ring
  have hden : 0 < σ - a * (-θ) := by nlinarith [mul_nonneg ha0 hθ0]
  have hgap : a * (a * σ - (((N2.u4Raw n : ℕ) : ℝ) + 1)) < σ := by
    rw [hdθ]; nlinarith [mul_nonneg ha0 hθ0]
  have hEgap : Eof N2.F (n : ℝ) (((N2.u4Raw n : ℕ) : ℝ) + 1) ≤
      2 * (N2.F.D : ℝ) * (a * σ - (((N2.u4Raw n : ℕ) : ℝ) + 1)) ^ 2 /
        (σ - a * (a * σ - (((N2.u4Raw n : ℕ) : ℝ) + 1))) :=
    Eof_gap_le N2.F (n : ℝ) _ hp hnR (by positivity) hdR hgap
  rw [hdθ] at hEgap
  have hE2 : 2 * (N2.F.D : ℝ) * (-θ) ^ 2 / (σ - a * (-θ)) ≤ 2 * (N2.F.D : ℝ) * θ ^ 2 / σ := by
    rw [div_le_div_iff₀ hden hσpos]
    nlinarith [mul_nonneg (mul_nonneg (mul_nonneg hDR.le ha0) (sq_nonneg θ)) hθ0]
  have hfin : 2 * θ ^ 2 / (Xof n (N2.child2 (u4 + 1 + v5) v5).F.p) ^ 2 =
      2 * (N2.F.D : ℝ) * θ ^ 2 / σ := by
    rw [hX2]
    field_simp
  have hεb : eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤
      1 + 2 * θ ^ 2 / (Xof n (N2.child2 (u4 + 1 + v5) v5).F.p) ^ 2 := by
    rw [hfin]
    linarith [hb2, hEgap, hE2]
  -- `μ`
  have hμ : Xof n (N2.child2 (u4 + 1 + v5) v5).F.p *
        Real.sqrt (eps1 n (N2.child2 (u4 + 1 + v5) v5)) - 2 ≤
      muH n (N2.child2 (u4 + 1 + v5) v5) := by
    have hmu := muH_eq n (N2.child2 (u4 + 1 + v5) v5) hRp0
    have hP := Phi_ge n (N2.child2 (u4 + 1 + v5) v5).F.p (N2.child2 (u4 + 1 + v5) v5).F.K
      hRp0 hKq (eps1 n (N2.child2 (u4 + 1 + v5) v5)) hb4.le
    unfold Xof
    rw [hmu]
    linarith [hP, hgid, hθ1]
  exact ⟨θ, hθ0, hθ1, hgid, hεb, hb4, hX5, hμ⟩

end Sladkey
end DirichletDivisor
