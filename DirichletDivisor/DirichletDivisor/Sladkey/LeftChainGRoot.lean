import DirichletDivisor.Sladkey.LeftChainG
import DirichletDivisor.Sladkey.RootEntry
import DirichletDivisor.Sladkey.RootStart

set_option linter.style.whitespace false

/-!
# Sladkey: `g ≤ 0` along a left lineage that starts at a root
(left_chain_strips Theorem 10 root start; height mirror of right_chain_strips Prop. 8)

At the root `mkRoot s w h c₁ c₂` (`p = s+1`, `q = s`, `K = 2s+1`), with `σ = √(n/(s+1))`,
`x₅ = ⌊σ⌋ + 1`, `δ = x₅ − σ ∈ (0,1]`, `Y₅ = ⌊n/x₅⌋`, `c₁ = (s+1) x₅ + Y₅`,
`h + c₂ = s x₅ + Y₅`:

* `g = ε₁ − 1 − δ`                         (exact),
* `0 < ε₁ ≤ 1 + (s+1) δ²/x₅ ≤ 1 + 2δ²/X²`   (`X² = σ/(s+1)`),
* `μ_h ≥ X √ε₁ − 2`                         (`Φ_ge_K`, `K = 2p − 1`),
* `X = (n/p³)^{1/4} ≥ 5`                    (`n = t³`, `s+1 ≤ t/10⁴`, `t ≥ 6`).

These are the start hypotheses of `lineage_g_le`, in the same shape as `rightStart_data`.

* `rootStartH_data`      : the package above;
* `leftChain_g_le`       : the chain argument of `rightStart_lineage_g_le`, with the start data as
                           hypotheses on `N 0`;
* `rootStart_lineage_g_le` : the root-start wrapper.
-/

namespace DirichletDivisor
namespace Sladkey

theorem aux_div_le (a δ x σ : ℝ) (ha : 0 < a) (hx0 : 0 < x) (hσ : 0 < σ) (hσx : σ ≤ x) :
    a * δ ^ 2 / x ≤ 2 * a * δ ^ 2 / σ := by
  rw [div_le_div_iff₀ hx0 hσ]
  have h1 : a * δ ^ 2 * σ ≤ a * δ ^ 2 * x :=
    mul_le_mul_of_nonneg_left hσx (by positivity)
  have h2 : 0 ≤ a * δ ^ 2 * x := by positivity
  nlinarith [h1, h2]

set_option maxHeartbeats 800000 in
theorem rootStartH_data_wide (n s w h c1 c2 Y5 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (X2 Y2 : ℕ)
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (hC2 : c2 = s * X2 + Y2) :
    ∃ δ : ℝ, 0 ≤ δ ∧ δ ≤ 1 ∧
      gOf n (mkRoot s w h c1 c2) = eps1 n (mkRoot s w h c1 c2) - 1 - δ ∧
      eps1 n (mkRoot s w h c1 c2) ≤
        1 + 2 * δ ^ 2 / (Xof n (mkRoot s w h c1 c2).F.p) ^ 2 ∧
      0 < eps1 n (mkRoot s w h c1 c2) ∧
      5 ≤ Xof n (mkRoot s w h c1 c2).F.p ∧
      Xof n (mkRoot s w h c1 c2).F.p * Real.sqrt (eps1 n (mkRoot s w h c1 c2)) - 2 ≤
        muH n (mkRoot s w h c1 c2) := by
  have hpM : (((mkRoot s w h c1 c2).F.p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.p]; push_cast; ring
  have hKM : (((mkRoot s w h c1 c2).F.K : ℕ) : ℝ) = 2 * (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.K]; push_cast; ring
  have hpN : (mkRoot s w h c1 c2).F.p = s + 1 := by exact_mod_cast hpM
  have hp0 : 0 < (mkRoot s w h c1 c2).F.p := by rw [hpN]; omega
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs1
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have ht0 : 0 < t := by linarith
  have hb := sqrt_div_bounds n (s + 1) (by omega)
  push_cast at hb
  obtain ⟨σ, hσdef⟩ : ∃ σ : ℝ, σ = Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) := ⟨_, rfl⟩
  rw [← hσdef] at hb
  have hσ2 : σ ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := by
    rw [hσdef]; exact Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = ((s : ℝ) + 1) * σ ^ 2 := by rw [hσ2]; field_simp
  have hsq : Real.sqrt (((s : ℝ) + 1) * n) = ((s : ℝ) + 1) * σ := by
    rw [hσdef]; exact (mul_sqrt_div ((s : ℝ) + 1) n ha).symm
  obtain ⟨x, hxdef⟩ : ∃ x : ℝ, x = ((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1 := ⟨_, rfl⟩
  have hx0 : 0 < x := by rw [hxdef]; positivity
  have hY : (Y5 : ℝ) ≤ (n : ℝ) / x := by
    have : (Y5 : ℝ) ≤ (n : ℝ) / ((Nat.sqrt (n / (s + 1)) + 1 : ℕ) : ℝ) := by
      rw [hY5]; exact Nat.cast_div_le
    push_cast at this
    rw [hxdef]; exact this
  have hfl : (n : ℝ) / x < (Y5 : ℝ) + 1 := by
    have := real_div_lt_natdiv_add_one n (Nat.sqrt (n / (s + 1)) + 1) (Nat.succ_pos _)
    rw [← hY5] at this
    push_cast at this
    rw [hxdef]; exact this
  have hhc1 : (c1 : ℝ) = ((s : ℝ) + 1) * x + Y5 := by
    rw [hxdef, hC1]; push_cast; ring
  have hhc2 : (h : ℝ) + c2 = (s : ℝ) * x + Y5 := by
    have : (h : ℤ) + c2 = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) := by
      rw [hC2]; push_cast; linarith
    have h2 : (h : ℝ) + c2 = (s : ℝ) * (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) + Y5 := by
      exact_mod_cast this
    rw [hxdef]; exact h2
  -- size of `σ`
  have hσ3 : 3 * t ≤ σ := by
    have h : (3 * t) ^ 2 ≤ (n : ℝ) / ((s : ℝ) + 1) := by
      rw [le_div_iff₀ ha, ht3]
      nlinarith [mul_le_mul_of_nonneg_left hst (by positivity : (0 : ℝ) ≤ (3 * t) ^ 2),
        pow_nonneg (by linarith : (0 : ℝ) ≤ t) 3]
    calc 3 * t = Real.sqrt ((3 * t) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ ≤ σ := by rw [hσdef]; exact Real.sqrt_le_sqrt h
  have hσpos : 0 < σ := by linarith
  have hσne : σ ≠ 0 := hσpos.ne'
  have hane : (s : ℝ) + 1 ≠ 0 := ha.ne'
  -- `δ`
  obtain ⟨δ, hδdef⟩ : ∃ δ : ℝ, δ = x - σ := ⟨_, rfl⟩
  have hσx : σ ≤ x := by rw [hxdef]; linarith [hb.2]
  have hδ0 : 0 ≤ δ := by rw [hδdef]; linarith
  have hδ1 : δ ≤ 1 := by rw [hδdef, hxdef]; linarith [hb.1]
  -- `ε₁` and `g`
  have hE : eps1 n (mkRoot s w h c1 c2) = (c1 : ℝ) + 1 - 2 * (((s : ℝ) + 1) * σ) := by
    have e1 : eps1 n (mkRoot s w h c1 c2) = (c1 : ℝ) + 1 -
        2 * Real.sqrt ((((mkRoot s w h c1 c2).F.p : ℕ) : ℝ) * n) := rfl
    rw [e1, hpM, hsq]
  have hG : gOf n (mkRoot s w h c1 c2) = (h : ℝ) + c2 - (2 * (s : ℝ) + 1) * σ := by
    have e1 : gOf n (mkRoot s w h c1 c2) = (h : ℝ) + c2 -
        (((mkRoot s w h c1 c2).F.K : ℕ) : ℝ) *
          Real.sqrt ((n : ℝ) / (((mkRoot s w h c1 c2).F.p : ℕ) : ℝ)) := rfl
    rw [e1, hKM, hpM, ← hσdef]
  have key : ((s : ℝ) + 1) * x + (n : ℝ) / x - 2 * (((s : ℝ) + 1) * σ) =
      ((s : ℝ) + 1) * δ ^ 2 / x := by
    rw [hδdef, hn]; field_simp; ring
  have hnn : 0 ≤ ((s : ℝ) + 1) * δ ^ 2 / x := by positivity
  have he0pos : 0 < eps1 n (mkRoot s w h c1 c2) := by
    rw [hE]; linarith [key, hnn, hfl, hhc1]
  have he0up : eps1 n (mkRoot s w h c1 c2) - 1 ≤ ((s : ℝ) + 1) * δ ^ 2 / x := by
    rw [hE]; linarith [key, hY, hhc1]
  have hgid : gOf n (mkRoot s w h c1 c2) = eps1 n (mkRoot s w h c1 c2) - 1 - δ := by
    rw [hG, hE, hδdef]; linarith [hhc1, hhc2]
  -- `X`
  have hXe : Xof n (mkRoot s w h c1 c2).F.p =
      Real.sqrt (Real.sqrt (((s : ℝ) + 1) * n)) / ((s : ℝ) + 1) := by
    unfold Xof; rw [hpM]
  have hy : Real.sqrt (Real.sqrt (((s : ℝ) + 1) * n)) ^ 2 = ((s : ℝ) + 1) * σ := by
    rw [Real.sq_sqrt (Real.sqrt_nonneg _), hsq]
  have hXsq : Xof n (mkRoot s w h c1 c2).F.p ^ 2 = σ / ((s : ℝ) + 1) := by
    rw [hXe, div_pow, hy]
    field_simp
  have hXnn : 0 ≤ Xof n (mkRoot s w h c1 c2).F.p := by unfold Xof; positivity
  have hX25 : 25 ≤ Xof n (mkRoot s w h c1 c2).F.p ^ 2 := by
    rw [hXsq, le_div_iff₀ ha]
    linarith
  have hX5 : 5 ≤ Xof n (mkRoot s w h c1 c2).F.p := by
    by_contra hc
    push Not at hc
    nlinarith [hXnn, hX25]
  have hfin : 2 * δ ^ 2 / (Xof n (mkRoot s w h c1 c2).F.p) ^ 2 =
      2 * ((s : ℝ) + 1) * δ ^ 2 / σ := by
    rw [hXsq]
    field_simp
  have hle : ((s : ℝ) + 1) * δ ^ 2 / x ≤ 2 * ((s : ℝ) + 1) * δ ^ 2 / σ :=
    aux_div_le _ δ x σ ha hx0 hσpos hσx
  have hεb : eps1 n (mkRoot s w h c1 c2) ≤
      1 + 2 * δ ^ 2 / (Xof n (mkRoot s w h c1 c2).F.p) ^ 2 := by
    rw [hfin]; linarith [he0up, hle]
  -- `μ_h`
  have hmu := muH_eq n (mkRoot s w h c1 c2) hp0
  have hP := Phi_ge_K n (mkRoot s w h c1 c2).F.p (mkRoot s w h c1 c2).F.K hp0
    (eps1 n (mkRoot s w h c1 c2)) he0pos.le
  rw [hpM, hKM] at hP
  have hKe : (2 * (s : ℝ) + 1) * eps1 n (mkRoot s w h c1 c2) / (2 * ((s : ℝ) + 1)) ≤
      eps1 n (mkRoot s w h c1 c2) := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith [he0pos.le]
  refine ⟨δ, hδ0, hδ1, hgid, hεb, he0pos, hX5, ?_⟩
  rw [hXe, hmu, hgid]
  linarith [hP, hKe, hδ1]

/-- The original narrow-range statement, as a corollary of `rootStartH_data_wide`. -/
theorem rootStartH_data (n s w h c1 c2 Y5 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (X2 Y2 : ℕ)
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (hC2 : c2 = s * X2 + Y2) :
    ∃ δ : ℝ, 0 ≤ δ ∧ δ ≤ 1 ∧
      gOf n (mkRoot s w h c1 c2) = eps1 n (mkRoot s w h c1 c2) - 1 - δ ∧
      eps1 n (mkRoot s w h c1 c2) ≤
        1 + 2 * δ ^ 2 / (Xof n (mkRoot s w h c1 c2).F.p) ^ 2 ∧
      0 < eps1 n (mkRoot s w h c1 c2) ∧
      5 ≤ Xof n (mkRoot s w h c1 c2).F.p ∧
      Xof n (mkRoot s w h c1 c2).F.p * Real.sqrt (eps1 n (mkRoot s w h c1 c2)) - 2 ≤
        muH n (mkRoot s w h c1 c2) :=
  rootStartH_data_wide n s w h c1 c2 Y5 t hs1 ht ht3 (by linarith) hY5 hC1 X2 Y2 hH hC2

/-- The chain argument of `rightStart_lineage_g_le`, with the start data as hypotheses on `N 0`. -/
theorem leftChain_g_le (n C : ℕ) (hn6 : 1000000 ≤ n)
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p)
    (θ : ℝ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hg0r : gOf n (N 0) = eps1 n (N 0) - 1 - θ)
    (hεr : eps1 n (N 0) ≤ 1 + 2 * θ ^ 2 / (Xof n (N 0).F.p) ^ 2)
    (he0pos : 0 < eps1 n (N 0)) (hX5r : 5 ≤ Xof n (N 0).F.p)
    (hμ0r : Xof n (N 0).F.p * Real.sqrt (eps1 n (N 0)) - 2 ≤ muH n (N 0))
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    ∀ j, j ≤ M → gOf n (N j) ≤ 0 := by
  have hn0 : 0 < n := by omega
  have hqn : 1000000 ≤ (N 0).F.p * n := by nlinarith [hn6, hp0]
  have hpj : ∀ j, j ≤ M → (N j).F.p = (N 0).F.p :=
    fun j hj => (left_chain_qK n C N R w M hs j hj).1
  have hKj : ∀ j, j ≤ M → (N 0).F.K + 2 * (N 0).F.p * j = (N j).F.K :=
    fun j hj => (left_chain_qK n C N R w M hs j hj).2
  have hpAll : ∀ j, j ≤ M → 0 < (N j).F.p := by
    intro j hj; rw [hpj j hj]; exact hp0
  have hIall : ∀ j, j ≤ M → OffInv n (N j) :=
    offInv_chain_left n C N R w M hs (fun j hj => hpAll j hj.le) hI0
  have hhpos : ∀ j, j < M → 1 ≤ (N j).h := by
    intro j hj
    obtain ⟨u, v, hL, hv⟩ := step_branch_L_lt n C (N j) _ _ _ (hs j hj)
    have := postStrip_h_le n (N j)
    omega
  have hstep : ∀ j, j < M →
      ∃ u v, v ≤ (postStrip n (N j)).h ∧ N (j + 1) = (postStrip n (N j)).child1 u v := by
    intro j hj
    obtain ⟨v4, -, -, hL, hle⟩ := step_branch_L_le n C (N j) (N (j + 1)) (R j) (w j) (hs j hj)
    exact ⟨_, _, hle, hL⟩
  have hp0R : (0 : ℝ) < ((N 0).F.p : ℝ) := by exact_mod_cast hp0
  have hp2 : (0 : ℝ) < 2 * ((N 0).F.p : ℝ) := mul_pos (by norm_num) hp0R
  have hZ : (0 : ℝ) < ((N 0).F.p : ℝ) * n := mul_pos hp0R (by exact_mod_cast hn0)
  -- abstractions
  obtain ⟨X, hXdef⟩ : ∃ X : ℝ, X = Xof n (N 0).F.p := ⟨_, rfl⟩
  rw [← hXdef] at hεr hX5r hμ0r
  have hXy : X * ((N 0).F.p : ℝ) = Real.sqrt (Real.sqrt (((N 0).F.p : ℝ) * n)) := by
    rw [hXdef]; unfold Xof; exact div_mul_cancel₀ _ hp0R.ne'
  obtain ⟨Rf, hRfdef⟩ : ∃ Rf : ℝ → ℝ, ∀ e, Rf e =
      Rq (4 * Real.sqrt (((N 0).F.p : ℝ) * n)) e / (2 * ((N 0).F.p : ℝ)) :=
    ⟨_, fun _ => rfl⟩
  obtain ⟨k, hkdef⟩ : ∃ k : ℕ → ℝ, ∀ j : ℕ,
      k j = ((N 0).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) + j := ⟨_, fun _ => rfl⟩
  obtain ⟨s0, hs0def⟩ : ∃ s0 : ℝ, s0 = Real.sqrt (eps1 n (N 0)) := ⟨_, rfl⟩
  have hs0sq : s0 ^ 2 = eps1 n (N 0) := by rw [hs0def]; exact Real.sq_sqrt he0pos.le
  rw [← hs0def] at hμ0r
  have hKcast : ∀ j, j ≤ M → ((N j).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) =
      ((N 0).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) + j := by
    intro j hj
    have h1 := hKj j hj
    have h2 : ((N 0).F.K : ℝ) + 2 * ((N 0).F.p : ℝ) * (j : ℝ) = ((N j).F.K : ℝ) := by
      exact_mod_cast h1
    rw [← h2, add_div]
    congr 1
    field_simp
  -- one-step data along the lineage
  have hεpost : ∀ j, j < M →
      eps1 n (N (j + 1)) = eps1 n (N j) + (if FireCol n (N j) then 1 else 0) := by
    intro j hj
    obtain ⟨u, v, hv, hN⟩ := hstep j hj
    rw [hN, eps1_left, eps1_post_exact]
  have hgstep : ∀ j, j < M → gOf n (N (j + 1)) = gOf n (N j) + eps1 n (N (j + 1)) - 1 := by
    intro j hj
    obtain ⟨u, v, hv, hN⟩ := hstep j hj
    have hpP : 0 < (postStrip n (N j)).F.p := by rw [postStrip_F]; exact hpAll j hj.le
    have e1 : eps1 n (N (j + 1)) = eps1 n (postStrip n (N j)) := by rw [hN, eps1_left]
    rw [e1, hN, g_left n _ u v hv hpP, gOf_postStrip n _ (hhpos j hj)]
  have hμpost : ∀ j, j < M → muH n (N (j + 1)) = muH n (postStrip n (N j)) - 1 := by
    intro j hj
    obtain ⟨u, v, hv, hN⟩ := hstep j hj
    have hpP : 0 < (postStrip n (N j)).F.p := by rw [postStrip_F]; exact hpAll j hj.le
    rw [hN, muH_child1 n _ u v hv hpP]
  -- inputs of `lineage_g_le`
  have hfire : ∀ j, j < M → gOf n (N j) ≤ 0 → (FireCol n (N j) ↔ muH n (N j) ≤ 0) :=
    fun j hj hg => fireCol_iff_muH_le n (N j) (hpAll j hj.le) (hIall j hj.le) (hhpos j hj) hg
  have hεf : ∀ j, j < M → FireCol n (N j) → eps1 n (N (j + 1)) = eps1 n (N j) + 1 := by
    intro j hj hf
    rw [hεpost j hj, if_pos hf]
  have hεn : ∀ j, j < M → ¬ FireCol n (N j) → eps1 n (N (j + 1)) = eps1 n (N j) := by
    intro j hj hf
    rw [hεpost j hj, if_neg hf, add_zero]
  have hμf : ∀ j, j < M → FireCol n (N j) →
      muH n (N (j + 1)) = muH n (N j) + (Rf (eps1 n (N j)) - k j) - 1 := by
    intro j hj hf
    have hpjR : ((N j).F.p : ℝ) = ((N 0).F.p : ℝ) := by exact_mod_cast hpj j hj.le
    rw [hμpost j hj, muH_postStrip_fire n (N j) (hpAll j hj.le) (hhpos j hj) hf,
      hpjR, hRfdef, hkdef, ← hKcast j hj.le]
    ring
  have hμn : ∀ j, j < M → ¬ FireCol n (N j) → muH n (N (j + 1)) = muH n (N j) - 1 := by
    intro j hj hf
    rw [hμpost j hj, muH_postStrip_nofire n (N j) (hpAll j hj.le) (hhpos j hj) hf]
  have hk : ∀ j : ℕ, k j = k 0 + j := by
    intro j
    rw [hkdef j, hkdef 0]
    simp
  have hk0 : 0 ≤ k 0 := by rw [hkdef 0]; positivity
  have hRf1 : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_041 n (N 0).F.p hp0 hqn e he he1
  have hRf2 : ∀ e, 0 ≤ e → e ≤ 4 / 25 → 66 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_066 n (N 0).F.p hp0 hqn e he (by linarith)
  have hsurv : ∀ j : ℕ, 1 ≤ j → j ≤ M → k j ≤ 1613 / 10000 * X := by
    intro j hj1 hjM
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    have hpj' := hpj j' (by omega)
    have hqn' : 1000000 ≤ (N j').F.p * n := by rw [hpj']; exact hqn
    have key := left_child_K_small n C hn0 (N j') (N (j' + 1)) (R j') (w j')
      (hs j' (by omega)) (hpAll j' (by omega)) (hIall j' (by omega)) 10
      (by have := hh (j' + 1) hj1 hjM; omega) le_rfl hqn'
    rw [hpj'] at key
    push_cast at key
    have hKbound : ((N (j' + 1)).F.K : ℝ) ≤
        3226 / 10000 * Real.sqrt (Real.sqrt (((N 0).F.p : ℝ) * n)) := by
      refine K_le_of_pow4 _ _ (((N 0).F.p : ℝ) * n) (Real.sqrt_nonneg _)
        (sqrt_sqrt_pow4 _ hZ.le) hZ ?_
      linarith
    rw [hkdef, ← hKcast (j' + 1) hjM, div_le_iff₀ hp2]
    nlinarith [hXy, hKbound]
  have hg0 : gOf n (N 0) = eps1 n (N 0) - 1 - θ := hg0r
  have hμ0 : X * s0 - 2 ≤ muH n (N 0) := hμ0r
  have key := lineage_g_le X θ (eps1 n (N 0)) s0 (muH n (N 0)) M
    (fun j => gOf n (N j)) (fun j => muH n (N j)) (fun j => eps1 n (N j)) k
    (fun j => FireCol n (N j)) Rf hX5r hθ0 hθ1 (by rw [hs0def]; exact Real.sqrt_nonneg _)
    hs0sq.symm hεr hg0 rfl rfl hμ0 hRf1 hRf2 hk hk0 hsurv
    hfire hεf hεn hgstep hμf hμn
  intro j hj
  exact key j hj

theorem rootStart_lineage_g_le_wide (n C : ℕ) (hn6 : 1000000 ≤ n)
    (s w0 h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10)
    (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = mkRoot s w0 h c1 c2)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    ∀ j, j ≤ M → gOf n (N j) ≤ 0 := by
  have hpN : (mkRoot s w0 h c1 c2).F.p = s + 1 := by
    have hpM : (((mkRoot s w0 h c1 c2).F.p : ℕ) : ℝ) = (s : ℝ) + 1 := by
      simp only [mkRoot, rootS, Farey.p]; push_cast; ring
    exact_mod_cast hpM
  have hp0 : 0 < (N 0).F.p := by rw [h0, hpN]; omega
  have hI0 : OffInv n (N 0) := by
    rw [h0]
    exact offInv_mkRoot n s w0 h c1 c2 X2 Y2 (Nat.sqrt (n / (s + 1)) + 1) Y5 hs1
      (Nat.succ_pos _) hY5 hC1 hX2pos hY2 hC2
  obtain ⟨δ, hδ0, hδ1, hgr, hεr, he0pos, hX5r, hμ0r⟩ :=
    rootStartH_data_wide n s w0 h c1 c2 Y5 t hs1 ht ht3 hst hY5 hC1 X2 Y2 hH hC2
  rw [← h0] at hgr hεr he0pos hX5r hμ0r
  exact leftChain_g_le n C hn6 N R w M hI0 hp0 δ hδ0 hδ1 hgr hεr he0pos hX5r hμ0r hs hh

/-- The original narrow-range statement, as a corollary of the wide one. -/
theorem rootStart_lineage_g_le (n C : ℕ) (hn6 : 1000000 ≤ n)
    (s w0 h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
      ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = mkRoot s w0 h c1 c2)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    ∀ j, j ≤ M → gOf n (N j) ≤ 0 :=
  rootStart_lineage_g_le_wide n C hn6 s w0 h c1 c2 Y5 X2 Y2 t hs1 ht ht3 (by linarith) hX2pos hY2
    hY5 hC1 hC2 hH N R w M h0 hs hh

end Sladkey
end DirichletDivisor
