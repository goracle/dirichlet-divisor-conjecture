import DirichletDivisor.Sladkey.LeftStart
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

/-!
# Sladkey: start data at a root, row side  (right_chain_strips Prop. 8)

At the root `mkRoot s w h c₁ c₂` (`p = s+1`, `q = s`, `K = 2s+1`), with `σ = √(n/s)`,
`x₄ = X₂ = ⌊σ⌋ > 0`, `δ = σ − x₄ ∈ [0,1)`, `Y₂ = ⌊n/x₄⌋`, `c₂ = s x₄ + Y₂`,
`w + c₁ = (s+1) x₄ + Y₂`:

* `g_w = ε₂ − 1 − δ`                                  (exact),
* `0 ≤ ε₂ ≤ 1 + s δ²/x₄`, hence `X² (ε₂ − 1) ≤ 1.002 δ²`   (`X² = σ/s`, `σ ≥ 501`),
* `μ_w ≥ X √ε₂ − 2 − ε₂/2`                            (Lemma 1, `K/(2q) = 1 + 1/(2s)`),
* `X = (n/s³)^{1/4} ≥ 5`                              (from `n = t³`, `s ≤ t/10⁴`, `t ≥ 6`).

* `Phi_ge_K`       : `Φ_q(e) ≥ X √e − K e/(2q)` for any `K` (`Phi_ge` needed `K ≤ 2q`);
* `rootStart_data` : the package above.
-/

namespace DirichletDivisor
namespace Sladkey

theorem Phi_ge_K (n q K : ℕ) (hq : 0 < q) (e : ℝ) (he : 0 ≤ e) :
    Real.sqrt (Real.sqrt ((q : ℝ) * n)) / q * Real.sqrt e - (K : ℝ) * e / (2 * q) ≤
      Phi n q K e := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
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
  have h3 : (Real.sqrt (Real.sqrt ((q : ℝ) * n)) / q * Real.sqrt e - (K : ℝ) * e / (2 * q)) *
      (2 * q) = 2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) * Real.sqrt e - (K : ℝ) * e := by
    field_simp <;> ring
  rw [h3]
  linarith [h1]

theorem rootStart_data_wide (n s w h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht220 : 220 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ))) :
    ∃ δ : ℝ, 0 ≤ δ ∧ δ ≤ 1 ∧ 0 ≤ eps2 n (mkRoot s w h c1 c2) ∧
      5 ≤ Xof n (mkRoot s w h c1 c2).F.q ∧
      gwOf n (mkRoot s w h c1 c2) = eps2 n (mkRoot s w h c1 c2) - 1 - δ ∧
      Xof n (mkRoot s w h c1 c2).F.q ^ 2 * (eps2 n (mkRoot s w h c1 c2) - 1) ≤
        1002 / 1000 * δ ^ 2 ∧
      Xof n (mkRoot s w h c1 c2).F.q * Real.sqrt (eps2 n (mkRoot s w h c1 c2)) - 2 -
        eps2 n (mkRoot s w h c1 c2) / 2 ≤ muW n (mkRoot s w h c1 c2) := by
  have hqM : (((mkRoot s w h c1 c2).F.q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [mkRoot, rootS, Farey.q]; push_cast; ring
  have hKM : (((mkRoot s w h c1 c2).F.K : ℕ) : ℝ) = 2 * (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.K]; push_cast; ring
  have hqN : (mkRoot s w h c1 c2).F.q = s := by exact_mod_cast hqM
  have hKN : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    have : (((mkRoot s w h c1 c2).F.K : ℕ) : ℝ) = ((2 * s + 1 : ℕ) : ℝ) := by
      push_cast; linarith [hKM]
    exact_mod_cast this
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs1
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have ht0 : 0 < t := by linarith
  have hb := sqrt_div_bounds n s (by omega)
  rw [← hX2] at hb
  obtain ⟨σ, hσdef⟩ : ∃ σ : ℝ, σ = Real.sqrt ((n : ℝ) / (s : ℝ)) := ⟨_, rfl⟩
  rw [← hσdef] at hb
  have hσ2 : σ ^ 2 = (n : ℝ) / (s : ℝ) := by
    rw [hσdef]; exact Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = (s : ℝ) * σ ^ 2 := by rw [hσ2]; field_simp
  have hsq : Real.sqrt ((s : ℝ) * n) = (s : ℝ) * σ := by
    rw [hσdef]; exact (mul_sqrt_div (s : ℝ) n hs0).symm
  have hX2R : (0 : ℝ) < X2 := by exact_mod_cast hX2pos
  have hY : (Y2 : ℝ) ≤ (n : ℝ) / (X2 : ℝ) := by
    rw [hY2]; exact Nat.cast_div_le
  have hfl : (n : ℝ) / (X2 : ℝ) < (Y2 : ℝ) + 1 := by
    rw [hY2]; exact real_div_lt_natdiv_add_one n X2 hX2pos
  have hwc : (w : ℝ) + c1 = ((s : ℝ) + 1) * X2 + Y2 := by
    have : (w : ℤ) + c1 = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) := by
      rw [hC1]; push_cast; linarith
    exact_mod_cast this
  have hc2R : (c2 : ℝ) = (s : ℝ) * X2 + Y2 := by rw [hC2]; push_cast; ring
  -- size of `σ`
  have hσ3 : 3 * t ≤ σ := by
    have h : (3 * t) ^ 2 ≤ (n : ℝ) / (s : ℝ) := by
      rw [le_div_iff₀ hs0, ht3]
      nlinarith [mul_le_mul_of_nonneg_left hst (by positivity : (0 : ℝ) ≤ (3 * t) ^ 2),
        pow_nonneg ht0.le 3]
    calc 3 * t = Real.sqrt ((3 * t) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ ≤ σ := by rw [hσdef]; exact Real.sqrt_le_sqrt h
  -- `δ`
  obtain ⟨δ, hδdef⟩ : ∃ δ : ℝ, δ = σ - X2 := ⟨_, rfl⟩
  have hδ0 : 0 ≤ δ := by rw [hδdef]; linarith [hb.1]
  have hδ1 : δ ≤ 1 := by rw [hδdef]; linarith [hb.2]
  -- `ε₂` and `g_w`
  have hE : eps2 n (mkRoot s w h c1 c2) = (c2 : ℝ) + 1 - 2 * ((s : ℝ) * σ) := by
    have e1 : eps2 n (mkRoot s w h c1 c2) =
        (c2 : ℝ) + 1 - 2 * Real.sqrt ((((mkRoot s w h c1 c2).F.q : ℕ) : ℝ) * n) := rfl
    rw [e1, hqM, hsq]
  have hG : gwOf n (mkRoot s w h c1 c2) = (w : ℝ) + c1 - (2 * (s : ℝ) + 1) * σ := by
    have e1 : gwOf n (mkRoot s w h c1 c2) = (w : ℝ) + c1 -
        (((mkRoot s w h c1 c2).F.K : ℕ) : ℝ) *
          Real.sqrt ((n : ℝ) / (((mkRoot s w h c1 c2).F.q : ℕ) : ℝ)) := rfl
    rw [e1, hKM, hqM, ← hσdef]
  have key : (s : ℝ) * X2 + (n : ℝ) / (X2 : ℝ) - 2 * (s : ℝ) * σ =
      (s : ℝ) * δ ^ 2 / (X2 : ℝ) := by
    rw [hδdef, hn]; field_simp; ring
  have hnn : 0 ≤ (s : ℝ) * δ ^ 2 / (X2 : ℝ) := by positivity
  have he0nn : 0 ≤ eps2 n (mkRoot s w h c1 c2) := by
    rw [hE]; linarith [key, hnn, hfl, hc2R]
  have he0up : eps2 n (mkRoot s w h c1 c2) - 1 ≤ (s : ℝ) * δ ^ 2 / (X2 : ℝ) := by
    rw [hE]; linarith [key, hY, hc2R]
  have hgw : gwOf n (mkRoot s w h c1 c2) = eps2 n (mkRoot s w h c1 c2) - 1 - δ := by
    rw [hG, hE, hδdef]; linarith [hwc, hc2R]
  -- `X`
  rw [hqN]
  have hy : Real.sqrt (Real.sqrt ((s : ℝ) * n)) ^ 2 = (s : ℝ) * σ := by
    rw [Real.sq_sqrt (Real.sqrt_nonneg _), hsq]
  have hXsq : Xof n s ^ 2 = σ / (s : ℝ) := by
    unfold Xof
    rw [div_pow, hy]
    field_simp <;> ring
  have hXnn : 0 ≤ Xof n s := by unfold Xof; positivity
  have hX25 : 25 ≤ Xof n s ^ 2 := by
    rw [hXsq, le_div_iff₀ hs0]
    linarith
  have hX5 : 5 ≤ Xof n s := by
    by_contra hc
    push Not at hc
    nlinarith [hXnn, hX25]
  have hratio : σ / (X2 : ℝ) ≤ 1002 / 1000 := by
    rw [div_le_iff₀ hX2R]
    have hX2big : (500 : ℝ) ≤ (X2 : ℝ) := by
      linarith [hb.2, hσ3, ht220]
    linarith [hb.2, hX2big]
  have he0hi : Xof n s ^ 2 * (eps2 n (mkRoot s w h c1 c2) - 1) ≤ 1002 / 1000 * δ ^ 2 := by
    have h1 : Xof n s ^ 2 * (eps2 n (mkRoot s w h c1 c2) - 1) ≤
        Xof n s ^ 2 * ((s : ℝ) * δ ^ 2 / (X2 : ℝ)) :=
      mul_le_mul_of_nonneg_left he0up (sq_nonneg _)
    have h2 : Xof n s ^ 2 * ((s : ℝ) * δ ^ 2 / (X2 : ℝ)) = δ ^ 2 * (σ / (X2 : ℝ)) := by
      rw [hXsq]; field_simp <;> ring
    have h3 : δ ^ 2 * (σ / (X2 : ℝ)) ≤ δ ^ 2 * (1002 / 1000) :=
      mul_le_mul_of_nonneg_left hratio (sq_nonneg δ)
    linarith [h1, h2, h3]
  -- `μ_w`
  have hq0 : 0 < (mkRoot s w h c1 c2).F.q := by rw [hqN]; omega
  have hP := Phi_ge_K n s (2 * s + 1) hs1 (eps2 n (mkRoot s w h c1 c2)) he0nn
  push_cast at hP
  have hKe : (2 * (s : ℝ) + 1) * eps2 n (mkRoot s w h c1 c2) / (2 * (s : ℝ)) =
      eps2 n (mkRoot s w h c1 c2) + eps2 n (mkRoot s w h c1 c2) / (2 * (s : ℝ)) := by
    field_simp <;> ring
  have hes : eps2 n (mkRoot s w h c1 c2) / (2 * (s : ℝ)) ≤ eps2 n (mkRoot s w h c1 c2) / 2 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith [mul_nonneg he0nn (sub_nonneg.2 hs1R)]
  have hmu : muW n (mkRoot s w h c1 c2) =
      gwOf n (mkRoot s w h c1 c2) + Phi n (mkRoot s w h c1 c2).F.q (mkRoot s w h c1 c2).F.K
        (eps2 n (mkRoot s w h c1 c2)) := muW_eq n _ hq0
  rw [hqN, hKN] at hmu
  refine ⟨δ, hδ0, hδ1, he0nn, hX5, hgw, he0hi, ?_⟩
  have hXu : Xof n s = Real.sqrt (Real.sqrt ((s : ℝ) * n)) / (s : ℝ) := rfl
  rw [hmu, hgw, hXu]
  linarith [hP, hKe, hes, hδ1]

/-- The original narrow-range statement, as a corollary of `rootStart_data_wide`. -/
theorem rootStart_data (n s w h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10000)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ))) :
    ∃ δ : ℝ, 0 ≤ δ ∧ δ ≤ 1 ∧ 0 ≤ eps2 n (mkRoot s w h c1 c2) ∧
      5 ≤ Xof n (mkRoot s w h c1 c2).F.q ∧
      gwOf n (mkRoot s w h c1 c2) = eps2 n (mkRoot s w h c1 c2) - 1 - δ ∧
      Xof n (mkRoot s w h c1 c2).F.q ^ 2 * (eps2 n (mkRoot s w h c1 c2) - 1) ≤
        1002 / 1000 * δ ^ 2 ∧
      Xof n (mkRoot s w h c1 c2).F.q * Real.sqrt (eps2 n (mkRoot s w h c1 c2)) - 2 -
        eps2 n (mkRoot s w h c1 c2) / 2 ≤ muW n (mkRoot s w h c1 c2) := by
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  exact rootStart_data_wide n s w h c1 c2 Y5 X2 Y2 t hs1 ht (by linarith) ht3
    (by linarith) hX2 hX2pos hY2 hC1 hC2 hW

end Sladkey
end DirichletDivisor
