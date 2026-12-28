import DirichletDivisor.FsEntire
import DirichletDivisor.ChebCoeff

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial

/-! # Block polynomial approximation of the weight times the phase remainder (paper Lemma 7 / (10))

`blockF t = W(a(B + K t)) e(V(t))` with the complex weight
`W(z) = c z^{-3/4} F_{s,δ}(2L √z)` (principal branches) is holomorphic on the half-plane
`{t : Re (B + K t) > 0}`, which contains the Bernstein ellipse `E₂` when `8K ≤ B`.  Any sup bound
`M` on `E₂` then gives a polynomial approximant from `chebyshev_poly_approx`. -/

/-- The complex block weight. -/
noncomputable def Wc (c : ℂ) (δ s L : ℝ) (z : ℂ) : ℂ :=
  c * z ^ (-(3 / 4 : ℂ)) * FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ))

/-- The block function `t ↦ W(a(B+Kt)) e(V(t))`. -/
noncomputable def blockF (c : ℂ) (δ s L a B K : ℝ) (V : ℂ → ℂ) (t : ℂ) : ℂ :=
  Wc c δ s L (a * (B + K * t)) * Complex.exp (2 * Real.pi * Complex.I * V t)

/-- The open half-plane where `B + K t` has positive real part. -/
def blockU (B K : ℝ) : Set ℂ := {t | 0 < (B + K * t).re}

theorem isOpen_blockU (B K : ℝ) : IsOpen (blockU B K) :=
  isOpen_lt continuous_const (by fun_prop)

theorem filledE2_sub_blockU (B K : ℝ) (hK0 : 0 ≤ K) (hK : 8 * K ≤ B) (hB : 0 < B) :
    filledE2 ⊆ blockU B K := by
  rintro t ⟨z, h1, h2, rfl⟩
  have hz : z ≠ 0 := by
    intro h; rw [h] at h1; simp at h1; linarith
  have hinv : ‖z⁻¹‖ ≤ 2 := by
    rw [norm_inv]; calc (‖z‖)⁻¹ ≤ (1 / 2 : ℝ)⁻¹ := inv_anti₀ (by norm_num) h1
      _ = 2 := by norm_num
  have hsum : ‖z + z⁻¹‖ ≤ 4 := (norm_add_le _ _).trans (by linarith)
  have hre : -4 ≤ (z + z⁻¹).re := by
    have := Complex.abs_re_le_norm (z + z⁻¹)
    have := abs_le.1 this
    linarith [this.1]
  unfold blockU jouk01
  simp only [Set.mem_setOf_eq, Complex.add_re, Complex.mul_re, Complex.ofReal_re,
    Complex.ofReal_im, zero_mul, sub_zero]
  have : ((1 / 2 : ℂ).re + ((z + z⁻¹) / 4 : ℂ).re) = 1 / 2 + (z + z⁻¹).re / 4 := by
    simp [Complex.div_re]
  rw [this]
  nlinarith

theorem differentiableOn_blockF (c : ℂ) (δ s L a B K : ℝ) (V : ℂ → ℂ) (hV : Differentiable ℂ V)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (ha : 0 < a) :
    DifferentiableOn ℂ (blockF c δ s L a B K V) (blockU B K) := by
  intro t ht
  have hz : 0 < (a * (B + K * t) : ℂ).re := by
    have : (a * (B + K * t) : ℂ).re = a * (B + K * t).re := by simp
    rw [this]; exact mul_pos ha ht
  have hslit : (a * (B + K * t) : ℂ) ∈ Complex.slitPlane := Or.inl hz
  have hlin : DifferentiableAt ℂ (fun t : ℂ => (a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) t := by fun_prop
  have hp1 : DifferentiableAt ℂ (fun t : ℂ => ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (-(3 / 4 : ℂ))) t :=
    hlin.cpow (differentiableAt_const _) hslit
  have hp2 : DifferentiableAt ℂ (fun t : ℂ => ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ)) t :=
    hlin.cpow (differentiableAt_const _) hslit
  have hF : DifferentiableAt ℂ
      (fun t : ℂ => FsC δ s (2 * (L : ℂ) * ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ))) t :=
    (differentiable_FsC δ s hδ0 hδ1 hs).differentiableAt.comp t (hp2.const_mul _)
  have hE : DifferentiableAt ℂ (fun t : ℂ => Complex.exp (2 * Real.pi * Complex.I * V t)) t :=
    ((hV t).const_mul _).cexp
  have := ((hp1.const_mul c).mul hF).mul hE
  have hfun : blockF c δ s L a B K V = fun t : ℂ =>
      c * ((a * (B + K * t) : ℂ) ^ (-(3 / 4 : ℂ))) *
        FsC δ s (2 * (L : ℂ) * (a * (B + K * t) : ℂ) ^ (1 / 2 : ℂ)) *
        Complex.exp (2 * Real.pi * Complex.I * V t) := rfl
  rw [hfun]
  exact this.differentiableWithinAt

/-- **Block polynomial approximation.**  If `8K ≤ B` and `‖blockF‖ ≤ M` on `E₂`, there is a
polynomial `P` with `‖blockF(x) − P(x)‖ ≤ 2M 2^{-D}` on `[0,1]` and monomial coefficient norm
`≤ 3M(Λ/2)^D`. -/
theorem block_poly_approx (c : ℂ) (δ s L a B K : ℝ) (V : ℂ → ℂ) (hV : Differentiable ℂ V)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (ha : 0 < a) (hB : 0 < B) (hK0 : 0 ≤ K)
    (hK : 8 * K ≤ B) (M : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t ∈ filledE2, ‖blockF c δ s L a B K V t‖ ≤ M) (D : ℕ) :
    ∃ P : ℂ[X],
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        ‖blockF c δ s L a B K V (x : ℂ) - P.eval (x : ℂ)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ D) ∧
      ∀ n, l1 n P ≤ 3 * M * (lam / 2) ^ D :=
  chebyshev_poly_approx _ (blockU B K) (isOpen_blockU B K)
    (differentiableOn_blockF c δ s L a B K V hV hδ0 hδ1 hs ha)
    (filledE2_sub_blockU B K hK0 hK hB) M hM hM0 D

/-- Sup bound of the block function from three scalar facts at the point `t`:
`‖z‖ ≥ 1` (so `‖z^{-3/4}‖ ≤ 1`), `|Im √z| ≤ Y`, and `‖e(V t)‖ ≤ E`. -/
theorem norm_blockF_le (c : ℂ) (δ s L a B K : ℝ) (V : ℂ → ℂ) (t : ℂ)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hL : 0 ≤ L) (Y E : ℝ)
    (hz : 1 ≤ ‖(a : ℂ) * ((B : ℂ) + (K : ℂ) * t)‖)
    (hY : |(((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ)).im| ≤ Y)
    (hE : ‖Complex.exp (2 * Real.pi * Complex.I * V t)‖ ≤ E) :
    ‖blockF c δ s L a B K V t‖
      ≤ ‖c‖ * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * Y)) * E := by
  set z : ℂ := (a : ℂ) * ((B : ℂ) + (K : ℂ) * t) with hzdef
  have hz0 : z ≠ 0 := by
    intro h; rw [h] at hz; simp at hz; linarith
  have h1 : ‖z ^ (-(3 / 4 : ℂ))‖ ≤ 1 := by
    rw [Complex.norm_cpow_of_ne_zero hz0]
    have : (-(3 / 4 : ℂ)).im = 0 := by simp
    rw [this, mul_zero, Real.exp_zero, div_one]
    have hre : (-(3 / 4 : ℂ)).re = -(3 / 4) := by simp
    rw [hre]
    exact Real.rpow_le_one_of_one_le_of_nonpos hz (by norm_num)
  have h2 : ‖FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ))‖
      ≤ (3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * Y) := by
    refine (norm_FsC_le δ s _ hδ0 hδ1 hs).trans ?_
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
    have : (2 * (L : ℂ) * z ^ (1 / 2 : ℂ)).im = 2 * L * (z ^ (1 / 2 : ℂ)).im := by
      simp [Complex.mul_im]
    rw [this, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * L)]
    nlinarith [Real.pi_pos, mul_le_mul_of_nonneg_left hY (by positivity : (0 : ℝ) ≤ 2 * L)]
  have hfun : blockF c δ s L a B K V t = c * z ^ (-(3 / 4 : ℂ))
      * FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ)) * Complex.exp (2 * Real.pi * Complex.I * V t) :=
    rfl
  rw [hfun, norm_mul, norm_mul, norm_mul]
  have hc := norm_nonneg c
  have hF0 := norm_nonneg (FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ)))
  calc ‖c‖ * ‖z ^ (-(3 / 4 : ℂ))‖ * ‖FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ))‖
        * ‖Complex.exp (2 * Real.pi * Complex.I * V t)‖
      ≤ ‖c‖ * 1 * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * Y)) * E := by
        refine mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left h1 hc) h2 hF0
          (by positivity)) hE (norm_nonneg _) (by positivity)
    _ = _ := by ring

end DirichletDivisor
