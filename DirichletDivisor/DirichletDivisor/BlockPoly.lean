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
noncomputable def Wc (c : ℂ) (γ δ s L : ℝ) (z : ℂ) : ℂ :=
  c * z ^ (-(γ : ℂ)) * FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ))

/-- The block function `t ↦ W(a(B+Kt)) e(V(t))`. -/
noncomputable def blockF (c : ℂ) (γ δ s L a B K : ℝ) (V : ℂ → ℂ) (t : ℂ) : ℂ :=
  Wc c γ δ s L (a * (B + K * t)) * Complex.exp (2 * Real.pi * Complex.I * V t)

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

theorem differentiableOn_blockF (c : ℂ) (γ δ s L a B K : ℝ) (V : ℂ → ℂ) (hV : DifferentiableOn ℂ V (blockU B K))
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (ha : 0 < a) :
    DifferentiableOn ℂ (blockF c γ δ s L a B K V) (blockU B K) := by
  intro t ht
  have hz : 0 < (a * (B + K * t) : ℂ).re := by
    have : (a * (B + K * t) : ℂ).re = a * (B + K * t).re := by simp
    rw [this]; exact mul_pos ha ht
  have hslit : (a * (B + K * t) : ℂ) ∈ Complex.slitPlane := Or.inl hz
  have hlin : DifferentiableAt ℂ (fun t : ℂ => (a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) t := by fun_prop
  have hp1 : DifferentiableAt ℂ (fun t : ℂ => ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (-(γ : ℂ))) t :=
    hlin.cpow (differentiableAt_const _) hslit
  have hp2 : DifferentiableAt ℂ (fun t : ℂ => ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ)) t :=
    hlin.cpow (differentiableAt_const _) hslit
  have hF : DifferentiableAt ℂ
      (fun t : ℂ => FsC δ s (2 * (L : ℂ) * ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ))) t :=
    (differentiable_FsC δ s hδ0 hδ1 hs).differentiableAt.comp t (hp2.const_mul _)
  have hE : DifferentiableAt ℂ (fun t : ℂ => Complex.exp (2 * Real.pi * Complex.I * V t)) t :=
    ((hV.differentiableAt ((isOpen_blockU B K).mem_nhds ht)).const_mul _).cexp
  have := ((hp1.const_mul c).mul hF).mul hE
  have hfun : blockF c γ δ s L a B K V = fun t : ℂ =>
      c * ((a * (B + K * t) : ℂ) ^ (-(γ : ℂ))) *
        FsC δ s (2 * (L : ℂ) * (a * (B + K * t) : ℂ) ^ (1 / 2 : ℂ)) *
        Complex.exp (2 * Real.pi * Complex.I * V t) := rfl
  rw [hfun]
  exact this.differentiableWithinAt

/-- **Block polynomial approximation.**  If `8K ≤ B` and `‖blockF‖ ≤ M` on `E₂`, there is a
polynomial `P` with `‖blockF(x) − P(x)‖ ≤ 2M 2^{-D}` on `[0,1]` and monomial coefficient norm
`≤ 3M(Λ/2)^D`. -/
theorem block_poly_approx (c : ℂ) (γ δ s L a B K : ℝ) (V : ℂ → ℂ) (hV : DifferentiableOn ℂ V (blockU B K))
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (ha : 0 < a) (hB : 0 < B) (hK0 : 0 ≤ K)
    (hK : 8 * K ≤ B) (M : ℝ) (hM0 : 0 ≤ M)
    (hM : ∀ t ∈ filledE2, ‖blockF c γ δ s L a B K V t‖ ≤ M) (D : ℕ) :
    ∃ P : ℂ[X],
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        ‖blockF c γ δ s L a B K V (x : ℂ) - P.eval (x : ℂ)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ D) ∧
      ∀ n, l1 n P ≤ 3 * M * (lam / 2) ^ D :=
  chebyshev_poly_approx _ (blockU B K) (isOpen_blockU B K)
    (differentiableOn_blockF c γ δ s L a B K V hV hδ0 hδ1 hs ha)
    (filledE2_sub_blockU B K hK0 hK hB) M hM hM0 D

/-- Sup bound of the block function from three scalar facts at the point `t`:
`‖z‖ ≥ 1` (so `‖z^{-3/4}‖ ≤ 1`), `|Im √z| ≤ Y`, and `‖e(V t)‖ ≤ E`. -/
theorem norm_blockF_le (c : ℂ) (γ δ s L a B K : ℝ) (V : ℂ → ℂ) (t : ℂ)
    (hγ : 0 ≤ γ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hL : 0 ≤ L) (Y E : ℝ)
    (hz : 1 ≤ ‖(a : ℂ) * ((B : ℂ) + (K : ℂ) * t)‖)
    (hY : |(((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ)).im| ≤ Y)
    (hE : ‖Complex.exp (2 * Real.pi * Complex.I * V t)‖ ≤ E) :
    ‖blockF c γ δ s L a B K V t‖
      ≤ ‖c‖ * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * Y)) * E := by
  set z : ℂ := (a : ℂ) * ((B : ℂ) + (K : ℂ) * t) with hzdef
  have hz0 : z ≠ 0 := by
    intro h; rw [h] at hz; simp at hz; linarith
  have h1 : ‖z ^ (-(γ : ℂ))‖ ≤ 1 := by
    rw [Complex.norm_cpow_of_ne_zero hz0]
    have : (-(γ : ℂ)).im = 0 := by simp
    rw [this, mul_zero, Real.exp_zero, div_one]
    have hre : (-(γ : ℂ)).re = -γ := by simp
    rw [hre]
    exact Real.rpow_le_one_of_one_le_of_nonpos hz (by linarith)
  have h2 : ‖FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ))‖
      ≤ (3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * Y) := by
    refine (norm_FsC_le δ s _ hδ0 hδ1 hs).trans ?_
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
    have : (2 * (L : ℂ) * z ^ (1 / 2 : ℂ)).im = 2 * L * (z ^ (1 / 2 : ℂ)).im := by
      simp [Complex.mul_im]
    rw [this, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * L)]
    nlinarith [Real.pi_pos, mul_le_mul_of_nonneg_left hY (by positivity : (0 : ℝ) ≤ 2 * L)]
  have hfun : blockF c γ δ s L a B K V t = c * z ^ (-(γ : ℂ))
      * FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ)) * Complex.exp (2 * Real.pi * Complex.I * V t) :=
    rfl
  rw [hfun, norm_mul, norm_mul, norm_mul]
  have hc := norm_nonneg c
  have hF0 := norm_nonneg (FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ)))
  calc ‖c‖ * ‖z ^ (-(γ : ℂ))‖ * ‖FsC δ s (2 * (L : ℂ) * z ^ (1 / 2 : ℂ))‖
        * ‖Complex.exp (2 * Real.pi * Complex.I * V t)‖
      ≤ ‖c‖ * 1 * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * Y)) * E := by
        refine mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left h1 hc) h2 hF0
          (by positivity)) hE (norm_nonneg _) (by positivity)
    _ = _ := by ring

/-- If `w² = z` and `Re z > 0` then `|Im w| ≤ |Im z| / (2 √(Re z))`. -/
theorem abs_im_sqrt_le (w z : ℂ) (hw : w ^ 2 = z) (hz : 0 < z.re) :
    |w.im| ≤ |z.im| / (2 * Real.sqrt z.re) := by
  have hre : w.re ^ 2 - w.im ^ 2 = z.re := by
    have := congrArg Complex.re hw; simpa [pow_two, Complex.mul_re] using this
  have him : 2 * w.re * w.im = z.im := by
    have := congrArg Complex.im hw; simp [pow_two, Complex.mul_im] at this; linarith
  have hx : Real.sqrt z.re ≤ |w.re| := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg w.im])
  have hs : 0 < Real.sqrt z.re := Real.sqrt_pos.2 hz
  rw [le_div_iff₀ (by positivity)]
  calc |w.im| * (2 * Real.sqrt z.re) ≤ |w.im| * (2 * |w.re|) :=
        mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
    _ = |z.im| := by rw [← him, abs_mul, abs_mul]; simp; ring

/-- **Scalar facts on `E₂` discharged.**  For `8K ≤ B`, `2 ≤ aB` and `‖V‖ ≤ Vm` on `E₂`,
`‖blockF‖ ≤ ‖c‖ (3/2)^s e^{4πLY} e^{2π Vm}` on `E₂`, with `Y = 3aK / (16 √(aB/2))`. -/
theorem blockF_bound_E2 (c : ℂ) (γ δ s L a B K : ℝ) (V : ℂ → ℂ) (Vm : ℝ)
    (hγ : 0 ≤ γ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hL : 0 ≤ L) (ha : 0 < a) (hB : 0 < B)
    (hK0 : 0 ≤ K) (hK : 8 * K ≤ B) (haB : 2 ≤ a * B)
    (hV : ∀ t ∈ filledE2, ‖V t‖ ≤ Vm) :
    ∀ t ∈ filledE2, ‖blockF c γ δ s L a B K V t‖
      ≤ ‖c‖ * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * (3 * a * K / (16 * Real.sqrt (a * B / 2)))))
          * Real.exp (2 * Real.pi * Vm) := by
  intro t ht
  obtain ⟨hr1, hr2, hi⟩ := filledE2_bounds ht
  have hzre : a * B / 2 ≤ ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).re := by
    have : ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).re = a * (B + K * t.re) := by simp
    rw [this]
    have h1 : B / 2 ≤ B + K * t.re := by nlinarith [mul_le_mul_of_nonneg_left hr1 hK0]
    nlinarith [mul_le_mul_of_nonneg_left h1 ha.le]
  have hzim : |((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).im| ≤ 3 * a * K / 8 := by
    have : ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).im = a * K * t.im := by simp; ring
    rw [this, abs_mul, abs_of_nonneg (by positivity : 0 ≤ a * K)]
    nlinarith [mul_nonneg ha.le hK0]
  have hpos : 0 < a * B / 2 := by positivity
  have hzpos : 0 < ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).re := lt_of_lt_of_le hpos hzre
  refine norm_blockF_le c γ δ s L a B K V t hγ hδ0 hδ1 hs hL _ _ ?_ ?_ ?_
  · exact le_trans (by linarith) ((Complex.re_le_norm _).trans' hzre |>.trans' le_rfl)
  · have hw : (((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) ^ (1 / 2 : ℂ)) ^ 2
        = (a : ℂ) * ((B : ℂ) + (K : ℂ) * t) := by
      have := Complex.cpow_nat_inv_pow ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)) (n := 2) (by norm_num)
      simpa [one_div] using this
    refine (abs_im_sqrt_le _ _ hw hzpos).trans ?_
    have hsq : Real.sqrt (a * B / 2) ≤ Real.sqrt ((a * (B + K * t.re))) := by
      apply Real.sqrt_le_sqrt
      have : ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).re = a * (B + K * t.re) := by simp
      linarith
    have hsq' : Real.sqrt (a * B / 2) ≤
        Real.sqrt (((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).re) :=
      Real.sqrt_le_sqrt hzre
    have hsp : 0 < Real.sqrt (a * B / 2) := Real.sqrt_pos.2 hpos
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [abs_nonneg ((a : ℂ) * ((B : ℂ) + (K : ℂ) * t)).im]
  · have h := hV t ht
    rw [Complex.norm_exp]
    refine Real.exp_le_exp.2 ?_
    have : (2 * Real.pi * Complex.I * V t).re = -(2 * Real.pi) * (V t).im := by
      simp [Complex.mul_re, Complex.mul_im]
    rw [this]
    nlinarith [Real.pi_pos, Complex.abs_im_le_norm (V t), neg_abs_le (V t).im]

end DirichletDivisor
