import DirichletDivisor.BlockOracle
import DirichletDivisor.DualFourier

set_option linter.style.whitespace false

namespace DirichletDivisor

open Complex

/-- On real frequencies and `0 ≤ δ ≤ 1/2`, the complex transform `FsC` is the real `Fs`. -/
theorem FsC_ofReal (δ s ξ : ℝ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) :
    FsC δ s (ξ : ℂ) = Fs s δ ξ := by
  unfold FsC Fs
  refine intervalIntegral.integral_congr fun u hu => ?_
  rw [Set.uIcc_of_le (by norm_num : (-1 : ℝ) ≤ 1)] at hu
  have hb : 0 ≤ 1 + δ * u := by
    nlinarith [mul_nonneg hδ0 (show 0 ≤ u + 1 by linarith [hu.1])]
  unfold Fint
  have e1 : (1 + (δ : ℂ) * (u : ℂ)) = ((1 + δ * u : ℝ) : ℂ) := by push_cast; ring
  have e2 : (1 + (δ : ℂ) * (u : ℂ)) ^ (s : ℂ) = (((1 + δ * u) ^ s : ℝ) : ℂ) := by
    rw [e1, Complex.ofReal_cpow hb]
  rw [e2]
  push_cast
  ring_nf

/-- The two Hankel coefficients, with the phase offset `e^{-5πi/4}` absorbed. -/
noncomputable def hankC1 (s : ℝ) : ℂ :=
  ((1 / (2 * Real.sqrt 2 * Real.pi ^ 2) * (Real.sqrt s) ^ 3 : ℝ) : ℂ) *
    Complex.exp (-(5 * Real.pi / 4 : ℝ) * Complex.I)

noncomputable def hankC2 (s : ℝ) : ℂ :=
  Complex.I * (((15 / (64 * Real.sqrt 2 * Real.pi ^ 3) * Real.sqrt s : ℝ)) : ℂ) *
    Complex.exp (-(5 * Real.pi / 4 : ℝ) * Complex.I)

/-- `Wc` at a positive real point is `c · z^{-γ} · Fs`. -/
theorem Wc_ofReal (c : ℂ) (γ δ s L z : ℝ) (hz : 0 ≤ z) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) :
    Wc c γ δ s L (z : ℂ) = c * ((z ^ (-γ) : ℝ) : ℂ) * Fs s δ (2 * L * Real.sqrt z) := by
  unfold Wc
  have h1 : (z : ℂ) ^ (-(γ : ℂ)) = ((z ^ (-γ) : ℝ) : ℂ) := by
    rw [Complex.ofReal_cpow hz]; push_cast; rfl
  have h2 : (z : ℂ) ^ (1 / 2 : ℂ) = ((Real.sqrt z : ℝ) : ℂ) := by
    rw [Real.sqrt_eq_rpow, Complex.ofReal_cpow hz]; push_cast; rfl
  rw [h1, h2]
  have h3 : 2 * (L : ℂ) * ((Real.sqrt z : ℝ) : ℂ) = ((2 * L * Real.sqrt z : ℝ) : ℂ) := by push_cast; ring
  rw [h3, FsC_ofReal _ _ _ hδ0 hδ1]

/-- **The Hankel pair as two block-weight terms.**  For `m ≥ 1` the dual term
`K₁ Im(e^{iθ} F_{3/2}) + K₂ Re(e^{iθ} F_{1/2})` is the imaginary part of a sum of two
`Wc`-weights (exponents `γ = 5/4`, `7/4`) times the common phase `e(2 s √m)`. -/
theorem hankel_pair_eq (s δ L : ℝ) (m : ℕ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (θ : ℝ)
    (hθ : θ = 4 * Real.pi * Real.sqrt (m : ℝ) * s - 5 * Real.pi / 4) :
    dualK1 s m * (Complex.exp ((θ : ℂ) * Complex.I) * Fs (3 / 2) δ (2 * L * Real.sqrt m)).im
      + dualK2 s m * (Complex.exp ((θ : ℂ) * Complex.I) * Fs (1 / 2) δ (2 * L * Real.sqrt m)).re
    = (Wc (hankC1 s) (5 / 4) δ (3 / 2) L (m : ℂ) *
          Complex.exp (2 * Real.pi * Complex.I * ((2 * s * Real.sqrt m : ℝ) : ℂ))
        + Wc (hankC2 s) (7 / 4) δ (1 / 2) L (m : ℂ) *
          Complex.exp (2 * Real.pi * Complex.I * ((2 * s * Real.sqrt m : ℝ) : ℂ))).im := by
  have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  rw [← Complex.ofReal_natCast m, Wc_ofReal _ _ _ _ _ _ hm0 hδ0 hδ1, Wc_ofReal _ _ _ _ _ _ hm0 hδ0 hδ1]
  have hexp : Complex.exp ((θ : ℂ) * Complex.I)
      = Complex.exp (2 * Real.pi * Complex.I * ((2 * s * Real.sqrt m : ℝ) : ℂ))
        * Complex.exp (-(5 * Real.pi / 4 : ℝ) * Complex.I) := by
    rw [← Complex.exp_add, hθ]; congr 1; push_cast; ring
  have e1 : ((Real.sqrt (Real.sqrt (m : ℝ))) ^ 5)⁻¹ = (m : ℝ) ^ (-(5 / 4 : ℝ)) := by
    rw [pow_sqrt_sqrt _ hm0, ← Real.rpow_neg hm0]; norm_num
  have e2 : ((Real.sqrt (Real.sqrt (m : ℝ))) ^ 7)⁻¹ = (m : ℝ) ^ (-(7 / 4 : ℝ)) := by
    rw [pow_sqrt_sqrt _ hm0, ← Real.rpow_neg hm0]; norm_num
  unfold dualK1 dualK2 hankC1 hankC2
  rw [e1, e2, hexp]
  set Z := Complex.exp (2 * Real.pi * Complex.I * ((2 * s * Real.sqrt m : ℝ) : ℂ))
  set E := Complex.exp (-(5 * Real.pi / 4 : ℝ) * Complex.I)
  set F1 := Fs (3 / 2) δ (2 * L * Real.sqrt m)
  set F2 := Fs (1 / 2) δ (2 * L * Real.sqrt m)
  set k1 : ℝ := 1 / (2 * Real.sqrt 2 * Real.pi ^ 2) * (Real.sqrt s) ^ 3
  set k2 : ℝ := 15 / (64 * Real.sqrt 2 * Real.pi ^ 3) * Real.sqrt s
  set p1 : ℝ := (m : ℝ) ^ (-(5 / 4 : ℝ))
  set p2 : ℝ := (m : ℝ) ^ (-(7 / 4 : ℝ))
  have l1 : (((k1 : ℝ) : ℂ) * E * ((p1 : ℝ) : ℂ) * F1 * Z
        + Complex.I * ((k2 : ℝ) : ℂ) * E * ((p2 : ℝ) : ℂ) * F2 * Z)
      = ((k1 * p1 : ℝ) : ℂ) * (Z * E * F1) + Complex.I * (((k2 * p2 : ℝ)) : ℂ) * (Z * E * F2) := by
    push_cast; ring
  have i2 : (Complex.I * (((k2 * p2 : ℝ)) : ℂ) * (Z * E * F2)).im = (k2 * p2) * (Z * E * F2).re := by
    rw [mul_assoc, Complex.I_mul_im, Complex.re_ofReal_mul]
  rw [l1, Complex.add_im, Complex.im_ofReal_mul, i2]
  simp only [k1, k2]
  ring

/-- Value of the Hankel pair on one block, from the two moment-table evaluations
(`γ = 5/4`, `7/4` share the same phase coefficients `q`). -/
noncomputable def hankBlockVal (P1 P2 : Polynomial ℂ) (D Kn : ℕ) (q : ℕ → ℤ) : ℝ :=
  ((∑ r ∈ Finset.range (D + 1), P1.coeff r * momT Kn 4 r q)
    + (∑ r ∈ Finset.range (D + 1), P2.coeff r * momT Kn 4 r q)).im

/-- **Block error for the Hankel pair**: two polynomial approximants of sup error `ε` give the
block's dual contribution within `2 K ε`. -/
theorem hankel_block_approx (s δ L a B A ε : ℝ) (Kn : ℕ) (hK : 0 < Kn) (q : ℕ → ℤ)
    (P1 P2 : Polynomial ℂ) (D : ℕ) (hD1 : P1.natDegree ≤ D) (hD2 : P2.natDegree ≤ D)
    (hP1 : ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
      ‖blockF (hankC1 s) (5 / 4) δ (3 / 2) L a B (Kn : ℝ) (phaseV A ((Kn : ℝ) / B) q) (x : ℂ)
        - P1.eval (x : ℂ)‖ ≤ ε)
    (hP2 : ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
      ‖blockF (hankC2 s) (7 / 4) δ (1 / 2) L a B (Kn : ℝ) (phaseV A ((Kn : ℝ) / B) q) (x : ℂ)
        - P2.eval (x : ℂ)‖ ≤ ε) :
    |(blockSum (hankC1 s) (5 / 4) δ (3 / 2) L a B A Kn
        + blockSum (hankC2 s) (7 / 4) δ (1 / 2) L a B A Kn).im - hankBlockVal P1 P2 D Kn q|
      ≤ 2 * (Kn * ε) := by
  have h1 := blockSum_approx (hankC1 s) (5 / 4) δ (3 / 2) L a B A Kn hK q P1 D hD1 ε hP1
  have h2 := blockSum_approx (hankC2 s) (7 / 4) δ (1 / 2) L a B A Kn hK q P2 D hD2 ε hP2
  unfold hankBlockVal
  rw [← Complex.sub_im]
  refine (Complex.abs_im_le_norm _).trans ?_
  have : blockSum (hankC1 s) (5 / 4) δ (3 / 2) L a B A Kn
        + blockSum (hankC2 s) (7 / 4) δ (1 / 2) L a B A Kn
        - ((∑ r ∈ Finset.range (D + 1), P1.coeff r * momT Kn 4 r q)
          + (∑ r ∈ Finset.range (D + 1), P2.coeff r * momT Kn 4 r q))
      = (blockSum (hankC1 s) (5 / 4) δ (3 / 2) L a B A Kn
          - ∑ r ∈ Finset.range (D + 1), P1.coeff r * momT Kn 4 r q)
        + (blockSum (hankC2 s) (7 / 4) δ (1 / 2) L a B A Kn
          - ∑ r ∈ Finset.range (D + 1), P2.coeff r * momT Kn 4 r q) := by ring
  rw [this]
  calc _ ≤ _ := norm_add_le _ _
    _ ≤ Kn * ε + Kn * ε := add_le_add h1 h2
    _ = 2 * (Kn * ε) := by ring

/-- **Aggregate block error `Eb`**: over any family of blocks, the total deviation of the table
values from the exact dual sum is at most `∑ 2 K_j ε_j`. -/
theorem hankel_blocks_total {ι : Type*} (S : Finset ι) (ex bo : ι → ℝ) (Kn : ι → ℕ) (ε : ι → ℝ)
    (h : ∀ i ∈ S, |ex i - bo i| ≤ 2 * ((Kn i : ℝ) * ε i)) :
    |∑ i ∈ S, ex i - ∑ i ∈ S, bo i| ≤ ∑ i ∈ S, 2 * ((Kn i : ℝ) * ε i) := by
  rw [← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum h)

end DirichletDivisor
