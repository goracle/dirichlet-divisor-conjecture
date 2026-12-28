import DirichletDivisor.BlockPhase
import DirichletDivisor.ChebDegree
import DirichletDivisor.DyadicRound

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial Finset

theorem differentiableOn_phaseV (A B K : ℝ) (q : ℕ → ℤ) (hB : 0 < B) :
    DifferentiableOn ℂ (phaseV A (K / B) q) (blockU B K) := by
  intro t ht
  have hre : 0 < (1 + ((K / B : ℝ) : ℂ) * t).re := by
    have : (1 + ((K / B : ℝ) : ℂ) * t).re = (B + K * t).re / B := by
      simp [Complex.add_re, Complex.mul_re]; field_simp
    rw [this]; exact div_pos ht hB
  have h1 : DifferentiableAt ℂ (fun t : ℂ => (1 + ((K / B : ℝ) : ℂ) * t) ^ (1 / 2 : ℂ)) t :=
    (by fun_prop : DifferentiableAt ℂ (fun t : ℂ => 1 + ((K / B : ℝ) : ℂ) * t) t).cpow
      (differentiableAt_const _) (Or.inl hre)
  have h2 : DifferentiableAt ℂ (fun t : ℂ => ∑ j ∈ range 5, (q j : ℂ) * t ^ j) t := by fun_prop
  exact ((h1.const_mul _).sub h2).differentiableWithinAt

/-- **Paper Lemma 7 / eq. (10).**  Under `8K ≤ B`, `2 ≤ aB`, rounded first five phase
coefficients and tail scale `A ρ^5 ≤ 1` (`ρ = K/B`), the block function
`W(a(B+Kt)) e(V(t))` is within `2M 2^{-D} + (D+1) 2^{-q'}` on `[0,1]` of a polynomial of degree
`≤ D` with coefficients in `2^{-q'}(ℤ+iℤ)` and `ℓ¹` norm `≤ 3M(Λ/2)^D + (D+1)2^{-q'}`,
where `M = ‖c‖ (3/2)^s e^{4πLY} e^{64π}`, `Y = 3aK/(16√(aB/2))`. -/
theorem block_lemma7 (c : ℂ) (γ δ s L a B K A : ℝ) (q : ℕ → ℤ)
    (hγ : 0 ≤ γ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hL : 0 ≤ L) (ha : 0 < a) (hB : 0 < B)
    (hK0 : 0 ≤ K) (hK : 8 * K ≤ B) (haB : 2 ≤ a * B) (hA : 0 ≤ A)
    (hq : ∀ j < 5, ‖(A : ℂ) * Ring.choose (1 / 2 : ℂ) j * ((K / B : ℝ) : ℂ) ^ j - q j‖ ≤ 1 / 2)
    (hAρ : A * (K / B) ^ 5 ≤ 1) (D q' : ℕ) :
    let M : ℝ := ‖c‖ * ((3 / 2 : ℝ) ^ s * Real.exp (4 * Real.pi * L * (3 * a * K / (16 * Real.sqrt (a * B / 2)))))
          * Real.exp (2 * Real.pi * 32)
    ∃ P' : ℂ[X], P'.natDegree ≤ D ∧ (∀ i, ∃ u v : ℤ, P'.coeff i = (((u : ℝ) / 2 ^ q' : ℝ) : ℂ) + (((v : ℝ) / 2 ^ q' : ℝ) : ℂ) * Complex.I) ∧
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        ‖blockF c γ δ s L a B K (phaseV A (K / B) q) (x : ℂ) - P'.eval (x : ℂ)‖
          ≤ 2 * M * (1 / 2 : ℝ) ^ D + (D + 1) * (1 / 2 : ℝ) ^ q') ∧
      ∑ i ∈ range (D + 1), ‖P'.coeff i‖ ≤ 3 * M * (lam / 2) ^ D + (D + 1) * (1 / 2 : ℝ) ^ q' := by
  intro M
  have hρ0 : 0 ≤ K / B := div_nonneg hK0 hB.le
  have hρ : K / B ≤ 1 / 8 := by rw [div_le_iff₀ hB]; linarith
  have hV : ∀ t ∈ filledE2, ‖phaseV A (K / B) q t‖ ≤ 32 := fun t ht => by
    obtain ⟨h1, h2, h3⟩ := filledE2_bounds ht
    refine norm_phaseV_le A (K / B) q t hA hρ0 hρ ?_ hq hAρ
    refine (Complex.norm_le_abs_re_add_abs_im t).trans ?_
    have : |t.re| ≤ 9 / 8 := abs_le.2 ⟨by linarith, h2⟩
    linarith
  have hM : ∀ t ∈ filledE2, ‖blockF c γ δ s L a B K (phaseV A (K / B) q) t‖ ≤ M :=
    blockF_bound_E2 c γ δ s L a B K _ 32 hγ hδ0 hδ1 hs hL ha hB hK0 hK haB hV
  have hM0 : 0 ≤ M := by positivity
  obtain ⟨P, hdeg, herr, hl1⟩ := chebyshev_poly_approx_deg _ (blockU B K) (isOpen_blockU B K)
    (differentiableOn_blockF c γ δ s L a B K _ (differentiableOn_phaseV A B K q hB) hδ0 hδ1 hs ha)
    (filledE2_sub_blockU B K hK0 hK hB) M hM hM0 D
  obtain ⟨P', hc, hev, hl⟩ := exists_dyadic_poly P (D + 1) q' (by omega)
  refine ⟨P', ?_, ?_, ?_, ?_⟩
  · rw [natDegree_le_iff_coeff_eq_zero]
    intro i hi
    rw [hc, coeff_eq_zero_of_natDegree_lt (by omega), dyadicRound_zero]
  · intro i
    rw [hc]
    refine ⟨round ((P.coeff i).re * 2 ^ q'), round ((P.coeff i).im * 2 ^ q'), ?_⟩
    apply Complex.ext
    · simp only [dyadicRound, Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re,
        Complex.ofReal_im, Complex.I_im]; ring
    · simp only [dyadicRound, Complex.add_im, Complex.ofReal_im, Complex.mul_im, Complex.I_re,
        Complex.ofReal_re, Complex.I_im]; ring
  · intro x h0 h1
    have := hev x h0 h1
    calc _ = ‖(blockF c γ δ s L a B K (phaseV A (K / B) q) (x : ℂ) - P.eval (x : ℂ))
            + (P.eval (x : ℂ) - P'.eval (x : ℂ))‖ := by ring_nf
      _ ≤ _ := (norm_add_le _ _).trans (add_le_add (herr x h0 h1) (by simpa using this))
  · have := hl1 (D + 1)
    unfold l1 at this
    push_cast at hl
    linarith

end DirichletDivisor
