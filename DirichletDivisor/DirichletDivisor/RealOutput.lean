import DirichletDivisor.DualFinal

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-! ## Removing the "exact real" quantities from `idealAhat`

`idealAhat s L K dual = (∫ η·P) + corrSum s L K - dual` treats the smooth main integral and
the local correction sum as exact reals.  The algorithm only has numerical values `Jhat`,
`Chat` for them.  Trick: shifting the dual approximation by the two numerical errors turns
`idealAhat` into `Jhat + Chat - dual` on the nose, so the existing theorems apply with the
dual error budget enlarged by `EJ + EC`. -/

theorem idealAhat_shift (s L : ℝ) (K : ℕ) (dual Jhat Chat : ℝ) :
    idealAhat s L K
        (dual + ((∫ u in (-1 : ℝ)..1, eta u * voronoiP ((s + L * u) ^ 2)) - Jhat)
          + (corrSum s L K - Chat))
      = Jhat + Chat - dual := by
  unfold idealAhat
  ring

/-- Generic version: any dual approximation, numerical main integral and correction sum. -/
theorem hoyingSum_eq_round_real (ci : CitedInputs) (n : ℕ)
    (H sigh ε Edual dualApprox Jhat Chat EJ EC Enon : ℝ)
    (hN : 2 ^ 65536 ≤ n + 1)
    (hH0 : 0 ≤ H) (hHN : H ≤ (n : ℝ) + 1)
    (hsig0 : 0 ≤ sigh) (hsig1 : sigh ≤ 1)
    (hsigε : |etaVar - sigh| ≤ ε)
    (hdual : |dualApprox - ∫ u in (-1 : ℝ)..1,
      eta u * dualMain ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)| ≤ Edual)
    (hJ : |Jhat - ∫ u in (-1 : ℝ)..1,
      eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)| ≤ EJ)
    (hC : |Chat - corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh)| ≤ EC)
    (hE : Edual + EJ + EC + H ^ 2 * ε * (1 + Real.log (2 * ((n : ℝ) + 1))) / 8 ≤ Enon)
    (hn : Enon ≤ (2 : ℝ) ^ 60 * (((n : ℝ) + 1) ^ 4)⁻¹) :
    (hoyingSum n : ℤ) = round (Jhat + Chat - dualApprox) := by
  obtain ⟨hd1, hd2⟩ := abs_le.mp hdual
  obtain ⟨hJ1, hJ2⟩ := abs_le.mp hJ
  obtain ⟨hC1, hC2⟩ := abs_le.mp hC
  have hdual' : |(dualApprox
        + ((∫ u in (-1 : ℝ)..1,
              eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)) - Jhat)
        + (corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh) - Chat))
      - ∫ u in (-1 : ℝ)..1,
          eta u * dualMain ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)|
      ≤ Edual + EJ + EC := by
    rw [abs_le]
    constructor <;> linarith
  have key := hoyingSum_eq_round_ideal' ci n H sigh ε (Edual + EJ + EC)
    (dualApprox
        + ((∫ u in (-1 : ℝ)..1,
              eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)) - Jhat)
        + (corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh) - Chat))
    Enon hN hH0 hHN hsig0 hsig1 hsigε hdual' (by linarith) hn
  rw [idealAhat_shift] at key
  exact key
  
/-- Oracle version: the dual sum comes from a `DualOracle`, and the main integral and the
correction sum are only known numerically (`Jhat`, `Chat`, with total error at most
`2^58 N^{-4}`). -/
theorem hoyingSum_eq_round_oracle_real (ci : CitedInputs) (n : ℕ) (H sigh ε Jhat Chat EJ EC : ℝ)
    (M : ℕ)
    (hH : H = ((n : ℝ) + 1) ^ (9 / 28 : ℝ))
    (hN : 2 ^ 65536 ≤ n + 1)
    (hsig0 : 0 ≤ sigh) (hsig1 : sigh ≤ 1)
    (hsigε : |etaVar - sigh| ≤ ε)
    (hM1 : tailM0 ((n : ℝ) + 1) ≤ (M : ℝ)) (hM2 : (M : ℝ) ≤ tailM0 ((n : ℝ) + 1) + 1)
    (O : DualOracle (parS (n + 1) H sigh) (parL (n + 1) H) M)
    (hεsum : ∑ j ∈ Finset.range M, O.err j ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hσbud : H ^ 2 * ε * (1 + Real.log (2 * ((n : ℝ) + 1))) / 8
      ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hJ : |Jhat - ∫ u in (-1 : ℝ)..1,
      eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)| ≤ EJ)
    (hC : |Chat - corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh)| ≤ EC)
    (hJC : EJ + EC ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹) :
    (hoyingSum n : ℤ) = round (Jhat + Chat - ∑ j ∈ Finset.range M, O.comp j) := by
  have hN' : (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 := by exact_mod_cast hN
  have hN2 : (2 : ℝ) ≤ (n : ℝ) + 1 := le_trans two_le_two_pow_65536 hN'
  have hN1 : (1 : ℝ) ≤ (n : ℝ) + 1 := le_trans (by norm_num) hN2
  have hN0 : (0 : ℝ) < (n : ℝ) + 1 := lt_of_lt_of_le one_pos hN1
  have hH0 : 0 ≤ H := by rw [hH]; exact Real.rpow_nonneg hN0.le _
  have hHN : H ≤ (n : ℝ) + 1 := by
    rw [hH]
    calc ((n : ℝ) + 1) ^ (9 / 28 : ℝ) ≤ ((n : ℝ) + 1) ^ (1 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le hN1 (by norm_num)
      _ = (n : ℝ) + 1 := Real.rpow_one _
  have hNpos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hHN' : H ≤ ((n + 1 : ℕ) : ℝ) := by push_cast; exact hHN
  have hs := parS_sq (n + 1) H sigh hNpos hH0 hHN' hsig0 hsig1
  push_cast at hs
  rw [parL_eq_tailL n H hH] at hs
  obtain ⟨hs_pos, hsN, hLs, hδ⟩ := tail_side_conditions ((n : ℝ) + 1)
    (parS (n + 1) H sigh) sigh hN2 hsig0 hsig1 (Real.sqrt_nonneg _) hs
  have hdual := hdual_of_oracle ((n : ℝ) + 1) (parS (n + 1) H sigh) (parL (n + 1) H) M hN'
    hM1 hM2 hs_pos hsN (parL_eq_tailL n H hH) hLs hδ O
  have hq : 0 ≤ (((n : ℝ) + 1) ^ 4)⁻¹ := by positivity
  have h6 := rpow_neg_six_le ((n : ℝ) + 1) hN1
  refine hoyingSum_eq_round_real ci n H sigh ε
    (((n : ℝ) + 1) ^ (-6 : ℝ) + ∑ j ∈ Finset.range M, O.err j)
    (∑ j ∈ Finset.range M, O.comp j) Jhat Chat EJ EC
    (2 ^ 60 * (((n : ℝ) + 1) ^ 4)⁻¹)
    hN hH0 hHN hsig0 hsig1 hsigε hdual hJ hC ?_ le_rfl
  -- the huge literal must not reach linarith
  clear hN hN' hdual hs hsN hLs hδ hs_pos
  linarith [hq, h6, hεsum, hσbud, hJC]


/-- Same, for the concrete quadrature oracle `FsQuadOracle`. -/
theorem hoyingSum_eq_round_quad_real (ci : CitedInputs) (n : ℕ)
    (H sigh ε εQ εφ Jhat Chat EJ EC : ℝ) (M : ℕ)
    (hH : H = ((n : ℝ) + 1) ^ (9 / 28 : ℝ))
    (hN : 2 ^ 65536 ≤ n + 1)
    (hsig0 : 0 ≤ sigh) (hsig1 : sigh ≤ 1)
    (hsigε : |etaVar - sigh| ≤ ε)
    (hM1 : tailM0 ((n : ℝ) + 1) ≤ (M : ℝ)) (hM2 : (M : ℝ) ≤ tailM0 ((n : ℝ) + 1) + 1)
    (hεQ0 : 0 ≤ εQ) (hεφ0 : 0 ≤ εφ)
    (hquad : (1 + εφ) * εQ + 2 * εφ ≤ (((n : ℝ) + 1) ^ 5)⁻¹)
    (O : FsQuadOracle (parS (n + 1) H sigh) (parL (n + 1) H) M εQ εφ)
    (hσbud : H ^ 2 * ε * (1 + Real.log (2 * ((n : ℝ) + 1))) / 8
      ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹)
    (hJ : |Jhat - ∫ u in (-1 : ℝ)..1,
      eta u * voronoiP ((parS (n + 1) H sigh + parL (n + 1) H * u) ^ 2)| ≤ EJ)
    (hC : |Chat - corrSum (parS (n + 1) H sigh) (parL (n + 1) H) (parK (n + 1) H sigh)| ≤ EC)
    (hJC : EJ + EC ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹) :
    (hoyingSum n : ℤ)
      = round (Jhat + Chat - ∑ j ∈ Finset.range M, O.comp j) := by
  obtain ⟨h1, hL0, hδ, hsN⟩ := param_facts n H sigh hH hN hsig0 hsig1
  have hs_pos : 0 < parS (n + 1) H sigh := lt_of_lt_of_le one_pos h1
  have hN' : (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 := by exact_mod_cast hN
  have hN2 : (2 : ℝ) ≤ (n : ℝ) + 1 := le_trans two_le_two_pow_65536 hN'
  have hN0 : (0 : ℝ) < (n : ℝ) + 1 :=
    lt_of_lt_of_le one_pos (le_trans (by norm_num) hN2)
  have hE0 : 0 ≤ (1 + εφ) * εQ + 2 * εφ :=
    add_nonneg (mul_nonneg (by linarith) hεQ0) (by linarith)
  have hsum : ∑ j ∈ Finset.range M, (O.toDualOracle hs_pos hL0 hδ).err j
      ≤ 2 ^ 58 * (((n : ℝ) + 1) ^ 4)⁻¹ := by
    show ∑ j ∈ Finset.range M, quadErr (parS (n + 1) H sigh) εQ εφ j ≤ _
    exact (quadErr_sum_le _ εQ εφ h1 hE0 M).trans
      (quad_budget ((n : ℝ) + 1) _ _ hN0
        (sqrt_cube_le _ _ h1 hsN) hE0 hquad)
  exact hoyingSum_eq_round_oracle_real ci n H sigh ε Jhat Chat EJ EC M hH hN hsig0 hsig1 hsigε
    hM1 hM2 (O.toDualOracle hs_pos hL0 hδ) hsum hσbud hJ hC hJC

end DirichletDivisor
