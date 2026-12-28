module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderFullRdivParameterEnvelope
public import DirichletDivisor.FrequencyLocalized.MordellRemainderTablePolynomialEnvelope
public import DirichletDivisor.FrequencyLocalized.MordellHalflineEShiftInputWorkspaceBound
public import DirichletDivisor.FrequencyLocalized.MordellHalflineEOperandSumBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# One polynomial bound for the full remainder workspace

`mordellRemainderFullWorkspaceBitBudget` has been reduced, leaf by leaf, to closed forms in the scheduled
parameters (`MordellRemainderFullRdivParameterEnvelope`).  This module collapses that closed form
to a single monomial bound `C * T ^ 3`, where
`T = p + P + Q + Jr + w(sn) + w(sd) + w(vn) + w(vd) + 1` and `w` is the binary width.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Binary width is at most the number plus one. -/
theorem mordellNatBitWidth_le_succ (n : ℕ) : mordellNatBitWidth n ≤ n + 1 := by
  unfold mordellNatBitWidth
  have := Nat.log_le_self 2 n
  omega

/-- A power of a fixed integer has width at most `exponent * width + 1`. -/
theorem mordellRemainderIntRangeMax_pow_le (c : ℤ) (Jr : ℕ) :
    mordellRemainderIntRangeMax Jr (fun k => c ^ k) ≤
      Jr * mordellIntBitWidth c + 1 := by
  apply mordellRemainderIntRangeMax_le_of_forall
  intro j hj
  by_cases hj0 : j = 0
  · subst hj0
    simp [mordellIntBitWidth, mordellNatBitWidth]
  · have hspec : c.natAbs < 2 ^ mordellIntBitWidth c := mordellIntBitWidth_spec c
    have hw : 1 ≤ mordellIntBitWidth c := by
      unfold mordellIntBitWidth mordellNatBitWidth; omega
    have hpow : (c ^ j).natAbs < 2 ^ (mordellIntBitWidth c * j) := by
      rw [Int.natAbs_pow, pow_mul]
      exact Nat.pow_lt_pow_left hspec hj0
    have hne : mordellIntBitWidth c * j ≠ 0 := by
      have := Nat.mul_pos (by omega : 0 < mordellIntBitWidth c) (Nat.pos_of_ne_zero hj0)
      omega
    have := mordellNatBitWidth_le_of_lt_pow hne hpow
    have hle : mordellIntBitWidth c * j ≤ Jr * mordellIntBitWidth c := by
      rw [mul_comm]; exact Nat.mul_le_mul_right _ hj
    unfold mordellIntBitWidth at *
    omega

/-! ## Leaf widths -/

theorem mordellNatBitWidth_mul_self_le {a b T : ℕ} (ha : a ≤ T) (hb : b ≤ T) :
    a * b ≤ T ^ 2 := by
  calc a * b ≤ T * T := Nat.mul_le_mul ha hb
    _ = T ^ 2 := by ring

/-- `piFx P` has at most `23 (P+1)` bits. -/
theorem mordellIntBitWidth_piFx_le_linear (P : ℕ) :
    mordellIntBitWidth (piFx P) ≤ 23 * (P + 1) := by
  have h := mordellIntBitWidth_piFx_le_parameterEnvelope P
  unfold mordellHalflineEWorkspacePiParameterEnvelope at h
  have h1 := mordellNatBitWidth_le_succ (2 * P + 1)
  have h2 := mordellNatBitWidth_le_succ P
  omega

theorem mordellPiWorkspaceBitBudget_le_linear (P : ℕ) :
    mordellPiWorkspaceBitBudget P ≤ 23 * (P + 1) := by
  have h := mordellPiWorkspaceBitBudget_le_parameterEnvelope P
  unfold mordellHalflineEWorkspacePiParameterEnvelope at h
  have h1 := mordellNatBitWidth_le_succ (2 * P + 1)
  have h2 := mordellNatBitWidth_le_succ P
  omega

/-- The H-side coefficient-input workspace is at most `150 T²`. -/
theorem mordellHCoefInputRdivReducedWorkspaceBitBudget_le_sq
    (p P Jr T : ℕ) (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hJ : Jr + 1 ≤ T) :
    mordellHCoefInputRdivReducedWorkspaceBitBudget p P Jr ≤ 150 * T ^ 2 := by
  have hu := mordellIntBitWidth_piFx_le_linear P
  have hpi := mordellPiWorkspaceBitBudget_le_linear P
  have hb := mordellNatBitWidth_le_succ Jr
  have hT : 1 ≤ T := by omega
  have e1 : Jr * mordellIntBitWidth (piFx P) ≤ 23 * T ^ 2 := by
    calc Jr * mordellIntBitWidth (piFx P) ≤ Jr * (23 * (P + 1)) := Nat.mul_le_mul_left _ hu
      _ = 23 * (Jr * (P + 1)) := by ring
      _ ≤ 23 * T ^ 2 := Nat.mul_le_mul_left _ (mordellNatBitWidth_mul_self_le (by omega) hP)
  have e2 : Jr * mordellNatBitWidth Jr ≤ T ^ 2 :=
    le_trans (Nat.mul_le_mul_left _ hb) (mordellNatBitWidth_mul_self_le (by omega) (by omega))
  have e3 : P * Jr ≤ T ^ 2 := mordellNatBitWidth_mul_self_le (by omega) (by omega)
  have e4 : 1 ≤ T ^ 2 := Nat.one_le_pow _ _ hT
  have e5 : T ≤ T ^ 2 := by nlinarith
  simp only [mordellHCoefInputRdivReducedWorkspaceBitBudget,
    mordellRemainderPiPowerRangeWidthBudget, mordellRemainderFactorialRangeWidthBudget,
    mordellRemainderHInputNumeratorRangeWidthBudget, mordellRemainderHInputDenominatorRangeWidthBudget,
    mordellRemainderHScaledNumeratorRangeWidthBudget, mordellRemainderHScaledRdivWorkspaceRangeWidthBudget,
    mordellIntMulBitBudget]
  have e6 : Jr * mordellNatBitWidth Jr + 1 ≤ T ^ 2 + 1 := by omega
  omega

/-- The Gaussian-side coefficient-input workspace is at most `300 T²`. -/
theorem mordellGaussCoefInputRdivReducedWorkspaceBitBudget_le_sq
    (p P sn sd Jr T : ℕ) (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hJ : Jr + 1 ≤ T)
    (hsn : mordellIntBitWidth (sn : ℤ) ≤ T) (hsd : mordellIntBitWidth (sd : ℤ) ≤ T) :
    mordellGaussCoefInputRdivReducedWorkspaceBitBudget p P sn sd Jr ≤ 300 * T ^ 2 := by
  have hu := mordellIntBitWidth_piFx_le_linear P
  have hpi := mordellPiWorkspaceBitBudget_le_linear P
  have hb := mordellNatBitWidth_le_succ Jr
  have hT : 1 ≤ T := by omega
  have e1 : Jr * mordellIntBitWidth (piFx P) ≤ 23 * T ^ 2 := by
    calc Jr * mordellIntBitWidth (piFx P) ≤ Jr * (23 * (P + 1)) := Nat.mul_le_mul_left _ hu
      _ = 23 * (Jr * (P + 1)) := by ring
      _ ≤ 23 * T ^ 2 := Nat.mul_le_mul_left _ (mordellNatBitWidth_mul_self_le (by omega) hP)
  have e2 : Jr * mordellNatBitWidth Jr ≤ T ^ 2 :=
    le_trans (Nat.mul_le_mul_left _ hb) (mordellNatBitWidth_mul_self_le (by omega) (by omega))
  have e3 : P * Jr ≤ T ^ 2 := mordellNatBitWidth_mul_self_le (by omega) (by omega)
  have e4 : 1 ≤ T ^ 2 := Nat.one_le_pow _ _ hT
  have e5 : T ≤ T ^ 2 := by nlinarith
  have e7 : Jr * mordellIntBitWidth (sn : ℤ) ≤ T ^ 2 := mordellNatBitWidth_mul_self_le (by omega) hsn
  have e8 : Jr * mordellIntBitWidth (sd : ℤ) ≤ T ^ 2 := mordellNatBitWidth_mul_self_le (by omega) hsd
  have e9 : Jr * P ≤ T ^ 2 := mordellNatBitWidth_mul_self_le (by omega) (by omega)
  have r1 := mordellRemainderIntRangeMax_pow_le (sn : ℤ) Jr
  have r2 := mordellRemainderIntRangeMax_pow_le (sd : ℤ) Jr
  have r3 := mordellRemainderIntRangeMax_pow_le (-1 : ℤ) Jr
  have hneg : mordellIntBitWidth (-1 : ℤ) = 1 := by
    simp [mordellIntBitWidth, mordellNatBitWidth]
  rw [hneg] at r3
  simp only [mordellGaussCoefInputRdivReducedWorkspaceBitBudget,
    mordellRemainderPiPowerRangeWidthBudget, mordellRemainderFactorialRangeWidthBudget,
    mordellRemainderSignPiProductRangeWidthBudget, mordellRemainderDyadicSdProductRangeWidthBudget,
    mordellRemainderGInputNumeratorRangeWidthBudget, mordellRemainderGInputDenominatorRangeWidthBudget,
    mordellRemainderGScaledNumeratorRangeWidthBudget,
    mordellRemainderGScaledRdivWorkspaceRangeWidthBudget, mordellIntMulBitBudget]
  have e10 : Jr * (P + mordellIntBitWidth (sd : ℤ)) ≤ 2 * T ^ 2 := by
    rw [Nat.mul_add]; omega
  have e11 : Jr * 1 ≤ T ^ 2 := by omega
  omega

/-- The coefficient-table input width is at most `300 T²`. -/
theorem mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget_le_sq
    (p P sn sd Jr T : ℕ) (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hJ : Jr + 1 ≤ T)
    (hsn : mordellIntBitWidth (sn : ℤ) ≤ T) (hsd : mordellIntBitWidth (sd : ℤ) ≤ T) :
    mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget p P sn sd Jr ≤
      300 * T ^ 2 := by
  have h1 := mordellHCoefInputRdivReducedWorkspaceBitBudget_le_sq p P Jr T hp hP hJ
  have h2 := mordellGaussCoefInputRdivReducedWorkspaceBitBudget_le_sq p P sn sd Jr T hp hP hJ hsn hsd
  unfold mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
  exact max_le (by omega) h2

/-- The factorial/rate weight-stream workspace (explicit chain parameters) is at most `200 T²`. -/
theorem mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget_le_sq
    (p P Q : ℕ) (vn : ℤ) (vd Jr T : ℕ) (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hQ : Q + 1 ≤ T)
    (hJ : Jr + 1 ≤ T) (hvn : mordellIntBitWidth vn ≤ T) (hvd : mordellIntBitWidth (vd : ℤ) ≤ T) :
    mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget p P Q vn vd Jr ≤
      200 * T ^ 2 := by
  have hT : 1 ≤ T := by omega
  have hpi := mordellPiWorkspaceBitBudget_le_linear P
  have hu := mordellIntBitWidth_piFx_le_linear P
  have hsq := mordellIntBitWidth_sqrt2Fx_le_parameterEnvelope Q
  have hsw := mordellSqrt2FxWorkspaceBitBudget_le_parameterEnvelope Q
  have hb := mordellNatBitWidth_le_succ Jr
  have e2 : Jr * mordellNatBitWidth Jr ≤ T ^ 2 :=
    le_trans (Nat.mul_le_mul_left _ hb) (mordellNatBitWidth_mul_self_le (by omega) (by omega))
  have e4 : 1 ≤ T ^ 2 := Nat.one_le_pow _ _ hT
  have e5 : T ≤ T ^ 2 := by nlinarith
  have hNum : mordellRatInvNumeratorExplicitBitBudget p P Q vd ≤ 6 * T := by
    unfold mordellRatInvNumeratorExplicitBitBudget; omega
  have hChain : mordellRemainderRateInvChainExplicitBitBudget p P Q vd Jr ≤ 8 * T ^ 2 := by
    unfold mordellRemainderRateInvChainExplicitBitBudget mordellGFxChainBitBudget
    have : (Jr + 1) * (mordellRatInvNumeratorExplicitBitBudget p P Q vd + 1) ≤ 7 * T ^ 2 := by
      calc (Jr + 1) * (mordellRatInvNumeratorExplicitBitBudget p P Q vd + 1)
          ≤ T * (7 * T) := Nat.mul_le_mul hJ (by omega)
        _ = 7 * T ^ 2 := by ring
    omega
  have hRate : mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget p P Q vn vd ≤ 80 * T := by
    have hn := mordellRatInvNumeratorBitBudget_eq_explicit p P Q vd
    have hd := mordellRatInvDenominatorBitBudget_eq_explicit P Q vn
    have hr := mordellRdivGWorkspaceBitBudget_le_sum
      (mordellRatInvNumeratorBitBudget p P Q vd) (mordellRatInvDenominatorBitBudget P Q vn)
    have h4 : mordellIntBitWidth (4 : ℤ) ≤ 5 := by
      simpa [mordellIntBitWidth] using mordellNatBitWidth_le_succ 4
    unfold mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
    unfold mordellRatInvDenominatorExplicitBitBudget at hd
    unfold mordellRatInvNumeratorExplicitBitBudget at hn
    omega
  simp only [mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget,
    mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget,
    mordellRemainderFactorialWordFactorialReducedBitBudget,
    mordellRemainderFactorialRangeWidthBudget, mordellGFxMulRWorkspaceBitBudget,
    mordellGFxMulBitBudget]
  rw [mordellIntBitWidth_two_pow_local, mordellIntBitWidth_two_pow_local]
  omega

/-- The persistent coefficient-table workspace is at most `1000 T³`. -/
theorem mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget_le_cube
    (p P sn sd Jr T : ℕ) (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hJ : Jr + 1 ≤ T)
    (hsn : mordellIntBitWidth (sn : ℤ) ≤ T) (hsd : mordellIntBitWidth (sd : ℤ) ≤ T) :
    mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget p P sn sd Jr ≤
      1000 * T ^ 3 := by
  have hT : 1 ≤ T := by omega
  have hG := mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget_le_sq
    p P sn sd Jr T hp hP hJ hsn hsd
  have hpoly :=
    mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget_le_polynomial
      p P sn sd Jr
  set G := mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget p P sn sd Jr with hGdef
  have e2 : T ^ 2 ≤ T ^ 3 := Nat.pow_le_pow_right hT (by norm_num)
  have e1 : T ≤ T ^ 3 := le_trans (by nlinarith) e2
  have e0 : 1 ≤ T ^ 3 := Nat.one_le_pow _ _ hT
  have hJG : Jr * (G + Jr + 3) ≤ 304 * T ^ 3 := by
    calc Jr * (G + Jr + 3) ≤ T * (300 * T ^ 2 + T + 3) :=
          Nat.mul_le_mul (by omega) (by omega)
      _ = 300 * T ^ 3 + T ^ 2 + 3 * T := by ring
      _ ≤ 304 * T ^ 3 := by omega
  have hb := mordellNatBitWidth_le_succ Jr
  have h2p : mordellIntBitWidth (2 ^ p : ℤ) = p + 1 := mordellIntBitWidth_two_pow_local p
  have h2p1 : mordellIntBitWidth (2 ^ (p + 1) : ℤ) = p + 2 := mordellIntBitWidth_two_pow_local (p + 1)
  refine le_trans hpoly ?_
  unfold mordellRemainderCoefficientTablePolynomialFullWorkspaceBitBudget
    mordellRemainderCoefficientTablePolynomialBitBudget
  rw [h2p, h2p1]
  omega

/-- **One polynomial bound for the whole remainder workspace.**  With
`T = max`-free sum of the scheduled parameters, the source-derived remainder workspace is at most
`4000 T³`. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_cube
    (p P Q sn sd : ℕ) (vn : ℤ) (vd Jr T : ℕ)
    (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hQ : Q + 1 ≤ T) (hJ : Jr + 1 ≤ T)
    (hsn : mordellIntBitWidth (sn : ℤ) ≤ T) (hsd : mordellIntBitWidth (sd : ℤ) ≤ T)
    (hvn : mordellIntBitWidth vn ≤ T) (hvd : mordellIntBitWidth (vd : ℤ) ≤ T) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤ 4000 * T ^ 3 := by
  have hT : 1 ≤ T := by omega
  have e2 : T ^ 2 ≤ T ^ 3 := Nat.pow_le_pow_right hT (by norm_num)
  have e1 : T ≤ T ^ 3 := le_trans (by nlinarith) e2
  have e0 : 1 ≤ T ^ 3 := Nat.one_le_pow _ _ hT
  have hTbl :=
    mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget_le_cube
      p P sn sd Jr T hp hP hJ hsn hsd
  have hWt :=
    mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget_le_sq
      p P Q vn vd Jr T hp hP hQ hJ hvn hvd
  have hb := mordellNatBitWidth_le_succ Jr
  refine le_trans (mordellRemainderFullWorkspaceBitBudget_le_rdivParameter p P Q sn sd vn vd Jr) ?_
  unfold mordellRemainderFullRdivParameterWorkspaceBitBudget mordellGFxMulRWorkspaceBitBudget
    mordellGFxMulBitBudget
  rw [mordellIntBitWidth_two_pow_local, mordellIntBitWidth_two_pow_local]
  omega

/-- The remainder primitive-operation envelope is at most `200 T⁴`. -/
theorem mordellRemainderPolynomialOperationEnvelope_le_quartic
    (p P Q Jr T : ℕ) (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hQ : Q + 1 ≤ T) (hJ : Jr + 1 ≤ T) :
    mordellRemainderPolynomialOperationEnvelope p P Q Jr ≤ 200 * T ^ 4 := by
  have hT : 1 ≤ T := by omega
  have q2 : T ≤ T ^ 2 := by nlinarith
  have q3 : T ^ 2 ≤ T ^ 3 := Nat.pow_le_pow_right hT (by norm_num)
  have q4 : T ^ 3 ≤ T ^ 4 := Nat.pow_le_pow_right hT (by norm_num)
  have m1 : P ^ 2 ≤ T ^ 2 := Nat.pow_le_pow_left (by omega) 2
  have m2 : Jr ^ 2 ≤ T ^ 2 := Nat.pow_le_pow_left (by omega) 2
  have m3 : P * Jr ≤ T ^ 2 := mordellNatBitWidth_mul_self_le (by omega) (by omega)
  have hA : (Jr + 1 + Jr ^ 2) * (8 * P ^ 2 + 10 * P + 3 + P * Jr + 5 * Jr + p + 12) ≤
      (2 * T ^ 2) * (40 * T ^ 2) := Nat.mul_le_mul (by omega) (by omega)
  have hB : Jr * (8 * P ^ 2 + 10 * P + 3 + 3 * p + P + 2 * Q + Jr + 14) ≤
      T * (42 * T ^ 2) := Nat.mul_le_mul (by omega) (by omega)
  unfold mordellRemainderPolynomialOperationEnvelope
  have e : (2 * T ^ 2) * (40 * T ^ 2) = 80 * T ^ 4 := by ring
  have e' : T * (42 * T ^ 2) = 42 * T ^ 3 := by ring
  omega

/-- **Remainder bit cost, closed.**  The schoolbook bit cost of the literal-source remainder is at most
`3.2e9 · Cword · T¹⁰`, a single polynomial in the scheduled parameters. -/
theorem mordellRemainderLiteralSourceSchoolbookBitCost_le_poly
    (Cword p P Q sn sd : ℕ) (vn : ℤ) (vd Jr T : ℕ)
    (hp : p + 1 ≤ T) (hP : P + 1 ≤ T) (hQ : Q + 1 ≤ T) (hJ : Jr + 1 ≤ T)
    (hsn : mordellIntBitWidth (sn : ℤ) ≤ T) (hsd : mordellIntBitWidth (sd : ℤ) ≤ T)
    (hvn : mordellIntBitWidth vn ≤ T) (hvd : mordellIntBitWidth (vd : ℤ) ≤ T) :
    mordellRemainderLiteralSourceSchoolbookBitCost Cword p P Q sn sd vn vd Jr ≤
      3200000000 * Cword * T ^ 10 := by
  have h1 := mordellRemainderLiteralSourceSchoolbookBitCost_le Cword p P Q sn sd vn vd Jr
  have h2 := mordellRemainderPolynomialOperationEnvelope_le_quartic p P Q Jr T hp hP hQ hJ
  have h3 := mordellRemainderFullWorkspaceBitBudget_le_cube p P Q sn sd vn vd Jr T
    hp hP hQ hJ hsn hsd hvn hvd
  refine le_trans h1 ?_
  calc _ ≤ (200 * T ^ 4) * Cword * (4000 * T ^ 3) ^ 2 :=
        Nat.mul_le_mul (Nat.mul_le_mul_right _ h2) (Nat.pow_le_pow_left h3 2)
    _ = 3200000000 * Cword * T ^ 10 := by ring

end ThreeTen
end DirichletDivisor
