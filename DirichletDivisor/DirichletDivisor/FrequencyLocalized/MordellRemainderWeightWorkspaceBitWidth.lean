module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderWorkspaceBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Source-derived workspace for reciprocal-rate and factorial weight words

The concrete remainder weight constructor is
  mordellFactorialRateWeightFx p (ratInvFx p P Q vn vd) j.

Its source first rounds the rational reciprocal-rate coordinate, then
rebuilds a rounded-product chain of length j+1 from the exact one word,
constructs the exact factorial word, and performs one final rounded
multiplication. This module bounds each of those intermediate words and
all raw mulR temporaries using the existing E/Machin/rdivG width lemmas.

No rateInv, piFx, or factorial-prefix memoization is assumed. The width
maxima explicitly range over every factorial prefix and every dyadic
scale prefix used by the source.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Rational reciprocal-rate constructor -/

/-- Workspace for the literal ratInvFx constructor. It covers the
Machin-pi workspace, sqrt2Fx's radicand and output, the numerator and
denominator product trees through the rdivG operand widths, and every
rdivG temporary. -/
def mordellRemainderRateInvInputWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellSqrt2FxWorkspaceBitBudget Q +
    mordellRdivGWorkspaceBitBudget
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q (vn : ℤ)) +
    mordellRemainderIntRangeMax p (fun i => (2 : ℤ) ^ i) +
    mordellRemainderIntRangeMax P (fun i => (2 : ℤ) ^ i) +
    mordellRemainderIntRangeMax Q (fun i => (2 : ℤ) ^ i)

/-- The three main constructor workspaces are bounded by the common
rate-input workspace. -/
theorem mordellRemainderRateInvInputWorkspace_components_le
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellPiWorkspaceBitBudget P ≤
      mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd ∧
    mordellSqrt2FxWorkspaceBitBudget Q ≤
      mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd ∧
    mordellRdivGWorkspaceBitBudget
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q (vn : ℤ)) ≤
      mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd := by
  dsimp [mordellRemainderRateInvInputWorkspaceBitBudget]
  omega

/-- The rounded reciprocal-rate word has both coordinates bounded by
the numerator width already used in the rational constructor. -/
theorem mordellRemainderRateInvFx_coordinates_fits
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) :
    (ratInvFx p P Q vn vd).re.natAbs <
        2 ^ mordellRatInvNumeratorBitBudget p P Q vd ∧
    (ratInvFx p P Q vn vd).im.natAbs <
        2 ^ mordellRatInvNumeratorBitBudget p P Q vd := by
  have h := ratInvRe_bitWidth_fits p P Q vn vd hP hvn
  constructor
  · simpa [ratInvFx] using h
  · simpa [ratInvFx] using
      (show (-(ratInvRe p P Q vn vd)).natAbs <
        2 ^ mordellRatInvNumeratorBitBudget p P Q vd by simpa using h)

/-- The exact numerator and denominator multiplication trees used by
ratInvRe, with the actual signed rational numerator vn. -/
theorem mordellRemainderRateInvProductTemporaries_fits
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    type_of% (mordellIntMul4Chain_fits
      (2 ^ p : ℤ) (sqrt2Fx Q : ℤ) (2 ^ P : ℤ) (vd : ℤ)
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth (sqrt2Fx Q : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (sqrt2Fx Q : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))) ∧
    type_of% (mordellIntMul4Chain_fits
      (4 : ℤ) (2 ^ Q : ℤ) (piFx P) vn
      (mordellIntBitWidth (4 : ℤ))
      (mordellIntBitWidth (2 ^ Q : ℤ))
      (mordellIntBitWidth (piFx P))
      (mordellIntBitWidth vn)
      (mordellIntBitWidth_spec (4 : ℤ))
      (mordellIntBitWidth_spec (2 ^ Q : ℤ))
      (mordellIntBitWidth_spec (piFx P))
      (mordellIntBitWidth_spec vn)) := by
  exact ⟨
    mordellIntMul4Chain_fits
      (2 ^ p : ℤ) (sqrt2Fx Q : ℤ) (2 ^ P : ℤ) (vd : ℤ)
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth (sqrt2Fx Q : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (sqrt2Fx Q : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ)),
    mordellIntMul4Chain_fits
      (4 : ℤ) (2 ^ Q : ℤ) (piFx P) vn
      (mordellIntBitWidth (4 : ℤ))
      (mordellIntBitWidth (2 ^ Q : ℤ))
      (mordellIntBitWidth (piFx P))
      (mordellIntBitWidth vn)
      (mordellIntBitWidth_spec (4 : ℤ))
      (mordellIntBitWidth_spec (2 ^ Q : ℤ))
      (mordellIntBitWidth_spec (piFx P))
      (mordellIntBitWidth_spec vn)⟩

/-- Raw input-constructor certificate for ratInvFx, with a shared
source-derived W covering pi, sqrt2, all scale-power prefixes, both
rational product trees, and the rounded division. -/
theorem mordellRemainderRateInvInputRawWorkspace_fits
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) :
    let W := mordellRemainderRateInvInputWorkspaceBitBudget
      p P Q vn vd
    type_of% (mordellPiFx_and_partialSums_fit P) ∧
    type_of% (mordellAtanInvFx_rawWorkspace_fits P 5 (by norm_num) (by omega)) ∧
    type_of% (mordellAtanInvFx_rawWorkspace_fits P 239 (by norm_num) (by omega)) ∧
    type_of% (mordellSqrt2Fx_rawWorkspace_fits Q) ∧
    type_of% (mordellRemainderRateInvProductTemporaries_fits p P Q vn vd) ∧
    type_of% (mordellRdivG_rawTemporaries_fit_under
      (2 ^ p * (sqrt2Fx Q : ℤ) * 2 ^ P * (vd : ℤ))
      (4 * 2 ^ Q * piFx P * vn)
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q vn)
      W
      (by
        have hpi := mordellPiFx_pos P hP
        positivity)
      (mordellRatInvNumerator_fits p P Q vd)
      (mordellRatInvDenominator_fits P Q vn)
      (by
        dsimp [W, mordellRemainderRateInvInputWorkspaceBitBudget]
        omega)) ∧
    (∀ i, i ≤ p → ((2 : ℤ) ^ i).natAbs < 2 ^ W) ∧
    (∀ i, i ≤ P → ((2 : ℤ) ^ i).natAbs < 2 ^ W) ∧
    (∀ i, i ≤ Q → ((2 : ℤ) ^ i).natAbs < 2 ^ W) ∧
    (ratInvFx p P Q vn vd).re.natAbs <
        2 ^ mordellRatInvNumeratorBitBudget p P Q vd ∧
    (ratInvFx p P Q vn vd).im.natAbs <
        2 ^ mordellRatInvNumeratorBitBudget p P Q vd := by
  let W := mordellRemainderRateInvInputWorkspaceBitBudget
    p P Q vn vd
  have hpi := mordellPiFx_and_partialSums_fit P
  have hraw5 :=
    mordellAtanInvFx_rawWorkspace_fits P 5 (by norm_num) (by omega)
  have hraw239 :=
    mordellAtanInvFx_rawWorkspace_fits P 239 (by norm_num) (by omega)
  have hsqrt := mordellSqrt2Fx_rawWorkspace_fits Q
  have hproducts := mordellRemainderRateInvProductTemporaries_fits
    p P Q vn vd
  have hpiPos : 0 < piFx P := mordellPiFx_pos P hP
  have hden : (0 : ℤ) < 4 * 2 ^ Q * piFx P * vn := by positivity
  have hdiv := mordellRdivG_rawTemporaries_fit_under
    (2 ^ p * (sqrt2Fx Q : ℤ) * 2 ^ P * (vd : ℤ))
    (4 * 2 ^ Q * piFx P * vn)
    (mordellRatInvNumeratorBitBudget p P Q vd)
    (mordellRatInvDenominatorBitBudget P Q vn)
    W hden
    (mordellRatInvNumerator_fits p P Q vd)
    (mordellRatInvDenominator_fits P Q vn)
    (by
      dsimp [W, mordellRemainderRateInvInputWorkspaceBitBudget]
      omega)
  have hrate := mordellRemainderRateInvFx_coordinates_fits
    p P Q vn vd hP hvn
  have hscaleP : mordellRemainderIntRangeMax p
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellRemainderRateInvInputWorkspaceBitBudget]
    omega
  have hscaleBigP : mordellRemainderIntRangeMax P
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellRemainderRateInvInputWorkspaceBitBudget]
    omega
  have hscaleQ : mordellRemainderIntRangeMax Q
      (fun i => (2 : ℤ) ^ i) ≤ W := by
    dsimp [W, mordellRemainderRateInvInputWorkspaceBitBudget]
    omega
  have hprefP : ∀ i, i ≤ p → ((2 : ℤ) ^ i).natAbs < 2 ^ W := by
    intro i hi
    have hb := mordellRemainderIntRangeMax_ge p i
      (fun i => (2 : ℤ) ^ i) hi
    exact lt_of_lt_of_le (mordellIntBitWidth_spec _) (mordellTwoPow_mono
      (le_trans hb hscaleP))
  have hprefBigP : ∀ i, i ≤ P → ((2 : ℤ) ^ i).natAbs < 2 ^ W := by
    intro i hi
    have hb := mordellRemainderIntRangeMax_ge P i
      (fun i => (2 : ℤ) ^ i) hi
    exact lt_of_lt_of_le (mordellIntBitWidth_spec _) (mordellTwoPow_mono
      (le_trans hb hscaleBigP))
  have hprefQ : ∀ i, i ≤ Q → ((2 : ℤ) ^ i).natAbs < 2 ^ W := by
    intro i hi
    have hb := mordellRemainderIntRangeMax_ge Q i
      (fun i => (2 : ℤ) ^ i) hi
    exact lt_of_lt_of_le (mordellIntBitWidth_spec _) (mordellTwoPow_mono
      (le_trans hb hscaleQ))
  exact ⟨hpi, hraw5, hraw239, hsqrt, hproducts, hdiv,
    hprefP, hprefBigP, hprefQ, hrate.1, hrate.2⟩

/-- Exact reciprocal-rate numerator width with the two dyadic leaves
written as exponent-plus-one widths. The sqrt2 and rational-denominator
leaf widths remain source-derived. -/
def mordellRatInvNumeratorExplicitBitBudget
    (p P Q : ℕ) (vd : ℕ) : ℕ :=
  (p + 1) + mordellIntBitWidth (sqrt2Fx Q : ℤ) +
    (P + 1) + mordellIntBitWidth (vd : ℤ)

/-- Exact reciprocal-rate denominator width with its dyadic leaf
written as exponent-plus-one. -/
def mordellRatInvDenominatorExplicitBitBudget
    (P Q : ℕ) (vn : ℤ) : ℕ :=
  mordellIntBitWidth (4 : ℤ) + (Q + 1) +
    mordellIntBitWidth (piFx P) + mordellIntBitWidth vn

/-- `mordellIntBitWidth (2^k) = k + 1`, proved here because the Halfline chain's copy of this
fact lives downstream of this file. -/
theorem mordellIntBitWidth_two_pow_local (k : ℕ) :
    mordellIntBitWidth ((2 : ℤ) ^ k) = k + 1 := by
  unfold mordellIntBitWidth mordellNatBitWidth
  have hnat : ((2 : ℤ) ^ k).natAbs = 2 ^ k := by
    rw [Int.natAbs_pow]
    norm_num
  rw [hnat]
  have hlog : Nat.log 2 (2 ^ k) = k := by
    first
    | exact Nat.log_pow (by norm_num) k
    | simp [Nat.log_pow]
  rw [hlog]

theorem mordellRatInvNumeratorBitBudget_eq_explicit
    (p P Q : ℕ) (vd : ℕ) :
    mordellRatInvNumeratorBitBudget p P Q vd =
      mordellRatInvNumeratorExplicitBitBudget p P Q vd := by
  unfold mordellRatInvNumeratorBitBudget
    mordellRatInvNumeratorExplicitBitBudget
  rw [mordellIntBitWidth_two_pow_local, mordellIntBitWidth_two_pow_local]

theorem mordellRatInvDenominatorBitBudget_eq_explicit
    (P Q : ℕ) (vn : ℤ) :
    mordellRatInvDenominatorBitBudget P Q vn =
      mordellRatInvDenominatorExplicitBitBudget P Q vn := by
  unfold mordellRatInvDenominatorBitBudget
    mordellRatInvDenominatorExplicitBitBudget
  rw [mordellIntBitWidth_two_pow_local]

/-- Explicit rounded-division workspace for the reciprocal-rate
constructor, with both product-tree leaf widths and the rdivG max
written directly. -/
def mordellRemainderRateInvInputExplicitWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellSqrt2FxWorkspaceBitBudget Q +
    (max
      (mordellRatInvNumeratorExplicitBitBudget p P Q vd + 1)
      (mordellRatInvDenominatorExplicitBitBudget P Q vn) + 1) +
    (p + 1) + (P + 1) + (Q + 1)


/-! ## Exact one word and the rate-inverse power chain -/

/-- The recursive rate-inverse power implementation is exactly a
GFx.chainFx with a constant factor. -/
theorem mordellRateInvPowFx_eq_chainFx
    (p : ℕ) (a : GFx) (n : ℕ) :
    mordellRateInvPowFx p a n =
      GFx.chainFx p (fun _ => a) (mordellGFxOne p) n := by
  induction n with
  | zero =>
      rfl
  | succ n ih =>
      simp [mordellRateInvPowFx, GFx.chainFx, ih]

/-- Common width for every exact factorial word
(j!)*2^p, including every factorial and dyadic-power prefix used by its
source construction. -/
def mordellRemainderFactorialWordBitBudget
    (p Jr : ℕ) : ℕ :=
  mordellRemainderIntRangeMax Jr
      (fun j => (j.factorial : ℤ)) +
    mordellRemainderIntRangeMax p (fun i => (2 : ℤ) ^ i)

/-- Every exact factorial word through Jr fits its common width. -/
theorem mordellRemainderFactorialWord_fits
    (p Jr : ℕ) :
    ∀ j, j ≤ Jr →
      (mordellFactorialWord p j).re.natAbs <
        2 ^ mordellRemainderFactorialWordBitBudget p Jr ∧
      (mordellFactorialWord p j).im.natAbs <
        2 ^ mordellRemainderFactorialWordBitBudget p Jr := by
  intro j hj
  let F := mordellRemainderIntRangeMax Jr
    (fun j => (j.factorial : ℤ))
  let S := mordellRemainderIntRangeMax p (fun i => (2 : ℤ) ^ i)
  have hF : mordellIntBitWidth (j.factorial : ℤ) ≤ F :=
    mordellRemainderIntRangeMax_ge Jr j
      (fun j => (j.factorial : ℤ)) hj
  have hS : mordellIntBitWidth ((2 : ℤ) ^ p) ≤ S :=
    mordellRemainderIntRangeMax_ge p p
      (fun i => (2 : ℤ) ^ i) le_rfl
  have hfac : (j.factorial : ℤ).natAbs < 2 ^ F :=
    lt_of_lt_of_le (mordellIntBitWidth_spec _) (mordellTwoPow_mono hF)
  have hscale : ((2 : ℤ) ^ p).natAbs < 2 ^ S :=
    lt_of_lt_of_le (mordellIntBitWidth_spec _) (mordellTwoPow_mono hS)
  have hprod := mordellIntMul_fits
    (j.factorial : ℤ) ((2 : ℤ) ^ p) F S hfac hscale
  unfold mordellIntMulBitBudget at hprod
  constructor
  · simpa [mordellFactorialWord, mordellRemainderFactorialWordBitBudget,
      F, S] using hprod
  · simp [mordellFactorialWord]

/-- Workspace of the repeated rounded-product chain that computes
(rateInv)^(j+1), for all j<Jr. -/
def mordellRemainderRateInvChainBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellGFxChainBitBudget
    (mordellIntBitWidth (2 ^ p : ℤ))
    (mordellRatInvNumeratorBitBudget p P Q vd)
    (Jr + 1)

/-- Workspace for every raw mulR temporary in that power chain. -/
def mordellRemainderRateInvChainMulWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellGFxMulRWorkspaceBitBudget p
    (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
    (mordellRatInvNumeratorBitBudget p P Q vd)

/-- The literal rate-inverse power chain and all its raw rounded-product
temporaries fit the branch-derived chain workspace. -/
theorem mordellRemainderRateInvChain_rawWorkspace_fits
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) :
    let a := ratInvFx p P Q vn vd
    let T0 := mordellGFxOne p
    let A := mordellIntBitWidth (2 ^ p : ℤ)
    let B := mordellRatInvNumeratorBitBudget p P Q vd
    let C := mordellRemainderRateInvChainBitBudget p P Q vn vd Jr
    type_of% (mordellGFxChain_rawWorkspace_fits p (fun _ => a) T0 A B (Jr + 1)
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (by simp [T0, mordellGFxOne, A])
      (by
        intro n hn
        exact (mordellRemainderRateInvFx_coordinates_fits
          p P Q vn vd hP hvn))) ∧
    type_of% (mordellGFxChain_roundingTemporaries_fits p (fun _ => a) T0 A B
      (Jr + 1)
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (by simp [T0, mordellGFxOne, A])
      (by
        intro n hn
        exact (mordellRemainderRateInvFx_coordinates_fits
          p P Q vn vd hP hvn))) ∧
    (∀ n, n ≤ Jr + 1 →
      (mordellRateInvPowFx p a n).re.natAbs < 2 ^ C ∧
      (mordellRateInvPowFx p a n).im.natAbs < 2 ^ C) := by
  let a : GFx := ratInvFx p P Q vn vd
  let T0 : GFx := mordellGFxOne p
  let A : ℕ := mordellIntBitWidth (2 ^ p : ℤ)
  let B : ℕ := mordellRatInvNumeratorBitBudget p P Q vd
  let C : ℕ := mordellRemainderRateInvChainBitBudget p P Q vn vd Jr
  have hStartRe : T0.re.natAbs < 2 ^ A := by
    exact mordellIntBitWidth_spec (2 ^ p : ℤ)
  have hStartIm : T0.im.natAbs < 2 ^ A := by
    simp [T0, mordellGFxOne, A]
  have hFactor : ∀ n < Jr + 1,
      (a.re).natAbs < 2 ^ B ∧ (a.im).natAbs < 2 ^ B := by
    intro n hn
    exact mordellRemainderRateInvFx_coordinates_fits
      p P Q vn vd hP hvn
  have hchain := mordellGFxChain_rawWorkspace_fits
    p (fun _ => a) T0 A B (Jr + 1) hStartRe hStartIm hFactor
  have hround := mordellGFxChain_roundingTemporaries_fits
    p (fun _ => a) T0 A B (Jr + 1) hStartRe hStartIm hFactor
  have hpow : ∀ n, n ≤ Jr + 1 →
      (mordellRateInvPowFx p a n).re.natAbs < 2 ^ C ∧
      (mordellRateInvPowFx p a n).im.natAbs < 2 ^ C := by
    intro n hn
    have h := hchain.1 n hn
    have heq := mordellRateInvPowFx_eq_chainFx p a n
    simpa [A, B, C, mordellRemainderRateInvChainBitBudget, heq] using h
  exact ⟨hchain, hround, hpow⟩

/-- The rate-inverse powers through `Jr + 1` fit the chain width. -/
theorem mordellRemainderRateInvPow_fits
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) :
    ∀ j, j ≤ Jr →
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1)).re.natAbs <
        2 ^ mordellRemainderRateInvChainBitBudget p P Q vn vd Jr ∧
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1)).im.natAbs <
        2 ^ mordellRemainderRateInvChainBitBudget p P Q vn vd Jr := by
  intro j hj
  obtain ⟨_, _, h⟩ :=
    mordellRemainderRateInvChain_rawWorkspace_fits p P Q vn vd Jr hP hvn
  exact h (j + 1) (by omega)

/-! ## The exact factorial/rate product at each weight index -/

/-- Workspace covering the rate constructor, power chain, factorial
words, and the final factorial-times-rate mulR for every index <Jr. -/
def mordellRemainderWeightStreamWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderRateInvInputWorkspaceBitBudget
      p P Q vn vd +
    mordellRemainderRateInvChainBitBudget p P Q vn vd Jr +
    mordellRemainderRateInvChainMulWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellRemainderFactorialWordBitBudget p Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderFactorialWordBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) +
    mordellGFxMulBitBudget
      (mordellRemainderFactorialWordBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)

/-- Every actual factorial/rate weight word through Jr has bounded output
coordinates, and its final rounded multiplication has the corresponding
raw integer workspace. -/
theorem mordellRemainderWeightStream_rawWorkspace_fits
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) :
    let W := mordellRemainderWeightStreamWorkspaceBitBudget
      p P Q vn vd Jr
    type_of% (mordellRemainderRateInvInputRawWorkspace_fits
      p P Q vn vd hP hvn) ∧
    type_of% (mordellRemainderRateInvChain_rawWorkspace_fits
      p P Q vn vd Jr hP hvn) ∧
    (∀ j, j ≤ Jr →
      (mordellFactorialWord p j).re.natAbs <
          2 ^ mordellRemainderFactorialWordBitBudget p Jr ∧
      (mordellFactorialWord p j).im.natAbs <
          2 ^ mordellRemainderFactorialWordBitBudget p Jr) ∧
    (mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd ≤ W) ∧
    (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr ≤ W) ∧
    (mordellRemainderRateInvChainMulWorkspaceBitBudget
      p P Q vn vd Jr ≤ W) ∧
    (mordellRemainderFactorialWordBitBudget p Jr ≤ W) ∧
    (mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderFactorialWordBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) ≤ W) ∧
    (∀ j, j ≤ Jr →
      (mordellRapproxWeightFxRat p P Q vn vd j).re.natAbs < 2 ^ W ∧
      (mordellRapproxWeightFxRat p P Q vn vd j).im.natAbs < 2 ^ W) ∧
    (∀ j, ∀ hj : j ≤ Jr,
      type_of% (mordellGFxMulR_rawTemporaries_fits p
        (mordellFactorialWord p j)
        (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1))
        (mordellRemainderFactorialWordBitBudget p Jr)
        (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
        (mordellRemainderFactorialWord_fits p Jr j hj).1
        (mordellRemainderFactorialWord_fits p Jr j hj).2
        (mordellRemainderRateInvPow_fits p P Q vn vd Jr hP hvn j hj).1
        (mordellRemainderRateInvPow_fits p P Q vn vd Jr hP hvn j hj).2)) ∧
    (∀ j, ∀ hj : j ≤ Jr,
      type_of% (mordellGFxMulR_roundingTemporaries_fits p
        (mordellFactorialWord p j)
        (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1))
        (mordellRemainderFactorialWordBitBudget p Jr)
        (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
        (mordellRemainderFactorialWord_fits p Jr j hj).1
        (mordellRemainderFactorialWord_fits p Jr j hj).2
        (mordellRemainderRateInvPow_fits p P Q vn vd Jr hP hvn j hj).1
        (mordellRemainderRateInvPow_fits p P Q vn vd Jr hP hvn j hj).2)) := by
  let W := mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr
  let rateInputW := mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd
  let chainW := mordellRemainderRateInvChainBitBudget p P Q vn vd Jr
  let chainMulW :=
    mordellRemainderRateInvChainMulWorkspaceBitBudget p P Q vn vd Jr
  let factorialW := mordellRemainderFactorialWordBitBudget p Jr
  let finalMulW := mordellGFxMulRWorkspaceBitBudget p factorialW chainW
  have hInput :=
    mordellRemainderRateInvInputRawWorkspace_fits p P Q vn vd hP hvn
  have hchain :=
    mordellRemainderRateInvChain_rawWorkspace_fits p P Q vn vd Jr hP hvn
  have hfactor : ∀ j, j ≤ Jr →
      (mordellFactorialWord p j).re.natAbs < 2 ^ factorialW ∧
      (mordellFactorialWord p j).im.natAbs < 2 ^ factorialW := by
    intro j hj
    exact mordellRemainderFactorialWord_fits p Jr j hj
  have hComponents : rateInputW ≤ W ∧ chainW ≤ W ∧
      chainMulW ≤ W ∧ factorialW ≤ W ∧ finalMulW ≤ W := by
    dsimp [W, mordellRemainderWeightStreamWorkspaceBitBudget,
      rateInputW, chainW, chainMulW, factorialW, finalMulW]
    omega
  have hPow : ∀ j, j ≤ Jr →
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1)).re.natAbs <
        2 ^ chainW ∧
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1)).im.natAbs <
        2 ^ chainW := by
    intro j hj
    exact mordellRemainderRateInvPow_fits p P Q vn vd Jr hP hvn j hj
  have hraw := fun j (hj : j ≤ Jr) =>
    mordellGFxMulR_rawTemporaries_fits p
      (mordellFactorialWord p j)
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1))
      factorialW chainW
      (hfactor j hj).1 (hfactor j hj).2
      (hPow j hj).1 (hPow j hj).2
  have hround := fun j (hj : j ≤ Jr) =>
    mordellGFxMulR_roundingTemporaries_fits p
      (mordellFactorialWord p j)
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1))
      factorialW chainW
      (hfactor j hj).1 (hfactor j hj).2
      (hPow j hj).1 (hPow j hj).2
  have hOutput : ∀ j, j ≤ Jr →
      (mordellRapproxWeightFxRat p P Q vn vd j).re.natAbs < 2 ^ W ∧
      (mordellRapproxWeightFxRat p P Q vn vd j).im.natAbs < 2 ^ W := by
    intro j hj
    have hmul := mordellGFxMulR_fits p
      (mordellFactorialWord p j)
      (mordellRateInvPowFx p (ratInvFx p P Q vn vd) (j + 1))
      factorialW chainW
      (hfactor j hj).1 (hfactor j hj).2
      (hPow j hj).1 (hPow j hj).2
    have hre := hmul.1
    have him := hmul.2
    have hmulOutW : mordellGFxMulBitBudget factorialW chainW ≤ W := by
      dsimp [W, mordellRemainderWeightStreamWorkspaceBitBudget,
        factorialW, chainW]
      omega
    constructor
    · simpa [mordellRapproxWeightFxRat, mordellFactorialRateWeightFx] using
        lt_of_lt_of_le hre (mordellTwoPow_mono hmulOutW)
    · simpa [mordellRapproxWeightFxRat, mordellFactorialRateWeightFx] using
        lt_of_lt_of_le him (mordellTwoPow_mono hmulOutW)
  exact ⟨hInput, hchain, hfactor, hComponents.1, hComponents.2.1,
    hComponents.2.2.1, hComponents.2.2.2.1, hComponents.2.2.2.2,
    hOutput, fun j hj => hraw j hj, fun j hj => hround j hj⟩


/-- The literal sqrt2 constructor workspace simplifies to a linear parameter bound.  The product
budget adds the two factor widths -- `width 2 = 2` and `width (4^Q) = 2Q+1` -- so the workspace is
`max (2Q+1) (2Q+3) = 2Q+3`, and it dominates the radicand width. -/
theorem mordellSqrt2FxWorkspaceBitBudget_eq_linear (Q : ℕ) :
    mordellSqrt2FxWorkspaceBitBudget Q = 2 * Q + 3 := by
  unfold mordellSqrt2FxWorkspaceBitBudget
    mordellSqrt2FxBitBudget mordellNatMulBitBudget
  omega



/-! ## Linearized transcendental constructor workspace -/

/-- A single explicit upper bound for the complete literal Machin-pi
workspace. It covers the odd indices, powers of 239, denominator
products, dyadic dividends, signed partial sums, and final piFx word. -/
def mordellPiWorkspaceParameterBitBudget (P : ℕ) : ℕ :=
  20 * (P + 1) +
    2 * mordellNatBitWidth (2 * P + 1) +
    2 * mordellNatBitWidth P + 10

/-- The full Machin workspace is bounded by a linear expression in P
and the two remaining logarithmic index widths. -/
theorem mordellPiWorkspaceBitBudget_le_parameter
    (P : ℕ) :
    mordellPiWorkspaceBitBudget P ≤
      mordellPiWorkspaceParameterBitBudget P := by
  have h239 : mordellNatBitWidth 239 = 8 := by
    norm_num [mordellNatBitWidth]
  unfold mordellPiWorkspaceBitBudget
    mordellPiWorkspaceParameterBitBudget
    mordellPiAtanDenominatorBitBudget
    mordellPiAtanSumBitBudget mordellPiFxBitBudget
  -- `mordellPiFxBitBudget` expands to an expression that mentions `mordellPiAtanSumBitBudget`
  -- again, and `unfold` has already passed that constant, so clear the new occurrences.
  unfold mordellPiAtanSumBitBudget
  rw [h239]
  simp only [Nat.max_le]
  omega

/-- Reciprocal-rate input workspace after replacing the two
transcendental constructor workspaces by explicit parameter bounds.
The rounded-division and rational product-tree terms remain exact. -/
def mordellRemainderRateInvInputParameterWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) : ℕ :=
  mordellPiWorkspaceParameterBitBudget P +
    (2 * Q + 3) +
    (max
      (mordellRatInvNumeratorExplicitBitBudget p P Q vd + 1)
      (mordellRatInvDenominatorExplicitBitBudget P Q vn) + 1) +
    (p + 1) + (P + 1) + (Q + 1)

/-- The exact reciprocal-rate input workspace is dominated by the
parameterized constructor envelope. This eliminates both the nested
Machin maximum and the sqrt2 constructor workspace from the endpoint. -/
theorem mordellRemainderRateInvInputExplicitWorkspaceBitBudget_le_parameter
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellRemainderRateInvInputExplicitWorkspaceBitBudget
        p P Q vn vd ≤
      mordellRemainderRateInvInputParameterWorkspaceBitBudget
        p P Q vn vd := by
  unfold mordellRemainderRateInvInputExplicitWorkspaceBitBudget
    mordellRemainderRateInvInputParameterWorkspaceBitBudget
  have hpi := mordellPiWorkspaceBitBudget_le_parameter P
  have hsqrt := mordellSqrt2FxWorkspaceBitBudget_eq_linear Q
  rw [hsqrt]
  omega



/-! ## Exact dyadic-range reduction and the complete weight-stream envelope -/

/-- The largest width among the dyadic words through exponent n is
exactly n+1. This removes the three recursively defined range maxima
from the reciprocal-rate constructor workspace. -/
theorem mordellRemainderIntRangeMax_two_pow_eq (n : ℕ) :
    mordellRemainderIntRangeMax n (fun i => (2 : ℤ) ^ i) = n + 1 := by
  induction n with
  | zero =>
      have h1 : mordellIntBitWidth (1 : ℤ) = 1 := by
        unfold mordellIntBitWidth mordellNatBitWidth
        first
        | norm_num
        | simp [Nat.log_one_right]
      simp [mordellRemainderIntRangeMax, h1]
  | succ n ih =>
      rw [mordellRemainderIntRangeMax, ih,
        mordellIntBitWidth_two_pow_local]
      omega

/-- The explicit reciprocal-rate workspace is definitionally exact
after reducing the three dyadic range maxima and the rational product
leaf widths. -/
theorem mordellRemainderRateInvInputWorkspaceBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd =
      mordellRemainderRateInvInputExplicitWorkspaceBitBudget
        p P Q vn vd := by
  unfold mordellRemainderRateInvInputWorkspaceBitBudget
    mordellRemainderRateInvInputExplicitWorkspaceBitBudget
  rw [mordellRatInvNumeratorBitBudget_eq_explicit,
    mordellRatInvDenominatorBitBudget_eq_explicit,
    mordellRemainderIntRangeMax_two_pow_eq,
    mordellRemainderIntRangeMax_two_pow_eq,
    mordellRemainderIntRangeMax_two_pow_eq]
  rfl

/-- The source-defined reciprocal-rate constructor workspace is
bounded by the fully parameterized Machin/sqrt2/rational envelope. -/
theorem mordellRemainderRateInvInputWorkspaceBitBudget_le_parameter
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd ≤
      mordellRemainderRateInvInputParameterWorkspaceBitBudget
        p P Q vn vd := by
  rw [mordellRemainderRateInvInputWorkspaceBitBudget_eq_explicit]
  exact mordellRemainderRateInvInputExplicitWorkspaceBitBudget_le_parameter
    p P Q vn vd

/-- Full source-derived factorial/rate stream with its reciprocal-rate
constructor replaced by the parameter-only constructor envelope. The
remaining chain and factorial-prefix maxima are retained exactly. -/
def mordellRemainderWeightStreamParameterWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderRateInvInputParameterWorkspaceBitBudget
      p P Q vn vd +
    mordellRemainderRateInvChainBitBudget p P Q vn vd Jr +
    mordellRemainderRateInvChainMulWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellRemainderFactorialWordBitBudget p Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderFactorialWordBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) +
    mordellGFxMulBitBudget
      (mordellRemainderFactorialWordBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)

/-- The complete literal weight-stream workspace is bounded by the
parameterized constructor envelope plus its unchanged power-chain,
factorial, and final-product costs. -/
theorem mordellRemainderWeightStreamWorkspaceBitBudget_le_parameter
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderWeightStreamWorkspaceBitBudget
        p P Q vn vd Jr ≤
      mordellRemainderWeightStreamParameterWorkspaceBitBudget
        p P Q vn vd Jr := by
  unfold mordellRemainderWeightStreamWorkspaceBitBudget
    mordellRemainderWeightStreamParameterWorkspaceBitBudget
  have h := mordellRemainderRateInvInputWorkspaceBitBudget_le_parameter
    p P Q vn vd
  omega

end ThreeTen
end DirichletDivisor
