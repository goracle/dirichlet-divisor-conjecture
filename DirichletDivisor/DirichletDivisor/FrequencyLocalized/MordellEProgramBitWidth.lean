module

public import DirichletDivisor.FrequencyLocalized.MordellGFxMulBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Branch-specific width bounds for the integer Mordell E programs

This module specializes the generic GFx chain and accumulation bounds to
the two actual branches of the executable E evaluator.

For the Watson branch, the index-dependent factor is
i * (2m+1) * rhoRe. Its width is bounded uniformly over m<N, and the
coordinate widths are propagated through watsonPh, sumFx, and the final
multiplication by ratInvFx.

For the entire-series branch, the even and odd ratio numerators are wFx
and 2*wFx. Their rounded quotients cannot exceed those numerators in
absolute value. The initial square-root words, both chains, the pairwise
even/odd addition, and the final sumFx are all included.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Monotonicity of powers of two in their natural exponent. -/
theorem mordellTwoPow_mono {a b : ℕ} (hab : a ≤ b) :
    2 ^ a ≤ 2 ^ b := by
  have hdiff : a + (b - a) = b := by omega
  calc
    2 ^ a = 2 ^ a * 1 := by simp
    _ ≤ 2 ^ a * 2 ^ (b - a) :=
      Nat.mul_le_mul_left _ (Nat.one_le_two_pow _)
    _ = 2 ^ (a + (b - a)) := (pow_add 2 a (b - a)).symm
    _ = 2 ^ b := by rw [hdiff]

/-- Width of the Watson factor at all indices below N. -/
def mordellWatsonFactorBitBudget
    (N rhoWidth : ℕ) : ℕ :=
  rhoWidth + mordellNatBitWidth (2 * N + 1)

/-- The integer coefficient 2m+1 fits the uniform width budget for m<N. -/
theorem mordellWatsonIndexCoefficient_fits
    (m N : ℕ) (hm : m < N) :
    (2 * (m : ℤ) + 1).natAbs <
      2 ^ mordellNatBitWidth (2 * N + 1) := by
  have hnat : 2 * m + 1 ≤ 2 * N + 1 := by omega
  have hpow : 2 * m + 1 < 2 ^ mordellNatBitWidth (2 * N + 1) :=
    lt_of_le_of_lt hnat (mordellNatBitWidth_spec (2 * N + 1))
  have hpos : (0 : ℝ) ≤ ((2 * (m : ℤ) + 1 : ℤ) : ℝ) := by positivity
  have habs :
      ((2 * (m : ℤ) + 1).natAbs : ℝ) = 2 * (m : ℝ) + 1 := by
    rw [mordellIntNatAbsCast, abs_of_nonneg hpos]
    push_cast
    ring
  have hreal :
      ((2 * (m : ℤ) + 1).natAbs : ℝ) <
        (2 ^ mordellNatBitWidth (2 * N + 1) : ℕ) := by
    rw [habs]
    exact_mod_cast hpow
  exact_mod_cast hreal

/-- The recursive Watson powers are the generic fixed-point chain with
the actual odd-index factors. -/
theorem mordellWatsonPh_eq_chain
    (p : ℕ) (rhoRe : ℤ) (n : ℕ) :
    GFx.watsonPh p rhoRe n =
      GFx.chainFx p
        (fun m => ⟨0, (2 * (m : ℤ) + 1) * rhoRe⟩)
        ⟨(2 : ℤ) ^ p, 0⟩ n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp [GFx.watsonPh, GFx.chainFx, ih]

/-- Every actual Watson factor below N fits the uniform coordinate budget. -/
theorem mordellWatsonFactors_fits
    (N : ℕ) (rhoRe : ℤ) (rhoWidth : ℕ)
    (hrho : rhoRe.natAbs < 2 ^ rhoWidth) :
    ∀ m < N,
      (⟨0, (2 * (m : ℤ) + 1) * rhoRe⟩ : GFx).re.natAbs <
          2 ^ mordellWatsonFactorBitBudget N rhoWidth ∧
      (⟨0, (2 * (m : ℤ) + 1) * rhoRe⟩ : GFx).im.natAbs <
          2 ^ mordellWatsonFactorBitBudget N rhoWidth := by
  intro m hm
  have hcoef := mordellWatsonIndexCoefficient_fits m N hm
  have hprod := mordellIntMul_fits
    (2 * (m : ℤ) + 1) rhoRe
    (mordellNatBitWidth (2 * N + 1)) rhoWidth hcoef hrho
  constructor
  · simp
  · change ((2 * (m : ℤ) + 1) * rhoRe).natAbs <
      2 ^ mordellWatsonFactorBitBudget N rhoWidth
    simpa [mordellWatsonFactorBitBudget, mordellIntMulBitBudget, Nat.add_comm] using hprod

/-- Coordinate width of all Watson powers with index at most N. -/
def mordellWatsonPowerBitBudget
    (p N : ℕ) (rhoWidth : ℕ) : ℕ :=
  mordellGFxChainBitBudget
    (mordellIntBitWidth (2 ^ p : ℤ))
    (mordellWatsonFactorBitBudget N rhoWidth) N

/-- Coordinate width of the accumulated Watson power sum. -/
def mordellWatsonSumBitBudget
    (p N : ℕ) (rhoWidth : ℕ) : ℕ :=
  mordellWatsonPowerBitBudget p N rhoWidth +
    mordellNatBitWidth N

/-- Output coordinate width of the complete Watson branch, including
the final rounded multiplication by the reciprocal-rate word. -/
def mordellWatsonProgramBitBudget
    (p P Q N sn sd vn vd : ℕ) : ℕ :=
  mordellGFxMulBitBudget
    (mordellRatInvNumeratorBitBudget p P Q vd)
    (mordellWatsonSumBitBudget p N
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd))

/-- Branch-specific bit-width certificate for the actual Watson evaluator. -/
theorem mordellWatsonFxProgram_fits
    (p P Q N sn sd vn vd : ℕ)
    (hP : 10 ≤ P) (hsd : 0 < sd) (hvn : 0 < vn) :
    (GFx.watsonFx p N
      (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)
      (ratInvFx p P Q (vn : ℤ) vd)).re.natAbs <
        2 ^ mordellWatsonProgramBitBudget p P Q N sn sd vn vd ∧
    (GFx.watsonFx p N
      (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)
      (ratInvFx p P Q (vn : ℤ) vd)).im.natAbs <
        2 ^ mordellWatsonProgramBitBudget p P Q N sn sd vn vd := by
  let rhoWidth := mordellRhoNumeratorBitBudget p P (sn : ℤ) vd
  let factorWidth := mordellWatsonFactorBitBudget N rhoWidth
  let initialWidth := mordellIntBitWidth (2 ^ p : ℤ)
  let powerWidth := mordellWatsonPowerBitBudget p N rhoWidth
  let sumWidth := mordellWatsonSumBitBudget p N rhoWidth
  let rateWidth := mordellRatInvNumeratorBitBudget p P Q vd
  have hrho : (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd).natAbs <
      2 ^ rhoWidth := by
    exact rhoRe_bitWidth_fits p P (sn : ℤ) (vn : ℤ) sd vd hP hsd hvn
  have hfactor := mordellWatsonFactors_fits N
    (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd) rhoWidth hrho
  have hinitialRe :
      ((2 : ℤ) ^ p).natAbs < 2 ^ initialWidth :=
    mordellIntBitWidth_spec (2 ^ p : ℤ)
  have hinitialIm : (0 : ℤ).natAbs < 2 ^ initialWidth := by
    simp [initialWidth]
  have hchain := mordellGFxChain_fits p
    (fun m => (⟨0, (2 * (m : ℤ) + 1) *
      rhoRe p P (sn : ℤ) (vn : ℤ) sd vd⟩ : GFx))
    (⟨(2 : ℤ) ^ p, 0⟩ : GFx)
    initialWidth factorWidth N
    hinitialRe hinitialIm hfactor
  have hpower : ∀ m ≤ N,
      (GFx.watsonPh p (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd) m).re.natAbs <
          2 ^ (mordellGFxChainBitBudget initialWidth factorWidth m) ∧
      (GFx.watsonPh p (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd) m).im.natAbs <
          2 ^ (mordellGFxChainBitBudget initialWidth factorWidth m) := by
    intro m hm
    rw [mordellWatsonPh_eq_chain]
    exact hchain m hm
  have hterms : ∀ m < N,
      (GFx.watsonPh p (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd) m).re.natAbs <
          2 ^ powerWidth ∧
      (GFx.watsonPh p (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd) m).im.natAbs <
          2 ^ powerWidth := by
    intro m hm
    have h := hpower m (Nat.le_of_lt hm)
    have hbudget :
        mordellGFxChainBitBudget initialWidth factorWidth m ≤ powerWidth := by
      dsimp [powerWidth, mordellWatsonPowerBitBudget]
      exact Nat.add_le_add_left
        (Nat.mul_le_mul_right (factorWidth + 1) (Nat.le_of_lt hm)) initialWidth
    have hpow := mordellTwoPow_mono hbudget
    exact ⟨lt_of_lt_of_le h.1 hpow, lt_of_lt_of_le h.2 hpow⟩
  have hsum := mordellGFxSumFx_fits
    (GFx.watsonPh p (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd))
    N powerWidth hterms
  have hrateRe :
      (ratInvRe p P Q (vn : ℤ) vd).natAbs < 2 ^ rateWidth :=
    ratInvRe_bitWidth_fits p P Q (vn : ℤ) vd hP hvn
  have hrateIm :
      (-(ratInvRe p P Q (vn : ℤ) vd)).natAbs < 2 ^ rateWidth := by
    simpa using hrateRe
  have hmul := mordellGFxMulR_fits p
    (ratInvFx p P Q (vn : ℤ) vd)
    (GFx.sumFx
      (GFx.watsonPh p (rhoRe p P (sn : ℤ) (vn : ℤ) sd vd)) N)
    rateWidth sumWidth hrateRe hrateIm hsum.1 hsum.2
  simpa [GFx.watsonFx, mordellWatsonProgramBitBudget,
    mordellWatsonSumBitBudget, mordellWatsonPowerBitBudget,
    mordellWatsonFactorBitBudget, mordellGFxMulBitBudget,
    rhoWidth, factorWidth, initialWidth, powerWidth, sumWidth, rateWidth] using hmul

/-! ## Entire-series even/odd ratio chains -/

/-- Initial coordinate-width budget for the concrete entire-series starts. -/
def mordellEntireStartBitBudget
    (p vn sd : ℕ) : ℕ :=
  max (mordellSqrtRatFxBitBudget p sd)
    (mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2))

/-- Uniform width of the even and odd ratio words. The odd numerator is
2*wFx, while the even numerator is wFx. -/
def mordellEntireRatioBitBudget
    (p P vn vd sn sd : ℕ) : ℕ :=
  mordellWFxRatNumeratorBitBudget p P vn sd +
    mordellIntBitWidth (2 : ℤ)

/-- Coordinate width of either entire-series chain after K products. -/
def mordellEntireChainBitBudget
    (p P vn vd sn sd K : ℕ) : ℕ :=
  mordellGFxChainBitBudget
    (mordellEntireStartBitBudget p vn sd)
    (mordellEntireRatioBitBudget p P vn vd sn sd) K

/-- Output coordinate width of the entire-series fallback, including
the exact even/odd additions and the final sumFx. -/
def mordellEntireProgramBitBudget
    (p P vn vd sn sd K : ℕ) : ℕ :=
  mordellEntireChainBitBudget p P vn vd sn sd K + 1 +
    mordellNatBitWidth K

/-- The actual even ratio word has the uniform width bound. -/
theorem mordellEntireEvenRatio_fits
    (j : ℕ) (wFx : ℤ) (W B : ℕ)
    (hw : wFx.natAbs < 2 ^ W)
    (hWB : W ≤ B) :
    (GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1))).re.natAbs < 2 ^ B ∧
    (GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1))).im.natAbs < 2 ^ B := by
  have hden : (0 : ℤ) < (j : ℤ) + 1 := by omega
  have hquot := mordellRdivG_fits wFx ((j : ℤ) + 1) W hden hw
  have hpow := mordellTwoPow_mono hWB
  constructor
  · simp [GFx.imagG]
  · change (GFx.rdivG wFx ((j : ℤ) + 1)).natAbs < 2 ^ B
    exact lt_of_lt_of_le (lt_of_le_of_lt hquot hw) hpow

/-- The actual odd ratio word has the uniform width bound. -/
theorem mordellEntireOddRatio_fits
    (j : ℕ) (wFx : ℤ) (W B : ℕ)
    (hw : wFx.natAbs < 2 ^ W)
    (hB : B = W + mordellIntBitWidth (2 : ℤ)) :
    (GFx.imagG (GFx.rdivG (2 * wFx) (2 * (j : ℤ) + 3))).re.natAbs < 2 ^ B ∧
    (GFx.imagG (GFx.rdivG (2 * wFx) (2 * (j : ℤ) + 3))).im.natAbs < 2 ^ B := by
  have hden : (0 : ℤ) < 2 * (j : ℤ) + 3 := by omega
  have htwo := mordellIntBitWidth_spec (2 : ℤ)
  have hnum := mordellIntMul_fits
    (2 : ℤ) wFx (mordellIntBitWidth (2 : ℤ)) W htwo hw
  have hquot := mordellRdivG_fits (2 * wFx)
    (2 * (j : ℤ) + 3) B hden (by simpa [hB, mordellIntMulBitBudget, Nat.add_comm] using hnum)
  constructor
  · simp [GFx.imagG]
  · change (GFx.rdivG (2 * wFx) (2 * (j : ℤ) + 3)).natAbs < 2 ^ B
    exact hquot

/-- Branch-specific bit-width certificate for the actual entire-series
program with its concrete integer square-root starting words. -/
theorem mordellEntireFxProgram_fits
    (p P K vn vd sn sd : ℕ)
    (hvd : 0 < vd) (hsn : 0 < sn) :
    (GFx.entireFx p (wFxRat p P vn vd sn sd)
      ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
      ⟨-(sqrtRatFx p ((vn * sd) ^ 2)
          (2 * (vd * sn) ^ 2) : ℤ),
        -(sqrtRatFx p ((vn * sd) ^ 2)
          (2 * (vd * sn) ^ 2) : ℤ)⟩ K).re.natAbs <
        2 ^ mordellEntireProgramBitBudget p P vn vd sn sd K ∧
    (GFx.entireFx p (wFxRat p P vn vd sn sd)
      ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
      ⟨-(sqrtRatFx p ((vn * sd) ^ 2)
          (2 * (vd * sn) ^ 2) : ℤ),
        -(sqrtRatFx p ((vn * sd) ^ 2)
          (2 * (vd * sn) ^ 2) : ℤ)⟩ K).im.natAbs <
        2 ^ mordellEntireProgramBitBudget p P vn vd sn sd K := by
  let wFx := wFxRat p P vn vd sn sd
  let E0 : GFx := ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩
  let oWord : ℤ :=
    (sqrtRatFx p ((vn * sd) ^ 2)
      (2 * (vd * sn) ^ 2) : ℤ)
  let O0 : GFx := ⟨-oWord, -oWord⟩
  let A := mordellEntireStartBitBudget p vn sd
  let W := mordellWFxRatNumeratorBitBudget p P vn sd
  let B := mordellEntireRatioBitBudget p P vn vd sn sd
  let chainWidth := mordellEntireChainBitBudget p P vn vd sn sd K
  let termWidth := chainWidth + 1
  let sumWidth := termWidth + mordellNatBitWidth K
  have hw : wFx.natAbs < 2 ^ W := by
    exact wFxRat_bitWidth_fits p P vn vd sn sd hvd hsn
  have hWle : W ≤ B := by
    dsimp [B, W, mordellEntireRatioBitBudget]
    omega
  have hEroot := mordellEntireE0InitialWord_fits p sn sd
  have hOroot := mordellEntireO0InitialWord_fits p vn vd sn sd
  have hAeven : mordellSqrtRatFxBitBudget p sd ≤ A := by
    dsimp [A, mordellEntireStartBitBudget]
    exact le_max_left _ _
  have hAodd :
      mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) ≤ A := by
    dsimp [A, mordellEntireStartBitBudget]
    exact le_max_right _ _
  have hErootInt :
      (sqrtRatFx p sd (4 * sn) : ℤ).natAbs <
        2 ^ mordellSqrtRatFxBitBudget p sd := by
    simpa using hEroot
  have hOrootInt :
      oWord.natAbs <
        2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) := by
    simpa [oWord] using hOroot
  have hE0Re : E0.re.natAbs < 2 ^ A := by
    dsimp [E0]
    exact lt_of_lt_of_le hErootInt (mordellTwoPow_mono hAeven)
  have hE0Im : E0.im.natAbs < 2 ^ A := by
    simp [E0, A]
  have hO0Re : O0.re.natAbs < 2 ^ A := by
    dsimp [O0]
    have h := lt_of_lt_of_le hOrootInt (mordellTwoPow_mono hAodd)
    simpa [oWord] using h
  have hO0Im : O0.im.natAbs < 2 ^ A := by
    dsimp [O0]
    have h := lt_of_lt_of_le hOrootInt (mordellTwoPow_mono hAodd)
    simpa [oWord] using h
  have hevenFactor :
      ∀ j < K,
        (GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1))).re.natAbs <
          2 ^ B ∧
        (GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1))).im.natAbs <
          2 ^ B := by
    intro j hj
    exact mordellEntireEvenRatio_fits j wFx W B hw hWle
  have hoddFactor :
      ∀ j < K,
        (GFx.imagG (GFx.rdivG (2 * wFx)
          (2 * (j : ℤ) + 3))).re.natAbs <
            2 ^ B ∧
        (GFx.imagG (GFx.rdivG (2 * wFx)
          (2 * (j : ℤ) + 3))).im.natAbs <
            2 ^ B := by
    intro j hj
    have hB : B = W + mordellIntBitWidth (2 : ℤ) := by
      rfl
    exact mordellEntireOddRatio_fits j wFx W B hw hB
  have hevenChain := mordellGFxChain_fits p
    (fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1)))
    E0 A B K hE0Re hE0Im hevenFactor
  have hoddChain := mordellGFxChain_fits p
    (fun j => GFx.imagG (GFx.rdivG (2 * wFx)
      (2 * (j : ℤ) + 3)))
    O0 A B K hO0Re hO0Im hoddFactor
  have hbudget :
      mordellGFxChainBitBudget A B K = chainWidth := by
    rfl
  have hterms :
      ∀ k < K,
        (GFx.add
          (GFx.chainFx p
            (fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1)))
            E0 k)
          (GFx.chainFx p
            (fun j => GFx.imagG (GFx.rdivG (2 * wFx)
              (2 * (j : ℤ) + 3)))
            O0 k)).re.natAbs < 2 ^ termWidth ∧
        (GFx.add
          (GFx.chainFx p
            (fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1)))
            E0 k)
          (GFx.chainFx p
            (fun j => GFx.imagG (GFx.rdivG (2 * wFx)
              (2 * (j : ℤ) + 3)))
            O0 k)).im.natAbs < 2 ^ termWidth := by
    intro k hk
    have he := hevenChain k (Nat.le_of_lt hk)
    have ho := hoddChain k (Nat.le_of_lt hk)
    have hmono :
        mordellGFxChainBitBudget A B k ≤ chainWidth := by
      dsimp [chainWidth, mordellEntireChainBitBudget,
        mordellGFxChainBitBudget]
      exact Nat.add_le_add_left
        (Nat.mul_le_mul_right (B + 1) (Nat.le_of_lt hk)) A
    have hpow := mordellTwoPow_mono hmono
    have her : (GFx.chainFx p
        (fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1)))
        E0 k).re.natAbs < 2 ^ chainWidth :=
      lt_of_lt_of_le he.1 hpow
    have hei : (GFx.chainFx p
        (fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1)))
        E0 k).im.natAbs < 2 ^ chainWidth :=
      lt_of_lt_of_le he.2 hpow
    have hor : (GFx.chainFx p
        (fun j => GFx.imagG (GFx.rdivG (2 * wFx)
          (2 * (j : ℤ) + 3)))
        O0 k).re.natAbs < 2 ^ chainWidth :=
      lt_of_lt_of_le ho.1 hpow
    have hoi : (GFx.chainFx p
        (fun j => GFx.imagG (GFx.rdivG (2 * wFx)
          (2 * (j : ℤ) + 3)))
        O0 k).im.natAbs < 2 ^ chainWidth :=
      lt_of_lt_of_le ho.2 hpow
    constructor
    · change (_ + _).natAbs < 2 ^ termWidth
      have hadd := mordellNatAddSameBudget_fits
        _ _ chainWidth her hor
      exact (mordellIntNatAbs_add_le _ _).trans_lt hadd
    · change (_ + _).natAbs < 2 ^ termWidth
      have hadd := mordellNatAddSameBudget_fits
        _ _ chainWidth hei hoi
      exact (mordellIntNatAbs_add_le _ _).trans_lt hadd
  have hsum := mordellGFxSumFx_fits
    (fun k =>
      GFx.add
        (GFx.chainFx p
          (fun j => GFx.imagG (GFx.rdivG wFx ((j : ℤ) + 1)))
          E0 k)
        (GFx.chainFx p
          (fun j => GFx.imagG (GFx.rdivG (2 * wFx)
            (2 * (j : ℤ) + 3)))
          O0 k))
    K termWidth hterms
  have hRe : (GFx.entireFx p wFx E0 O0 K).re.natAbs <
      2 ^ sumWidth := by
    have h := hsum.1
    simpa [GFx.entireFx, sumWidth, termWidth, hbudget,
      E0, O0, wFx] using h
  have hIm : (GFx.entireFx p wFx E0 O0 K).im.natAbs <
      2 ^ sumWidth := by
    have h := hsum.2
    simpa [GFx.entireFx, sumWidth, termWidth, hbudget,
      E0, O0, wFx] using h
  constructor
  · simpa [mordellEntireProgramBitBudget, mordellEntireChainBitBudget,
      mordellEntireStartBitBudget, mordellEntireRatioBitBudget,
      mordellWFxRatNumeratorBitBudget,
      sumWidth, termWidth, chainWidth, A, B, W, wFx, E0, O0, oWord] using hRe
  · simpa [mordellEntireProgramBitBudget, mordellEntireChainBitBudget,
      mordellEntireStartBitBudget, mordellEntireRatioBitBudget,
      sumWidth, termWidth, chainWidth, A, B, W, wFx, E0, O0, oWord] using hIm


/-! ## The actual Nat/Bool dispatcher -/

/-- Branch-dependent output width for the fully executable E dispatcher. -/
def mordellEFxEffectiveProgramBitBudget
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    mordellWatsonProgramBitBudget p P Q N sn sd vn vd
  else
    mordellEntireProgramBitBudget p P vn vd sn sd
      (mordellEntireCutoff sn sd vn vd m)

/-- The complete Nat/Bool E dispatcher has a branch-specific uniform
coordinate-width certificate. The true selector case uses its certified
positive-v premise to discharge the Watson input-width theorem; the false
case uses the integer-cutoff entire-series width theorem. -/
theorem mordellEFxEffectiveProgram_fits
    (p P Q m N sn sd vn vd : ℕ)
    (hP : 10 ≤ P) (hsn : 0 < sn) (hsd : 0 < sd) (hvd : 0 < vd) :
    (mordellEFxEffective p P Q sn sd vn vd m N).re.natAbs <
        2 ^ mordellEFxEffectiveProgramBitBudget p P Q m N sn sd vn vd ∧
    (mordellEFxEffective p P Q sn sd vn vd m N).im.natAbs <
        2 ^ mordellEFxEffectiveProgramBitBudget p P Q m N sn sd vn vd := by
  by_cases hsel : mordellWatsonSafeSelector N sn sd vn vd = true
  · have hcond :
        0 < vn ∧
          (4 * N + 2) * vd ^ 2 * sn ≤ 3 * vn ^ 2 * sd :=
      of_decide_eq_true (by
        simpa [mordellWatsonSafeSelector] using hsel)
    rw [mordellEFxEffective_watson_branch
      p P Q sn sd vn vd m N hsel]
    simpa [mordellEFxEffectiveProgramBitBudget, hsel] using
      (mordellWatsonFxProgram_fits p P Q N sn sd vn vd
        hP hsd hcond.1)
  · have hfalse :
        mordellWatsonSafeSelector N sn sd vn vd = false := by
      cases hs : mordellWatsonSafeSelector N sn sd vn vd with
      | false => rfl
      | true => exact (hsel hs).elim
    rw [mordellEFxEffective_entire_branch
      p P Q sn sd vn vd m N hfalse]
    simpa [mordellEFxEffectiveProgramBitBudget, hfalse] using
      (mordellEntireFxProgram_fits p P
        (mordellEntireCutoff sn sd vn vd m)
        vn vd sn sd hvd hsn)

end ThreeTen
end DirichletDivisor
