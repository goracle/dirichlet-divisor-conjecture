module

public import DirichletDivisor.FrequencyLocalized.MordellPiWorkspaceBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Raw workspaces for rational E input constructors

This module composes the already-proved pi workspace with the literal
rounded divisions that construct rhoRe, ratInvRe, and wFxRat. It separately
bounds the power, radicand, quotient, and integer-square-root words used by
sqrt2Fx and the two entire-series initial terms.

The resulting Watson/entire input workspaces are computable functions of
the integer rational data and the chosen precision parameters. They are
designed to be max-combined with the iterative-core workspace.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Reusable multiplication-tree and dyadic-prefix bounds -/

/-- Every multiplication node in the source tree
`(x*y*z)*(u*v)` fits the sum of the five leaf-width budgets. -/
theorem mordellIntMul5Tree_fits
    (x y z u v : ℤ) (A B C D E : ℕ)
    (hx : x.natAbs < 2 ^ A) (hy : y.natAbs < 2 ^ B)
    (hz : z.natAbs < 2 ^ C) (hu : u.natAbs < 2 ^ D)
    (hv : v.natAbs < 2 ^ E) :
    (x.natAbs < 2 ^ (A + B + C + D + E)) ∧
    (y.natAbs < 2 ^ (A + B + C + D + E)) ∧
    (z.natAbs < 2 ^ (A + B + C + D + E)) ∧
    (u.natAbs < 2 ^ (A + B + C + D + E)) ∧
    (v.natAbs < 2 ^ (A + B + C + D + E)) ∧
    ((x * y).natAbs < 2 ^ (A + B + C + D + E)) ∧
    (((x * y) * z).natAbs < 2 ^ (A + B + C + D + E)) ∧
    ((u * v).natAbs < 2 ^ (A + B + C + D + E)) ∧
    ((((x * y) * z) * (u * v)).natAbs <
      2 ^ (A + B + C + D + E)) := by
  have hxy := mordellIntMul_fits x y A B hx hy
  have hxyz := mordellIntMul_fits (x * y) z (A + B) C hxy hz
  have huv := mordellIntMul_fits u v D E hu hv
  have hfull := mordellIntMul_fits ((x * y) * z) (u * v)
    (A + B + C) (D + E) hxyz huv
  have hA : A ≤ A + B + C + D + E := by omega
  have hB : B ≤ A + B + C + D + E := by omega
  have hC : C ≤ A + B + C + D + E := by omega
  have hD : D ≤ A + B + C + D + E := by omega
  have hE : E ≤ A + B + C + D + E := by omega
  have hAB : A + B ≤ A + B + C + D + E := by omega
  have hABC : A + B + C ≤ A + B + C + D + E := by omega
  have hDE : D + E ≤ A + B + C + D + E := by omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact lt_of_lt_of_le hx (mordellTwoPow_mono hA)
  · exact lt_of_lt_of_le hy (mordellTwoPow_mono hB)
  · exact lt_of_lt_of_le hz (mordellTwoPow_mono hC)
  · exact lt_of_lt_of_le hu (mordellTwoPow_mono hD)
  · exact lt_of_lt_of_le hv (mordellTwoPow_mono hE)
  · exact lt_of_lt_of_le hxy (mordellTwoPow_mono hAB)
  · exact lt_of_lt_of_le hxyz (mordellTwoPow_mono hABC)
  · exact lt_of_lt_of_le huv (mordellTwoPow_mono hDE)
  · exact lt_of_lt_of_le hfull (mordellTwoPow_mono (by omega))

/-- Every multiplication node in a four-factor left-associated product
fits the sum of its four leaf-width budgets. -/
theorem mordellIntMul4Chain_fits
    (x y z u : ℤ) (A B C D : ℕ)
    (hx : x.natAbs < 2 ^ A) (hy : y.natAbs < 2 ^ B)
    (hz : z.natAbs < 2 ^ C) (hu : u.natAbs < 2 ^ D) :
    (x.natAbs < 2 ^ (A + B + C + D)) ∧
    (y.natAbs < 2 ^ (A + B + C + D)) ∧
    (z.natAbs < 2 ^ (A + B + C + D)) ∧
    (u.natAbs < 2 ^ (A + B + C + D)) ∧
    ((x * y).natAbs < 2 ^ (A + B + C + D)) ∧
    (((x * y) * z).natAbs < 2 ^ (A + B + C + D) ) ∧
    ((((x * y) * z) * u).natAbs < 2 ^ (A + B + C + D)) := by
  have hxy := mordellIntMul_fits x y A B hx hy
  have hxyz := mordellIntMul_fits (x * y) z (A + B) C hxy hz
  have hxyzu := mordellIntMul_fits ((x * y) * z) u (A + B + C) D hxyz hu
  have hA : A ≤ A + B + C + D := by omega
  have hB : B ≤ A + B + C + D := by omega
  have hC : C ≤ A + B + C + D := by omega
  have hD : D ≤ A + B + C + D := by omega
  have hAB : A + B ≤ A + B + C + D := by omega
  have hABC : A + B + C ≤ A + B + C + D := by omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact lt_of_lt_of_le hx (mordellTwoPow_mono hA)
  · exact lt_of_lt_of_le hy (mordellTwoPow_mono hB)
  · exact lt_of_lt_of_le hz (mordellTwoPow_mono hC)
  · exact lt_of_lt_of_le hu (mordellTwoPow_mono hD)
  · exact lt_of_lt_of_le hxy (mordellTwoPow_mono hAB)
  · exact lt_of_lt_of_le hxyz (mordellTwoPow_mono hABC)
  · exact lt_of_lt_of_le hxyzu (mordellTwoPow_mono (by omega))

/-- Every intermediate signed dyadic power 2^i with i≤P fits the
binary-width budget of the final 2^P word. -/
theorem mordellIntTwoPow_natAbs (n : ℕ) :
    ((2 : ℤ) ^ n).natAbs = 2 ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [pow_succ, Int.natAbs_mul, ih]
      norm_num

theorem mordellIntTwoPow_prefix_fits
    (i P : ℕ) (hi : i ≤ P) :
    ((2 : ℤ) ^ i).natAbs <
      2 ^ mordellIntBitWidth (2 ^ P : ℤ) := by
  have hpow : 2 ^ i ≤ 2 ^ P :=
    Nat.pow_le_pow_right (by norm_num) hi
  have hfinal := mordellIntBitWidth_spec (2 ^ P : ℤ)
  rw [mordellIntTwoPow_natAbs] at hfinal ⊢
  exact lt_of_le_of_lt hpow hfinal

/-- Every intermediate 4^i scale word with i≤P fits the common
2P+1-bit workspace used by sqrtRatFx. -/
theorem mordellFourPow_prefix_fits
    (i P : ℕ) (hi : i ≤ P) :
    4 ^ i < 2 ^ (2 * P + 1) := by
  have hsmall := mordellFourPow_fits i
  have hexp : 2 * i + 1 ≤ 2 * P + 1 := by omega
  exact lt_of_lt_of_le hsmall (mordellTwoPow_mono hexp)

/-! ## Integer square-root constructor workspaces -/

/-- Workspace for sqrtRatFx p n d. It covers the repeated 4^p scale
construction, the numerator n*4^p, the divisor, the quotient, and the
returned integer square root. -/
def mordellSqrtRatFxWorkspaceBitBudget
    (p n d : ℕ) : ℕ :=
  max (2 * p + 1)
    (max
      (mordellNatMulBitBudget (mordellNatBitWidth n) (2 * p + 1))
      (mordellNatBitWidth d))

/-- Every natural-integer intermediate in sqrtRatFx fits its computed
workspace. -/
theorem mordellSqrtRatFx_rawWorkspace_fits
    (p n d : ℕ) :
    let W := mordellSqrtRatFxWorkspaceBitBudget p n d
    (4 ^ p) < 2 ^ W ∧
    (∀ i, i ≤ p → 4 ^ i < 2 ^ W) ∧
    n < 2 ^ W ∧
    d < 2 ^ W ∧
    (n * 4 ^ p) < 2 ^ W ∧
    (n * 4 ^ p / d) < 2 ^ W ∧
    sqrtRatFx p n d < 2 ^ W := by
  dsimp
  let scaleWidth := 2 * p + 1
  let productWidth :=
    mordellNatMulBitBudget (mordellNatBitWidth n) scaleWidth
  let divisorWidth := mordellNatBitWidth d
  let W := mordellSqrtRatFxWorkspaceBitBudget p n d
  have hscale := mordellFourPow_fits p
  have hn := mordellNatBitWidth_spec n
  have hd := mordellNatBitWidth_spec d
  have hprod := mordellNatMul_fits n (4 ^ p)
    (mordellNatBitWidth n) scaleWidth hn hscale
  have hdiv : n * 4 ^ p / d < 2 ^ productWidth :=
    (Nat.div_le_self _ _).trans_lt hprod
  have hsqrt := mordellNatSqrt_fits
    (n * 4 ^ p / d) productWidth hdiv
  have hscaleW : scaleWidth ≤ W := by
    dsimp [W, mordellSqrtRatFxWorkspaceBitBudget]
    exact Nat.le_max_left _ _
  have hscalePrefix : ∀ i, i ≤ p → 4 ^ i < 2 ^ W := by
    intro i hi
    exact lt_of_lt_of_le (mordellFourPow_prefix_fits i p hi)
      (mordellTwoPow_mono hscaleW)
  have hprodW : productWidth ≤ W := by
    dsimp [W, mordellSqrtRatFxWorkspaceBitBudget]
    exact le_trans (Nat.le_max_left _ _)
      (Nat.le_max_right _ _)
  have hdivisorW : divisorWidth ≤ W := by
    dsimp [W, mordellSqrtRatFxWorkspaceBitBudget]
    exact le_trans (Nat.le_max_right _ _)
      (Nat.le_max_right _ _)
  have hnprod : mordellNatBitWidth n ≤ productWidth := by
    dsimp [productWidth, mordellNatMulBitBudget]
    exact Nat.le_add_right _ _
  have hnW : mordellNatBitWidth n ≤ W := le_trans hnprod hprodW
  refine ⟨?_, hscalePrefix, ?_, ?_, ?_, ?_, ?_⟩
  · exact lt_of_lt_of_le hscale (mordellTwoPow_mono hscaleW)
  · exact lt_of_lt_of_le hn (mordellTwoPow_mono hnW)
  · exact lt_of_lt_of_le hd (mordellTwoPow_mono hdivisorW)
  · exact lt_of_lt_of_le hprod (mordellTwoPow_mono hprodW)
  · exact lt_of_lt_of_le hdiv (mordellTwoPow_mono hprodW)
  · exact lt_of_lt_of_le hsqrt (mordellTwoPow_mono hprodW)

/-- Workspace for sqrt2Fx Q, including 4^Q, its doubled radicand,
and the integer square root output. -/
def mordellSqrt2FxWorkspaceBitBudget (Q : ℕ) : ℕ :=
  max (2 * Q + 1) (mordellSqrt2FxBitBudget Q)

/-- The literal sqrt2Fx construction fits its workspace. -/
theorem mordellSqrt2Fx_rawWorkspace_fits (Q : ℕ) :
    let W := mordellSqrt2FxWorkspaceBitBudget Q
    (4 ^ Q) < 2 ^ W ∧
    (∀ i, i ≤ Q → 4 ^ i < 2 ^ W) ∧
    (2 * 4 ^ Q) < 2 ^ W ∧
    sqrt2Fx Q < 2 ^ W := by
  dsimp
  let scaleWidth := 2 * Q + 1
  let rootWidth := mordellSqrt2FxBitBudget Q
  let W := mordellSqrt2FxWorkspaceBitBudget Q
  have hscale := mordellFourPow_fits Q
  have htwo : 2 < 2 ^ 2 := by norm_num
  have hrad := mordellNatMul_fits 2 (4 ^ Q) 2 scaleWidth htwo hscale
  have hroot := mordellSqrt2Fx_fits Q
  have hscaleW : scaleWidth ≤ W := by
    dsimp [W, mordellSqrt2FxWorkspaceBitBudget]
    exact Nat.le_max_left _ _
  have hscalePrefix : ∀ i, i ≤ Q → 4 ^ i < 2 ^ W := by
    intro i hi
    exact lt_of_lt_of_le (mordellFourPow_prefix_fits i Q hi)
      (mordellTwoPow_mono hscaleW)
  have hrootW : rootWidth ≤ W := by
    dsimp [W, mordellSqrt2FxWorkspaceBitBudget]
    exact Nat.le_max_right _ _
  exact ⟨
    lt_of_lt_of_le hscale (mordellTwoPow_mono hscaleW),
    hscalePrefix,
    lt_of_lt_of_le hrad (mordellTwoPow_mono hrootW),
    lt_of_lt_of_le hroot (mordellTwoPow_mono hrootW)⟩

/-- Product temporaries used to prepare the two integer radicands
of the entire-series E0/O0 square-root words. -/
theorem mordellEntireInitialRadicandProductTemps_fits
    (p vn vd sn sd : ℕ) :
    mordellNatMul_fits vn sd
      (mordellNatBitWidth vn) (mordellNatBitWidth sd)
      (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd) ∧
    mordellNatMul_fits (vn * sd) (vn * sd)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth sd))
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth sd))
      (mordellNatMul_fits vn sd
        (mordellNatBitWidth vn) (mordellNatBitWidth sd)
        (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd))
      (mordellNatMul_fits vn sd
        (mordellNatBitWidth vn) (mordellNatBitWidth sd)
        (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd)) ∧
    mordellNatMul_fits vd sn
      (mordellNatBitWidth vd) (mordellNatBitWidth sn)
      (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn) ∧
    mordellNatMul_fits (vd * sn) (vd * sn)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMul_fits vd sn
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))
      (mordellNatMul_fits vd sn
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn)) ∧
    mordellNatMul_fits 4 sn
      (mordellNatBitWidth 4) (mordellNatBitWidth sn)
      (mordellNatBitWidth_spec 4) (mordellNatBitWidth_spec sn) ∧
    mordellNatMul_fits 2 ((vd * sn) ^ 2)
      (mordellNatBitWidth 2)
      (mordellNatMulBitBudget
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn))
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)))
      (mordellNatBitWidth_spec 2)
      (mordellNatMul_fits (vd * sn) (vd * sn)
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn))
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn))
        (mordellNatMul_fits vd sn
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)
          (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))
        (mordellNatMul_fits vd sn
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)
          (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))) := by
  exact ⟨
    mordellNatMul_fits vn sd
      (mordellNatBitWidth vn) (mordellNatBitWidth sd)
      (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd),
    mordellNatMul_fits (vn * sd) (vn * sd)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth sd))
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth sd))
      (mordellNatMul_fits vn sd
        (mordellNatBitWidth vn) (mordellNatBitWidth sd)
        (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd))
      (mordellNatMul_fits vn sd
        (mordellNatBitWidth vn) (mordellNatBitWidth sd)
        (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd)),
    mordellNatMul_fits vd sn
      (mordellNatBitWidth vd) (mordellNatBitWidth sn)
      (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn),
    mordellNatMul_fits (vd * sn) (vd * sn)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMul_fits vd sn
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))
      (mordellNatMul_fits vd sn
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn)),
    mordellNatMul_fits 4 sn
      (mordellNatBitWidth 4) (mordellNatBitWidth sn)
      (mordellNatBitWidth_spec 4) (mordellNatBitWidth_spec sn),
    mordellNatMul_fits 2 ((vd * sn) ^ 2)
      (mordellNatBitWidth 2)
      (mordellNatMulBitBudget
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn))
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)))
      (mordellNatBitWidth_spec 2)
      (mordellNatMul_fits (vd * sn) (vd * sn)
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn))
        (mordellNatMulBitBudget
          (mordellNatBitWidth vd) (mordellNatBitWidth sn))
        (mordellNatMul_fits vd sn
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)
          (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))
        (mordellNatMul_fits vd sn
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)
          (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))⟩

/-! ## Watson rational-input constructor workspace -/

/-- Branch workspace for rhoRe and ratInvRe. The first rounded division
constructs rho; the second constructs the reciprocal-rate coordinate.
Both are combined with the literal Machin-pi workspace and sqrt2Fx setup. -/
def mordellWatsonEInputWorkspaceBitBudget
    (p P Q sn sd vn vd : ℕ) : ℕ :=
  max (mordellPiWorkspaceBitBudget P)
    (max
      (mordellRdivGWorkspaceBitBudget
        (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd)
        (mordellRhoDenominatorBitBudget P sd (vn : ℤ)))
      (max
        (mordellRdivGWorkspaceBitBudget
          (mordellRatInvNumeratorBitBudget p P Q vd)
          (mordellRatInvDenominatorBitBudget P Q (vn : ℤ))
        (mordellSqrt2FxWorkspaceBitBudget Q))))

/-- Each Watson input-constructor component is bounded by the single
branch workspace. -/
theorem mordellWatsonEInputWorkspace_components_le
    (p P Q sn sd vn vd : ℕ) :
    let piW := mordellPiWorkspaceBitBudget P
    let rhoW := mordellRdivGWorkspaceBitBudget
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd)
      (mordellRhoDenominatorBitBudget P sd (vn : ℤ))
    let rateW := mordellRdivGWorkspaceBitBudget
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q (vn : ℤ))
    let sqrtW := mordellSqrt2FxWorkspaceBitBudget Q
    let W := mordellWatsonEInputWorkspaceBitBudget p P Q sn sd vn vd
    piW ≤ W ∧ rhoW ≤ W ∧ rateW ≤ W ∧ sqrtW ≤ W := by
  dsimp [mordellWatsonEInputWorkspaceBitBudget]
  refine ⟨Nat.le_max_left _ _, ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))

/-- Multiplication-tree intermediates used to assemble rhoRe and
ratInvRe are bounded by the corresponding sum-of-leaf-width budgets.
This accounts for the square words and every product prefix before the
final rdivG call. -/
theorem mordellWatsonEInputProductTemporaries_fits
    (p P Q sn sd vn vd : ℕ) :
    mordellIntMul5Tree_fits
      (2 ^ p : ℤ) (sn : ℤ) (2 ^ P : ℤ) (vd : ℤ) (vd : ℤ)
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth (sn : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (sn : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ)) ∧
    mordellIntMul5Tree_fits
      (2 : ℤ) (sd : ℤ) (piFx P) (vn : ℤ) (vn : ℤ)
      (mordellIntBitWidth (2 : ℤ))
      (mordellIntBitWidth (sd : ℤ))
      (mordellIntBitWidth (piFx P))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth_spec (2 : ℤ))
      (mordellIntBitWidth_spec (sd : ℤ))
      (mordellIntBitWidth_spec (piFx P))
      (mordellIntBitWidth_spec (vn : ℤ))
      (mordellIntBitWidth_spec (vn : ℤ)) ∧
    mordellIntMul4Chain_fits
      (2 ^ p : ℤ) (sqrt2Fx Q : ℤ) (2 ^ P : ℤ) (vd : ℤ)
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth (sqrt2Fx Q : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (sqrt2Fx Q : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ)) ∧
    mordellIntMul4Chain_fits
      (4 : ℤ) (2 ^ Q : ℤ) (piFx P) (vn : ℤ)
      (mordellIntBitWidth (4 : ℤ))
      (mordellIntBitWidth (2 ^ Q : ℤ))
      (mordellIntBitWidth (piFx P))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth_spec (4 : ℤ))
      (mordellIntBitWidth_spec (2 ^ Q : ℤ))
      (mordellIntBitWidth_spec (piFx P))
      (mordellIntBitWidth_spec (vn : ℤ)) := by
  exact ⟨
    mordellIntMul5Tree_fits
      (2 ^ p : ℤ) (sn : ℤ) (2 ^ P : ℤ) (vd : ℤ) (vd : ℤ)
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth (sn : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (sn : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ)),
    mordellIntMul5Tree_fits
      (2 : ℤ) (sd : ℤ) (piFx P) (vn : ℤ) (vn : ℤ)
      (mordellIntBitWidth (2 : ℤ))
      (mordellIntBitWidth (sd : ℤ))
      (mordellIntBitWidth (piFx P))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth_spec (2 : ℤ))
      (mordellIntBitWidth_spec (sd : ℤ))
      (mordellIntBitWidth_spec (piFx P))
      (mordellIntBitWidth_spec (vn : ℤ))
      (mordellIntBitWidth_spec (vn : ℤ)),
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
      (4 : ℤ) (2 ^ Q : ℤ) (piFx P) (vn : ℤ)
      (mordellIntBitWidth (4 : ℤ))
      (mordellIntBitWidth (2 ^ Q : ℤ))
      (mordellIntBitWidth (piFx P))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth_spec (4 : ℤ))
      (mordellIntBitWidth_spec (2 ^ Q : ℤ))
      (mordellIntBitWidth_spec (piFx P))
      (mordellIntBitWidth_spec (vn : ℤ))⟩

/-- The Watson branch's literal rational inputs, Machin words and
sqrt2Fx radicand/output all fit the component workspaces above. -/
theorem mordellWatsonEInputRawWorkspace_fits
    (p P Q sn sd vn vd : ℕ)
    (hP : 10 ≤ P) (hsd : 0 < sd) (hvn : 0 < vn) :
    mordellPiFx_and_partialSums_fit P ∧
    mordellAtanInvFx_rawWorkspace_fits P 5 (by norm_num) (by omega) ∧
    mordellAtanInvFx_rawWorkspace_fits P 239 (by norm_num) (by omega) ∧
    mordellRdivG_rawTemporaries_fits
      (2 ^ p * (sn : ℤ) * 2 ^ P * (vd : ℤ) ^ 2)
      (2 * (sd : ℤ) * piFx P * (vn : ℤ) ^ 2)
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd)
      (mordellRhoDenominatorBitBudget P sd (vn : ℤ)
      ) (by
        have hpi : 0 < piFx P := mordellPiFx_pos P hP
        positivity)
      (mordellRhoNumerator_fits p P (sn : ℤ) vd)
      (mordellRhoDenominator_fits P sd (vn : ℤ)) ∧
    mordellRdivG_rawTemporaries_fits
      (2 ^ p * (sqrt2Fx Q : ℤ) * 2 ^ P * (vd : ℤ))
      (4 * 2 ^ Q * piFx P * (vn : ℤ))
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q (vn : ℤ))
      (by
        have hpi : 0 < piFx P := mordellPiFx_pos P hP
        positivity)
      (mordellRatInvNumerator_fits p P Q vd)
      (mordellRatInvDenominator_fits P Q (vn : ℤ)) ∧
    mordellSqrt2Fx_rawWorkspace_fits Q ∧
    mordellWatsonEInputProductTemporaries_fits p P Q sn sd vn vd := by
  have hpiRaw5 := mordellAtanInvFx_rawWorkspace_fits P 5 (by norm_num) (by omega)
  have hpiRaw239 := mordellAtanInvFx_rawWorkspace_fits P 239 (by norm_num) (by omega)
  have hpi := mordellPiFx_and_partialSums_fit P
  have hrhoDen : (0 : ℤ) <
      2 * (sd : ℤ) * piFx P * (vn : ℤ) ^ 2 := by
    have hpiPos := mordellPiFx_pos P hP
    positivity
  have hrateDen : (0 : ℤ) <
      4 * 2 ^ Q * piFx P * (vn : ℤ) := by
    have hpiPos := mordellPiFx_pos P hP
    positivity
  exact ⟨hpi, hpiRaw5, hpiRaw239,
    mordellRdivG_rawTemporaries_fits _ _ _ _
      hrhoDen (mordellRhoNumerator_fits p P (sn : ℤ) vd)
      (mordellRhoDenominator_fits P sd (vn : ℤ)),
    mordellRdivG_rawTemporaries_fits _ _ _ _
      hrateDen (mordellRatInvNumerator_fits p P Q vd)
      (mordellRatInvDenominator_fits P Q (vn : ℤ)),
    mordellSqrt2Fx_rawWorkspace_fits Q,
    mordellWatsonEInputProductTemporaries_fits p P Q sn sd vn vd⟩

/-! ## Entire-series rational inputs and initial square roots -/

/-- Workspace for the two actual initial square-root words and the
products used to form their rational radicands. -/
def mordellEntireEInitialWorkspaceBitBudget
    (p vn vd sn sd : ℕ) : ℕ :=
  max (mordellSqrtRatFxWorkspaceBitBudget p sd (4 * sn))
    (max
      (mordellSqrtRatFxWorkspaceBitBudget p
        ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2))
      (max
        (mordellNatBitWidth (vn * sd))
        (max
          (mordellNatBitWidth (vd * sn))
          (mordellNatBitWidth ((vd * sn) ^ 2)))))

/-- Each initial-square-root preparation component is covered by the
single entire initial-word workspace. -/
theorem mordellEntireEInitialWorkspace_components_le
    (p vn vd sn sd : ℕ) :
    let evenW := mordellSqrtRatFxWorkspaceBitBudget p sd (4 * sn)
    let oddW := mordellSqrtRatFxWorkspaceBitBudget p
      ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2)
    let vnsdW := mordellNatBitWidth (vn * sd)
    let vdsnW := mordellNatBitWidth (vd * sn)
    let vdsnSqW := mordellNatBitWidth ((vd * sn) ^ 2)
    let W := mordellEntireEInitialWorkspaceBitBudget p vn vd sn sd
    evenW ≤ W ∧ oddW ≤ W ∧ vnsdW ≤ W ∧
      vdsnW ≤ W ∧ vdsnSqW ≤ W := by
  dsimp [mordellEntireEInitialWorkspaceBitBudget]
  refine ⟨Nat.le_max_left _ _, ?_, ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))

/-- Entire-series input workspace: the Machin pi word, wFxRat division,
both initial square-root evaluations, and their rational radicand products. -/
def mordellEntireEInputWorkspaceBitBudget
    (p P vn vd sn sd : ℕ) : ℕ :=
  max (mordellPiWorkspaceBitBudget P)
    (max
      (mordellRdivGWorkspaceBitBudget
        (mordellWFxRatNumeratorBitBudget p P vn sd)
        (mordellWFxRatDenominatorBitBudget P vd sn))
      (mordellEntireEInitialWorkspaceBitBudget p vn vd sn sd))

/-- The entire-series input workspace components all fit its branch W. -/
theorem mordellEntireEInputWorkspace_components_le
    (p P vn vd sn sd : ℕ) :
    let piW := mordellPiWorkspaceBitBudget P
    let wW := mordellRdivGWorkspaceBitBudget
      (mordellWFxRatNumeratorBitBudget p P vn sd)
      (mordellWFxRatDenominatorBitBudget P vd sn)
    let initW := mordellEntireEInitialWorkspaceBitBudget p vn vd sn sd
    let W := mordellEntireEInputWorkspaceBitBudget p P vn vd sn sd
    piW ≤ W ∧ wW ≤ W ∧ initW ≤ W := by
  dsimp [mordellEntireEInputWorkspaceBitBudget]
  exact ⟨Nat.le_max_left _ _,
    le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _),
    le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)⟩

/-- The multiplication trees inside wFxRat and its initial square-root
radicands are separately bounded. The four-factor chain covers the
`vn^2 * sd * 2^p` numerator subtree and `vd^2 * sn * 2^P`
denominator subtree; the two natural product bounds cover the O0
rational radicand preparation. -/
theorem mordellEntireEInputProductTemporaries_fits
    (p P vn vd sn sd : ℕ) :
    mordellIntMul4Chain_fits
      (vn : ℤ) (vn : ℤ) (sd : ℤ) (2 ^ p : ℤ)
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth (sd : ℤ))
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (vn : ℤ))
      (mordellIntBitWidth_spec (vn : ℤ))
      (mordellIntBitWidth_spec (sd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ)) ∧
    mordellIntMul4Chain_fits
      (vd : ℤ) (vd : ℤ) (sn : ℤ) (2 ^ P : ℤ)
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth (sn : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))
      (mordellIntBitWidth_spec (sn : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ)) ∧
    mordellWFxRatNumerator_fits p P vn sd ∧
    mordellWFxRatDenominator_fits P vd sn ∧
    mordellNatMul_fits vn sd
      (mordellNatBitWidth vn) (mordellNatBitWidth sd)
      (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd) ∧
    mordellNatMul_fits vd sn
      (mordellNatBitWidth vd) (mordellNatBitWidth sn)
      (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn) ∧
    mordellNatMul_fits (vd * sn) (vd * sn)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (by
        exact mordellNatMul_fits vd sn
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)
          (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))
      (by
        exact mordellNatMul_fits vd sn
          (mordellNatBitWidth vd) (mordellNatBitWidth sn)
          (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn)) := by
  exact ⟨
    mordellIntMul4Chain_fits
      (vn : ℤ) (vn : ℤ) (sd : ℤ) (2 ^ p : ℤ)
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth (vn : ℤ))
      (mordellIntBitWidth (sd : ℤ))
      (mordellIntBitWidth (2 ^ p : ℤ))
      (mordellIntBitWidth_spec (vn : ℤ))
      (mordellIntBitWidth_spec (vn : ℤ))
      (mordellIntBitWidth_spec (sd : ℤ))
      (mordellIntBitWidth_spec (2 ^ p : ℤ)),
    mordellIntMul4Chain_fits
      (vd : ℤ) (vd : ℤ) (sn : ℤ) (2 ^ P : ℤ)
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth (vd : ℤ))
      (mordellIntBitWidth (sn : ℤ))
      (mordellIntBitWidth (2 ^ P : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))
      (mordellIntBitWidth_spec (vd : ℤ))
      (mordellIntBitWidth_spec (sn : ℤ))
      (mordellIntBitWidth_spec (2 ^ P : ℤ)),
    mordellWFxRatNumerator_fits p P vn sd,
    mordellWFxRatDenominator_fits P vd sn,
    mordellNatMul_fits vn sd
      (mordellNatBitWidth vn) (mordellNatBitWidth sd)
      (mordellNatBitWidth_spec vn) (mordellNatBitWidth_spec sd),
    mordellNatMul_fits vd sn
      (mordellNatBitWidth vd) (mordellNatBitWidth sn)
      (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn),
    mordellNatMul_fits (vd * sn) (vd * sn)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth sn))
      (mordellNatMul_fits vd sn
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))
      (mordellNatMul_fits vd sn
        (mordellNatBitWidth vd) (mordellNatBitWidth sn)
        (mordellNatBitWidth_spec vd) (mordellNatBitWidth_spec sn))⟩

/-- The actual entire-series rational scale word, both rounded-division
temporaries and both square-root constructors are bounded explicitly. -/
theorem mordellEntireEInputRawWorkspace_fits
    (p P vn vd sn sd : ℕ)
    (hvd : 0 < vd) (hsn : 0 < sn) :
    mordellPiFx_and_partialSums_fit P ∧
    mordellAtanInvFx_rawWorkspace_fits P 5 (by norm_num) (by omega) ∧
    mordellAtanInvFx_rawWorkspace_fits P 239 (by norm_num) (by omega) ∧
    mordellRdivG_rawTemporaries_fits
      (piFx P * ((vn : ℤ) ^ 2 * sd * 2 ^ p))
      (2 ^ P * ((vd : ℤ) ^ 2 * sn))
      (mordellWFxRatNumeratorBitBudget p P vn sd)
      (mordellWFxRatDenominatorBitBudget P vd sn)
      (by positivity)
      (mordellWFxRatNumerator_fits p P vn sd)
      (mordellWFxRatDenominator_fits P vd sn) ∧
    mordellSqrtRatFx_rawWorkspace_fits p sd (4 * sn) ∧
    mordellSqrtRatFx_rawWorkspace_fits p ((vn * sd) ^ 2)
      (2 * (vd * sn) ^ 2) ∧
    mordellEntireEInputProductTemporaries_fits p P vn vd sn sd ∧
    mordellEntireInitialRadicandProductTemps_fits p vn vd sn sd := by
  have hpiRaw5 := mordellAtanInvFx_rawWorkspace_fits P 5 (by norm_num) (by omega)
  have hpiRaw239 := mordellAtanInvFx_rawWorkspace_fits P 239 (by norm_num) (by omega)
  have hpi := mordellPiFx_and_partialSums_fit P
  have hwden : (0 : ℤ) <
      2 ^ P * ((vd : ℤ) ^ 2 * sn) := by positivity
  exact ⟨hpi, hpiRaw5, hpiRaw239,
    mordellRdivG_rawTemporaries_fits _ _ _ _ hwden
      (mordellWFxRatNumerator_fits p P vn sd)
      (mordellWFxRatDenominator_fits P vd sn),
    mordellSqrtRatFx_rawWorkspace_fits p sd (4 * sn),
    mordellSqrtRatFx_rawWorkspace_fits p ((vn * sd) ^ 2)
      (2 * (vd * sn) ^ 2),
    mordellEntireEInputProductTemporaries_fits p P vn vd sn sd,
    mordellEntireInitialRadicandProductTemps_fits p vn vd sn sd⟩

/-! ## The actual dispatcher -/

/-- Input-constructor workspace selected by the same Nat/Bool selector
as mordellEFxEffective. -/
def mordellEFxEffectiveInputWorkspaceBitBudget
    (p P Q N sn sd vn vd : ℕ) : ℕ :=
  if mordellWatsonSafeSelector N sn sd vn vd then
    mordellWatsonEInputWorkspaceBitBudget p P Q sn sd vn vd
  else
    mordellEntireEInputWorkspaceBitBudget p P vn vd sn sd

/-- Full workspace for the iterative E core and all rational/Machin/
square-root input constructors, with the actual branch selection. -/
def mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
    (p P Q m N sn sd vn vd : ℕ) : ℕ :=
  max
    (mordellEFxEffectiveCoreWorkspaceBitBudget p P Q m N sn sd vn vd)
    (mordellEFxEffectiveInputWorkspaceBitBudget p P Q N sn sd vn vd)

/-- The effective branch workspace contains both its selected core and
its selected rational-input construction workspace. -/
theorem mordellEFxEffectiveCoreAndInputWorkspace_components_le
    (p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreWorkspaceBitBudget p P Q m N sn sd vn vd ≤
      mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
        p P Q m N sn sd vn vd ∧
    mordellEFxEffectiveInputWorkspaceBitBudget p P Q N sn sd vn vd ≤
      mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
        p P Q m N sn sd vn vd := by
  exact ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩

/-- The existing E-core-plus-input schoolbook bound with one actual
branch-derived workspace substituted for W. Selector/cutoff arithmetic
is not included in the operation count. -/
theorem mordellEFxEffectiveCoreAndInputSchoolbookBitCost_withWorkspace_le
    (Cword p P Q m N sn sd vn vd : ℕ) :
    mordellEFxEffectiveCoreAndInputSchoolbookBitCost
      Cword
      (mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
        p P Q m N sn sd vn vd)
      p P Q m N sn sd vn vd ≤
      (if mordellWatsonSafeSelector N sn sd vn vd then
        19 * N ^ 2 + 2 * N + 16 +
          2 * mordellPiConstructionPrimitiveOperations P +
          2 * p + 2 * P + 2 * Q + 24
       else
        28 * (mordellEntireCutoff sn sd vn vd m) ^ 2 +
          4 * mordellEntireCutoff sn sd vn vd m +
          mordellPiConstructionPrimitiveOperations P + 3 * p + P + 25) *
      Cword *
      (mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
        p P Q m N sn sd vn vd) ^ 2 := by
  exact mordellEFxEffectiveCoreAndInputSchoolbookBitCost_le
    Cword
    (mordellEFxEffectiveCoreAndInputWorkspaceBitBudget
      p P Q m N sn sd vn vd)
    p P Q m N sn sd vn vd

end ThreeTen
end DirichletDivisor
