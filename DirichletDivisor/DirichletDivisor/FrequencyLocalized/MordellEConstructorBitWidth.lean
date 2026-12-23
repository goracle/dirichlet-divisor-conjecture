module

public import DirichletDivisor.FrequencyLocalized.MordellEIntegerBitWidth
public import DirichletDivisor.FrequencyLocalized.FixedPointWatsonInputs
public import DirichletDivisor.FrequencyLocalized.FixedPointEntireInputs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Intermediate widths of the rational Mordell E constructors

The rational Watson and entire-series inputs are assembled by integer
products followed by one rounded division. This module exposes the widths
of those exact intermediate numerators and denominators, and proves that a
positive-divisor rounded quotient cannot have greater magnitude than its
numerator. It also bounds the integer square-root words used to initialize
the entire-series chains.

The width of an integer z is the binary width of z.natAbs. Widths of
piFx(P) are kept explicit here; the separate Machin-word construction still
has to be charged by its own arithmetic ledger.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Binary width of a signed integer, with width one assigned to zero. -/
def mordellIntBitWidth (z : ℤ) : ℕ :=
  mordellNatBitWidth z.natAbs

theorem mordellIntBitWidth_spec (z : ℤ) :
    z.natAbs < 2 ^ mordellIntBitWidth z :=
  mordellNatBitWidth_spec z.natAbs

/-- Casting the natural absolute value of an integer gives its real absolute
value. -/
theorem mordellIntNatAbsCast (z : ℤ) :
    (z.natAbs : ℝ) = |(z : ℝ)| := by
  cases z with
  | ofNat n => simp
  | negSucc n => simp

/-- Multiplication adds operand-width budgets. -/
def mordellIntMulBitBudget (A B : ℕ) : ℕ := A + B

theorem mordellIntMul_fits
    (x y : ℤ) (A B : ℕ)
    (hx : x.natAbs < 2 ^ A)
    (hy : y.natAbs < 2 ^ B) :
    (x * y).natAbs < 2 ^ mordellIntMulBitBudget A B := by
  simpa [mordellIntMulBitBudget] using
    (mordellNatMul_fits x.natAbs y.natAbs A B hx hy)

theorem mordellIntMul4_fits
    (a b c d : ℤ) (A B C D : ℕ)
    (ha : a.natAbs < 2 ^ A) (hb : b.natAbs < 2 ^ B)
    (hc : c.natAbs < 2 ^ C) (hd : d.natAbs < 2 ^ D) :
    (a * b * c * d).natAbs < 2 ^ (A + B + C + D) := by
  have hab := mordellIntMul_fits a b A B ha hb
  have habc := mordellIntMul_fits (a * b) c (A + B) C hab hc
  have habcd := mordellIntMul_fits (a * b * c) d (A + B + C) D habc hd
  simpa [mordellIntMulBitBudget, Nat.add_assoc] using habcd

theorem mordellIntMul5_fits
    (a b c d e : ℤ) (A B C D E : ℕ)
    (ha : a.natAbs < 2 ^ A) (hb : b.natAbs < 2 ^ B)
    (hc : c.natAbs < 2 ^ C) (hd : d.natAbs < 2 ^ D)
    (he : e.natAbs < 2 ^ E) :
    (a * b * c * d * e).natAbs < 2 ^ (A + B + C + D + E) := by
  have habcd := mordellIntMul4_fits a b c d A B C D ha hb hc hd
  have habcde := mordellIntMul_fits (a * b * c * d) e
    (A + B + C + D) E habcd he
  simpa [mordellIntMulBitBudget, Nat.add_assoc] using habcde

/-- Rounding x/d to the nearest integer cannot increase |x| when
the integer divisor is positive. -/
theorem mordellRdivG_natAbs_le
    (x d : ℤ) (hd : 0 < d) :
    (GFx.rdivG x d).natAbs ≤ x.natAbs := by
  have hround := GFx.rdivG_error x d hd
  have hdOne : (1 : ℤ) ≤ d := by omega
  have hdR : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hdOne
  have hdRpos : (0 : ℝ) < (d : ℝ) := lt_of_lt_of_le (by norm_num) hdR
  have hdiv : |(x : ℝ) / (d : ℝ)| ≤ |(x : ℝ)| := by
    rw [abs_div, abs_of_pos hdRpos]
    rw [div_le_iff₀ hdRpos]
    nlinarith [abs_nonneg (x : ℝ), hdR]
  have hqBound :
      |((GFx.rdivG x d : ℤ) : ℝ)| ≤ |(x : ℝ)| + 1 / 2 := by
    calc
      |((GFx.rdivG x d : ℤ) : ℝ)| =
          |(((GFx.rdivG x d : ℤ) : ℝ) -
              (x : ℝ) / (d : ℝ) + (x : ℝ) / (d : ℝ)) := by
                congr 1
                ring
      _ ≤
          |((GFx.rdivG x d : ℤ) : ℝ) - (x : ℝ) / (d : ℝ)| +
            |(x : ℝ) / (d : ℝ)| := abs_add_le _ _
      _ ≤ 1 / 2 + |(x : ℝ)| := add_le_add hround hdiv
      _ = |(x : ℝ)| + 1 / 2 := by ring
  have hqNat :
      ((GFx.rdivG x d).natAbs : ℝ) ≤ (x.natAbs : ℝ) + 1 / 2 := by
    rw [mordellIntNatAbsCast, mordellIntNatAbsCast]
    exact hqBound
  by_contra hle
  have hlt : x.natAbs < (GFx.rdivG x d).natAbs := Nat.not_le.mp hle
  have hstep : x.natAbs + 1 ≤ (GFx.rdivG x d).natAbs :=
    Nat.succ_le_of_lt hlt
  have hstepR :
      (x.natAbs : ℝ) + 1 ≤ ((GFx.rdivG x d).natAbs : ℝ) := by
    exact_mod_cast hstep
  linarith

/-- A width bound for a rounded quotient follows directly from a width
bound for its numerator; the divisor is required only to be positive. -/
theorem mordellRdivG_fits
    (x d : ℤ) (A : ℕ) (hd : 0 < d)
    (hx : x.natAbs < 2 ^ A) :
    (GFx.rdivG x d).natAbs < 2 ^ A :=
  (mordellRdivG_natAbs_le x d hd).trans_lt hx

/-- Every natural square root is no larger than its radicand. -/
theorem mordellNatSqrt_le (n : ℕ) : Nat.sqrt n ≤ n := by
  by_cases hn : n = 0
  · simp [hn]
  · have hnpos : 0 < n := Nat.pos_of_ne_zero hn
    have hsquare := Nat.sqrt_le n
    have hsquareR :
        (Nat.sqrt n : ℝ) * (Nat.sqrt n : ℝ) ≤ (n : ℝ) := by
      exact_mod_cast hsquare
    have hnOne : (1 : ℝ) ≤ (n : ℝ) := by
      exact_mod_cast (show 1 ≤ n by omega)
    by_contra hle
    have hltNat : n < Nat.sqrt n := Nat.not_le.mp hle
    have hltR : (n : ℝ) < (Nat.sqrt n : ℝ) := by
      exact_mod_cast hltNat
    have hfactor :
        0 < ((Nat.sqrt n : ℝ) - n) *
          ((Nat.sqrt n : ℝ) + n) :=
      mul_pos (by linarith) (by positivity)
    have hnquad : 0 ≤ (n : ℝ) * ((n : ℝ) - 1) :=
      mul_nonneg (by linarith) (by linarith)
    nlinarith

theorem mordellNatSqrt_fits
    (n A : ℕ) (hn : n < 2 ^ A) :
    Nat.sqrt n < 2 ^ A :=
  (mordellNatSqrt_le n).trans_lt hn

/-- The natural power 4^p fits in 2p+1 bits. -/
theorem mordellFourPow_fits (p : ℕ) :
    4 ^ p < 2 ^ (2 * p + 1) := by
  have heq : 4 ^ p = 2 ^ (2 * p) := by
    calc
      4 ^ p = (2 ^ 2) ^ p := by norm_num
      _ = 2 ^ (2 * p) := by rw [← pow_mul]
  have hpos : 0 < 2 ^ (2 * p) := by positivity
  calc
    4 ^ p = 2 ^ (2 * p) := heq
    _ < 2 ^ (2 * p) * 2 := by nlinarith
    _ = 2 ^ (2 * p + 1) := by rw [pow_succ]

/-- Width bound for the integer square-root approximation sqrtRatFx p n d.
The denominator can only reduce the natural quotient. -/
def mordellSqrtRatFxBitBudget (p n : ℕ) : ℕ :=
  mordellNatMulBitBudget (mordellNatBitWidth n) (2 * p + 1)

theorem mordellSqrtRatFx_fits (p n d : ℕ) :
    sqrtRatFx p n d < 2 ^ mordellSqrtRatFxBitBudget p n := by
  have hn := mordellNatBitWidth_spec n
  have hfour := mordellFourPow_fits p
  have hprod := mordellNatMul_fits n (4 ^ p)
    (mordellNatBitWidth n) (2 * p + 1) hn hfour
  have hquot :
      n * 4 ^ p / d <
        2 ^ mordellSqrtRatFxBitBudget p n := by
    exact (Nat.div_le_self _ _).trans_lt hprod
  exact mordellNatSqrt_fits _ _ hquot

/-- Width bound for the rounded sqrt(2) word used in the Watson rate. -/
def mordellSqrt2FxBitBudget (Q : ℕ) : ℕ :=
  mordellNatMulBitBudget 2 (2 * Q + 1)

theorem mordellSqrt2Fx_fits (Q : ℕ) :
    sqrt2Fx Q < 2 ^ mordellSqrt2FxBitBudget Q := by
  have htwo : 2 < 2 ^ 2 := by norm_num
  have hfour := mordellFourPow_fits Q
  have hprod := mordellNatMul_fits 2 (4 ^ Q) 2 (2 * Q + 1)
    htwo hfour
  exact mordellNatSqrt_fits _ _ (by simpa [sqrt2Fx] using hprod)

/-! ## Raw rational-constructor operands -/

def mordellRhoNumeratorBitBudget
    (p P : ℕ) (sn : ℤ) (vd : ℕ) : ℕ :=
  mordellIntBitWidth (2 ^ p : ℤ) +
    mordellIntBitWidth sn +
    mordellIntBitWidth (2 ^ P : ℤ) +
    mordellIntBitWidth (vd : ℤ) +
    mordellIntBitWidth (vd : ℤ)

def mordellRhoDenominatorBitBudget
    (P : ℕ) (sd : ℕ) (vn : ℤ) : ℕ :=
  mordellIntBitWidth (2 : ℤ) +
    mordellIntBitWidth (sd : ℤ) +
    mordellIntBitWidth (piFx P) +
    mordellIntBitWidth vn +
    mordellIntBitWidth vn

theorem mordellRhoNumerator_fits
    (p P : ℕ) (sn : ℤ) (vd : ℕ) :
    (2 ^ p * sn * 2 ^ P * (vd : ℤ) ^ 2).natAbs <
      2 ^ mordellRhoNumeratorBitBudget p P sn vd := by
  have h1 := mordellIntBitWidth_spec (2 ^ p : ℤ)
  have h2 := mordellIntBitWidth_spec sn
  have h3 := mordellIntBitWidth_spec (2 ^ P : ℤ)
  have h4 := mordellIntBitWidth_spec (vd : ℤ)
  have h := mordellIntMul5_fits
    (2 ^ p : ℤ) sn (2 ^ P : ℤ) (vd : ℤ) (vd : ℤ)
    (mordellIntBitWidth (2 ^ p : ℤ))
    (mordellIntBitWidth sn)
    (mordellIntBitWidth (2 ^ P : ℤ))
    (mordellIntBitWidth (vd : ℤ))
    (mordellIntBitWidth (vd : ℤ))
    h1 h2 h3 h4 h4
  simpa [mordellRhoNumeratorBitBudget, pow_two, Nat.add_assoc,
    Int.natAbs_mul] using h

theorem mordellRhoDenominator_fits
    (P : ℕ) (sd : ℕ) (vn : ℤ) :
    (2 * (sd : ℤ) * piFx P * vn ^ 2).natAbs <
      2 ^ mordellRhoDenominatorBitBudget P sd vn := by
  have h1 := mordellIntBitWidth_spec (2 : ℤ)
  have h2 := mordellIntBitWidth_spec (sd : ℤ)
  have h3 := mordellIntBitWidth_spec (piFx P)
  have h4 := mordellIntBitWidth_spec vn
  have h := mordellIntMul5_fits
    (2 : ℤ) (sd : ℤ) (piFx P) vn vn
    (mordellIntBitWidth (2 : ℤ))
    (mordellIntBitWidth (sd : ℤ))
    (mordellIntBitWidth (piFx P))
    (mordellIntBitWidth vn)
    (mordellIntBitWidth vn)
    h1 h2 h3 h4 h4
  simpa [mordellRhoDenominatorBitBudget, pow_two, Nat.add_assoc,
    Int.natAbs_mul] using h

theorem mordellPiFx_pos (P : ℕ) (hP : 10 ≤ P) : 0 < piFx P := by
  have hge := piHat_ge_two P hP
  have hpow : (0 : ℝ) < 2 ^ P := by positivity
  have hlower : (2 : ℝ) * 2 ^ P ≤ (piFx P : ℝ) :=
    (le_div_iff₀ hpow).mp hge
  have hpos : (0 : ℝ) < (piFx P : ℝ) :=
    lt_of_lt_of_le (by positivity) hlower
  exact_mod_cast hpos

theorem rhoRe_bitWidth_fits
    (p P : ℕ) (sn vn : ℤ) (sd vd : ℕ)
    (hP : 10 ≤ P) (hsd : 0 < sd) (hvn : 0 < vn) :
    (rhoRe p P sn vn sd vd).natAbs <
      2 ^ mordellRhoNumeratorBitBudget p P sn vd := by
  have hpi : 0 < piFx P := mordellPiFx_pos P hP
  have hden : (0 : ℤ) < 2 * (sd : ℤ) * piFx P * vn ^ 2 := by
    positivity
  unfold rhoRe
  exact mordellRdivG_fits _ _ _ hden
    (mordellRhoNumerator_fits p P sn vd)

def mordellRatInvNumeratorBitBudget
    (p P Q : ℕ) (vd : ℕ) : ℕ :=
  mordellIntBitWidth (2 ^ p : ℤ) +
    mordellIntBitWidth (sqrt2Fx Q : ℤ) +
    mordellIntBitWidth (2 ^ P : ℤ) +
    mordellIntBitWidth (vd : ℤ)

def mordellRatInvDenominatorBitBudget
    (P Q : ℕ) (vn : ℤ) : ℕ :=
  mordellIntBitWidth (4 : ℤ) +
    mordellIntBitWidth (2 ^ Q : ℤ) +
    mordellIntBitWidth (piFx P) +
    mordellIntBitWidth vn

theorem mordellRatInvNumerator_fits
    (p P Q : ℕ) (vd : ℕ) :
    (2 ^ p * (sqrt2Fx Q : ℤ) * 2 ^ P * (vd : ℤ)).natAbs <
      2 ^ mordellRatInvNumeratorBitBudget p P Q vd := by
  have h1 := mordellIntBitWidth_spec (2 ^ p : ℤ)
  have h2 := mordellIntBitWidth_spec (sqrt2Fx Q : ℤ)
  have h3 := mordellIntBitWidth_spec (2 ^ P : ℤ)
  have h4 := mordellIntBitWidth_spec (vd : ℤ)
  have h := mordellIntMul4_fits
    (2 ^ p : ℤ) (sqrt2Fx Q : ℤ) (2 ^ P : ℤ) (vd : ℤ)
    (mordellIntBitWidth (2 ^ p : ℤ))
    (mordellIntBitWidth (sqrt2Fx Q : ℤ))
    (mordellIntBitWidth (2 ^ P : ℤ))
    (mordellIntBitWidth (vd : ℤ))
    h1 h2 h3 h4
  simpa [mordellRatInvNumeratorBitBudget, Nat.add_assoc,
    Int.natAbs_mul] using h

theorem mordellRatInvDenominator_fits
    (P Q : ℕ) (vn : ℤ) :
    (4 * 2 ^ Q * piFx P * vn).natAbs <
      2 ^ mordellRatInvDenominatorBitBudget P Q vn := by
  have h1 := mordellIntBitWidth_spec (4 : ℤ)
  have h2 := mordellIntBitWidth_spec (2 ^ Q : ℤ)
  have h3 := mordellIntBitWidth_spec (piFx P)
  have h4 := mordellIntBitWidth_spec vn
  have h := mordellIntMul4_fits
    (4 : ℤ) (2 ^ Q : ℤ) (piFx P) vn
    (mordellIntBitWidth (4 : ℤ))
    (mordellIntBitWidth (2 ^ Q : ℤ))
    (mordellIntBitWidth (piFx P))
    (mordellIntBitWidth vn)
    h1 h2 h3 h4
  simpa [mordellRatInvDenominatorBitBudget, Nat.add_assoc,
    Int.natAbs_mul] using h

theorem ratInvRe_bitWidth_fits
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) :
    (ratInvRe p P Q vn vd).natAbs <
      2 ^ mordellRatInvNumeratorBitBudget p P Q vd := by
  have hpi : 0 < piFx P := mordellPiFx_pos P hP
  have hden : (0 : ℤ) < 4 * 2 ^ Q * piFx P * vn := by
    positivity
  unfold ratInvRe
  exact mordellRdivG_fits _ _ _ hden
    (mordellRatInvNumerator_fits p P Q vd)

def mordellWFxRatNumeratorBitBudget
    (p P : ℕ) (vn sd : ℕ) : ℕ :=
  mordellIntBitWidth (piFx P) +
    mordellIntBitWidth (vn : ℤ) +
    mordellIntBitWidth (vn : ℤ) +
    mordellIntBitWidth (sd : ℤ) +
    mordellIntBitWidth (2 ^ p : ℤ)

def mordellWFxRatDenominatorBitBudget
    (P : ℕ) (vd sn : ℕ) : ℕ :=
  mordellIntBitWidth (2 ^ P : ℤ) +
    mordellIntBitWidth (vd : ℤ) +
    mordellIntBitWidth (vd : ℤ) +
    mordellIntBitWidth (sn : ℤ)

theorem mordellWFxRatNumerator_fits
    (p P : ℕ) (vn sd : ℕ) :
    (piFx P * ((vn : ℤ) ^ 2 * sd * 2 ^ p)).natAbs <
      2 ^ mordellWFxRatNumeratorBitBudget p P vn sd := by
  have h1 := mordellIntBitWidth_spec (piFx P)
  have h2 := mordellIntBitWidth_spec (vn : ℤ)
  have h3 := mordellIntBitWidth_spec (sd : ℤ)
  have h4 := mordellIntBitWidth_spec (2 ^ p : ℤ)
  have h := mordellIntMul5_fits
    (piFx P) (vn : ℤ) (vn : ℤ) (sd : ℤ) (2 ^ p : ℤ)
    (mordellIntBitWidth (piFx P))
    (mordellIntBitWidth (vn : ℤ))
    (mordellIntBitWidth (vn : ℤ))
    (mordellIntBitWidth (sd : ℤ))
    (mordellIntBitWidth (2 ^ p : ℤ))
    h1 h2 h2 h3 h4
  simpa [mordellWFxRatNumeratorBitBudget, pow_two, Nat.add_assoc,
    Int.natAbs_mul, mul_assoc] using h

theorem mordellWFxRatDenominator_fits
    (P : ℕ) (vd sn : ℕ) :
    (2 ^ P * ((vd : ℤ) ^ 2 * sn)).natAbs <
      2 ^ mordellWFxRatDenominatorBitBudget P vd sn := by
  have h1 := mordellIntBitWidth_spec (2 ^ P : ℤ)
  have h2 := mordellIntBitWidth_spec (vd : ℤ)
  have h3 := mordellIntBitWidth_spec (sn : ℤ)
  have h := mordellIntMul4_fits
    (2 ^ P : ℤ) (vd : ℤ) (vd : ℤ) (sn : ℤ)
    (mordellIntBitWidth (2 ^ P : ℤ))
    (mordellIntBitWidth (vd : ℤ))
    (mordellIntBitWidth (vd : ℤ))
    (mordellIntBitWidth (sn : ℤ))
    h1 h2 h2 h3
  simpa [mordellWFxRatDenominatorBitBudget, pow_two, Nat.add_assoc,
    Int.natAbs_mul, mul_assoc] using h

/-- The entire-series scale word has output width controlled by the raw
numerator width. -/
theorem wFxRat_bitWidth_fits
    (p P : ℕ) (vn vd sn sd : ℕ) (hvd : 0 < vd) (hsn : 0 < sn) :
    (wFxRat p P vn vd sn sd).natAbs <
      2 ^ mordellWFxRatNumeratorBitBudget p P vn sd := by
  have hvdZ : (0 : ℤ) < (vd : ℤ) := by exact_mod_cast hvd
  have hsnZ : (0 : ℤ) < (sn : ℤ) := by exact_mod_cast hsn
  have hden : (0 : ℤ) < 2 ^ P * ((vd : ℤ) ^ 2 * sn) := by
    positivity
  unfold wFxRat
  exact mordellRdivG_fits _ _ _ hden
    (mordellWFxRatNumerator_fits p P vn sd)

/-! ## Integer square-root initial words -/

theorem mordellEntireE0InitialWord_fits
    (p sn sd : ℕ) :
    sqrtRatFx p sd (4 * sn) <
      2 ^ mordellSqrtRatFxBitBudget p sd :=
  mordellSqrtRatFx_fits p sd (4 * sn)

theorem mordellEntireO0InitialWord_fits
    (p vn vd sn sd : ℕ) :
    sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) <
      2 ^ mordellSqrtRatFxBitBudget p ((vn * sd) ^ 2) :=
  mordellSqrtRatFx_fits p ((vn * sd) ^ 2)
    (2 * (vd * sn) ^ 2)

end ThreeTen
end DirichletDivisor
