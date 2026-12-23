module

public import DirichletDivisor.FrequencyLocalized.MordellPiWordOperationCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Intermediate workspace widths for the literal Machin-pi evaluator

The word-operation ledger counts the literal atanInvFx/Machin computations.
This module bounds the corresponding Nat and Int temporaries: the odd
indices, powers 5^(2k+1) and 239^(2k+1), denominator products, dyadic
dividend, quotient terms, signed partial sums, and final Machin linear
combination.

In particular, the width bound is for the actual uncached source
expressions, not just for the final piFx output.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Powers and individual arctangent terms -/

/-- If m fits in A bits, then every positive power m^e fits in A*e
bits. The positivity of e is needed for a strict binary-width bound. -/
theorem mordellNatPow_lt_of_base_lt
    (m A e : ℕ) (hm : m < 2 ^ A) (he : 0 < e) :
    m ^ e < 2 ^ (A * e) := by
  have hle : ∀ n : ℕ, m ^ n ≤ 2 ^ (A * n) := by
    intro n
    induction n with
    | zero =>
        simp
    | succ n ih =>
        calc
          m ^ (n + 1) = m ^ n * m := by rw [pow_succ]
          _ ≤ 2 ^ (A * n) * m :=
            Nat.mul_le_mul_right m ih
          _ ≤ 2 ^ (A * n) * 2 ^ A :=
            Nat.mul_le_mul_left _ (Nat.le_of_lt hm)
          _ = 2 ^ (A * (n + 1)) := by
            calc
              _ = 2 ^ (A * n + A) := (pow_add 2 (A * n) A).symm
              _ = 2 ^ (A * (n + 1)) := by rw [Nat.mul_succ]
  let r := e - 1
  have hr : r + 1 = e := Nat.sub_add_cancel he
  rw [← hr, pow_succ]
  calc
    m ^ r * m ≤ 2 ^ (A * r) * m :=
      Nat.mul_le_mul_right m (hle r)
    _ < 2 ^ (A * r) * 2 ^ A :=
      Nat.mul_lt_mul_of_pos_left hm (by positivity)
    _ = 2 ^ (A * r + A) := (pow_add 2 (A * r) A).symm
    _ = 2 ^ (A * (r + 1)) := by rw [Nat.mul_succ]

/-- Absolute value of the alternating sign word in atanInvFx. -/
theorem mordellNegOnePow_natAbs (k : ℕ) :
    ((-1 : ℤ) ^ k).natAbs = 1 := by
  induction k with
  | zero =>
      simp
  | succ k ih =>
      rw [pow_succ, Int.natAbs_mul, ih]
      norm_num

/-- Uniform width of the odd index 2k+1 when k<P. -/
theorem mordellPiOddIndex_fits
    (P k : ℕ) (hk : k < P) :
    2 * k + 1 < 2 ^ mordellNatBitWidth (2 * P + 1) := by
  have h := mordellNatBitWidth_spec (2 * P + 1)
  exact lt_of_le_of_lt (by omega) h

/-- Uniform width of m^(2k+1), for either Machin denominator m=5 or
m=239. The common base-width budget is the bit width of 239. -/
theorem mordellPiOddPower_fits
    (P k m : ℕ) (hm : m ≤ 239) (hk : k < P) :
    m ^ (2 * k + 1) <
      2 ^ (mordellNatBitWidth 239 * (2 * P + 1)) := by
  have h239 := mordellNatBitWidth_spec 239
  have hbase : m < 2 ^ mordellNatBitWidth 239 :=
    lt_of_le_of_lt hm h239
  have he : 0 < 2 * k + 1 := by omega
  have hpow := mordellNatPow_lt_of_base_lt
    m (mordellNatBitWidth 239) (2 * k + 1) hbase he
  have hexp :
      mordellNatBitWidth 239 * (2 * k + 1) ≤
        mordellNatBitWidth 239 * (2 * P + 1) :=
    Nat.mul_le_mul_left _ (by omega)
  exact lt_of_lt_of_le hpow (mordellTwoPow_mono hexp)

/-- Powers of a natural base at least one are monotone in the
exponent. This bounds every multiplication prefix used to build the
literal power m^(2k+1). -/
theorem mordellNatPow_exp_mono
    (m e n : ℕ) (hm : 1 ≤ m) (he : e ≤ n) :
    m ^ e ≤ m ^ n := by
  have hone : ∀ r : ℕ, 1 ≤ m ^ r := by
    intro r
    induction r with
    | zero => simp
    | succ r ih =>
        rw [pow_succ]
        calc
          1 = 1 * 1 := by simp
          _ ≤ m ^ r * m := Nat.mul_le_mul ih hm
  have heq : e + (n - e) = n := by omega
  calc
    m ^ e = m ^ e * 1 := by simp
    _ ≤ m ^ e * m ^ (n - e) :=
      Nat.mul_le_mul_left _ (hone (n - e))
    _ = m ^ (e + (n - e)) := (pow_add m e (n - e)).symm
    _ = m ^ n := by rw [heq]

/-- Every intermediate power m^e for e≤2k+1 is bounded by the final
power occurring in an actual length-P Machin arctangent term. -/
theorem mordellPiOddPowerPrefix_fits
    (P k m e : ℕ) (hmPos : 1 ≤ m) (hm : m ≤ 239)
    (hk : k < P) (he : e ≤ 2 * k + 1) :
    m ^ e <
      2 ^ (mordellNatBitWidth 239 * (2 * P + 1)) := by
  have hprefix := mordellNatPow_exp_mono m e (2 * k + 1) hmPos he
  have hfinal := mordellPiOddPower_fits P k m hm hk
  exact lt_of_le_of_lt hprefix hfinal

/-- Width of the denominator (2k+1)*m^(2k+1) in an atanInvFx term. -/
def mordellPiAtanDenominatorBitBudget (P : ℕ) : ℕ :=
  mordellNatBitWidth (2 * P + 1) +
    mordellNatBitWidth 239 * (2 * P + 1)

/-- The exact denominator in every length-P Machin arctangent term fits
its uniform denominator budget. -/
theorem mordellPiAtanDenominator_fits
    (P k m : ℕ) (hm : m ≤ 239) (hk : k < P) :
    (2 * k + 1) * m ^ (2 * k + 1) <
      2 ^ mordellPiAtanDenominatorBitBudget P := by
  exact mordellNatMul_fits
    (2 * k + 1) (m ^ (2 * k + 1))
    (mordellNatBitWidth (2 * P + 1))
    (mordellNatBitWidth 239 * (2 * P + 1))
    (mordellPiOddIndex_fits P k hk)
    (mordellPiOddPower_fits P k m hm hk)

/-- Every quotient used in atanInvFx P m P is bounded by the dyadic
dividend width P+1. -/
theorem mordellPiAtanQuotient_fits
    (P k m : ℕ) (hm : m ≤ 239) (hk : k < P) :
    (2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1))) <
      2 ^ (P + 1) := by
  have hnum : 2 ^ P < 2 ^ (P + 1) := by
    rw [pow_succ]
    have hp : 0 < 2 ^ P := by positivity
    nlinarith
  exact (Nat.div_le_self _ _).trans_lt hnum

/-- The signed integer term of atanInvFx has a uniform P+2 bit budget:
P+1 bits for the quotient and one further bit for multiplying by the
alternating sign word. -/
theorem mordellPiAtanTerm_fits
    (P k m : ℕ) (hm : m ≤ 239) (hk : k < P) :
    ((-1 : ℤ) ^ k *
      ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)).natAbs <
        2 ^ (P + 2) := by
  have hsign : ((-1 : ℤ) ^ k).natAbs < 2 ^ 1 := by
    rw [mordellNegOnePow_natAbs]
    norm_num
  have hquot := mordellPiAtanQuotient_fits P k m hm hk
  have hquotInt :
      (((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)).natAbs <
        2 ^ (P + 1) := by
    simpa using hquot
  have hmul := mordellIntMul_fits
    ((-1 : ℤ) ^ k)
    ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)
    1 (P + 1) hsign hquotInt
  simpa [mordellIntMulBitBudget, Nat.add_assoc] using hmul

/-! ## Partial sums and the final piFx word -/

/-- Uniform width of every prefix of the signed atanInvFx P m P sum. -/
def mordellPiAtanSumBitBudget (P : ℕ) : ℕ :=
  P + 2 + mordellNatBitWidth P

theorem mordellAtanInvFx_prefix_fits
    (P m : ℕ) (hm : m ≤ 239)
    (n : ℕ) (hn : n ≤ P) :
    (atanInvFx P m n).natAbs <
      2 ^ mordellPiAtanSumBitBudget P := by
  let term : ℕ → ℤ := fun k =>
    (-1 : ℤ) ^ k *
      ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)
  have hterms : ∀ k < P, (term k).natAbs < 2 ^ (P + 2) := by
    intro k hk
    exact mordellPiAtanTerm_fits P k m hm hk
  have hsum := mordellNatSumRange_fits_of_prefix
    term n P (P + 2) hn hterms
  have hnatAbs := mordellIntNatAbs_sum_range_le term n
  unfold atanInvFx
  have hsum' :
      (∑ k ∈ Finset.range n, term k).natAbs <
        2 ^ mordellPiAtanSumBitBudget P :=
    hnatAbs.trans_lt (by simpa [mordellPiAtanSumBitBudget] using hsum)
  simpa [term] using hsum'

/-- Final integer width of the exact Machin linear combination
16*atanInvFx(P,5,P) - 4*atanInvFx(P,239,P). -/
def mordellPiFxBitBudget (P : ℕ) : ℕ :=
  max (5 + mordellPiAtanSumBitBudget P)
      (3 + mordellPiAtanSumBitBudget P) + 1

theorem mordellPiFx_fits (P : ℕ) :
    (piFx P).natAbs < 2 ^ mordellPiFxBitBudget P := by
  have h5 := mordellAtanInvFx_prefix_fits P 5 (by norm_num) P le_rfl
  have h239 := mordellAtanInvFx_prefix_fits P 239 (by omega) P le_rfl
  have h16 : (16 : ℤ).natAbs < 2 ^ 5 := by norm_num
  have h4 : (4 : ℤ).natAbs < 2 ^ 3 := by norm_num
  have hmul16 := mordellIntMul_fits
    (16 : ℤ) (atanInvFx P 5 P)
    5 (mordellPiAtanSumBitBudget P) h16 h5
  have hmul4 := mordellIntMul_fits
    (4 : ℤ) (atanInvFx P 239 P)
    3 (mordellPiAtanSumBitBudget P) h4 h239
  have hsub := mordellIntSub_fits_max
    (16 * atanInvFx P 5 P) (4 * atanInvFx P 239 P)
    (5 + mordellPiAtanSumBitBudget P)
    (3 + mordellPiAtanSumBitBudget P) hmul16 hmul4
  simpa [piFx, mordellPiFxBitBudget] using hsub

/-! ## One workspace for the full Machin construction -/

/-- Workspace maximum for the literal Machin evaluator. It covers the
dyadic dividend, odd-index and power terms, denominator product, signed
term, all partial sums, and the final piFx output. -/
def mordellPiWorkspaceBitBudget (P : ℕ) : ℕ :=
  max (P + 1)
    (max (mordellNatBitWidth (2 * P + 1))
      (max
        (mordellNatBitWidth 239 * (2 * P + 1))
        (max (mordellPiAtanDenominatorBitBudget P)
          (max (P + 2)
            (max (mordellPiAtanSumBitBudget P)
              (mordellPiFxBitBudget P))))))

/-- Every named component of the Machin workspace fits the single
mordellPiWorkspaceBitBudget P. -/
theorem mordellPiWorkspace_components_le (P : ℕ) :
    (P + 1 ≤ mordellPiWorkspaceBitBudget P) ∧
    (mordellNatBitWidth (2 * P + 1) ≤ mordellPiWorkspaceBitBudget P) ∧
    (mordellNatBitWidth 239 * (2 * P + 1) ≤ mordellPiWorkspaceBitBudget P) ∧
    (mordellPiAtanDenominatorBitBudget P ≤ mordellPiWorkspaceBitBudget P) ∧
    (P + 2 ≤ mordellPiWorkspaceBitBudget P) ∧
    (mordellPiAtanSumBitBudget P ≤ mordellPiWorkspaceBitBudget P) ∧
    (mordellPiFxBitBudget P ≤ mordellPiWorkspaceBitBudget P) := by
  dsimp [mordellPiWorkspaceBitBudget]
  refine ⟨Nat.le_max_left _ _, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))))
  · exact le_trans (Nat.le_max_left _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (Nat.le_max_right _ _))))
  · exact le_trans (Nat.le_max_right _ _)
      (le_trans (Nat.le_max_right _ _)
        (le_trans (Nat.le_max_right _ _)
          (le_trans (Nat.le_max_right _ _)
            (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))))

/-- Every quotient, denominator, and signed term in an atanInvFx call
fits the same Machin workspace. This theorem is uniform over both actual
Machin bases m=5 and m=239. -/
theorem mordellAtanInvFx_rawWorkspace_fits
    (P m : ℕ) (hmPos : 1 ≤ m) (hm : m ≤ 239) :
    ∀ k, ∀ hk : k < P,
      (2 * k + 1) < 2 ^ mordellPiWorkspaceBitBudget P ∧
      m ^ (2 * k + 1) < 2 ^ mordellPiWorkspaceBitBudget P ∧
      ((2 * k + 1) * m ^ (2 * k + 1)) <
        2 ^ mordellPiWorkspaceBitBudget P ∧
      (2 ^ P) < 2 ^ mordellPiWorkspaceBitBudget P ∧
      (2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1))) <
        2 ^ mordellPiWorkspaceBitBudget P ∧
      ((-1 : ℤ) ^ k).natAbs < 2 ^ mordellPiWorkspaceBitBudget P ∧
      ((-1 : ℤ) ^ k *
        ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)).natAbs <
          2 ^ mordellPiWorkspaceBitBudget P ∧
      (∀ e, e ≤ 2 * k + 1 →
        m ^ e < 2 ^ mordellPiWorkspaceBitBudget P) ∧
      (∀ e, e ≤ P →
        2 ^ e < 2 ^ mordellPiWorkspaceBitBudget P) := by
  intro k hk
  obtain ⟨hDividend, hIndex, hPower, hDenom, hTerm, hSum, hPi⟩ :=
    mordellPiWorkspace_components_le P
  have hidx := mordellPiOddIndex_fits P k hk
  have hpow := mordellPiOddPower_fits P k m hm hk
  have hden := mordellPiAtanDenominator_fits P k m hm hk
  have hquot := mordellPiAtanQuotient_fits P k m hm hk
  have hsign : ((-1 : ℤ) ^ k).natAbs < 2 ^ 1 := by
    rw [mordellNegOnePow_natAbs]
    norm_num
  have hsigned := mordellPiAtanTerm_fits P k m hm hk
  have liftNat {x a b : ℕ} (hx : x < 2 ^ a) (hab : a ≤ b) :
      x < 2 ^ b :=
    lt_of_lt_of_le hx (mordellTwoPow_mono hab)
  have liftInt {x : ℤ} {a b : ℕ} (hx : x.natAbs < 2 ^ a) (hab : a ≤ b) :
      x.natAbs < 2 ^ b :=
    lt_of_lt_of_le hx (mordellTwoPow_mono hab)
  have hdividend : 2 ^ P < 2 ^ (P + 1) := by
    rw [pow_succ]
    have hp : 0 < 2 ^ P := by positivity
    nlinarith
  have hpowPrefixes : ∀ e, e ≤ 2 * k + 1 →
      m ^ e < 2 ^ mordellPiWorkspaceBitBudget P := by
    intro e he
    exact liftNat
      (mordellPiOddPowerPrefix_fits P k m e hmPos hm hk he)
      hPower
  have hdyadicPrefixes : ∀ e, e ≤ P →
      2 ^ e < 2 ^ mordellPiWorkspaceBitBudget P := by
    intro e he
    have hle : 2 ^ e ≤ 2 ^ P :=
      Nat.pow_le_pow_right (by norm_num) he
    exact lt_of_le_of_lt hle (liftNat hdividend hDividend)
  exact ⟨liftNat hidx hIndex,
    liftNat hpow hPower,
    liftNat hden hDenom,
    liftNat hdividend hDividend,
    liftNat hquot hDividend,
    liftInt hsign (by omega),
    liftInt hsigned hTerm,
    hpowPrefixes,
    hdyadicPrefixes⟩

/-- The final piFx word and every intermediate signed partial sum fit the
same Machin workspace. -/
theorem mordellPiFx_and_partialSums_fit (P : ℕ) :
    (piFx P).natAbs < 2 ^ mordellPiWorkspaceBitBudget P ∧
    (∀ n ≤ P, (atanInvFx P 5 n).natAbs <
      2 ^ mordellPiWorkspaceBitBudget P) ∧
    (∀ n ≤ P, (atanInvFx P 239 n).natAbs <
      2 ^ mordellPiWorkspaceBitBudget P) := by
  obtain ⟨hDividend, hIndex, hPower, hDenom, hTerm, hSum, hPi⟩ :=
    mordellPiWorkspace_components_le P
  have hpi := mordellPiFx_fits P
  have h5 := fun n hn => mordellAtanInvFx_prefix_fits P 5 (by norm_num) n hn
  have h239 := fun n hn => mordellAtanInvFx_prefix_fits P 239 (by omega) n hn
  constructor
  · exact lt_of_lt_of_le hpi (mordellTwoPow_mono hPi)
  constructor
  · intro n hn
    exact lt_of_lt_of_le (h5 n hn) (mordellTwoPow_mono hSum)
  · intro n hn
    exact lt_of_lt_of_le (h239 n hn) (mordellTwoPow_mono hSum)


/-! ## Instantiated schoolbook bit cost for Machin pi -/

/-- The complete literal Machin construction has the already-derived
workspace width W(P), including its powers, denominators, quotient words,
partial sums, and final piFx linear combination. -/
def mordellPiConstructionSchoolbookBitCost
    (Cword P : ℕ) : ℕ :=
  mordellPiConstructionPrimitiveOperations P *
    (Cword * mordellPiWorkspaceBitBudget P ^ 2)

/-- Schoolbook bit cost of the literal Machin-pi construction with its
own source-derived workspace substituted, not a free width parameter. -/
theorem mordellPiConstructionSchoolbookBitCost_le
    (Cword P : ℕ) :
    mordellPiConstructionSchoolbookBitCost Cword P ≤
      (8 * P ^ 2 + 10 * P + 3) * Cword *
        mordellPiWorkspaceBitBudget P ^ 2 := by
  unfold mordellPiConstructionSchoolbookBitCost
  calc
    _ ≤ (8 * P ^ 2 + 10 * P + 3) *
        (Cword * mordellPiWorkspaceBitBudget P ^ 2) :=
      Nat.mul_le_mul_right _
        (mordellPiConstructionPrimitiveOperations_le P)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
