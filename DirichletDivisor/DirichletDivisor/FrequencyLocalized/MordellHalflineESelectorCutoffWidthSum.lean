module

public import DirichletDivisor.FrequencyLocalized.MordellHalflineEOperandSumBound

@[expose] public section

set_option linter.style.whitespace false

/-
# Reduce selector and fallback-cutoff widths to primitive bit widths

The preceding E operand-sum module still contains the binary widths of
large polynomial size envelopes for the Watson selector and the
false-selector cutoff constructor.  This module replaces those widths by
explicit sums of the binary widths of N, sn, sd, M, vd, and m.

The conversion from a certified power-of-two size bound to a Nat.log
width bound is kept generic and is reused for products and sums.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Generic width inequalities -/

/-- A strict power-of-two size bound gives the corresponding binary
width bound. -/
theorem mordellNatBitWidth_le_of_lt_pow
    {n B : ℕ} (hB : B ≠ 0) (h : n < 2 ^ B) :
    mordellNatBitWidth n ≤ B := by
  unfold mordellNatBitWidth
  have hlog : Nat.log 2 n < B := by
    first
      | exact Nat.log_lt_of_lt_pow' hB h
      | exact Nat.log_lt_of_lt_pow hB h
      | exact Nat.log_lt_of_lt_pow' (by norm_num) h
  omega

/-- Width of a product is at most the sum of the factor widths. -/
theorem mordellNatBitWidth_mul_le (a b : ℕ) :
    mordellNatBitWidth (a * b) ≤
      mordellNatBitWidth a + mordellNatBitWidth b := by
  apply mordellNatBitWidth_le_of_lt_pow (by unfold mordellNatBitWidth; omega)
  exact mordellNatMul_fits a b
    (mordellNatBitWidth a) (mordellNatBitWidth b)
    (mordellNatBitWidth_spec a) (mordellNatBitWidth_spec b)

/-- Width of a sum is at most the sum of the widths plus two guard bits. -/
theorem mordellNatBitWidth_add_le (a b : ℕ) :
    mordellNatBitWidth (a + b) ≤
      mordellNatBitWidth a + mordellNatBitWidth b + 2 := by
  have h := mordellNatAdd_fits a b
    (mordellNatBitWidth a) (mordellNatBitWidth b)
    (mordellNatBitWidth_spec a) (mordellNatBitWidth_spec b)
  have hw := mordellNatBitWidth_le_of_lt_pow
    (by unfold mordellNatAddBitBudget mordellNatBitWidth; omega) h
  unfold mordellNatAddBitBudget at hw
  omega

/-- Width of a square is at most twice the input width. -/
theorem mordellNatBitWidth_sq_le (a : ℕ) :
    mordellNatBitWidth (a ^ 2) ≤ 2 * mordellNatBitWidth a := by
  rw [pow_two]
  have h := mordellNatBitWidth_mul_le a a
  omega

/-- A list sum has width at most the sum of its component widths, with
two guard bits per addition. -/
def mordellNatBitWidthSumBudget : List ℕ → ℕ
  | [] => 1
  | a :: xs => mordellNatBitWidth a +
      mordellNatBitWidthSumBudget xs + 2

theorem mordellNatBitWidth_sum_le (xs : List ℕ) :
    mordellNatBitWidth xs.sum ≤ mordellNatBitWidthSumBudget xs := by
  induction xs with
  | nil =>
      simp [mordellNatBitWidthSumBudget, mordellNatBitWidth]
  | cons a xs ih =>
      rw [List.sum_cons]
      calc
        mordellNatBitWidth (a + xs.sum) ≤
            mordellNatBitWidth a + mordellNatBitWidth xs.sum + 2 :=
          mordellNatBitWidth_add_le a xs.sum
        _ ≤ mordellNatBitWidth a +
            mordellNatBitWidthSumBudget xs + 2 := by omega
        _ = mordellNatBitWidthSumBudget (a :: xs) := rfl

/-- The sum budget of a fifteen-term list, over free variables. -/
theorem mordellNatBitWidthSumBudget_list15
    (a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : ℕ) :
    mordellNatBitWidthSumBudget
      [a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15] =
      31 + mordellNatBitWidth a1 + mordellNatBitWidth a2 +
        mordellNatBitWidth a3 + mordellNatBitWidth a4 +
        mordellNatBitWidth a5 + mordellNatBitWidth a6 +
        mordellNatBitWidth a7 + mordellNatBitWidth a8 +
        mordellNatBitWidth a9 + mordellNatBitWidth a10 +
        mordellNatBitWidth a11 + mordellNatBitWidth a12 +
        mordellNatBitWidth a13 + mordellNatBitWidth a14 +
        mordellNatBitWidth a15 := by
  simp only [mordellNatBitWidthSumBudget]
  ring

/-! ## Selector parameter width -/

/-- The exact summands in the selector's source-level size envelope. -/
def mordellHalflineSelectorWorkspaceEnvelopePieces
    (N sn sd M vd : ℕ) : List ℕ :=
  [4, 3, N, sn, sd, M, vd,
    4 * N, 4 * N + 2, vd ^ 2,
    (4 * N + 2) * vd ^ 2,
    (4 * N + 2) * vd ^ 2 * sn,
    M ^ 2, 3 * M ^ 2, 3 * M ^ 2 * sd]

/-- Primitive-parameter width sum for the selector envelope. -/
def mordellHalflineSelectorWorkspaceExplicitWidthSum
    (N sn sd M vd : ℕ) : ℕ :=
  31 + 3 + 2 +
    mordellNatBitWidth N +
    mordellNatBitWidth sn +
    mordellNatBitWidth sd +
    mordellNatBitWidth M +
    mordellNatBitWidth vd +
    (3 + mordellNatBitWidth N) +
    (mordellNatBitWidth N + 7) +
    2 * mordellNatBitWidth vd +
    (mordellNatBitWidth N + 7 + 2 * mordellNatBitWidth vd) +
    (mordellNatBitWidth N + 7 +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) +
    2 * mordellNatBitWidth M +
    (2 + 2 * mordellNatBitWidth M) +
    (2 + 2 * mordellNatBitWidth M + mordellNatBitWidth sd)

/-- The polynomial selector size envelope is exactly the sum of the
source-level terms recorded in the piece list. -/
theorem mordellHalflineSelectorWorkspaceEnvelopeValue_eq_pieces
    (N sn sd M vd : ℕ) :
    mordellHalflineSelectorWorkspaceParameterEnvelopeValue N sn sd M vd =
      (mordellHalflineSelectorWorkspaceEnvelopePieces N sn sd M vd).sum := by
  simp [mordellHalflineSelectorWorkspaceParameterEnvelopeValue,
    mordellHalflineSelectorWorkspaceEnvelopePieces]
  ring

/-- The selector's large polynomial bit width is bounded by a sum of
the primitive input widths. -/
theorem mordellHalflineSelectorWorkspaceParameterEnvelope_le_widthSum
    (N sn sd M vd : ℕ) :
    mordellHalflineSelectorWorkspaceParameterEnvelope N sn sd M vd ≤
      mordellHalflineSelectorWorkspaceExplicitWidthSum N sn sd M vd := by
  have h4 : mordellNatBitWidth 4 = 3 := by
    norm_num [mordellNatBitWidth]
  have h3 : mordellNatBitWidth 3 = 2 := by
    norm_num [mordellNatBitWidth]
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have hmul4N :
      mordellNatBitWidth (4 * N) ≤ 3 + mordellNatBitWidth N := by
    simpa [h4] using mordellNatBitWidth_mul_le 4 N
  have hsum4N :
      mordellNatBitWidth (4 * N + 2) ≤
        mordellNatBitWidth N + 7 := by
    have h := mordellNatBitWidth_add_le (4 * N) 2
    have h' := Nat.add_le_add_right hmul4N (mordellNatBitWidth 2 + 2)
    omega
  have hvdSq :
      mordellNatBitWidth (vd ^ 2) ≤ 2 * mordellNatBitWidth vd :=
    mordellNatBitWidth_sq_le vd
  have hA_vdSq :
      mordellNatBitWidth ((4 * N + 2) * vd ^ 2) ≤
        mordellNatBitWidth N + 7 + 2 * mordellNatBitWidth vd := by
    exact le_trans (mordellNatBitWidth_mul_le (4 * N + 2) (vd ^ 2))
      (Nat.add_le_add hsum4N hvdSq)
  have hA_vdSq_sn :
      mordellNatBitWidth ((4 * N + 2) * vd ^ 2 * sn) ≤
        mordellNatBitWidth N + 7 + 2 * mordellNatBitWidth vd +
          mordellNatBitWidth sn := by
    exact le_trans
      (mordellNatBitWidth_mul_le ((4 * N + 2) * vd ^ 2) sn)
      (Nat.add_le_add hA_vdSq le_rfl)
  have hM2 :
      mordellNatBitWidth (M ^ 2) ≤ 2 * mordellNatBitWidth M :=
    mordellNatBitWidth_sq_le M
  have h3M2 :
      mordellNatBitWidth (3 * M ^ 2) ≤
        2 + 2 * mordellNatBitWidth M := by
    calc
      mordellNatBitWidth (3 * M ^ 2) ≤
          mordellNatBitWidth 3 + mordellNatBitWidth (M ^ 2) :=
        mordellNatBitWidth_mul_le 3 (M ^ 2)
      _ ≤ 2 + 2 * mordellNatBitWidth M :=
        Nat.add_le_add h3.le hM2
  have h3M2sd :
      mordellNatBitWidth (3 * M ^ 2 * sd) ≤
        2 + 2 * mordellNatBitWidth M + mordellNatBitWidth sd := by
    exact le_trans
      (mordellNatBitWidth_mul_le (3 * M ^ 2) sd)
      (Nat.add_le_add_right h3M2 _)
  have hbudget :
      mordellNatBitWidthSumBudget
          (mordellHalflineSelectorWorkspaceEnvelopePieces N sn sd M vd) ≤
        mordellHalflineSelectorWorkspaceExplicitWidthSum N sn sd M vd := by
    unfold mordellHalflineSelectorWorkspaceEnvelopePieces
    first | dsimp only | skip
    rw [mordellNatBitWidthSumBudget_list15]
    unfold mordellHalflineSelectorWorkspaceExplicitWidthSum
    omega
  calc
    mordellHalflineSelectorWorkspaceParameterEnvelope N sn sd M vd
      = mordellNatBitWidth
          (mordellHalflineSelectorWorkspaceEnvelopePieces N sn sd M vd).sum := by
          rw [mordellHalflineSelectorWorkspaceParameterEnvelope,
            mordellHalflineSelectorWorkspaceEnvelopeValue_eq_pieces]
    _ ≤ mordellNatBitWidthSumBudget
          (mordellHalflineSelectorWorkspaceEnvelopePieces N sn sd M vd) :=
        mordellNatBitWidth_sum_le _
    _ ≤ mordellHalflineSelectorWorkspaceExplicitWidthSum N sn sd M vd :=
      hbudget

/-- The sum budget of a fourteen-term list, over free variables. -/
theorem mordellNatBitWidthSumBudget_list14
    (a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 : ℕ) :
    mordellNatBitWidthSumBudget
      [a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14] =
      29 + mordellNatBitWidth a1 + mordellNatBitWidth a2 +
        mordellNatBitWidth a3 + mordellNatBitWidth a4 +
        mordellNatBitWidth a5 + mordellNatBitWidth a6 +
        mordellNatBitWidth a7 + mordellNatBitWidth a8 +
        mordellNatBitWidth a9 + mordellNatBitWidth a10 +
        mordellNatBitWidth a11 + mordellNatBitWidth a12 +
        mordellNatBitWidth a13 + mordellNatBitWidth a14 := by
  simp only [mordellNatBitWidthSumBudget]
  ring

/-! ## False-selector cutoff parameter width -/

/-- The exact summands in the false-selector cutoff's source-level
workspace envelope. -/
def mordellFalseSelectorCutoffWorkspaceEnvelopePieces
    (N sn sd vd m : ℕ) : List ℕ :=
  let scale := mordellFalseSelectorCutoffScale N sn vd
  [8, sn, sd, scale, vd, m, scale,
    8 * scale, 8 * scale, vd ^ 2, vd ^ 2 * sn,
    8 * (4 * N + 2), 8 * (4 * N + 2),
    mordellFalseSelectorEntireCutoffParameterBound N m]

/-- Primitive-parameter width sum for the false-selector cutoff
workspace envelope. -/
def mordellFalseSelectorCutoffWorkspaceExplicitWidthSum
    (N sn sd vd m : ℕ) : ℕ :=
  29 + 4 +
    mordellNatBitWidth sn +
    mordellNatBitWidth sd +
    (mordellNatBitWidth N + 7 +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) +
    mordellNatBitWidth vd +
    mordellNatBitWidth m +
    (mordellNatBitWidth N + 7 +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) +
    2 * (4 + mordellNatBitWidth N + 7 +
      2 * mordellNatBitWidth vd + mordellNatBitWidth sn) +
    2 * mordellNatBitWidth vd +
    (2 * mordellNatBitWidth vd + mordellNatBitWidth sn) +
    2 * (mordellNatBitWidth N + 11) +
    (mordellNatBitWidth N + mordellNatBitWidth m + 13)

/-- The false-selector cutoff size envelope is exactly the sum of the
source-level words used by its constructor. -/
theorem mordellFalseSelectorCutoffWorkspaceEnvelopeValue_eq_pieces
    (N sn sd vd m : ℕ) :
    mordellFalseSelectorCutoffWorkspaceParameterEnvelopeValue N sn sd vd m =
      (mordellFalseSelectorCutoffWorkspaceEnvelopePieces
        N sn sd vd m).sum := by
  simp [mordellFalseSelectorCutoffWorkspaceParameterEnvelopeValue,
    mordellFalseSelectorCutoffWorkspaceEnvelopePieces]
  ring

/-- The false-selector cutoff's polynomial size width is bounded by a
sum of primitive input widths. -/
theorem mordellFalseSelectorCutoffWorkspaceParameterEnvelope_le_widthSum
    (N sn sd vd m : ℕ) :
    mordellFalseSelectorCutoffWorkspaceParameterEnvelope N sn sd vd m ≤
      mordellFalseSelectorCutoffWorkspaceExplicitWidthSum
        N sn sd vd m := by
  have h2 : mordellNatBitWidth 2 = 2 := by
    norm_num [mordellNatBitWidth]
  have h4 : mordellNatBitWidth 4 = 3 := by
    norm_num [mordellNatBitWidth]
  have h8 : mordellNatBitWidth 8 = 4 := by
    norm_num [mordellNatBitWidth]
  have hA :
      mordellNatBitWidth (4 * N + 2) ≤
        mordellNatBitWidth N + 7 := by
    have hmul : mordellNatBitWidth (4 * N) ≤
        3 + mordellNatBitWidth N := by
      simpa [h4] using mordellNatBitWidth_mul_le 4 N
    have hadd := mordellNatBitWidth_add_le (4 * N) 2
    omega
  have hvdSq :
      mordellNatBitWidth (vd ^ 2) ≤ 2 * mordellNatBitWidth vd :=
    mordellNatBitWidth_sq_le vd
  have hScale :
      mordellNatBitWidth (mordellFalseSelectorCutoffScale N sn vd) ≤
        mordellNatBitWidth N + 7 +
          2 * mordellNatBitWidth vd + mordellNatBitWidth sn := by
    unfold mordellFalseSelectorCutoffScale
    exact le_trans
      (mordellNatBitWidth_mul_le ((4 * N + 2) * vd ^ 2) sn)
      (Nat.add_le_add
        (le_trans
          (mordellNatBitWidth_mul_le (4 * N + 2) (vd ^ 2))
          (Nat.add_le_add hA hvdSq))
        le_rfl)
  have h8A :
      mordellNatBitWidth (8 * (4 * N + 2)) ≤
        4 + mordellNatBitWidth N + 7 := by
    have hmul := mordellNatBitWidth_mul_le 8 (4 * N + 2)
    omega
  have h8Scale :
      mordellNatBitWidth
          (8 * mordellFalseSelectorCutoffScale N sn vd) ≤
        4 + mordellNatBitWidth N + 7 +
          2 * mordellNatBitWidth vd + mordellNatBitWidth sn := by
    have hmul := mordellNatBitWidth_mul_le 8
      (mordellFalseSelectorCutoffScale N sn vd)
    omega
  have hCut :
      mordellNatBitWidth
          (mordellFalseSelectorEntireCutoffParameterBound N m) ≤
        mordellNatBitWidth N + mordellNatBitWidth m + 13 := by
    unfold mordellFalseSelectorEntireCutoffParameterBound
    have hadd := mordellNatBitWidth_add_le (8 * (4 * N + 2)) m
    omega
  have hvdSqSn :
      mordellNatBitWidth (vd ^ 2 * sn) ≤
        2 * mordellNatBitWidth vd + mordellNatBitWidth sn := by
    have h := mordellNatBitWidth_mul_le (vd ^ 2) sn
    omega
  have hbudget :
      mordellNatBitWidthSumBudget
          (mordellFalseSelectorCutoffWorkspaceEnvelopePieces N sn sd vd m) ≤
        mordellFalseSelectorCutoffWorkspaceExplicitWidthSum
          N sn sd vd m := by
    unfold mordellFalseSelectorCutoffWorkspaceEnvelopePieces
    first | dsimp only | skip
    rw [mordellNatBitWidthSumBudget_list14]
    unfold mordellFalseSelectorCutoffWorkspaceExplicitWidthSum
    omega
  calc
    mordellFalseSelectorCutoffWorkspaceParameterEnvelope N sn sd vd m
      = mordellNatBitWidth
          (mordellFalseSelectorCutoffWorkspaceEnvelopePieces N sn sd vd m).sum := by
          rw [mordellFalseSelectorCutoffWorkspaceParameterEnvelope,
            mordellFalseSelectorCutoffWorkspaceEnvelopeValue_eq_pieces]
    _ ≤ mordellNatBitWidthSumBudget
          (mordellFalseSelectorCutoffWorkspaceEnvelopePieces N sn sd vd m) :=
        mordellNatBitWidth_sum_le _
    _ ≤ mordellFalseSelectorCutoffWorkspaceExplicitWidthSum
        N sn sd vd m := hbudget

/-! ## Substitute the reduced selector and cutoff widths into S_E -/

/-- Operand-sum envelope with the selector and false-branch cutoff
polynomial widths replaced by sums of primitive parameter widths. -/
def mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
    (p P Q m N sn sd M vd : ℕ) : ℕ :=
  1 +
    mordellHalflineEWorkspaceWatsonInputSumBudget
      p P Q sn sd M vd +
    mordellHalflineEWorkspaceEntireInputSumBudget
      p P M vd sn sd +
    mordellHalflineSelectorWorkspaceExplicitWidthSum N sn sd M vd +
    mordellFalseSelectorCutoffWorkspaceExplicitWidthSum N sn sd vd m +
    mordellRhoNumeratorBitBudget p P (sn : ℤ) vd +
    mordellWatsonFactorBitBudget N
      (mordellRhoNumeratorBitBudget p P (sn : ℤ) vd) +
    mordellIntBitWidth (2 ^ p : ℤ) +
    mordellRatInvNumeratorBitBudget p P Q vd +
    mordellNatBitWidth N +
    mordellWFxRatNumeratorBitBudget p P M sd +
    mordellEntireStartBitBudget p M sd +
    mordellEntireRatioBitBudget p P M vd sn sd +
    mordellEntireRatioDenominatorBitBudget
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellNatBitWidth
      (mordellFalseSelectorEntireCutoffParameterBound N m) +
    mordellIntBitWidth (2 ^ (p + 1) : ℤ)

/-- The explicit E operand sum is now bounded entirely by primitive
width sums for the selector and cutoff-constructor parts. -/
theorem mordellHalflineEWorkspaceExplicitOperandSumBudget_le_selectorCutoffReduced
    (p P Q m N sn sd M vd : ℕ) :
    mordellHalflineEWorkspaceExplicitOperandSumBudget
      p P Q m N sn sd M vd ≤
    mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
      p P Q m N sn sd M vd := by
  have hsel :=
    mordellHalflineSelectorWorkspaceParameterEnvelope_le_widthSum
      N sn sd M vd
  have hcut :=
    mordellFalseSelectorCutoffWorkspaceParameterEnvelope_le_widthSum
      N sn sd vd m
  unfold mordellHalflineEWorkspaceExplicitOperandSumBudget
    mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
  omega

/-- Full schoolbook cost with the selector and false-branch cutoff
widths replaced by their primitive-parameter sums. -/
theorem mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_selectorCutoffReducedOperandSum
    (Cword p P Q m N sn sd : ℕ) (hsd : 0 < sd)
    (un : ℤ) (ud K : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
      Cword p P Q m N sn sd un ud K vn vd Jr ≤
      (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
  let M := mordellHalflineShiftNumeratorParameterBound un ud K
  let E := mordellHalflineEWorkspaceExplicitOperandSumBudget
    p P Q m N sn sd M (2 * ud)
  let S := mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
    p P Q m N sn sd M (2 * ud)
  let A := (2 * K) * 30000 *
    mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
    Cword * (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2
  let R := mordellRemainderPolynomialOperationEnvelope p P Q Jr *
    Cword * (mordellRemainderFullWorkspaceBitBudget
      p P Q sn sd vn vd Jr) ^ 2
  have hES :
      E ≤ S := by
    exact mordellHalflineEWorkspaceExplicitOperandSumBudget_le_selectorCutoffReduced
      p P Q m N sn sd M (2 * ud)
  have hE1 : E + 1 ≤ S + 1 := Nat.add_le_add_right hES 1
  have hSq : (E + 1) ^ 2 ≤ (S + 1) ^ 2 :=
    Nat.pow_le_pow_left hE1 2
  have hMul : A * (E + 1) ^ 2 ≤ A * (S + 1) ^ 2 :=
    Nat.mul_le_mul_left A hSq
  have hBase :=
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost_le_explicitOperandSum
      Cword p P Q m N sn sd hsd un ud K vn vd Jr
  calc
    mordellHalfAndRemainderLiteralUniformSchoolbookBitCost
        Cword p P Q m N sn sd un ud K vn vd Jr
      ≤ A * (E + 1) ^ 2 + R := by
        simpa [A, E, M, R] using hBase
    _ ≤ A * (S + 1) ^ 2 + R :=
      Nat.add_le_add_right hMul R
    _ = (2 * K) * 30000 *
        mordellHalflineEPrimitiveParameterSum p P Q m N ^ 2 *
        Cword *
        (mordellFalseSelectorEntireCutoffParameterBound N m + 8) ^ 2 *
        (mordellHalflineEWorkspaceSelectorCutoffReducedOperandSumBudget
          p P Q m N sn sd
          (mordellHalflineShiftNumeratorParameterBound un ud K)
          (2 * ud) + 1) ^ 2 +
      mordellRemainderPolynomialOperationEnvelope p P Q Jr *
        Cword *
        (mordellRemainderFullWorkspaceBitBudget
          p P Q sn sd vn vd Jr) ^ 2 := by
        rfl

end ThreeTen
end DirichletDivisor
