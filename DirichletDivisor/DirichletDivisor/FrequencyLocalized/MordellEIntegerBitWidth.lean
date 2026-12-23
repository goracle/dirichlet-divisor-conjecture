module

public import DirichletDivisor.FrequencyLocalized.MordellEFixedPointCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operand-width bounds for the integer Mordell E dispatcher

This module records upper bounds on the binary widths of the natural integer
expressions used by the branch selector and entire-series cutoff. It does not
yet assign machine times to multiplication or division; it provides operand
sizes needed by such a cost model.

The width convention is floor(log₂ n)+1, with width one assigned to zero.
-/

namespace DirichletDivisor
namespace ThreeTen

def mordellNatBitWidth (n : ℕ) : ℕ :=
  Nat.log 2 n + 1

theorem mordellNatBitWidth_spec (n : ℕ) :
    n < 2 ^ mordellNatBitWidth n := by
  exact Nat.lt_pow_succ_log_self (by norm_num) n

def mordellNatAddBitBudget (a b : ℕ) : ℕ := a + b + 2

def mordellNatMulBitBudget (a b : ℕ) : ℕ := a + b

theorem mordellNatMul_fits
    (x y A B : ℕ)
    (hx : x < 2 ^ A) (hy : y < 2 ^ B) :
    x * y < 2 ^ mordellNatMulBitBudget A B := by
  by_cases hy0 : y = 0
  · simp [hy0, mordellNatMulBitBudget]
  · have hypos : 0 < y := Nat.pos_of_ne_zero hy0
    calc
      x * y < 2 ^ A * y :=
        Nat.mul_lt_mul_of_pos_right hx hypos
      _ < 2 ^ A * 2 ^ B :=
        Nat.mul_lt_mul_of_pos_left hy (by positivity)
      _ = 2 ^ mordellNatMulBitBudget A B := by
        simp [mordellNatMulBitBudget, pow_add]

theorem mordellNatAdd_fits
    (x y A B : ℕ)
    (hx : x < 2 ^ A) (hy : y < 2 ^ B) :
    x + y < 2 ^ mordellNatAddBitBudget A B := by
  have hA : 2 ^ A ≤ 2 ^ (A + B + 1) := by
    calc
      2 ^ A = 2 ^ A * 1 := by simp
      _ ≤ 2 ^ A * 2 ^ (B + 1) := Nat.mul_le_mul_left _ Nat.one_le_two_pow
      _ = 2 ^ (A + B + 1) := by
        rw [← pow_add]
        exact congrArg (fun k => 2 ^ k) (by omega)
  have hB : 2 ^ B ≤ 2 ^ (A + B + 1) := by
    calc
      2 ^ B = 1 * 2 ^ B := by simp
      _ ≤ 2 ^ (A + 1) * 2 ^ B := Nat.mul_le_mul_right _ Nat.one_le_two_pow
      _ = 2 ^ (A + B + 1) := by
        rw [← pow_add]
        exact congrArg (fun k => 2 ^ k) (by omega)
  calc
    x + y < 2 ^ A + 2 ^ B := Nat.add_lt_add hx hy
    _ ≤ 2 ^ (A + B + 1) + 2 ^ (A + B + 1) :=
      Nat.add_le_add hA hB
    _ = 2 ^ mordellNatAddBitBudget A B := by
      simp [mordellNatAddBitBudget, pow_succ]
      ring

theorem mordellNatDiv_fits
    (x y A : ℕ) (hx : x < 2 ^ A) :
    x / y < 2 ^ A := by
  exact (Nat.div_le_self x y).trans_lt hx

/-! Widths of the selector cross-multiplication operands. -/

def mordellWatsonSelectorLeftBitBudget
    (N sn vd : ℕ) : ℕ :=
  mordellNatMulBitBudget
    (mordellNatMulBitBudget
      (mordellNatAddBitBudget
        (mordellNatMulBitBudget 3 (mordellNatBitWidth N)) 2)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth vd)))
    (mordellNatBitWidth sn)

def mordellWatsonSelectorRightBitBudget
    (vn sd : ℕ) : ℕ :=
  mordellNatMulBitBudget
    (mordellNatMulBitBudget 2
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth vn)))
    (mordellNatBitWidth sd)

theorem mordellWatsonSelectorLeft_fits
    (N sn vd : ℕ) :
    (4 * N + 2) * vd ^ 2 * sn <
      2 ^ mordellWatsonSelectorLeftBitBudget N sn vd := by
  have hN := mordellNatBitWidth_spec N
  have hsn := mordellNatBitWidth_spec sn
  have hvd := mordellNatBitWidth_spec vd
  have hfour : 4 < 2 ^ 3 := by norm_num
  have htwo : 2 < 2 ^ 2 := by norm_num
  have hfourN := mordellNatMul_fits 4 N 3
    (mordellNatBitWidth N) hfour hN
  have hlinear := mordellNatAdd_fits
    (4 * N) 2 (mordellNatMulBitBudget 3 (mordellNatBitWidth N))
    2 hfourN htwo
  have hvdSq := mordellNatMul_fits vd vd
    (mordellNatBitWidth vd) (mordellNatBitWidth vd) hvd hvd
  have hleft := mordellNatMul_fits
    (4 * N + 2) (vd * vd)
    (mordellNatAddBitBudget
      (mordellNatMulBitBudget 3 (mordellNatBitWidth N)) 2)
    (mordellNatMulBitBudget
      (mordellNatBitWidth vd) (mordellNatBitWidth vd))
    hlinear (by simpa [pow_two] using hvdSq)
  have hfinal := mordellNatMul_fits
    ((4 * N + 2) * (vd * vd)) sn
    (mordellNatMulBitBudget
      (mordellNatAddBitBudget
        (mordellNatMulBitBudget 3 (mordellNatBitWidth N)) 2)
      (mordellNatMulBitBudget
        (mordellNatBitWidth vd) (mordellNatBitWidth vd)))
    (mordellNatBitWidth sn) hleft hsn
  simpa [mordellWatsonSelectorLeftBitBudget,
    mordellNatMulBitBudget, mordellNatAddBitBudget,
    Nat.pow_two, Nat.mul_assoc] using hfinal

theorem mordellWatsonSelectorRight_fits
    (vn sd : ℕ) :
    3 * vn ^ 2 * sd <
      2 ^ mordellWatsonSelectorRightBitBudget vn sd := by
  have hvn := mordellNatBitWidth_spec vn
  have hsd := mordellNatBitWidth_spec sd
  have hthree : 3 < 2 ^ 2 := by norm_num
  have hvnSq := mordellNatMul_fits vn vn
    (mordellNatBitWidth vn) (mordellNatBitWidth vn) hvn hvn
  have hthreeSq := mordellNatMul_fits 3 (vn * vn) 2
    (mordellNatMulBitBudget
      (mordellNatBitWidth vn) (mordellNatBitWidth vn))
    hthree (by simpa [pow_two] using hvnSq)
  have hfinal := mordellNatMul_fits (3 * (vn * vn)) sd
    (mordellNatMulBitBudget 2
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth vn)))
    (mordellNatBitWidth sd) hthreeSq hsd
  simpa [mordellWatsonSelectorRightBitBudget,
    mordellNatMulBitBudget, Nat.pow_two, Nat.mul_assoc] using hfinal

/-! Widths of the numerator and denominator of the fallback cutoff. -/

def mordellEntireCutoffNumeratorBitBudget
    (vn sd : ℕ) : ℕ :=
  mordellNatMulBitBudget
    (mordellNatMulBitBudget 4
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth vn)))
    (mordellNatBitWidth sd)

def mordellEntireCutoffDenominatorBitBudget
    (vd sn : ℕ) : ℕ :=
  mordellNatMulBitBudget
    (mordellNatMulBitBudget
      (mordellNatBitWidth vd) (mordellNatBitWidth vd))
    (mordellNatBitWidth sn)

theorem mordellEntireCutoffNumerator_fits
    (vn sd : ℕ) :
    8 * vn ^ 2 * sd <
      2 ^ mordellEntireCutoffNumeratorBitBudget vn sd := by
  have hvn := mordellNatBitWidth_spec vn
  have hsd := mordellNatBitWidth_spec sd
  have height : 8 < 2 ^ 4 := by norm_num
  have hvnSq := mordellNatMul_fits vn vn
    (mordellNatBitWidth vn) (mordellNatBitWidth vn) hvn hvn
  have hprod := mordellNatMul_fits 8 (vn * vn) 4
    (mordellNatMulBitBudget
      (mordellNatBitWidth vn) (mordellNatBitWidth vn))
    height (by simpa [pow_two] using hvnSq)
  have hfinal := mordellNatMul_fits (8 * (vn * vn)) sd
    (mordellNatMulBitBudget 4
      (mordellNatMulBitBudget
        (mordellNatBitWidth vn) (mordellNatBitWidth vn)))
    (mordellNatBitWidth sd) hprod hsd
  simpa [mordellEntireCutoffNumeratorBitBudget,
    mordellNatMulBitBudget, Nat.pow_two, Nat.mul_assoc] using hfinal

theorem mordellEntireCutoffDenominator_fits
    (vd sn : ℕ) :
    vd ^ 2 * sn <
      2 ^ mordellEntireCutoffDenominatorBitBudget vd sn := by
  have hvd := mordellNatBitWidth_spec vd
  have hsn := mordellNatBitWidth_spec sn
  have hvdSq := mordellNatMul_fits vd vd
    (mordellNatBitWidth vd) (mordellNatBitWidth vd) hvd hvd
  have hfinal := mordellNatMul_fits (vd * vd) sn
    (mordellNatMulBitBudget
      (mordellNatBitWidth vd) (mordellNatBitWidth vd))
    (mordellNatBitWidth sn)
    (by simpa [pow_two] using hvdSq) hsn
  simpa [mordellEntireCutoffDenominatorBitBudget,
    mordellNatMulBitBudget, Nat.pow_two, Nat.mul_assoc] using hfinal

def mordellEntireCutoffBitBudget
    (vn sd m : ℕ) : ℕ :=
  mordellNatAddBitBudget
    (mordellNatAddBitBudget
      (mordellEntireCutoffNumeratorBitBudget vn sd) 2)
    (mordellNatBitWidth m)

theorem mordellEntireCutoff_fits
    (sn sd vn vd m : ℕ) :
    mordellEntireCutoff sn sd vn vd m <
      2 ^ mordellEntireCutoffBitBudget vn sd m := by
  have hnum := mordellEntireCutoffNumerator_fits vn sd
  have hdiv :
      (8 * vn ^ 2 * sd) / (vd ^ 2 * sn) <
        2 ^ mordellEntireCutoffNumeratorBitBudget vn sd :=
    mordellNatDiv_fits
      (8 * vn ^ 2 * sd) (vd ^ 2 * sn)
      (mordellEntireCutoffNumeratorBitBudget vn sd) hnum
  have hone : 1 < 2 ^ 2 := by norm_num
  have hbase := mordellNatAdd_fits
    ((8 * vn ^ 2 * sd) / (vd ^ 2 * sn)) 1
    (mordellEntireCutoffNumeratorBitBudget vn sd) 2 hdiv hone
  have hm := mordellNatBitWidth_spec m
  have hsum := mordellNatAdd_fits
    ((8 * vn ^ 2 * sd) / (vd ^ 2 * sn) + 1) m
    (mordellNatAddBitBudget
      (mordellEntireCutoffNumeratorBitBudget vn sd) 2)
    (mordellNatBitWidth m) hbase hm
  simpa [mordellEntireCutoffBitBudget,
    mordellEntireCutoff, mordellEntireBaseCutoff,
    mordellNatAddBitBudget] using hsum

end ThreeTen
end DirichletDivisor
