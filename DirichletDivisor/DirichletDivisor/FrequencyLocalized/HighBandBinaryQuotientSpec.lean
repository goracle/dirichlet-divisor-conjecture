module

public import DirichletDivisor.FrequencyLocalized.HighBandMinFacPersistentRestart
public import Mathlib.Tactic.Ring
public import Mathlib.Data.Num.Lemmas
public import Mathlib.Computability.Encoding

@[expose] public section

/-!
# Restoring binary division: quotient-bit specification

The wrapper's saved cofactor and the just-returned minFac value are the
dividend and divisor for the next restart. The actual TM2 quotient routine
will scan the dividend most-significant-bit first. At each bit it updates
the remainder by 2*r+b; the quotient digit is one precisely when this
quantity is at least the divisor.

This file isolates and proves the exact arithmetic contract for that loop.
It intentionally does not yet claim a compiled TM2 implementation.
-/

namespace DirichletDivisor
namespace ThreeTen

open Computability

/-- Mathlib's binary encoding at a final one-bit. -/
theorem highBand_encodeNum_bit1 (m : Num) :
    encodeNum (Num.bit1 m) = true :: encodeNum m := by
  cases m <;> rfl

/-- Mathlib's binary encoding at a final zero-bit. -/
theorem highBand_encodeNum_bit0 (m : Num) :
    encodeNum (Num.bit0 m) =
      if m = 0 then [] else false :: encodeNum m := by
  cases m
  · rfl
  · simp only [Num.bit0, encodeNum, encodePosNum, reduceCtorEq, if_false]

/-- The binary encoding of 2*n+b, including the special canonical zero
case. -/
theorem highBand_encodeNat_bit (b : Bool) (n : ℕ) :
    encodeNat (Nat.bit b n) =
      if b = false ∧ n = 0 then [] else b :: encodeNat n := by
  unfold encodeNat
  rw [← Num.ofNat'_eq, Num.ofNat'_bit, ← Num.ofNat'_eq n]
  cases b
  · simp only [cond_false, highBand_encodeNum_bit0, true_and]
    by_cases hn : n = 0
    · subst hn
      simp
    · have hne : Num.ofNat' n ≠ 0 := by
        rw [Num.ofNat'_eq]
        exact_mod_cast hn
      simp [hne, hn]
  · simp [highBand_encodeNum_bit1]

/-- Mathlib's natural-number encoding after one binary digit. -/
theorem highBand_encodeNat_two_mul_add (b : Bool) (n : ℕ) :
    encodeNat (2 * n + b.toNat) =
      if b = false ∧ n = 0 then [] else b :: encodeNat n := by
  rw [← highBand_encodeNat_bit]
  congr 1
  cases b <;> simp [Nat.bit] <;> ring

/-- The canonical natural-number encoding of one is the singleton true bit. -/
theorem highBand_encodeNat_one : encodeNat 1 = [true] := by
  simpa using (highBand_encodeNat_two_mul_add true 0)

/-- The singleton word [true] is exactly the canonical encoding of one. This
is the arithmetic specification for the quotient controller's terminal test. -/
theorem highBand_encodeNat_eq_true_singleton_iff (n : ℕ) :
    encodeNat n = [true] ↔ n = 1 := by
  constructor
  · intro h
    have hdecode := Computability.decode_encodeNat n
    rw [h] at hdecode
    have hvalue : 1 = n := by
      simpa [Computability.decodeNat, Computability.decodeNum,
        Computability.decodePosNum] using hdecode
    omega
  · rintro rfl
    exact highBand_encodeNat_one

/-- Interpret a list of bits in most-significant-bit-first order, starting
from an already accumulated prefix value. -/
def highBandBinaryValueFrom : ℕ → List Bool → ℕ
  | v, [] => v
  | v, b :: bits => highBandBinaryValueFrom (2 * v + b.toNat) bits

/-- Linearity in the initial prefix: appending bits multiplies the
initial value by 2^bits.length. -/
theorem highBandBinaryValueFrom_linear (bits : List Bool) (v : ℕ) :
    highBandBinaryValueFrom v bits =
      2 ^ bits.length * v + highBandBinaryValueFrom 0 bits := by
  induction bits generalizing v with
  | nil => simp [highBandBinaryValueFrom]
  | cons b bits ih =>
      simp only [highBandBinaryValueFrom, List.length_cons, pow_succ]
      simp only [Nat.mul_zero, Nat.zero_add]
      rw [ih (2 * v + b.toNat), ih b.toNat]
      ring

/-- Consume an MSB-first stream, suppressing only its leading zeroes and
pushing the remaining bits onto an LSB-first output stack. -/
def highBandStripAux : Bool → List Bool → List Bool → List Bool
  | _, [], acc => acc
  | _, true :: bits, acc =>
      highBandStripAux true bits (true :: acc)
  | seen, false :: bits, acc =>
      highBandStripAux seen bits (if seen then false :: acc else acc)

/-- The trimming/reversal stack routine computes precisely Mathlib's
canonical encoding of the value obtained by appending the MSB-first bits. -/
theorem highBandStripAux_encodeNat :
    ∀ (bits : List Bool) (v : ℕ),
      highBandStripAux (decide (0 < v)) bits (encodeNat v) =
        encodeNat (highBandBinaryValueFrom v bits)
  | [], v => by
      rfl
  | true :: bits, v => by
      simp only [highBandStripAux, highBandBinaryValueFrom]
      have h := highBandStripAux_encodeNat bits (2 * v + 1)
      have hpos : decide (0 < 2 * v + 1) = true := by simp
      rw [hpos,
        show 2 * v + 1 = 2 * v + true.toNat from rfl,
        highBand_encodeNat_two_mul_add] at h
      simpa using h
  | false :: bits, v => by
      simp only [highBandStripAux, highBandBinaryValueFrom]
      have h := highBandStripAux_encodeNat bits (2 * v + false.toNat)
      rw [highBand_encodeNat_two_mul_add] at h
      by_cases hv : v = 0
      · subst hv
        simp only [Nat.mul_zero, Nat.zero_add, Bool.toNat_false,
          lt_self_iff_false, decide_false, Bool.false_eq_true, if_false,
          and_self, if_true] at h ⊢
        exact h
      · have hpos : decide (0 < v) = true := by
          simp
          omega
        have hpos' : decide (0 < 2 * v + false.toNat) = true := by
          simp
          omega
        rw [hpos'] at h
        rw [hpos]
        simpa [hv] using h


/-- One restoring-division digit. The Boolean component is the quotient
bit; the natural component is the new remainder. -/
def highBandBinaryDivDigit (d r : ℕ) (b : Bool) : Bool × ℕ :=
  let x := 2 * r + b.toNat
  (decide (d ≤ x), x % d)

/-- A single digit satisfies 2*r+b = d*qbit + r', and leaves a legal
remainder whenever the incoming remainder is legal. -/
theorem highBandBinaryDivDigit_spec (d r : ℕ) (hd : 0 < d)
    (hr : r < d) (b : Bool) :
    2 * r + b.toNat =
        d * (highBandBinaryDivDigit d r b).1.toNat +
          (highBandBinaryDivDigit d r b).2
      ∧ (highBandBinaryDivDigit d r b).2 < d := by
  let x := 2 * r + b.toNat
  have hx : x < 2 * d := by
    dsimp [x]
    cases b <;> simp <;> omega
  change x = d * (decide (d ≤ x)).toNat + x % d ∧ x % d < d
  constructor
  · by_cases h : d ≤ x
    · have hmod : x % d = x - d := by
        rw [Nat.mod_eq_sub_mod h, Nat.mod_eq_of_lt (by omega)]
      simp [h, hmod] <;> omega
    · have hlt : x < d := by omega
      rw [Nat.mod_eq_of_lt hlt]
      simp [h] <;> omega
  · exact Nat.mod_lt _ hd

/-- Process a most-significant-bit-first dividend. The output quotient word
is also most-significant-bit first; each recursive call carries the exact
current remainder. -/
def highBandBinaryDivStream (d : ℕ) : ℕ → List Bool → List Bool × ℕ
  | r, [] => ([], r)
  | r, b :: bits =>
      let digit := highBandBinaryDivDigit d r b
      let tail := highBandBinaryDivStream d digit.2 bits
      (digit.1 :: tail.1, tail.2)

/-- Exact division invariant for the complete bit stream. The input value
equals divisor times the value of the quotient bits plus the final
remainder. The quotient length equals the input length. -/
theorem highBandBinaryDivStream_spec (d : ℕ) (hd : 0 < d) :
    ∀ (bits : List Bool) (r : ℕ), r < d →
      let output := highBandBinaryDivStream d r bits
      highBandBinaryValueFrom r bits =
          d * highBandBinaryValueFrom 0 output.1 + output.2
        ∧ output.2 < d
        ∧ output.1.length = bits.length := by
  intro bits
  induction bits with
  | nil =>
      intro r hr
      simp [highBandBinaryDivStream, highBandBinaryValueFrom, hr]
  | cons b bits ih =>
      intro r hr
      let digit := highBandBinaryDivDigit d r b
      let tail := highBandBinaryDivStream d digit.2 bits
      have hdigit := highBandBinaryDivDigit_spec d r hd hr b
      have htail := ih digit.2 hdigit.2
      have hlinX :=
        highBandBinaryValueFrom_linear bits (2 * r + b.toNat)
      have hlinR :=
        highBandBinaryValueFrom_linear bits digit.2
      have hlinQ :
          highBandBinaryValueFrom 0 (digit.1 :: tail.1) =
            2 ^ bits.length * digit.1.toNat +
              highBandBinaryValueFrom 0 tail.1 := by
        calc
          highBandBinaryValueFrom 0 (digit.1 :: tail.1) =
              highBandBinaryValueFrom digit.1.toNat tail.1 := by
            simp [highBandBinaryValueFrom]
          _ = 2 ^ tail.1.length * digit.1.toNat +
              highBandBinaryValueFrom 0 tail.1 :=
            highBandBinaryValueFrom_linear tail.1 digit.1.toNat
          _ = 2 ^ bits.length * digit.1.toNat +
              highBandBinaryValueFrom 0 tail.1 := by
            rw [htail.2.2]
      change
        highBandBinaryValueFrom r (b :: bits) =
            d * highBandBinaryValueFrom 0 (digit.1 :: tail.1) + tail.2
          ∧ tail.2 < d
          ∧ (digit.1 :: tail.1).length = (b :: bits).length
      refine ⟨?_, htail.2.1, ?_⟩
      · calc
          highBandBinaryValueFrom r (b :: bits) =
              highBandBinaryValueFrom (2 * r + b.toNat) bits := rfl
          _ = 2 ^ bits.length * (2 * r + b.toNat) +
              highBandBinaryValueFrom 0 bits := hlinX
          _ = 2 ^ bits.length *
                (d * digit.1.toNat + digit.2) +
              highBandBinaryValueFrom 0 bits := by rw [hdigit.1]
          _ = d * (2 ^ bits.length * digit.1.toNat) +
                (2 ^ bits.length * digit.2 +
                  highBandBinaryValueFrom 0 bits) := by ring
          _ = d * (2 ^ bits.length * digit.1.toNat) +
                highBandBinaryValueFrom digit.2 bits := by
                  rw [← hlinR]
          _ = d * (2 ^ bits.length * digit.1.toNat) +
                (d * highBandBinaryValueFrom 0 tail.1 + tail.2) := by
                  rw [htail.1]
          _ = d * highBandBinaryValueFrom 0 (digit.1 :: tail.1) +
                tail.2 := by
                  rw [hlinQ]
                  ring
      · simp only [List.length_cons]
        rw [htail.2.2]

/-- Starting from remainder zero, the stream's bit-value decomposition
is the usual Euclidean division identity. -/
theorem highBandBinaryDivStream_zero_spec (d : ℕ) (hd : 0 < d)
    (bits : List Bool) :
    let output := highBandBinaryDivStream d 0 bits
    highBandBinaryValueFrom 0 bits =
        d * highBandBinaryValueFrom 0 output.1 + output.2
      ∧ output.2 < d
      ∧ output.1.length = bits.length := by
  exact highBandBinaryDivStream_spec d hd bits 0 (by omega)

/-- If a streamed quotient has zero final remainder, the dividend is
exactly divisor times the quotient-bit value. This is the condition
guaranteed by the minFac divisibility fact in the factoring loop. -/
theorem highBandBinaryDivStream_exact_of_remainder_zero
    (d : ℕ) (hd : 0 < d) (bits : List Bool)
    (hrem : (highBandBinaryDivStream d 0 bits).2 = 0) :
    highBandBinaryValueFrom 0 bits =
      d * highBandBinaryValueFrom 0
        (highBandBinaryDivStream d 0 bits).1 := by
  have h := highBandBinaryDivStream_zero_spec d hd bits
  simpa [hrem] using h.1


/-- The streamed remainder agrees with the ordinary natural-number
remainder. -/
theorem highBandBinaryDivStream_remainder_eq_mod
    (d : ℕ) (hd : 0 < d) (bits : List Bool) :
    (highBandBinaryDivStream d 0 bits).2 =
      highBandBinaryValueFrom 0 bits % d := by
  have h := highBandBinaryDivStream_zero_spec d hd bits
  calc
    (highBandBinaryDivStream d 0 bits).2 =
        (d * highBandBinaryValueFrom 0
          (highBandBinaryDivStream d 0 bits).1 +
          (highBandBinaryDivStream d 0 bits).2) % d := by
            rw [Nat.add_mod, Nat.mul_mod]
            simp [Nat.mod_eq_of_lt h.2.1]
    _ = highBandBinaryValueFrom 0 bits % d := by
      rw [← h.1]

/-- For a divisor of the input value, the streamed quotient bits encode
the ordinary natural-number quotient. The zero-remainder hypothesis is
derived from divisibility using the preceding remainder identity. -/
theorem highBandBinaryDivStream_quotient_eq_div
    (d : ℕ) (hd : 0 < d) (bits : List Bool)
    (hdiv : d ∣ highBandBinaryValueFrom 0 bits) :
    highBandBinaryValueFrom 0
        (highBandBinaryDivStream d 0 bits).1 =
      highBandBinaryValueFrom 0 bits / d := by
  have hrem := highBandBinaryDivStream_remainder_eq_mod d hd bits
  have hzero : (highBandBinaryDivStream d 0 bits).2 = 0 := by
    rw [hrem]
    exact Nat.mod_eq_zero_of_dvd hdiv
  have hexact :=
    highBandBinaryDivStream_exact_of_remainder_zero d hd bits hzero
  calc
    highBandBinaryValueFrom 0
        (highBandBinaryDivStream d 0 bits).1 =
      (d * highBandBinaryValueFrom 0
        (highBandBinaryDivStream d 0 bits).1) / d := by
          symm
          exact Nat.mul_div_cancel_left _ hd
    _ = highBandBinaryValueFrom 0 bits / d := by
          rw [← hexact]


/-- The complete quotient output, after suppressing its padded high-order
zeroes, is exactly Mathlib's canonical encodeNat word. -/
theorem highBandBinaryDivStream_encodeNat_of_dvd
    (d : ℕ) (hd : 0 < d) (bits : List Bool)
    (hdiv : d ∣ highBandBinaryValueFrom 0 bits) :
    highBandStripAux false
        (highBandBinaryDivStream d 0 bits).1 [] =
      encodeNat (highBandBinaryValueFrom 0 bits / d) := by
  have hstrip :=
    highBandStripAux_encodeNat
      (highBandBinaryDivStream d 0 bits).1 0
  have hquot := highBandBinaryDivStream_quotient_eq_div d hd bits hdiv
  rw [hquot] at hstrip
  simpa [encodeNat, encodeNum] using hstrip

end ThreeTen
end DirichletDivisor
