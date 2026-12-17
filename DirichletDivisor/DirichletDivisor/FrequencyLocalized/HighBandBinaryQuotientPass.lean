module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientProgram
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
# Arithmetic specification of the quotient program's bit-serial pass

The low-level routine scans LSB-first remainder and divisor words. This file
formalizes the subtract-with-borrow pass independently of the stack-machine
execution proof. The width condition d ≤ 2^(w-1) ensures the final shifted-out
bit is zero, which is precisely the precondition under which finishDiv leaves
the borrow flag unchanged.
-/

namespace DirichletDivisor
namespace ThreeTen

open HighBandBinaryQuotientProgram

/-- Value of an LSB-first word. -/
def highBandBinaryValueLSB : List Bool → ℕ
  | [] => 0
  | b :: bits => b.toNat + 2 * highBandBinaryValueLSB bits

/-- The fixed-width LSB-first representation of x modulo 2^w. -/
def highBandBinaryBitsW : ℕ → ℕ → List Bool
  | 0, _ => []
  | w + 1, x =>
      (x % 2 == 1) :: highBandBinaryBitsW w (x / 2)

theorem highBandBinaryValueLSB_lt :
    ∀ bits : List Bool,
      highBandBinaryValueLSB bits < 2 ^ bits.length
  | [] => by simp [highBandBinaryValueLSB]
  | b :: bits => by
      have ih := highBandBinaryValueLSB_lt bits
      have hb := Bool.toNat_le b
      simp only [highBandBinaryValueLSB, List.length_cons, pow_succ]
      omega

@[simp] theorem highBandBinaryBitsW_length (w x : ℕ) :
    (highBandBinaryBitsW w x).length = w := by
  induction w generalizing x with
  | zero => rfl
  | succ w ih => simp [highBandBinaryBitsW, ih]

theorem highBandBinaryToNatModTwo (x : ℕ) :
    (x % 2 == 1).toNat = x % 2 := by
  rcases Nat.mod_two_eq_zero_or_one x with h | h <;> simp [h]

theorem highBandBinaryValueLSB_bitsW :
    ∀ w x : ℕ,
      highBandBinaryValueLSB (highBandBinaryBitsW w x) = x % 2 ^ w
  | 0, x => by simp [highBandBinaryBitsW, highBandBinaryValueLSB, Nat.mod_one]
  | w + 1, x => by
      rw [highBandBinaryBitsW, highBandBinaryValueLSB,
        highBandBinaryValueLSB_bitsW w]
      rw [highBandBinaryToNatModTwo, Nat.pow_succ,
        Nat.mul_comm (2 ^ w) 2, Nat.mod_mul]

theorem highBandBinaryBitsW_value :
    ∀ bits : List Bool,
      highBandBinaryBitsW bits.length
        (highBandBinaryValueLSB bits) = bits
  | [] => rfl
  | b :: bits => by
      rw [List.length_cons, highBandBinaryBitsW, highBandBinaryValueLSB]
      have h1 :
          (b.toNat + 2 * highBandBinaryValueLSB bits) % 2 = b.toNat := by
        have hb := Bool.toNat_le b
        omega
      have h2 :
          (b.toNat + 2 * highBandBinaryValueLSB bits) / 2 =
            highBandBinaryValueLSB bits := by
        have hb := Bool.toNat_le b
        omega
      rw [h1, h2, highBandBinaryBitsW_value bits]
      cases b <;> rfl

theorem highBandBinaryBitsW_eq_of_value
    {w x : ℕ} {bits : List Bool}
    (hlen : bits.length = w)
    (hval : highBandBinaryValueLSB bits = x) :
    bits = highBandBinaryBitsW w x := by
  calc
    bits =
        highBandBinaryBitsW bits.length
          (highBandBinaryValueLSB bits) :=
      (highBandBinaryBitsW_value bits).symm
    _ = highBandBinaryBitsW w x := by rw [hlen, hval]

/-- The mathematical result of one low-to-high subtract pass. The two lists
are respectively the difference bits and the shifted-input bits; the third
component is the shifted-out high bit and the fourth is the final borrow. -/
def highBandBinaryPassSpec :
    Bool → Bool → List Bool → List Bool →
      List Bool × List Bool × Bool × Bool
  | prev, borrow, [], _ => ([], [], prev, borrow)
  | prev, borrow, r :: rs, ds =>
      let d := ds.headD false
      let tail := highBandBinaryPassSpec r (bbit prev d borrow) rs ds.tail
      (zbit prev d borrow :: tail.1,
        prev :: tail.2.1, tail.2.2.1, tail.2.2.2)

/-- Difference and shifted-input outputs retain exactly the width of R. -/
theorem highBandBinaryPassSpec_length (prev borrow : Bool) :
    ∀ (rs ds : List Bool),
      (highBandBinaryPassSpec prev borrow rs ds).1.length = rs.length ∧
      (highBandBinaryPassSpec prev borrow rs ds).2.1.length = rs.length
  | [], _ => by simp [highBandBinaryPassSpec]
  | r :: rs, ds => by
      have ih :=
        highBandBinaryPassSpec_length r
          (bbit prev (ds.headD false) borrow) rs ds.tail
      simp only [highBandBinaryPassSpec, List.length_cons]
      exact ⟨congrArg (fun n => n + 1) ih.1,
        congrArg (fun n => n + 1) ih.2⟩

/-- The shifted-input pass represents 2*value(R)+prev, with the final
high bit returned separately. -/
theorem highBandBinaryPassSpec_shifted_value (prev borrow : Bool) :
    ∀ (rs ds : List Bool),
      highBandBinaryValueLSB
          (highBandBinaryPassSpec prev borrow rs ds).2.1 +
        2 ^ rs.length *
          (highBandBinaryPassSpec prev borrow rs ds).2.2.1.toNat =
        prev.toNat + 2 * highBandBinaryValueLSB rs
  | [], _ => by simp [highBandBinaryPassSpec, highBandBinaryValueLSB]
  | r :: rs, ds => by
      have ih :=
        highBandBinaryPassSpec_shifted_value r
          (bbit prev (ds.headD false) borrow) rs ds.tail
      simp only [highBandBinaryPassSpec, highBandBinaryValueLSB,
        List.length_cons, pow_succ] at ih ⊢
      nlinarith [ih]

/-- The subtract pass satisfies the exact difference-plus-borrow
identity, provided the divisor word has the same width. -/
theorem highBandBinaryPassSpec_subtract (prev borrow : Bool) :
    ∀ (rs ds : List Bool),
      ds.length = rs.length →
      highBandBinaryValueLSB
          (highBandBinaryPassSpec prev borrow rs ds).1 +
        highBandBinaryValueLSB ds + borrow.toNat =
      highBandBinaryValueLSB
          (highBandBinaryPassSpec prev borrow rs ds).2.1 +
        2 ^ rs.length *
          (highBandBinaryPassSpec prev borrow rs ds).2.2.2.toNat
  | [], [], _ => by
      simp [highBandBinaryPassSpec, highBandBinaryValueLSB]
  | r :: rs, d :: ds, hlen => by
      have ih :=
        highBandBinaryPassSpec_subtract r (bbit prev d borrow)
          rs ds (by simpa using hlen)
      have hb := zbit_bbit_sub_spec prev d borrow
      simp only [highBandBinaryPassSpec, List.headD_cons, List.tail_cons,
        highBandBinaryValueLSB, List.length_cons, pow_succ] at ih ⊢
      nlinarith [ih, hb]

/-- If r<d≤2^(w-1), the shifted input is exactly 2*r+b in w bits,
and the shifted-out high bit is zero. The final borrow selects whether
the low difference or the unmodified shifted input is the remainder. -/
theorem highBandBinaryPassSpec_step
    (w r d : ℕ) (b : Bool)
    (hw : 1 ≤ w) (hrd : r < d) (hd : d ≤ 2 ^ (w - 1)) :
    let t := highBandBinaryPassSpec b false
      (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
    t.2.1 = highBandBinaryBitsW w (2 * r + b.toNat) ∧
      t.2.1.length = w ∧
      t.2.2.1 = false ∧
      (t.2.2.2 = true →
        t.2.1 = highBandBinaryBitsW w ((2 * r + b.toNat) % d)) ∧
      (t.2.2.2 = false →
        t.1 = highBandBinaryBitsW w ((2 * r + b.toNat) % d)) := by
  intro t
  have hl := highBandBinaryPassSpec_length b false
    (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
  simp only [highBandBinaryBitsW_length] at hl
  have hx := highBandBinaryPassSpec_shifted_value b false
    (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
  have hs := highBandBinaryPassSpec_subtract b false
    (highBandBinaryBitsW w r) (highBandBinaryBitsW w d) (by simp)
  simp only [highBandBinaryBitsW_length, highBandBinaryValueLSB_bitsW] at hx hs
  have hpow : 2 ^ w = 2 * 2 ^ (w - 1) := by
    rw [← pow_succ']
    congr 1
    omega
  have hr : r < 2 ^ w := by omega
  have hd2 : d < 2 ^ w := by omega
  rw [Nat.mod_eq_of_lt hr] at hx
  rw [Nat.mod_eq_of_lt hd2] at hs
  have hb := Bool.toNat_le b
  have hlast : t.2.2.1 = false := by
    by_contra hc
    have hone : t.2.2.1.toNat = 1 := by simpa using hc
    have hv := highBandBinaryValueLSB_lt t.2.1
    rw [hl.2] at hv
    change highBandBinaryValueLSB t.2.1 +
        2 ^ w * t.2.2.1.toNat = _ at hx
    rw [hone] at hx
    omega
  have hxv : highBandBinaryValueLSB t.2.1 = 2 * r + b.toNat := by
    change highBandBinaryValueLSB t.2.1 +
        2 ^ w * t.2.2.1.toNat = _ at hx
    rw [hlast] at hx
    simp only [Bool.toNat_false, mul_zero, add_zero] at hx
    omega
  have hxw :
      t.2.1 = highBandBinaryBitsW w (2 * r + b.toNat) :=
    highBandBinaryBitsW_eq_of_value hl.2 hxv
  refine ⟨hxw, hl.2, hlast, fun hc => ?_, fun hc => ?_⟩
  · change highBandBinaryValueLSB t.1 + d + 0 =
      highBandBinaryValueLSB t.2.1 +
        2 ^ w * t.2.2.2.toNat at hs
    rw [hc] at hs
    have hz := highBandBinaryValueLSB_lt t.1
    rw [hl.1] at hz
    simp only [Bool.toNat_true, mul_one] at hs
    have hlt : 2 * r + b.toNat < d := by omega
    rw [Nat.mod_eq_of_lt hlt]
    exact hxw
  · change highBandBinaryValueLSB t.1 + d + 0 =
      highBandBinaryValueLSB t.2.1 +
        2 ^ w * t.2.2.2.toNat at hs
    rw [hc] at hs
    simp only [Bool.toNat_false, mul_zero, add_zero] at hs
    have hge : d ≤ 2 * r + b.toNat := by omega
    have hmod : (2 * r + b.toNat) % d =
        2 * r + b.toNat - d := by
      rw [Nat.mod_eq_sub_mod hge,
        Nat.mod_eq_of_lt (by omega)]
    rw [hmod]
    exact highBandBinaryBitsW_eq_of_value hl.1 (by omega)



/-- Under the legal-remainder and half-width divisor bounds, the final
borrow bit is exactly the comparison that decides whether the shifted
remainder is smaller than the divisor. -/
theorem highBandBinaryPassSpec_borrow_eq
    (w r d : ℕ) (b : Bool)
    (hw : 1 ≤ w) (hrd : r < d) (hd : d ≤ 2 ^ (w - 1)) :
    let t := highBandBinaryPassSpec b false
      (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
    t.2.2.2 = decide (2 * r + b.toNat < d) := by
  intro t
  have hpow : 2 ^ w = 2 * 2 ^ (w - 1) := by
    rw [← pow_succ']
    congr 1
    omega
  have hdlt : d < 2 ^ w := by
    rw [hpow]
    omega
  have hxlt : 2 * r + b.toNat < 2 ^ w := by
    rw [hpow]
    have hb := Bool.toNat_le b
    omega
  have hstep := highBandBinaryPassSpec_step w r d b hw hrd hd
  have hshift :
      highBandBinaryValueLSB t.2.1 = 2 * r + b.toNat := by
    rw [hstep.1, highBandBinaryValueLSB_bitsW,
      Nat.mod_eq_of_lt hxlt]
  have hsub := highBandBinaryPassSpec_subtract b false
    (highBandBinaryBitsW w r) (highBandBinaryBitsW w d) (by simp)
  rw [highBandBinaryValueLSB_bitsW,
    Nat.mod_eq_of_lt hdlt] at hsub
  simp only [Bool.toNat_false, add_zero] at hsub
  have hlen : t.1.length = w := by
    exact (highBandBinaryPassSpec_length b false
      (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)).1.trans
        (highBandBinaryBitsW_length w r)
  have hdifflt : highBandBinaryValueLSB t.1 < 2 ^ w := by
    have hlt := highBandBinaryValueLSB_lt t.1
    rw [hlen] at hlt
    exact hlt
  have hsub' :
      highBandBinaryValueLSB t.1 + d =
        2 * r + b.toNat + 2 ^ w * t.2.2.2.toNat := by
    simpa [t, hshift] using hsub
  cases hb : t.2.2.2 with
  | false =>
      have hge : d ≤ 2 * r + b.toNat := by
        rw [hb] at hsub'
        simp at hsub'
        omega
      simp [hb, not_lt_of_ge hge]
  | true =>
      have hlt : 2 * r + b.toNat < d := by
        rw [hb] at hsub'
        simp at hsub'
        omega
      simp [hb, hlt]

/-- The final shifted-out bit is zero, so finishDiv merely empties PREV
and preserves the borrow flag. -/
theorem highBand_finishDiv_exec_of_zero_shifted_bit
    (S : Stacks) (borrow : Bool)
    (hPREV : S sPREV = [false])
    (hBOR : S sBOR = if borrow then [true] else []) :
    (finishDiv.exec S) sPREV = [] ∧
      (finishDiv.exec S) sBOR = if borrow then [true] else [] := by
  have h := finishDiv_exec S false [] borrow hPREV hBOR
  cases borrow <;> simpa [bbit] using h

end ThreeTen
end DirichletDivisor
