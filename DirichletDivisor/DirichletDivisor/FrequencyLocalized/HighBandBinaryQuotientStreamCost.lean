module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientDigitCost

@[expose] public section

/-!
# Source cost of the binary quotient dividend stream

The stream loop processes the MSB-first dividend one bit at a time. The
induction invariant is the same restoring-division invariant as the
execution theorem: the current remainder is below the divisor, both words
have fixed width `w`, and every temporary subtraction stack is empty.

Combining that invariant with the one-digit estimate gives
`bits.length * (14*w + 12) + 1` source units for the entire stream loop.
This is still the source-program cost, before TM2 compilation.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgram
namespace HighBandBinaryQuotientCost

open Prog
open DirichletDivisor.ThreeTen.HighBandBinaryQuotientExec

/-- Cost bound for the complete MSB-first dividend stream. The quotient
accumulator may contain an arbitrary prefix; its current value does not
affect the cost estimate. -/
theorem highBandBinaryQuotient_stream_cost_le
    (w d : ℕ) (hw : 1 ≤ w) (hd : 0 < d)
    (hdbound : d ≤ 2 ^ (w - 1)) :
    ∀ (bits : List Bool) (r : ℕ) (S : Stacks) (q : List Bool),
      r < d →
      S sNR = bits →
      S sR = highBandBinaryBitsW w r →
      S sD = highBandBinaryBitsW w d →
      S sPREV = [] →
      S sBOR = [] →
      S sDT = [] →
      S sS = [] →
      S sX = [] →
      S sQ = q →
      (Prog.loop sNR
        (seq (push sNT true) (divstepWithQuotient true))
        (seq (push sNT false) (divstepWithQuotient false))).cost S
          ≤ bits.length * (14 * w + 12) + 1 := by
  intro bits
  induction bits with
  | nil =>
      intro r S q hr hNR hR hD hPREV hBOR hDT hS hX hQ
      simp [Prog.cost, Prog.loopCost, hNR]
  | cons b bits ih =>
      intro r S q hr hNR hR hD hPREV hBOR hDT hS hX hQ
      let S₀ : Stacks := Function.update S sNR bits
      let S₁ : Stacks := (push sNT b).exec S₀
      let S₂ : Stacks := (divstepWithQuotient b).exec S₁
      let r' : ℕ := (2 * r + b.toNat) % d
      let qb : Bool := decide (d ≤ 2 * r + b.toNat)

      have hR₁ : S₁ sR = highBandBinaryBitsW w r := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hR]
      have hD₁ : S₁ sD = highBandBinaryBitsW w d := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hD]
      have hPREV₁ : S₁ sPREV = [] := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hPREV]
      have hBOR₁ : S₁ sBOR = [] := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hBOR]
      have hDT₁ : S₁ sDT = [] := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hDT]
      have hS₁ : S₁ sS = [] := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hS]
      have hX₁ : S₁ sX = [] := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hX]
      have hQ₁ : S₁ sQ = q := by
        simp +decide [S₁, Prog.exec, S₀, Function.update_apply, hQ]
      have hNR₁ : S₁ sNR = bits := by
        simp [S₁, Prog.exec, S₀, Function.update_apply, sNR, sNT]
      have hNR₂ : S₂ sNR = bits := by
        calc
          S₂ sNR = S₁ sNR :=
            highBandBinaryQuotient_exec_preserves_of_uses_false
              (divstepWithQuotient b) S₁ sNR
              (highBandBinaryQuotient_divstep_uses_sNR b)
          _ = bits := hNR₁
      have hNRstep :
          (divstepWithQuotient b).exec S₁ sNR = bits := by
        simpa [S₂] using hNR₂
      have hbodyState :
          (seq (push sNT b) (divstepWithQuotient b)).exec S₀ = S₂ := by
        rfl

      have hshift :
          (highBandBinaryPassSpec b false
            (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)).2.2.1 = false := by
        exact (highBandBinaryPassSpec_step w r d b hw hr hdbound).2.2.1

      have hDigitCost :
          (divstepWithQuotient b).cost S₁ ≤ 14 * w + 10 := by
        have hDigitCost' :
            (divstepWithQuotient b).cost S₁ ≤
              14 * (highBandBinaryBitsW w r).length + 10 :=
          divstepWithQuotient_cost_le
            (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
            b S₁ (by simp) hR₁ hD₁ hPREV₁ hBOR₁ hDT₁ hS₁ hX₁ hshift
        simpa only [highBandBinaryBitsW_length] using hDigitCost'

      have hBodyCost :
          (seq (push sNT b) (divstepWithQuotient b)).cost S₀
            ≤ 14 * w + 11 := by
        change (push sNT b).cost S₀ +
          (divstepWithQuotient b).cost S₁ ≤ 14 * w + 11
        have hpush : (push sNT b).cost S₀ = 1 := rfl
        rw [hpush]
        omega

      have hstep :=
        highBandBinaryQuotient_divstep_exec_of_bounds
          w r d b S₁ q hw hr hdbound
          hR₁ hD₁ hPREV₁ hBOR₁ hDT₁ hS₁ hX₁ hQ₁
      dsimp only at hstep
      rcases hstep with
        ⟨hRstep, hDstep, hQstep, hPREVstep, hBORstep,
          hDTstep, hSstep, hXstep⟩

      have hr' : r' < d := by
        dsimp [r']
        exact Nat.mod_lt _ hd
      have hR₂ : S₂ sR = highBandBinaryBitsW w r' := by
        simpa [S₂, r'] using hRstep
      have hD₂ : S₂ sD = highBandBinaryBitsW w d := by
        simpa [S₂] using hDstep
      have hQ₂ : S₂ sQ = qb :: q := by
        simpa [S₂, qb] using hQstep
      have hPREV₂ : S₂ sPREV = [] := by
        simpa [S₂] using hPREVstep
      have hBOR₂ : S₂ sBOR = [] := by
        simpa [S₂] using hBORstep
      have hDT₂ : S₂ sDT = [] := by
        simpa [S₂] using hDTstep
      have hS₂ : S₂ sS = [] := by
        simpa [S₂] using hSstep
      have hX₂ : S₂ sX = [] := by
        simpa [S₂] using hXstep

      have htail :=
        ih r' S₂ (qb :: q) hr' hNR₂ hR₂ hD₂
          hPREV₂ hBOR₂ hDT₂ hS₂ hX₂ hQ₂

      have hrec :
          (Prog.loop sNR
            (seq (push sNT true) (divstepWithQuotient true))
            (seq (push sNT false) (divstepWithQuotient false))).cost S
            ≤ (bits.length + 1) * (14 * w + 12) + 1 := by
        have hcost :
            (Prog.loop sNR
              (seq (push sNT true) (divstepWithQuotient true))
              (seq (push sNT false) (divstepWithQuotient false))).cost S =
              1 +
                (seq (push sNT b) (divstepWithQuotient b)).cost S₀ +
                (Prog.loop sNR
                  (seq (push sNT true) (divstepWithQuotient true))
                  (seq (push sNT false) (divstepWithQuotient false))).cost S₂ := by
          cases b <;>
            simp [Prog.cost, Prog.loopCost, S₀, hNR, hNRstep, hbodyState] <;>
            rw [← hNR₂]
        rw [hcost]
        calc
          1 + (seq (push sNT b) (divstepWithQuotient b)).cost S₀ +
              (Prog.loop sNR
                (seq (push sNT true) (divstepWithQuotient true))
                (seq (push sNT false) (divstepWithQuotient false))).cost S₂
              ≤ 1 + (14 * w + 11) +
                  (bits.length * (14 * w + 12) + 1) :=
                Nat.add_le_add (Nat.add_le_add_left hBodyCost 1) htail
          _ = (bits.length + 1) * (14 * w + 12) + 1 := by
            rw [Nat.add_mul]
            omega
      exact hrec

end HighBandBinaryQuotientCost
end HighBandBinaryQuotientProgram
end ThreeTen
end DirichletDivisor
