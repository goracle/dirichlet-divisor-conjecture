module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientPass
public import Mathlib.Logic.Function.Basic

@[expose] public section

/-!
# Execution lemmas for the quotient source program

This starts the implementation-to-arithmetic bridge. The first lemma records
the exact stack update of one subtract-pass digit. The loop proof will compose
this equation with the pass specification.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientExec

open HighBandBinaryQuotientProgram

/-- The canonical one-bit borrow stack: true is [true], false is empty. -/
def highBandBinaryFlagStack (b : Bool) : List Bool :=
  if b then [true] else []

@[simp] theorem highBandBinaryFlagStack_true :
    highBandBinaryFlagStack true = [true] := rfl

@[simp] theorem highBandBinaryFlagStack_false :
    highBandBinaryFlagStack false = [] := rfl

/-- Exact execution of one subtraction digit. The divisor bit is moved to
the restoration stack, the shifted-input bit and difference bit are saved,
and the borrow flag is updated. -/
theorem highBandBinaryQuotient_bodyDiv_exec
    (r prev d borrow : Bool) (ds : List Bool) (S : Stacks)
    (hPREV : S sPREV = [prev])
    (hD : S sD = d :: ds)
    (hBOR : S sBOR = highBandBinaryFlagStack borrow) :
    (bodyDiv r).exec S =
      Function.update
        (Function.update
          (Function.update
            (Function.update
              (Function.update
                (Function.update S sPREV [r])
                sD ds)
              sDT (d :: S sDT))
            sS (zbit prev d borrow :: S sS))
          sX (prev :: S sX))
        sBOR (highBandBinaryFlagStack (bbit prev d borrow)) := by
  have hPREV' : S 6 = [prev] := by
    simpa [sPREV] using hPREV
  have hD' : S 3 = d :: ds := by
    simpa [sD] using hD
  have hBOR' : S 7 = highBandBinaryFlagStack borrow := by
    simpa [sBOR] using hBOR
  cases borrow <;> cases prev <;> cases d <;>
    simp [bodyDiv, readBit, seqs, Prog.exec, hPREV', hD', hBOR',
      highBandBinaryFlagStack, sPREV, sD, sDT, sBOR, sS, sX, zbit, bbit] <;>
    (funext i
     simp only [Function.update_apply]
     split_ifs <;> simp_all)

end HighBandBinaryQuotientExec
end ThreeTen
end DirichletDivisor
