module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientSpec
public import Mathlib.Logic.Function.Basic

@[expose] public section

/-!
# Fixed source program for binary quotient production

This is the finite-stack source program underlying the next TM2 wrapper layer.
It adapts the machine-checked (but not human-audited) bit-serial subtract/borrow design in
Isaac Rudich and Louis-Martin Rousseau, *SubexponentialDeterministicFactoring*,
`FactoringAux/Trial/Prog.lean` and `FactoringAux/Trial/Bits.lean`
(upstream snapshot `main`, inspected 2026-12-16; Apache-2.0).

The material change is in `divstepWithQuotient`: the final borrow branch is
retained as an output bit. A borrow emits `false`; no borrow emits `true`.
The program then reverses the MSB-first quotient stream and strips its leading
zeroes into the canonical LSB-first output stack.

This file is deliberately only the *source-program* layer. It does not yet
claim the arithmetic execution theorem or the compiled TM2 embedding. Those
are the next proof/compiler steps. The local source program has no sorry or
axiom.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgram

abbrev Stacks := ℕ → List Bool

/-- A structured finite-stack program. A stack head is its top symbol. -/
inductive Prog
  | skip
  | push (k : ℕ) (b : Bool)
  | read (k : ℕ) (pt pf pe : Prog)
  | seq (p q : Prog)
  | loop (k : ℕ) (pt pf : Prog)
  deriving Inhabited

namespace Prog

def loopExec (k : ℕ) (f : Bool → Stacks → Stacks) :
    List Bool → Stacks → Stacks
  | [], s => s
  | b :: l, s => loopExec k f l (f b (Function.update s k l))

def loopCost (k : ℕ) (f : Bool → Stacks → Stacks)
    (c : Bool → Stacks → ℕ) : List Bool → Stacks → ℕ
  | [], _ => 1
  | b :: l, s =>
      1 + c b (Function.update s k l) +
        loopCost k f c l (f b (Function.update s k l))

def exec : Prog → Stacks → Stacks
  | .skip, s => s
  | .push k b, s => Function.update s k (b :: s k)
  | .read k pt pf pe, s =>
      match s k with
      | true :: l => exec pt (Function.update s k l)
      | false :: l => exec pf (Function.update s k l)
      | [] => exec pe s
  | .seq p q, s => exec q (exec p s)
  | .loop k pt pf, s =>
      loopExec k (fun b => if b then exec pt else exec pf) (s k) s

def cost : Prog → Stacks → ℕ
  | .skip, _ => 0
  | .push _ _, _ => 1
  | .read k pt pf pe, s =>
      1 + match s k with
        | true :: l => cost pt (Function.update s k l)
        | false :: l => cost pf (Function.update s k l)
        | [] => cost pe s
  | .seq p q, s => cost p s + cost q (exec p s)
  | .loop k pt pf, s =>
      loopCost k (fun b => if b then exec pt else exec pf)
        (fun b => if b then cost pt else cost pf) (s k) s

def uses (j : ℕ) : Prog → Bool
  | .skip => false
  | .push k _ => k == j
  | .read k pt pf pe => k == j || uses j pt || uses j pf || uses j pe
  | .seq p q => uses j p || uses j q
  | .loop k pt pf => k == j || uses j pt || uses j pf

/-- Every loop body leaves its own controller stack untouched. -/
def WF : Prog → Bool
  | .skip => true
  | .push _ _ => true
  | .read _ pt pf pe => WF pt && WF pf && WF pe
  | .seq p q => WF p && WF q
  | .loop k pt pf => !uses k pt && !uses k pf && WF pt && WF pf

/-- All stacks mentioned by the program lie below the fixed stack count. -/
def StacksBelow (n : ℕ) : Prog → Bool
  | .skip => true
  | .push k _ => decide (k < n)
  | .read k pt pf pe =>
      decide (k < n) && StacksBelow n pt &&
        StacksBelow n pf && StacksBelow n pe
  | .seq p q => StacksBelow n p && StacksBelow n q
  | .loop k pt pf =>
      decide (k < n) && StacksBelow n pt && StacksBelow n pf

end Prog

open Prog

def seqs : List Prog → Prog
  | [] => skip
  | p :: ps => seq p (seqs ps)

def readBit (k : ℕ) (f : Bool → Prog) : Prog :=
  read k (f true) (f false) (f false)

/-- Pop all of stack `a`, pushing its symbols onto `b`; this reverses it. -/
def move (a b : ℕ) : Prog :=
  loop a (push b true) (push b false)

/-- Empty one stack. -/
def clear (a : ℕ) : Prog := loop a skip skip

/-- Copy stack `a` to `b`, restoring `a`, using an initially empty scratch stack. -/
def copy (a b scratch : ℕ) : Prog :=
  seq (move a scratch)
    (loop scratch
      (seq (push a true) (push b true))
      (seq (push a false) (push b false)))

/-! ### Stack allocation for the quotient routine -/

def sW : ℕ := 0
def sCNT : ℕ := 1
def sNR : ℕ := 2
def sD : ℕ := 3
def sR : ℕ := 4
def sNT : ℕ := 5
def sPREV : ℕ := 6
def sBOR : ℕ := 7
def sS : ℕ := 8
def sX : ℕ := 9
def sDT : ℕ := 10
def sTMP : ℕ := 11
def sQ : ℕ := 12
def sQMSB : ℕ := 13
def sOUT : ℕ := 14
def sSEEN : ℕ := 15

/-- Number of Boolean stacks used by the source routine. -/
def nStacks : ℕ := 16

/-- Difference bit of `x - d - c`. -/
def zbit (x d c : Bool) : Bool := xor (xor x d) c

/-- Borrow out of `x - d - c`. -/
def bbit (x d c : Bool) : Bool :=
  (!x && (d || c)) || (x && d && c)

/-- One bit of the subtraction pass. `r` is the next bit of the shifted
remainder. The pass carries the borrow from the less significant bit. -/
def bodyDiv (r : Bool) : Prog :=
  readBit sPREV (fun x =>
    seq (push sPREV r)
      (readBit sD (fun d =>
        seq (push sDT d)
          (readBit sBOR (fun c =>
            seqs
              [ push sS (zbit x d c)
              , push sX x
              , if bbit x d c then push sBOR true else skip ])))))

/-- The final carry bit of the shifted remainder is one bit above the
ordinary remainder-width subtraction. Process it against the implicit
zero-extension of the divisor before selecting x or x-d. This final
borrow is essential when the incoming remainder has its top bit set. -/
def finishDiv : Prog :=
  readBit sPREV (fun x =>
    readBit sBOR (fun c =>
      if bbit x false c then push sBOR true else skip))

/-- The one-bit full-subtractor identity, expressed without signed integers. -/
theorem zbit_bbit_sub_spec (x d c : Bool) :
    (zbit x d c).toNat + d.toNat + c.toNat =
      x.toNat + 2 * (bbit x d c).toNat := by
  cases x <;> cases d <;> cases c <;> rfl

/-- Executing the high-bit finish consumes the pending carry and updates
the borrow flag exactly as subtraction against a zero divisor bit. -/
theorem finishDiv_exec
    (S : Stacks) (x : Bool) (xs : List Bool) (c : Bool)
    (hPREV : S sPREV = x :: xs)
    (hBOR : S sBOR = if c then [true] else []) :
    (finishDiv.exec S) sPREV = xs ∧
    (finishDiv.exec S) sBOR =
      if bbit x false c then [true] else [] := by
  have hPREV' : S 6 = x :: xs := by
    simpa [sPREV] using hPREV
  have hBOR' : S 7 = (if c then [true] else []) := by
    simpa [sBOR] using hBOR
  cases c <;> cases x <;>
    simp [finishDiv, readBit, Prog.exec, hPREV', hBOR',
      sPREV, sBOR, bbit]

/-- One restoring-division digit, now retaining the final borrow decision
as the quotient bit. The valid borrow stack is either `[true]` or empty:
borrow means q=0; no borrow means q=1. -/
def divstepWithQuotient (b : Bool) : Prog :=
  seqs
    [ push sPREV b
    , loop sR (bodyDiv true) (bodyDiv false)
    , finishDiv
    , move sDT sD
    , read sBOR
        (seqs [move sX sR, clear sS, push sQ false])
        (push sQ true)
        (seqs [move sS sR, clear sX, push sQ true])
    ]

/-- Initialize a width-`w` remainder to zero, then stream the dividend's
MSB-first bits through the quotient-emitting restoring-division digit. The
dividend stack is restored afterwards; the quotient bits are accumulated
LSB-first on `sQ` (the reverse of the MSB-first stream). -/
def binaryLongDivision : Prog :=
  seqs
    [ copy sW sCNT sTMP
    , loop sCNT (push sR false) (push sR false)
    , loop sNR
        (seq (push sNT true) (divstepWithQuotient true))
        (seq (push sNT false) (divstepWithQuotient false))
    , move sNT sNR
    ]

/-- Process a quotient bit in the MSB-first direction. Leading zeroes are
discarded; after the first one, every bit is pushed onto the LSB-first output. -/
def stripQuotientDigit (b : Bool) : Prog :=
  if b then
    seqs [clear sSEEN, push sSEEN true, push sOUT true]
  else
    read sSEEN (seq (push sSEEN true) (push sOUT false)) skip skip

/-- Reverse the accumulated quotient stream, then trim its leading zeroes.
At completion `sOUT` is in Mathlib's `encodeNat` (LSB-first) orientation. -/
def stripQuotient : Prog :=
  seq (move sQ sQMSB)
    (loop sQMSB
      (stripQuotientDigit true)
      (stripQuotientDigit false))

/-- The complete fixed-width binary quotient source program. Preconditions:
`sW` contains one marker per bit; `sNR` is the MSB-first dividend word;
`sD` is the equally wide LSB-first divisor; all work/output stacks are empty.
The result is on `sOUT`, and the final remainder is on `sR`. -/
def binaryQuotientProgram : Prog :=
  seq binaryLongDivision stripQuotient

/-- Every loop is well formed: none of its bodies modifies the stack being
iterated. -/
theorem binaryQuotientProgram_WF : binaryQuotientProgram.WF = true := by
  decide

/-- The quotient source program uses exactly the allocated finite stack
range `0,...,15`. -/
theorem binaryQuotientProgram_stacks :
    binaryQuotientProgram.StacksBelow nStacks = true := by
  decide

end HighBandBinaryQuotientProgram
end ThreeTen
end DirichletDivisor
