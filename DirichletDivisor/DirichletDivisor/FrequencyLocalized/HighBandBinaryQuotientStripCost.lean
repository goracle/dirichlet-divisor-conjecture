module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientLongDivisionCost
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientComposition
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# Source cost of quotient reversal and leading-zero trimming

The trim controller scans the reversed quotient stream. Its seen marker is
always either empty or the singleton [true]: leading zeroes leave it empty,
the first one sets it, and later digits preserve it. This invariant gives a
uniform constant cost per trim digit without pretending that clearing an
arbitrary stack has constant cost.

The resulting trim/reversal bound is 7*n+2. It is then composed with the
complete long-division estimate to bound the whole quotient source program.
These are structured source-program costs, not yet costs of the compiled
persistent TM2.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgram
namespace HighBandBinaryQuotientCost

open Prog
open DirichletDivisor.ThreeTen.HighBandBinaryQuotientExec
open DirichletDivisor.ThreeTen.HighBandBinaryQuotientComposition

/-- A trim digit preserves the invariant that the seen marker is empty or
the singleton [true]. -/
theorem stripQuotientDigit_seen
    (b : Bool) (S : Stacks)
    (hSeen : S sSEEN = [] ∨ S sSEEN = [true]) :
    (stripQuotientDigit b).exec S sSEEN = [] ∨
      (stripQuotientDigit b).exec S sSEEN = [true] := by
  cases b with
  | false =>
      rcases hSeen with hSeen | hSeen
      · have hSeen' : S 15 = [] := by
          simpa [sSEEN] using hSeen
        simp [stripQuotientDigit, readBit, Prog.exec, hSeen', sSEEN]
      · have hSeen' : S 15 = [true] := by
          simpa [sSEEN] using hSeen
        simp [stripQuotientDigit, readBit, Prog.exec, hSeen', sSEEN, sOUT]
  | true =>
      simp [stripQuotientDigit, seqs, Prog.exec,
        highBandBinaryQuotient_clear_exec, Function.update_apply,
        sSEEN, sOUT]

/-- On the reachable seen-marker states, either trim digit costs at most
four source instructions. The true branch may clear the marker, but its
length is at most one by the invariant. -/
theorem stripQuotientDigit_cost_le
    (b : Bool) (S : Stacks)
    (hSeen : S sSEEN = [] ∨ S sSEEN = [true]) :
    (stripQuotientDigit b).cost S ≤ 4 := by
  cases b with
  | false =>
      rcases hSeen with hSeen | hSeen
      · have hSeen' : S 15 = [] := by
          simpa [sSEEN] using hSeen
        norm_num [stripQuotientDigit, readBit, Prog.cost, hSeen', sSEEN]
      · have hSeen' : S 15 = [true] := by
          simpa [sSEEN] using hSeen
        norm_num [stripQuotientDigit, readBit, Prog.cost, hSeen', sSEEN]
  | true =>
      have hclear := clear_cost_le sSEEN S
      rcases hSeen with hSeen | hSeen
      · rw [hSeen] at hclear
        simp only [List.length_nil] at hclear
        change (clear sSEEN).cost S + 2 ≤ 4
        omega
      · rw [hSeen] at hclear
        simp only [List.length_singleton] at hclear
        change (clear sSEEN).cost S + 2 ≤ 4
        omega

/-- The trim loop costs at most five units per input bit, plus its
terminal controller unit, provided the seen marker starts in a reachable
state. -/
theorem stripQuotient_loop_cost_le
    (bits : List Bool) :
    ∀ (S : Stacks), S sQMSB = bits →
      (S sSEEN = [] ∨ S sSEEN = [true]) →
      (loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).cost S
          ≤ 5 * bits.length + 1 := by
  induction bits with
  | nil =>
      intro S hQMSB hSeen
      simp [Prog.cost, Prog.loopCost, hQMSB]
  | cons b bits ih =>
      intro S hQMSB hSeen
      let S₀ : Stacks := Function.update S sQMSB bits
      let S₁ : Stacks := (stripQuotientDigit b).exec S₀

      have hQMSB₀ : S₀ sQMSB = bits := by
        simp [S₀, Function.update_apply, sQMSB]
      have hSeen₀ : S₀ sSEEN = [] ∨ S₀ sSEEN = [true] := by
        have hpres : S₀ sSEEN = S sSEEN := by
          simp [S₀, Function.update_apply, sQMSB, sSEEN]
        rw [hpres]
        exact hSeen
      have hSeen₁ := stripQuotientDigit_seen b S₀ hSeen₀
      have hQMSB₁ : S₁ sQMSB = bits := by
        calc
          S₁ sQMSB = S₀ sQMSB :=
            highBandBinaryQuotient_exec_preserves_of_uses_false
              (stripQuotientDigit b) S₀ sQMSB (by cases b <;> decide)
          _ = bits := hQMSB₀
      have hbodyCost : (stripQuotientDigit b).cost S₀ ≤ 4 :=
        stripQuotientDigit_cost_le b S₀ hSeen₀
      have hcost :
          (loop sQMSB (stripQuotientDigit true)
            (stripQuotientDigit false)).cost S =
            1 + (stripQuotientDigit b).cost S₀ +
              (loop sQMSB (stripQuotientDigit true)
                (stripQuotientDigit false)).cost S₁ := by
        change
          Prog.loopCost sQMSB
            (fun bit =>
              if bit then (stripQuotientDigit true).exec
              else (stripQuotientDigit false).exec)
            (fun bit =>
              if bit then (stripQuotientDigit true).cost
              else (stripQuotientDigit false).cost)
            (S sQMSB) S =
          1 + (stripQuotientDigit b).cost S₀ +
            Prog.loopCost sQMSB
              (fun bit =>
                if bit then (stripQuotientDigit true).exec
                else (stripQuotientDigit false).exec)
              (fun bit =>
                if bit then (stripQuotientDigit true).cost
                else (stripQuotientDigit false).cost)
              (S₁ sQMSB) S₁
        rw [hQMSB, hQMSB₁]
        cases b <;> rfl
      have htail :=
        ih S₁ hQMSB₁ hSeen₁
      rw [hcost]
      calc
        1 + (stripQuotientDigit b).cost S₀ +
            (loop sQMSB (stripQuotientDigit true)
              (stripQuotientDigit false)).cost S₁
            ≤ 1 + 4 + (5 * bits.length + 1) := by omega
        _ = 5 * (bits.length + 1) + 1 := by omega

/-- Reversing the quotient stack and trimming its leading zeroes costs at
most 7*n+2 source units when the quotient stack has n bits and the
destination, seen-marker, and output stacks are initially empty. -/
theorem stripQuotient_cost_le
    (S : Stacks) (q : List Bool)
    (hQ : S sQ = q)
    (hQMSB : S sQMSB = [])
    (hSeen : S sSEEN = []) :
    stripQuotient.cost S ≤ 7 * q.length + 2 := by
  let S₁ : Stacks := (move sQ sQMSB).exec S
  have hmoveExec :=
    highBandBinaryQuotient_move_exec sQ sQMSB (by decide) S
  have hS₁QMSB : S₁ sQMSB = q.reverse := by
    change (move sQ sQMSB).exec S sQMSB = q.reverse
    rw [hmoveExec]
    change (S sQ).reverse ++ S sQMSB = q.reverse
    rw [hQ, hQMSB]
    simp
  have hS₁Seen : S₁ sSEEN = [] := by
    calc
      S₁ sSEEN = S sSEEN :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (move sQ sQMSB) S sSEEN (by decide)
      _ = [] := hSeen
  have hmoveCost : (move sQ sQMSB).cost S ≤ 2 * q.length + 1 := by
    have h := move_cost_le sQ sQMSB S
    rw [hQ] at h
    exact h
  have hloopCost :
      (loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).cost S₁
          ≤ 5 * q.length + 1 := by
    have h := stripQuotient_loop_cost_le q.reverse S₁
      hS₁QMSB (Or.inl hS₁Seen)
    simpa [List.length_reverse] using h
  have hcost :
      stripQuotient.cost S =
        (move sQ sQMSB).cost S +
          (loop sQMSB (stripQuotientDigit true)
            (stripQuotientDigit false)).cost S₁ := by
    rfl
  rw [hcost]
  calc
    (move sQ sQMSB).cost S +
        (loop sQMSB (stripQuotientDigit true)
          (stripQuotientDigit false)).cost S₁
        ≤ (2 * q.length + 1) + (5 * q.length + 1) :=
          Nat.add_le_add hmoveCost hloopCost
    _ = 7 * q.length + 2 := by omega

/-- Complete binary quotient source program: long division, followed by
quotient reversal and leading-zero trimming, costs at most
n*(14*w+21)+7*w+7 for an n-bit dividend and width w. -/
theorem binaryQuotientProgram_cost_le
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (h : HighBandBinaryQuotientInput w d marks bits S) :
    binaryQuotientProgram.cost S
      ≤ bits.length * (14 * w + 21) + 7 * w + 7 := by
  let S₁ : Stacks := binaryLongDivision.exec S
  have hlongExec :=
    highBandBinaryQuotient_binaryLongDivision_exec
      w d marks bits S h.widthPos h.divisorPos h.divisorBound
      h.marksWidth h.widthStack h.dividendStack h.divisorStack
      h.remainderEmpty h.countEmpty h.temporaryEmpty
      h.dividendCopyEmpty h.previousBitEmpty h.borrowEmpty
      h.differenceEmpty h.shiftedEmpty h.candidateEmpty
      h.quotientEmpty
  dsimp only at hlongExec

  have hQLong :
      S₁ sQ = (highBandBinaryDivStream d 0 bits).1.reverse :=
    hlongExec.2.2.2.1
  have hQMSBLong : S₁ sQMSB = [] := by
    calc
      S₁ sQMSB = S sQMSB :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sQMSB (by decide)
      _ = [] := h.quotientMSBEmpty
  have hSeenLong : S₁ sSEEN = [] := by
    calc
      S₁ sSEEN = S sSEEN :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          binaryLongDivision S sSEEN (by decide)
      _ = [] := h.seenEmpty

  have hlongCost :=
    binaryLongDivision_cost_le
      w d marks bits S h.widthPos h.divisorPos h.divisorBound
      h.marksWidth h.widthStack h.dividendStack h.divisorStack
      h.remainderEmpty h.countEmpty h.temporaryEmpty
      h.dividendCopyEmpty h.previousBitEmpty h.borrowEmpty
      h.differenceEmpty h.shiftedEmpty h.candidateEmpty
      h.quotientEmpty
  have hquotientLength :
      ((highBandBinaryDivStream d 0 bits).1.reverse).length =
        bits.length := by
    rw [List.length_reverse]
    exact (highBandBinaryDivStream_zero_spec d h.divisorPos bits).2.2
  have hstripCost :
      stripQuotient.cost S₁ ≤ 7 * bits.length + 2 := by
    calc
      stripQuotient.cost S₁
          ≤ 7 * ((highBandBinaryDivStream d 0 bits).1.reverse).length + 2 :=
            stripQuotient_cost_le S₁
              (highBandBinaryDivStream d 0 bits).1.reverse
              hQLong hQMSBLong hSeenLong
      _ = 7 * bits.length + 2 := by rw [hquotientLength]

  have hcost :
      binaryQuotientProgram.cost S =
        binaryLongDivision.cost S + stripQuotient.cost S₁ := by
    rfl
  rw [hcost]
  calc
    binaryLongDivision.cost S + stripQuotient.cost S₁
        ≤ (bits.length * (14 * w + 14) + 7 * w + 5) +
            (7 * bits.length + 2) :=
          Nat.add_le_add hlongCost hstripCost
    _ = bits.length * (14 * w + 21) + 7 * w + 7 := by ring

end HighBandBinaryQuotientCost
end HighBandBinaryQuotientProgram
end ThreeTen
end DirichletDivisor
