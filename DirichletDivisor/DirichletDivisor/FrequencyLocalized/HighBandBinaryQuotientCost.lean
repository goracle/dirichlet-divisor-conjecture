module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientProgram

@[expose] public section

/-!
# Source-program cost bounds for binary quotient production

This module starts the quantitative audit of the fixed-stack quotient source
program. It gives a state-uniform cost majorant for loop-free fragments, a
generic iteration bound for controller loops, and the first concrete bound
for the repeated subtract/borrow pass.

The cost is the source-program cost from `HighBandBinaryQuotientProgram`.
These are source-level bounds; they do not yet establish a TM2 compilation
or a bit-cost bound for the complete quotient routine.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgram
namespace Prog

/-- A program containing no controller loop. -/
def LoopFree : Prog → Prop
  | .skip => True
  | .push _ _ => True
  | .read _ pt pf pe => LoopFree pt ∧ LoopFree pf ∧ LoopFree pe
  | .seq p q => LoopFree p ∧ LoopFree q
  | .loop _ _ _ => False

/-- State-independent upper bound for the cost of a loop-free program.
For a read, take the maximum over all three possible branches. -/
def costBound : Prog → ℕ
  | .skip => 0
  | .push _ _ => 1
  | .read _ pt pf pe =>
      1 + max (costBound pt) (max (costBound pf) (costBound pe))
  | .seq p q => costBound p + costBound q
  | .loop _ _ _ => 0

/-- Every loop-free program is bounded by its branchwise structural cost. -/
theorem cost_le_costBound (p : Prog) :
    LoopFree p → ∀ S, cost p S ≤ costBound p := by
  induction p with
  | skip =>
      intro h S
      simp [LoopFree, costBound, cost]
  | push k b =>
      intro h S
      simp [LoopFree, costBound, cost]
  | read k pt pf pe ihpt ihpf ihpe =>
      intro h S
      change LoopFree pt ∧ LoopFree pf ∧ LoopFree pe at h
      simp only [cost, costBound]
      cases hs : S k with
      | nil =>
          simp only [hs]
          exact Nat.add_le_add_left
            (le_trans (ihpe h.2.2 S)
              (le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))) 1
      | cons b bs =>
          cases b
          · simp only [hs]
            exact Nat.add_le_add_left
              (le_trans (ihpf h.2.1 (Function.update S k bs))
                (le_trans (Nat.le_max_right _ _) (Nat.le_max_left _ _))) 1
          · simp only [hs]
            exact Nat.add_le_add_left
              (le_trans (ihpt h.1 (Function.update S k bs))
                (Nat.le_max_left _ _)) 1
  | seq p q ihp ihq =>
      intro h S
      change LoopFree p ∧ LoopFree q at h
      simp only [cost, costBound]
      exact Nat.add_le_add (ihp h.1 S) (ihq h.2 (exec p S))
  | loop k pt pf =>
      intro h S
      simp only [LoopFree] at h
      exact False.elim h

/-- Uniform iteration bound for a loop whose body cost is bounded in every
state. The controller contributes one unit per iteration and one terminal
unit. -/
theorem loopCost_le_of_uniform_bound
    {k : ℕ} {f : Bool → Stacks → Stacks}
    {c : Bool → Stacks → ℕ} {C : ℕ}
    (xs : List Bool) (S : Stacks)
    (hc : ∀ b T, c b T ≤ C) :
    loopCost k f c xs S ≤ xs.length * (C + 1) + 1 := by
  induction xs generalizing S with
  | nil =>
      simp [loopCost]
  | cons b bs ih =>
      change
        1 + c b (Function.update S k bs) +
            loopCost k f c bs (f b (Function.update S k bs))
          ≤ (bs.length + 1) * (C + 1) + 1
      have hbody := hc b (Function.update S k bs)
      have htail := ih (f b (Function.update S k bs))
      calc
        1 + c b (Function.update S k bs) +
            loopCost k f c bs (f b (Function.update S k bs))
            = (1 + c b (Function.update S k bs)) +
                loopCost k f c bs (f b (Function.update S k bs)) := rfl
        _ ≤ (1 + C) +
              loopCost k f c bs (f b (Function.update S k bs)) :=
          Nat.add_le_add_right (Nat.add_le_add_left hbody 1) _
        _ ≤ (1 + C) + (bs.length * (C + 1) + 1) :=
          Nat.add_le_add_left htail _
        _ = (bs.length + 1) * (C + 1) + 1 := by ring

/-- The cost of a controller loop is bounded by the controller length times
one plus the larger uniform branch cost, with one terminal unit. -/
theorem cost_loop_le
    (k : ℕ) (pt pf : Prog) (S : Stacks) (C : ℕ)
    (hpt : ∀ T, cost pt T ≤ C)
    (hpf : ∀ T, cost pf T ≤ C) :
    cost (.loop k pt pf) S ≤ (S k).length * (C + 1) + 1 := by
  change
    loopCost k
      (fun b => if b then exec pt else exec pf)
      (fun b => if b then cost pt else cost pf)
      (S k) S ≤ (S k).length * (C + 1) + 1
  apply loopCost_le_of_uniform_bound
  intro b T
  cases b
  · exact hpf T
  · exact hpt T

end Prog

namespace HighBandBinaryQuotientCost

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog

/-- Moving a stack has at most two cost units per source symbol, plus the
terminal loop unit. -/
theorem move_cost_le (a b : ℕ) (S : Stacks) :
    (move a b).cost S ≤ 2 * (S a).length + 1 := by
  have h :=
    Prog.cost_loop_le a (Prog.push b true) (Prog.push b false) S 1
      (by intro T; rfl)
      (by intro T; rfl)
  simpa [move, Nat.mul_comm] using h

/-- Clearing a stack has one cost unit per source symbol, plus the terminal
loop unit. -/
theorem clear_cost_le (a : ℕ) (S : Stacks) :
    (clear a).cost S ≤ (S a).length + 1 := by
  have h :=
    Prog.cost_loop_le a Prog.skip Prog.skip S 0
      (by intro T; rfl)
      (by intro T; rfl)
  simpa [clear] using h

/-- The single subtract/borrow body is loop-free. -/
theorem bodyDiv_loopFree (r : Bool) :
    Prog.LoopFree (bodyDiv r) := by
  simp [Prog.LoopFree, bodyDiv, readBit, seqs, bbit]

/-- Every subtract/borrow body costs at most eight source instructions,
uniformly in the contents of all stacks. -/
theorem bodyDiv_cost_le (r : Bool) (S : Stacks) :
    (bodyDiv r).cost S ≤ 8 := by
  have h :=
    Prog.cost_le_costBound (bodyDiv r) (bodyDiv_loopFree r) S
  norm_num [Prog.costBound, bodyDiv, readBit, seqs, bbit] at h
  exact h

/-- The high-bit finish check is loop-free. -/
theorem finishDiv_loopFree : Prog.LoopFree finishDiv := by
  simp [Prog.LoopFree, finishDiv, readBit, bbit]

/-- The high-bit finish check has a uniform source cost of at most three. -/
theorem finishDiv_cost_le (S : Stacks) : finishDiv.cost S ≤ 3 := by
  have h :=
    Prog.cost_le_costBound finishDiv finishDiv_loopFree S
  norm_num [Prog.costBound, finishDiv, readBit, bbit] at h
  exact h

/-- Processing a width-`w` remainder in one subtract/borrow pass costs at
most `9*w + 1` source-program units. -/
theorem subtractPass_cost_le
    (rs : List Bool) (S : Stacks) (hR : S sR = rs) :
    (Prog.loop sR (bodyDiv true) (bodyDiv false)).cost S
      ≤ 9 * rs.length + 1 := by
  have h :=
    Prog.cost_loop_le sR (bodyDiv true) (bodyDiv false) S 8
      (by intro T; exact bodyDiv_cost_le true T)
      (by intro T; exact bodyDiv_cost_le false T)
  rw [hR] at h
  simpa [Nat.mul_comm] using h

end HighBandBinaryQuotientCost
end HighBandBinaryQuotientProgram
end ThreeTen
end DirichletDivisor
