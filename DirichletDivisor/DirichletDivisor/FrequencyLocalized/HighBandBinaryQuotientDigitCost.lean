module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientCost
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientExec

@[expose] public section

/-!
# Cost of one quotient-producing restoring-division digit

This module combines the source-cost estimates with the exact pass/finish/
selection execution lemmas. Under the same zero-shifted-out-bit invariant
used by the arithmetic correctness proof, one complete digit has cost at
most `14*w + 10` when the remainder and divisor have width `w`.

The result is still a source-program bound. The compiled TM2 wrapper and
its bit-operation overhead are separate obligations.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgram
namespace HighBandBinaryQuotientCost

open Prog
open DirichletDivisor.ThreeTen.HighBandBinaryQuotientExec

/-- Cost decomposition for a three-stage source sequence. -/
theorem cost_seqs_three (p q r : Prog) (S : Stacks) :
    (seqs [p, q, r]).cost S =
      p.cost S + (q.cost (p.exec S) +
        r.cost (q.exec (p.exec S))) := by
  simp [seqs, Prog.cost]

def highBandBinaryQuotientBorrowBranch : Prog :=
  seqs [move sX sR, clear sS, push sQ false]

def highBandBinaryQuotientNoBorrowBranch : Prog :=
  seqs [move sS sR, clear sX, push sQ true]

def highBandBinaryQuotientSelect : Prog :=
  read sBOR highBandBinaryQuotientBorrowBranch
    (push sQ true) highBandBinaryQuotientNoBorrowBranch

/-- Moving the candidate word leaves the difference-word stack unchanged. -/
theorem highBandBinaryQuotient_move_preserves_sS (S : Stacks) :
    (move sX sR).exec S sS = S sS := by
  rw [highBandBinaryQuotient_move_exec sX sR (by decide) S]
  simp [sX, sR, sS]

/-- Moving the difference word leaves the candidate-word stack unchanged. -/
theorem highBandBinaryQuotient_move_preserves_sX (S : Stacks) :
    (move sS sR).exec S sX = S sX := by
  rw [highBandBinaryQuotient_move_exec sS sR (by decide) S]
  simp [sS, sR, sX]

/-- The borrow branch moves one width-w candidate and clears the other. -/
theorem highBandBinaryQuotient_borrowBranch_cost_le
    (S : Stacks) (w : ℕ)
    (hS : (S sS).length = w)
    (hX : (S sX).length = w) :
    highBandBinaryQuotientBorrowBranch.cost S ≤ 3 * w + 3 := by
  let T : Stacks := (move sX sR).exec S
  have hTS : T sS = S sS := by
    simpa [T] using highBandBinaryQuotient_move_preserves_sS S
  have hmove : (move sX sR).cost S ≤ 2 * w + 1 := by
    have h := move_cost_le sX sR S
    rw [hX] at h
    exact h
  have hclear : (clear sS).cost T ≤ w + 1 := by
    have h := clear_cost_le sS T
    have hlen : (T sS).length = w := by rw [hTS, hS]
    rw [hlen] at h
    exact h
  unfold highBandBinaryQuotientBorrowBranch
  rw [cost_seqs_three]
  change
    (move sX sR).cost S +
      (clear sS).cost T +
        (push sQ false).cost ((clear sS).exec T) ≤ 3 * w + 3
  calc
    (move sX sR).cost S +
        (clear sS).cost T +
          (push sQ false).cost ((clear sS).exec T)
        ≤ (2 * w + 1) + (w + 1) + 1 := by
          have hp : (push sQ false).cost ((clear sS).exec T) = 1 := rfl
          rw [hp]
          exact Nat.add_le_add_right (Nat.add_le_add hmove hclear) 1
    _ = 3 * w + 3 := by omega

/-- The no-borrow branch moves one width-w difference word and clears the
unused candidate word. -/
theorem highBandBinaryQuotient_noBorrowBranch_cost_le
    (S : Stacks) (w : ℕ)
    (hS : (S sS).length = w)
    (hX : (S sX).length = w) :
    highBandBinaryQuotientNoBorrowBranch.cost S ≤ 3 * w + 3 := by
  let T : Stacks := (move sS sR).exec S
  have hTX : T sX = S sX := by
    simpa [T] using highBandBinaryQuotient_move_preserves_sX S
  have hmove : (move sS sR).cost S ≤ 2 * w + 1 := by
    have h := move_cost_le sS sR S
    rw [hS] at h
    exact h
  have hclear : (clear sX).cost T ≤ w + 1 := by
    have h := clear_cost_le sX T
    have hlen : (T sX).length = w := by rw [hTX, hX]
    rw [hlen] at h
    exact h
  unfold highBandBinaryQuotientNoBorrowBranch
  rw [cost_seqs_three]
  change
    (move sS sR).cost S +
      (clear sX).cost T +
        (push sQ true).cost ((clear sX).exec T) ≤ 3 * w + 3
  calc
    (move sS sR).cost S +
        (clear sX).cost T +
          (push sQ true).cost ((clear sX).exec T)
        ≤ (2 * w + 1) + (w + 1) + 1 := by
          have hp : (push sQ true).cost ((clear sX).exec T) = 1 := rfl
          rw [hp]
          exact Nat.add_le_add_right (Nat.add_le_add hmove hclear) 1
    _ = 3 * w + 3 := by omega

/-- The borrow-controlled selector costs at most one read plus the cost of
moving and clearing two width-w temporary words. -/
theorem highBandBinaryQuotientSelect_cost_le
    (S : Stacks) (w : ℕ) (borrow : Bool)
    (hBOR : S sBOR = highBandBinaryFlagStack borrow)
    (hS : (S sS).length = w)
    (hX : (S sX).length = w) :
    highBandBinaryQuotientSelect.cost S ≤ 3 * w + 4 := by
  cases borrow with
  | false =>
      have hbranch :=
        highBandBinaryQuotient_noBorrowBranch_cost_le S w hS hX
      have hcost :
          highBandBinaryQuotientSelect.cost S =
            1 + highBandBinaryQuotientNoBorrowBranch.cost S := by
        simp [highBandBinaryQuotientSelect, Prog.cost, hBOR,
          highBandBinaryFlagStack]
      rw [hcost]
      omega
  | true =>
      let S' : Stacks := Function.update S sBOR []
      have hS' : (S' sS).length = w := by
        change (S sS).length = w
        exact hS
      have hX' : (S' sX).length = w := by
        change (S sX).length = w
        exact hX
      have hbranch :=
        highBandBinaryQuotient_borrowBranch_cost_le S' w hS' hX'
      have hcost :
          highBandBinaryQuotientSelect.cost S =
            1 + highBandBinaryQuotientBorrowBranch.cost S' := by
        simp [highBandBinaryQuotientSelect, Prog.cost, hBOR,
          highBandBinaryFlagStack, S']
      rw [hcost]
      omega

/-- One quotient-producing restoring-division digit costs at most
`14*w + 10` source units. Preconditions are exactly the finite-stack
invariants used by the execution proof: equal-width remainder/divisor,
empty carry/work stacks, and zero shifted-out high bit. -/
theorem divstepWithQuotient_cost_le
    (rs ds : List Bool) (b : Bool) (S : Stacks)
    (hlen : ds.length = rs.length)
    (hR : S sR = rs)
    (hD : S sD = ds)
    (hPREV : S sPREV = [])
    (hBOR : S sBOR = [])
    (hDT : S sDT = [])
    (hS : S sS = [])
    (hX : S sX = [])
    (hshift :
      (highBandBinaryPassSpec b false rs ds).2.2.1 = false) :
    (divstepWithQuotient b).cost S ≤ 14 * rs.length + 10 := by
  let pass := highBandBinaryPassSpec b false rs ds
  let S₁ : Stacks := (push sPREV b).exec S
  let S₂ : Stacks :=
    (loop sR (bodyDiv true) (bodyDiv false)).exec S₁
  let S₃ : Stacks := finishDiv.exec S₂
  let S₄ : Stacks := (move sDT sD).exec S₃

  have h1R : S₁ sR = rs := by
    calc
      S₁ sR = S sR := by simp [S₁, Prog.exec, sPREV, sR]
      _ = rs := hR
  have h1D : S₁ sD = ds := by
    calc
      S₁ sD = S sD := by simp [S₁, Prog.exec, sPREV, sD]
      _ = ds := hD
  have h1PREV : S₁ sPREV = [b] := by
    change (Function.update S sPREV (b :: S sPREV)) sPREV = [b]
    simp [Function.update_apply, hPREV]
  have h1BOR : S₁ sBOR = [] := by
    calc
      S₁ sBOR = S sBOR := by simp [S₁, Prog.exec, sPREV, sBOR]
      _ = [] := hBOR
  have h1DT : S₁ sDT = [] := by
    calc
      S₁ sDT = S sDT := by simp [S₁, Prog.exec, sPREV, sDT]
      _ = [] := hDT
  have h1S : S₁ sS = [] := by
    calc
      S₁ sS = S sS := by simp [S₁, Prog.exec, sPREV, sS]
      _ = [] := hS
  have h1X : S₁ sX = [] := by
    calc
      S₁ sX = S sX := by simp [S₁, Prog.exec, sPREV, sX]
      _ = [] := hX

  have hpassExec :=
    highBandBinaryQuotient_exec_pass
      rs ds b false S₁ hlen h1R h1PREV h1D h1BOR
  have hpass :
      S₂ =
        Function.update
          (Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update S₁ sR [])
                    sPREV [pass.2.2.1])
                  sD [])
                sDT ds.reverse)
              sS pass.1.reverse)
            sX pass.2.1.reverse)
          sBOR (highBandBinaryFlagStack pass.2.2.2) := by
    simpa [S₂, pass, h1DT, h1S, h1X] using hpassExec

  have h2R : S₂ sR = [] := by
    rw [hpass]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR]
  have h2PREV : S₂ sPREV = [false] := by
    rw [hpass]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
      pass, hshift]
  have h2BOR : S₂ sBOR = highBandBinaryFlagStack pass.2.2.2 := by
    rw [hpass]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR]
  have h2DT : S₂ sDT = ds.reverse := by
    rw [hpass]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR]
  have h2S : S₂ sS = pass.1.reverse := by
    rw [hpass]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR]
  have h2X : S₂ sX = pass.2.1.reverse := by
    rw [hpass]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR]

  have hfinish :
      S₃ = Function.update S₂ sPREV [] := by
    simpa [S₃] using
      highBandBinaryQuotient_finishDiv_exec_of_zero
        S₂ pass.2.2.2 h2PREV h2BOR
  have h3R : S₃ sR = [] := by
    rw [hfinish]
    simpa [Function.update_apply, sPREV, sR] using h2R
  have h3BOR :
      S₃ sBOR = highBandBinaryFlagStack pass.2.2.2 := by
    rw [hfinish]
    simpa [Function.update_apply, sPREV, sBOR] using h2BOR
  have h3DT : S₃ sDT = ds.reverse := by
    rw [hfinish]
    simpa [Function.update_apply, sPREV, sDT] using h2DT
  have h3S : S₃ sS = pass.1.reverse := by
    rw [hfinish]
    simpa [Function.update_apply, sPREV, sS] using h2S
  have h3X : S₃ sX = pass.2.1.reverse := by
    rw [hfinish]
    simpa [Function.update_apply, sPREV, sX] using h2X

  have hmove :
      S₄ =
        Function.update (Function.update S₃ sDT [])
          sD ((S₃ sDT).reverse ++ S₃ sD) := by
    simpa [S₄] using
      highBandBinaryQuotient_move_exec sDT sD (by decide) S₃
  have h4BOR :
      S₄ sBOR = highBandBinaryFlagStack pass.2.2.2 := by
    rw [hmove]
    simpa [Function.update_apply, sDT, sD, sBOR] using h3BOR
  have h4S : S₄ sS = pass.1.reverse := by
    rw [hmove]
    simpa [Function.update_apply, sDT, sD, sS] using h3S
  have h4X : S₄ sX = pass.2.1.reverse := by
    rw [hmove]
    simpa [Function.update_apply, sDT, sD, sX] using h3X

  have hpassLen := highBandBinaryPassSpec_length b false rs ds
  have h4Slen : (S₄ sS).length = rs.length := by
    rw [h4S, List.length_reverse]
    exact hpassLen.1
  have h4Xlen : (S₄ sX).length = rs.length := by
    rw [h4X, List.length_reverse]
    exact hpassLen.2
  have h3DTlen : (S₃ sDT).length = rs.length := by
    rw [h3DT, List.length_reverse, hlen]

  have hpassCost :
      (loop sR (bodyDiv true) (bodyDiv false)).cost S₁
        ≤ 9 * rs.length + 1 :=
    subtractPass_cost_le rs S₁ h1R
  have hfinishCost : finishDiv.cost S₂ ≤ 3 :=
    finishDiv_cost_le S₂
  have hmoveCost : (move sDT sD).cost S₃ ≤ 2 * rs.length + 1 := by
    have h := move_cost_le sDT sD S₃
    rw [h3DTlen] at h
    exact h
  have hselectCost :
      highBandBinaryQuotientSelect.cost S₄ ≤ 3 * rs.length + 4 :=
    highBandBinaryQuotientSelect_cost_le
      S₄ rs.length pass.2.2.2 h4BOR h4Slen h4Xlen

  have hcost :
      (divstepWithQuotient b).cost S =
        (push sPREV b).cost S +
          ((loop sR (bodyDiv true) (bodyDiv false)).cost S₁ +
            (finishDiv.cost S₂ +
              ((move sDT sD).cost S₃ +
                highBandBinaryQuotientSelect.cost S₄))) := by
    simp [divstepWithQuotient, seqs, Prog.cost, S₁, S₂, S₃, S₄,
      highBandBinaryQuotientSelect, highBandBinaryQuotientBorrowBranch,
      highBandBinaryQuotientNoBorrowBranch]
  rw [hcost]
  have hpush : (push sPREV b).cost S = 1 := rfl
  rw [hpush]
  omega

end HighBandBinaryQuotientCost
end HighBandBinaryQuotientProgram
end ThreeTen
end DirichletDivisor
