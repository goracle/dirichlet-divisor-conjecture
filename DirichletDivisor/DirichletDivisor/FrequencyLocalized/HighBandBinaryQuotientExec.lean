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


/-- The two branches used by the source loop are the Boolean-indexed
one-bit subtraction routine. -/
theorem highBandBinaryQuotient_bodyDiv_fun :
    (fun b => if b then (bodyDiv true).exec else (bodyDiv false).exec) =
      fun b => (bodyDiv b).exec := by
  funext b
  cases b <;> rfl

/-- Exact execution of the subtraction pass. The input word is consumed,
the divisor is consumed and copied to sDT, and the difference and shifted
input words are accumulated in reverse order. -/
theorem highBandBinaryQuotient_exec_passLoop :
    ∀ (rs ds : List Bool) (prev borrow : Bool) (S : Stacks),
      ds.length = rs.length →
      S sR = rs →
      S sPREV = [prev] →
      S sD = ds →
      S sBOR = highBandBinaryFlagStack borrow →
      Prog.loopExec sR (fun b => (bodyDiv b).exec) rs S =
        Function.update
          (Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update S sR [])
                    sPREV [(highBandBinaryPassSpec prev borrow rs ds).2.2.1])
                  sD [])
                sDT (ds.reverse ++ S sDT))
              sS ((highBandBinaryPassSpec prev borrow rs ds).1.reverse ++ S sS))
            sX ((highBandBinaryPassSpec prev borrow rs ds).2.1.reverse ++ S sX))
          sBOR (highBandBinaryFlagStack
            (highBandBinaryPassSpec prev borrow rs ds).2.2.2)
  | [], ds, prev, borrow, S, hlen, hR, hPREV, hD, hBOR => by
      have hds : ds = [] := List.eq_nil_of_length_eq_zero hlen
      subst hds
      have hR' : S 4 = [] := by simpa [sR] using hR
      have hPREV' : S 6 = [prev] := by simpa [sPREV] using hPREV
      have hD' : S 3 = [] := by simpa [sD] using hD
      have hBOR' : S 7 = highBandBinaryFlagStack borrow := by
        simpa [sBOR] using hBOR
      funext i
      change S i = _
      simp [Function.update_apply, highBandBinaryPassSpec,
        List.reverse_nil, List.nil_append, sR, sPREV, sD, sDT,
        sS, sX, sBOR, hR', hPREV', hD', hBOR', highBandBinaryFlagStack] <;>
        (split_ifs <;> simp_all)
  | r :: rs, ds, prev, borrow, S, hlen, hR, hPREV, hD, hBOR => by
      obtain ⟨d, ds, rfl⟩ : ∃ d ds', ds = d :: ds' := by
        cases ds with
        | nil => simp at hlen
        | cons d ds' => exact ⟨d, ds', rfl⟩
      have hPREV' : (Function.update S sR rs) sPREV = [prev] := by
        simpa [sR, sPREV] using hPREV
      have hD' : (Function.update S sR rs) sD = d :: ds := by
        simpa [sR, sD] using hD
      have hBOR' :
          (Function.update S sR rs) sBOR =
            highBandBinaryFlagStack borrow := by
        simpa [sR, sBOR] using hBOR
      set S' := (bodyDiv r).exec (Function.update S sR rs) with hS'
      have hstep :
          S' =
            Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update
                      (Function.update (Function.update S sR rs) sPREV [r])
                      sD ds)
                    sDT (d :: S sDT))
                  sS (zbit prev d borrow :: S sS))
                sX (prev :: S sX))
              sBOR (highBandBinaryFlagStack (bbit prev d borrow)) := by
        rw [hS']
        exact highBandBinaryQuotient_bodyDiv_exec
          r prev d borrow ds (Function.update S sR rs) hPREV' hD' hBOR'
      have hR' : S' sR = rs := by
        rw [hstep]
        simp [sR, sPREV, sD, sDT, sS, sX, sBOR]
      have hPREV'' : S' sPREV = [r] := by
        rw [hstep]
        simp [sR, sPREV, sD, sDT, sS, sX, sBOR]
      have hD'' : S' sD = ds := by
        rw [hstep]
        simp [sR, sPREV, sD, sDT, sS, sX, sBOR]
      have hBOR'' :
          S' sBOR = highBandBinaryFlagStack (bbit prev d borrow) := by
        rw [hstep]
        simp [sR, sPREV, sD, sDT, sS, sX, sBOR]
      have hlen' : ds.length = rs.length := by
        simpa using hlen
      have hrec := highBandBinaryQuotient_exec_passLoop
        rs ds r (bbit prev d borrow) S' hlen' hR' hPREV'' hD'' hBOR''
      change Prog.loopExec sR (fun b => (bodyDiv b).exec) (r :: rs) S = _
      change Prog.loopExec sR (fun b => (bodyDiv b).exec) rs
        ((bodyDiv r).exec (Function.update S sR rs)) = _
      rw [← hS', hrec]
      simp only [highBandBinaryPassSpec, List.headD_cons, List.tail_cons,
        List.reverse_cons, List.append_assoc, List.singleton_append,
        Function.update_apply]
      have hX : S' = _ := highBandBinaryQuotient_bodyDiv_exec
        r prev d borrow ds (Function.update S sR rs) hPREV' hD' hBOR'
      clear hS' hstep
      clear_value S'
      funext i
      simp only [Function.update_apply]
      split_ifs <;>
        simp_all [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
          highBandBinaryFlagStack]

/-- The source loop over sR is exactly the pass specified by
highBandBinaryPassSpec. -/
theorem highBandBinaryQuotient_exec_pass
    (rs ds : List Bool) (prev borrow : Bool) (S : Stacks)
    (hlen : ds.length = rs.length)
    (hR : S sR = rs)
    (hPREV : S sPREV = [prev])
    (hD : S sD = ds)
    (hBOR : S sBOR = highBandBinaryFlagStack borrow) :
    (Prog.loop sR (bodyDiv true) (bodyDiv false)).exec S =
      Function.update
        (Function.update
          (Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update S sR [])
                  sPREV [(highBandBinaryPassSpec prev borrow rs ds).2.2.1])
                sD [])
              sDT (ds.reverse ++ S sDT))
            sS ((highBandBinaryPassSpec prev borrow rs ds).1.reverse ++ S sS))
          sX ((highBandBinaryPassSpec prev borrow rs ds).2.1.reverse ++ S sX))
        sBOR (highBandBinaryFlagStack
          (highBandBinaryPassSpec prev borrow rs ds).2.2.2) := by
  change Prog.loopExec sR
    (fun b => if b then (bodyDiv true).exec else (bodyDiv false).exec)
    (S sR) S = _
  rw [hR, highBandBinaryQuotient_bodyDiv_fun]
  exact highBandBinaryQuotient_exec_passLoop
    rs ds prev borrow S hlen hR hPREV hD hBOR



/-- Moving a Boolean stack onto a distinct stack reverses its order. -/
theorem highBandBinaryQuotient_move_exec
    (src dst : ℕ) (hsrcdst : src ≠ dst) (S : Stacks) :
    (move src dst).exec S =
      Function.update (Function.update S src [])
        dst ((S src).reverse ++ S dst) := by
  have hloop :
      ∀ (bits : List Bool) (S : Stacks),
        S src = bits →
        Prog.loopExec src
          (fun bit => if bit then (Prog.push dst true).exec
            else (Prog.push dst false).exec)
          bits S =
          Function.update (Function.update S src [])
            dst (bits.reverse ++ S dst) := by
    intro bits
    induction bits with
    | nil =>
        intro S hS
        funext i
        by_cases hi : i = src
        · subst i
          simp [Prog.loopExec, Function.update_apply, hS, hsrcdst]
        · by_cases hd : i = dst
          · subst i
            simp [Prog.loopExec, Function.update_apply, hi, hsrcdst]
          · simp [Prog.loopExec, Function.update_apply, hi, hd]
    | cons bit bits ih =>
        intro S hS
        have hdst : (Function.update S src bits) dst = S dst := by
          simp [Function.update_apply, Ne.symm hsrcdst]
        have hsrc :
            (Function.update
              (Function.update S src bits) dst (bit :: S dst)) src = bits := by
          simp [Function.update_apply, hsrcdst]
        have hbody :
            (if bit then (Prog.push dst true).exec
              else (Prog.push dst false).exec)
              (Function.update S src bits) =
              Function.update (Function.update S src bits)
                dst (bit :: S dst) := by
          cases bit <;>
            simp [Prog.exec, Function.update_apply, Ne.symm hsrcdst]
        rw [Prog.loopExec, hbody]
        rw [ih _ hsrc]
        funext i
        by_cases hi : i = src
        · subst i
          simp [Function.update_apply, hsrcdst]
        · by_cases hd : i = dst
          · subst i
            simp [Function.update_apply, hi, hsrcdst,
              List.reverse_cons, List.append_assoc]
          · simp [Function.update_apply, hi, hd, List.reverse_cons,
              List.append_assoc]
  change Prog.loopExec src
      (fun bit => if bit then (Prog.push dst true).exec
        else (Prog.push dst false).exec)
      (S src) S = _
  exact hloop (S src) S rfl

/-- Clearing a stack consumes every symbol and leaves all other stacks
unchanged. -/
theorem highBandBinaryQuotient_clear_exec (k : ℕ) (S : Stacks) :
    (clear k).exec S = Function.update S k [] := by
  have hloop :
      ∀ (bits : List Bool) (S : Stacks),
        S k = bits →
        Prog.loopExec k (fun _ state => state) bits S =
          Function.update S k [] := by
    intro bits
    induction bits with
    | nil =>
        intro S hS
        funext i
        by_cases hi : i = k
        · subst i
          simp [Prog.loopExec, Function.update_apply, hS]
        · simp [Prog.loopExec, Function.update_apply, hi]
    | cons bit bits ih =>
        intro S hS
        have htail : (Function.update S k bits) k = bits := by
          simp [Function.update_apply]
        change Prog.loopExec k (fun _ state => state) bits
          (Function.update S k bits) = Function.update S k []
        rw [ih (Function.update S k bits) htail]
        funext i
        by_cases hi : i = k
        · subst i
          simp [Function.update_apply]
        · simp [Function.update_apply, hi]
  simpa [clear, Prog.exec] using hloop (S k) S rfl




/-- With a zero shifted-out bit, the final subtraction check removes its
temporary carry and preserves every other stack. -/
theorem highBandBinaryQuotient_finishDiv_exec_of_zero
    (S : Stacks) (borrow : Bool)
    (hPREV : S sPREV = [false])
    (hBOR : S sBOR = highBandBinaryFlagStack borrow) :
    (finishDiv).exec S = Function.update S sPREV [] := by
  have hPREV' : S 6 = [false] := by simpa [sPREV] using hPREV
  cases borrow with
  | false =>
      have hBOR' : S 7 = [] := by
        simpa [sBOR, highBandBinaryFlagStack] using hBOR
      funext i
      simp [finishDiv, readBit, Prog.exec, Function.update_apply,
        highBandBinaryFlagStack, hPREV', hBOR', bbit,
        sPREV, sBOR]
  | true =>
      have hBOR' : S sBOR = [true] := by
        simpa [highBandBinaryFlagStack] using hBOR
      /- The read consumes the borrow marker and the selected branch pushes
         it back. Prove the resulting stack equality pointwise, since the
         two updates are not in the same syntactic order. -/
      funext i
      by_cases hi : i = sPREV
      · subst i
        simp [finishDiv, readBit, Prog.exec, Function.update_apply,
          hPREV, hBOR', bbit, sPREV, sBOR]
      · by_cases hb : i = sBOR
        · subst i
          simp [finishDiv, readBit, Prog.exec, Function.update_apply,
            hPREV, hBOR', bbit, sPREV, sBOR, hi]
        · simp [finishDiv, readBit, Prog.exec, Function.update_apply,
            hPREV, hBOR', bbit, sPREV, sBOR, hi, hb]

/-- The final borrow-controlled branch chooses the shifted word on
borrow, or the subtracted word when there is no borrow. It moves the
selected word to the remainder stack, clears the unused candidate, and
pushes the corresponding quotient bit. -/
theorem highBandBinaryQuotient_select_exec
    (S : Stacks) (borrow : Bool)
    (differenceRev shiftedRev q : List Bool)
    (hBOR : S sBOR = highBandBinaryFlagStack borrow)
    (hR : S sR = [])
    (hS : S sS = differenceRev)
    (hX : S sX = shiftedRev)
    (hQ : S sQ = q) :
    let T : Stacks :=
      (Prog.read sBOR
        (seqs [move sX sR, clear sS, Prog.push sQ false])
        (Prog.push sQ true)
        (seqs [move sS sR, clear sX, Prog.push sQ true])).exec S
    T sR = (if borrow then shiftedRev.reverse else differenceRev.reverse)
      ∧ T sQ = (!borrow) :: q
      ∧ T sBOR = []
      ∧ T sS = []
      ∧ T sX = []
      ∧ T sD = S sD
      ∧ T sPREV = S sPREV
      ∧ T sDT = S sDT := by
  dsimp only
  cases borrow with
  | false =>
      have hBOR' : S sBOR = [] := by
        simpa [highBandBinaryFlagStack] using hBOR
      have hread :
          (Prog.read sBOR
            (seqs [move sX sR, clear sS, Prog.push sQ false])
            (Prog.push sQ true)
            (seqs [move sS sR, clear sX, Prog.push sQ true])).exec S =
          (seqs [move sS sR, clear sX, Prog.push sQ true]).exec S := by
        simp [Prog.exec, hBOR']
      rw [hread]
      change
        ((Prog.push sQ true).exec
          ((clear sX).exec ((move sS sR).exec S))) sR =
            differenceRev.reverse
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sQ = true :: q
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sBOR = []
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sS = []
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sX = []
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sD = S sD
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sPREV = S sPREV
          ∧ ((Prog.push sQ true).exec
            ((clear sX).exec ((move sS sR).exec S))) sDT = S sDT
      rw [highBandBinaryQuotient_move_exec sS sR (by decide) S]
      rw [highBandBinaryQuotient_clear_exec sX]
      simp [Prog.exec, Function.update_apply, sBOR, sR, sS, sX, sQ,
        sD, sPREV, sDT]
      constructor
      · change (S sS).reverse ++ S sR = differenceRev.reverse
        simpa [hS, hR]
      constructor
      · change S sQ = q
        exact hQ
      · change S sBOR = []
        exact hBOR'
  | true =>
      have hBOR' : S sBOR = [true] := by
        simpa [highBandBinaryFlagStack] using hBOR
      have hread :
          (Prog.read sBOR
            (seqs [move sX sR, clear sS, Prog.push sQ false])
            (Prog.push sQ true)
            (seqs [move sS sR, clear sX, Prog.push sQ true])).exec S =
          (seqs [move sX sR, clear sS, Prog.push sQ false]).exec
            (Function.update S sBOR []) := by
        simp [Prog.exec, hBOR']
      rw [hread]
      change
        ((Prog.push sQ false).exec
          ((clear sS).exec
            ((move sX sR).exec (Function.update S sBOR [])))) sR =
              shiftedRev.reverse
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sQ = false :: q
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sBOR = []
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sS = []
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sX = []
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sD = S sD
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sPREV = S sPREV
          ∧ ((Prog.push sQ false).exec
            ((clear sS).exec
              ((move sX sR).exec (Function.update S sBOR [])))) sDT = S sDT
      rw [highBandBinaryQuotient_move_exec sX sR (by decide)
        (Function.update S sBOR [])]
      rw [highBandBinaryQuotient_clear_exec sS]
      simp [Prog.exec, Function.update_apply, sBOR, sR, sS, sX, sQ,
        sD, sPREV, sDT]
      constructor
      · change (S sX).reverse ++ S sR = shiftedRev.reverse
        simpa [hX, hR]
      · change S sQ = q
        exact hQ

end HighBandBinaryQuotientExec
end ThreeTen
end DirichletDivisor
