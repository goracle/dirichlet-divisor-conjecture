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

end HighBandBinaryQuotientExec
end ThreeTen
end DirichletDivisor
