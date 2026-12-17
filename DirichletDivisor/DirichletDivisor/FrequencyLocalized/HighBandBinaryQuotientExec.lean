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
open HighBandBinaryQuotientProgram.Prog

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
      have hBOR' : S 7 = [true] := by
        simpa [sBOR, highBandBinaryFlagStack] using hBOR
      /- The nested reads consume and then restore the true borrow marker.
         Simplifying with the numeric stack equalities makes the two
         Function.update operations explicit and reduces the result to
         clearing only sPREV. -/
      simp [finishDiv, readBit, Prog.exec, hPREV', hBOR',
        bbit, sPREV, sBOR]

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


/-- Exact execution of one complete restoring-division digit.

The input remainder and divisor are equally wide LSB-first words. The
temporary stacks are initially empty. The theorem composes the initial
incoming-bit push, the subtract-pass loop, the zero-shifted-bit finish,
divisor restoration, and the borrow-controlled quotient/remainder selector.
-/
theorem highBandBinaryQuotient_divstep_exec
    (rs ds : List Bool) (b : Bool) (S : Stacks) (q : List Bool)
    (hlen : ds.length = rs.length)
    (hR : S sR = rs)
    (hD : S sD = ds)
    (hPREV : S sPREV = [])
    (hBOR : S sBOR = [])
    (hDT : S sDT = [])
    (hS : S sS = [])
    (hX : S sX = [])
    (hQ : S sQ = q)
    (hshift :
      (highBandBinaryPassSpec b false rs ds).2.2.1 = false) :
    let T := (divstepWithQuotient b).exec S
    T sR =
        (if (highBandBinaryPassSpec b false rs ds).2.2.2
          then (highBandBinaryPassSpec b false rs ds).2.1
          else (highBandBinaryPassSpec b false rs ds).1)
      ∧ T sD = ds
      ∧ T sQ = (!(highBandBinaryPassSpec b false rs ds).2.2.2) :: q
      ∧ T sPREV = []
      ∧ T sBOR = []
      ∧ T sDT = []
      ∧ T sS = []
      ∧ T sX = [] := by
  let pass := highBandBinaryPassSpec b false rs ds
  let S₁ : Stacks := (Prog.push sPREV b).exec S
  let S₂ : Stacks :=
    (Prog.loop sR (bodyDiv true) (bodyDiv false)).exec S₁
  let S₃ : Stacks := (finishDiv).exec S₂
  let S₄ : Stacks := (move sDT sD).exec S₃
  let S₅ : Stacks :=
    (Prog.read sBOR
      (seqs [move sX sR, clear sS, Prog.push sQ false])
      (Prog.push sQ true)
      (seqs [move sS sR, clear sX, Prog.push sQ true])).exec S₄
  change
    S₅ sR = (if pass.2.2.2 then pass.2.1 else pass.1)
      ∧ S₅ sD = ds
      ∧ S₅ sQ = (!pass.2.2.2) :: q
      ∧ S₅ sPREV = []
      ∧ S₅ sBOR = []
      ∧ S₅ sDT = []
      ∧ S₅ sS = []
      ∧ S₅ sX = []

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
  have h1Q : S₁ sQ = q := by
    calc
      S₁ sQ = S sQ := by simp [S₁, Prog.exec, sPREV, sQ]
      _ = q := hQ

  have h2 :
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
    simpa [S₂, pass, h1DT, h1S, h1X] using
      (highBandBinaryQuotient_exec_pass
        rs ds b false S₁ hlen h1R h1PREV h1D h1BOR)
  have h2R : S₂ sR = [] := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
      h1R, h1D, h1PREV, h1BOR, h1DT, h1S, h1X]
  have h2D : S₂ sD = [] := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
      h1R, h1D, h1PREV, h1BOR, h1DT, h1S, h1X]
  have h2PREV : S₂ sPREV = [false] := by
    rw [h2]
    simpa [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
      h1R, h1D, h1PREV, h1BOR, h1DT, h1S, h1X] using
      congrArg (fun bit : Bool => [bit]) hshift
  have h2DT : S₂ sDT = ds.reverse := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
      h1R, h1D, h1PREV, h1BOR, h1DT, h1S, h1X]
  have h2S : S₂ sS = pass.1.reverse := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR, h1R, h1D, h1DT, h1S, h1X, h1BOR]
  have h2X : S₂ sX = pass.2.1.reverse := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR, h1R, h1D, h1DT, h1S, h1X, h1BOR]
  have h2BOR :
      S₂ sBOR = highBandBinaryFlagStack pass.2.2.2 := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR,
      h1R, h1D, h1PREV, h1DT, h1S, h1X]
  have h1Q' : S₁ 12 = q := by
    simpa [sQ] using h1Q
  have h2Q : S₂ sQ = q := by
    rw [h2]
    simp [Function.update_apply, sR, sPREV, sD, sDT, sS, sX, sBOR, sQ,
      h1Q', h1R, h1D, h1PREV, h1BOR, h1DT, h1S, h1X]

  have h3 :
      S₃ = Function.update S₂ sPREV [] := by
    simpa [S₃] using
      (highBandBinaryQuotient_finishDiv_exec_of_zero
        S₂ pass.2.2.2 h2PREV h2BOR)
  have h3R : S₃ sR = [] := by
    rw [h3]
    simp +decide [Function.update_apply, h2R]
  have h3D : S₃ sD = [] := by
    rw [h3]
    simp +decide [Function.update_apply, h2D]
  have h3PREV : S₃ sPREV = [] := by
    rw [h3]
    simp +decide [Function.update_apply]
  have h3BOR :
      S₃ sBOR = highBandBinaryFlagStack pass.2.2.2 := by
    rw [h3]
    simp +decide [Function.update_apply, h2BOR]
  have h3DT : S₃ sDT = ds.reverse := by
    rw [h3]
    simp +decide [Function.update_apply, h2DT]
  have h3S : S₃ sS = pass.1.reverse := by
    rw [h3]
    simp +decide [Function.update_apply, h2S]
  have h3X : S₃ sX = pass.2.1.reverse := by
    rw [h3]
    simp +decide [Function.update_apply, h2X]
  have h3Q : S₃ sQ = q := by
    rw [h3]
    simp +decide [Function.update_apply, h2Q]

  have h4 :
      S₄ =
        Function.update (Function.update S₃ sDT [])
          sD ((S₃ sDT).reverse ++ S₃ sD) := by
    simpa [S₄] using
      (highBandBinaryQuotient_move_exec sDT sD (by decide) S₃)
  have h4R : S₄ sR = [] := by
    rw [h4]
    simp +decide [Function.update_apply, h3R, h3DT, h3D]
  have h4D : S₄ sD = ds := by
    rw [h4]
    simp +decide [Function.update_apply, h3DT, h3D]
  have h4PREV : S₄ sPREV = [] := by
    rw [h4]
    simp +decide [Function.update_apply, h3PREV, h3DT, h3D]
  have h4BOR :
      S₄ sBOR = highBandBinaryFlagStack pass.2.2.2 := by
    rw [h4]
    simp +decide [Function.update_apply, h3BOR, h3DT, h3D]
  have h4DT : S₄ sDT = [] := by
    rw [h4]
    simp +decide [Function.update_apply, h3DT, h3D]
  have h4S : S₄ sS = pass.1.reverse := by
    rw [h4]
    simp +decide [Function.update_apply, h3S, h3DT, h3D]
  have h4X : S₄ sX = pass.2.1.reverse := by
    rw [h4]
    simp +decide [Function.update_apply, h3X, h3DT, h3D]
  have h4Q : S₄ sQ = q := by
    rw [h4]
    simp +decide [Function.update_apply, h3Q, h3DT, h3D]

  have h5 :
      S₅ sR = (if pass.2.2.2 then pass.2.1 else pass.1)
        ∧ S₅ sQ = (!pass.2.2.2) :: q
        ∧ S₅ sBOR = []
        ∧ S₅ sS = []
        ∧ S₅ sX = []
        ∧ S₅ sD = S₄ sD
        ∧ S₅ sPREV = S₄ sPREV
        ∧ S₅ sDT = S₄ sDT := by
    simpa [S₅] using
      (highBandBinaryQuotient_select_exec
        S₄ pass.2.2.2 pass.1.reverse pass.2.1.reverse q
        h4BOR h4R h4S h4X h4Q)

  have hT_D : S₅ sD = ds := h5.2.2.2.2.2.1.trans h4D
  have hT_PREV : S₅ sPREV = [] := by
    rw [h5.2.2.2.2.2.2.1, h4PREV]
  have hT_DT : S₅ sDT = [] := by
    rw [h5.2.2.2.2.2.2.2, h4DT]
  exact
    ⟨h5.1, hT_D, h5.2.1, hT_PREV, h5.2.2.1,
      hT_DT, h5.2.2.2.1, h5.2.2.2.2.1⟩


/-- The source digit has the exact natural-number restoring-division
semantics when both words have fixed width and the incoming remainder is
smaller than the divisor. It returns the canonical width-w remainder bits,
emits the comparison bit, restores the divisor, and clears every temporary
stack. -/
theorem highBandBinaryQuotient_divstep_exec_of_bounds
    (w r d : ℕ) (b : Bool) (S : Stacks) (q : List Bool)
    (hw : 1 ≤ w) (hrd : r < d) (hd : d ≤ 2 ^ (w - 1))
    (hR : S sR = highBandBinaryBitsW w r)
    (hD : S sD = highBandBinaryBitsW w d)
    (hPREV : S sPREV = [])
    (hBOR : S sBOR = [])
    (hDT : S sDT = [])
    (hS : S sS = [])
    (hX : S sX = [])
    (hQ : S sQ = q) :
    let T := (divstepWithQuotient b).exec S
    T sR = highBandBinaryBitsW w ((2 * r + b.toNat) % d)
      ∧ T sD = highBandBinaryBitsW w d
      ∧ T sQ = decide (d ≤ 2 * r + b.toNat) :: q
      ∧ T sPREV = []
      ∧ T sBOR = []
      ∧ T sDT = []
      ∧ T sS = []
      ∧ T sX = [] := by
  let pass := highBandBinaryPassSpec b false
    (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
  have hstep :
      pass.2.1 = highBandBinaryBitsW w (2 * r + b.toNat)
        ∧ pass.2.1.length = w
        ∧ pass.2.2.1 = false
        ∧ (pass.2.2.2 = true →
          pass.2.1 =
            highBandBinaryBitsW w ((2 * r + b.toNat) % d))
        ∧ (pass.2.2.2 = false →
          pass.1 =
            highBandBinaryBitsW w ((2 * r + b.toNat) % d)) := by
    simpa [pass] using
      (highBandBinaryPassSpec_step w r d b hw hrd hd)
  have hborrow :
      pass.2.2.2 = decide (2 * r + b.toNat < d) := by
    simpa [pass] using
      (highBandBinaryPassSpec_borrow_eq w r d b hw hrd hd)
  have hselected :
      (if pass.2.2.2 then pass.2.1 else pass.1) =
        highBandBinaryBitsW w ((2 * r + b.toNat) % d) := by
    by_cases hlt : 2 * r + b.toNat < d
    · have hb : pass.2.2.2 = true := by
        rw [hborrow]
        simp [hlt]
      simp only [hb, if_true]
      exact hstep.2.2.2.1 hb
    · have hb : pass.2.2.2 = false := by
        rw [hborrow]
        simp [hlt]
      simp only [hb]
      exact hstep.2.2.2.2 hb
  have hquotientBit :
      (!pass.2.2.2) = decide (d ≤ 2 * r + b.toNat) := by
    rw [hborrow]
    by_cases hlt : 2 * r + b.toNat < d
    · have hnot : ¬ d ≤ 2 * r + b.toNat := by omega
      simp [hlt, hnot]
    · have hge : d ≤ 2 * r + b.toNat := by omega
      simp [hlt, hge]
  have hshift : pass.2.2.1 = false := hstep.2.2.1
  have hexec :=
    highBandBinaryQuotient_divstep_exec
      (highBandBinaryBitsW w r) (highBandBinaryBitsW w d)
      b S q (by simp) hR hD hPREV hBOR hDT hS hX hQ
      (by simpa [pass] using hshift)
  dsimp only at hexec
  change
    ((divstepWithQuotient b).exec S) sR =
        highBandBinaryBitsW w ((2 * r + b.toNat) % d)
      ∧ ((divstepWithQuotient b).exec S) sD = highBandBinaryBitsW w d
      ∧ ((divstepWithQuotient b).exec S) sQ =
          decide (d ≤ 2 * r + b.toNat) :: q
      ∧ ((divstepWithQuotient b).exec S) sPREV = []
      ∧ ((divstepWithQuotient b).exec S) sBOR = []
      ∧ ((divstepWithQuotient b).exec S) sDT = []
      ∧ ((divstepWithQuotient b).exec S) sS = []
      ∧ ((divstepWithQuotient b).exec S) sX = []
  rcases hexec with
    ⟨hRemExec, hDivExec, hQuotExec, hPrevExec, hBorExec,
      hDtExec, hSExec, hXExec⟩
  rw [hRemExec, hselected]
  have hQuotFinal :
      ((divstepWithQuotient b).exec S) sQ =
        decide (d ≤ 2 * r + b.toNat) :: q := by
    rw [hQuotExec]
    change (!pass.2.2.2) :: q =
      decide (d ≤ 2 * r + b.toNat) :: q
    rw [hquotientBit]
  exact ⟨rfl, hDivExec, hQuotFinal, hPrevExec, hBorExec,
    hDtExec, hSExec, hXExec⟩



/-- A loop preserves any stack distinct from its controller when every
iteration preserves that stack. -/
theorem highBandBinaryQuotient_loopExec_preserves
    (k j : ℕ) (f : Bool → Stacks → Stacks)
    (hkj : k ≠ j)
    (hf : ∀ b S, f b S j = S j) :
    ∀ (bits : List Bool) (S : Stacks),
      Prog.loopExec k f bits S j = S j := by
  intro bits
  induction bits with
  | nil =>
      intro S
      rfl
  | cons b bits ih =>
      intro S
      change
        Prog.loopExec k f bits
          (f b (Function.update S k bits)) j = S j
      calc
        Prog.loopExec k f bits
            (f b (Function.update S k bits)) j =
          (f b (Function.update S k bits)) j := ih _
        _ = (Function.update S k bits) j := hf _ _
        _ = S j := by
          simp [Function.update_apply, Ne.symm hkj]

/-- Syntactic non-use implies semantic preservation of a stack. This is
used to certify that the quotient digit does not overwrite either the
dividend-loop controller or the persistent dividend copy. -/
theorem highBandBinaryQuotient_exec_preserves_of_uses_false :
    ∀ (p : Prog) (S : Stacks) (j : ℕ),
      p.uses j = false → p.exec S j = S j := by
  intro p
  induction p with
  | skip =>
      intro S j h
      rfl
  | push k b =>
      intro S j h
      have hkj : k ≠ j := by
        intro hEq
        subst j
        simp [Prog.uses] at h
      simp [Prog.exec, Function.update_apply, Ne.symm hkj]
  | read k pt pf pe ihpt ihpf ihpe =>
      intro S j h
      have hparts :
          (k == j) = false
            ∧ pt.uses j = false
            ∧ pf.uses j = false
            ∧ pe.uses j = false := by
        simpa [Prog.uses, Bool.or_eq_false_iff, and_assoc] using h
      have hkj : k ≠ j := by
        intro hEq
        subst k
        simp at hparts
      cases hpop : S k with
      | nil =>
          simp only [Prog.exec, hpop]
          exact ihpe S j hparts.2.2.2
      | cons b bits =>
          simp only [Prog.exec, hpop]
          cases b with
          | false =>
              calc
                (Prog.exec pf (Function.update S k bits)) j =
                    (Function.update S k bits) j :=
                  ihpf (Function.update S k bits) j hparts.2.2.1
                _ = S j := by
                  simp [Function.update_apply, Ne.symm hkj]
          | true =>
              calc
                (Prog.exec pt (Function.update S k bits)) j =
                    (Function.update S k bits) j :=
                  ihpt (Function.update S k bits) j hparts.2.1
                _ = S j := by
                  simp [Function.update_apply, Ne.symm hkj]
  | seq p q ihp ihq =>
      intro S j h
      have hparts : p.uses j = false ∧ q.uses j = false := by
        simpa [Prog.uses, Bool.or_eq_false_iff] using h
      calc
        (Prog.exec q (Prog.exec p S)) j =
            (Prog.exec p S) j :=
          ihq (Prog.exec p S) j hparts.2
        _ = S j := ihp S j hparts.1
  | loop k pt pf ihpt ihpf =>
      intro S j h
      have hparts :
          (k == j) = false
            ∧ pt.uses j = false
            ∧ pf.uses j = false := by
        simpa [Prog.uses, Bool.or_eq_false_iff, and_assoc] using h
      have hkj : k ≠ j := by
        intro hEq
        subst k
        simp at hparts
      have hf :
          ∀ (b : Bool) (S' : Stacks),
            (if b then Prog.exec pt else Prog.exec pf) S' j = S' j := by
        intro b S'
        cases b with
        | false => exact ihpf S' j hparts.2.2
        | true => exact ihpt S' j hparts.2.1
      change
        Prog.loopExec k
          (fun b => if b then Prog.exec pt else Prog.exec pf)
          (S k) S j = S j
      exact highBandBinaryQuotient_loopExec_preserves
        k j _ hkj hf (S k) S

theorem highBandBinaryQuotient_divstep_uses_sNR (b : Bool) :
    (divstepWithQuotient b).uses sNR = false := by
  cases b <;> decide

theorem highBandBinaryQuotient_divstep_uses_sNT (b : Bool) :
    (divstepWithQuotient b).uses sNT = false := by
  cases b <;> decide

/-- The source loop realizes the complete restoring-division stream.
The incoming word is MSB-first; the quotient bits are accumulated on
sQ in reverse order, while sNT preserves a reversed copy of the input.
All subtraction work stacks are empty again after the loop. -/
theorem highBandBinaryQuotient_exec_streamLoop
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
      let T := Prog.loopExec sNR
        (fun bit =>
          (seq (push sNT bit) (divstepWithQuotient bit)).exec)
        bits S
      T sNR = []
        ∧ T sR =
            highBandBinaryBitsW w (highBandBinaryDivStream d r bits).2
        ∧ T sD = highBandBinaryBitsW w d
        ∧ T sQ =
            (highBandBinaryDivStream d r bits).1.reverse ++ q
        ∧ T sNT = bits.reverse ++ S sNT
        ∧ T sPREV = []
        ∧ T sBOR = []
        ∧ T sDT = []
        ∧ T sS = []
        ∧ T sX = [] := by
  intro bits
  induction bits with
  | nil =>
      intro r S q hr hNR hR hD hPREV hBOR hDT hS hX hQ
      change
        S sNR = []
          ∧ S sR = highBandBinaryBitsW w r
          ∧ S sD = highBandBinaryBitsW w d
          ∧ S sQ = ([] : List Bool).reverse ++ q
          ∧ S sNT = ([] : List Bool).reverse ++ S sNT
          ∧ S sPREV = []
          ∧ S sBOR = []
          ∧ S sDT = []
          ∧ S sS = []
          ∧ S sX = []
      exact ⟨hNR, hR, hD, by simpa using hQ, by simp,
        hPREV, hBOR, hDT, hS, hX⟩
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
      have hNT₁ : S₁ sNT = b :: S sNT := by
        simp [S₁, Prog.exec, S₀, Function.update_apply, sNR, sNT]
      have hNR₂ : S₂ sNR = bits := by
        calc
          S₂ sNR = S₁ sNR :=
            highBandBinaryQuotient_exec_preserves_of_uses_false
              (divstepWithQuotient b) S₁ sNR
              (highBandBinaryQuotient_divstep_uses_sNR b)
          _ = bits := hNR₁
      have hNT₂ : S₂ sNT = b :: S sNT := by
        calc
          S₂ sNT = S₁ sNT :=
            highBandBinaryQuotient_exec_preserves_of_uses_false
              (divstepWithQuotient b) S₁ sNT
              (highBandBinaryQuotient_divstep_uses_sNT b)
          _ = b :: S sNT := hNT₁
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
      change
        (let T := Prog.loopExec sNR
          (fun bit =>
            (seq (push sNT bit) (divstepWithQuotient bit)).exec)
          bits S₂
         T sNR = []
          ∧ T sR =
              highBandBinaryBitsW w
                (highBandBinaryDivStream d r (b :: bits)).2
          ∧ T sD = highBandBinaryBitsW w d
          ∧ T sQ =
              (highBandBinaryDivStream d r (b :: bits)).1.reverse ++ q
          ∧ T sNT = (b :: bits).reverse ++ S sNT
          ∧ T sPREV = []
          ∧ T sBOR = []
          ∧ T sDT = []
          ∧ T sS = []
          ∧ T sX = [])
      rcases htail with
        ⟨hNRtail, hRtail, hDtail, hQtail, hNTtail,
          hPREVtail, hBORtail, hDTtail, hStail, hXtail⟩
      refine
        ⟨hNRtail, ?_, hDtail, ?_, ?_, hPREVtail,
          hBORtail, hDTtail, hStail, hXtail⟩
      · simpa [highBandBinaryDivStream, highBandBinaryDivDigit, r'] using hRtail
      · simpa [highBandBinaryDivStream, highBandBinaryDivDigit, qb,
          List.reverse_cons, List.append_assoc] using hQtail
      · simpa [List.reverse_cons, List.append_assoc, hNT₂] using hNTtail

/-- The actual Prog.loop in binaryLongDivision executes the same
MSB-first stream semantics as the loopExec theorem above. -/
theorem highBandBinaryQuotient_exec_stream
    (w d : ℕ) (hw : 1 ≤ w) (hd : 0 < d)
    (hdbound : d ≤ 2 ^ (w - 1))
    (bits : List Bool) (r : ℕ) (S : Stacks) (q : List Bool)
    (hr : r < d)
    (hNR : S sNR = bits)
    (hR : S sR = highBandBinaryBitsW w r)
    (hD : S sD = highBandBinaryBitsW w d)
    (hPREV : S sPREV = [])
    (hBOR : S sBOR = [])
    (hDT : S sDT = [])
    (hS : S sS = [])
    (hX : S sX = [])
    (hQ : S sQ = q) :
    let T := (Prog.loop sNR
      (seq (push sNT true) (divstepWithQuotient true))
      (seq (push sNT false) (divstepWithQuotient false))).exec S
    T sNR = []
      ∧ T sR =
          highBandBinaryBitsW w (highBandBinaryDivStream d r bits).2
      ∧ T sD = highBandBinaryBitsW w d
      ∧ T sQ = (highBandBinaryDivStream d r bits).1.reverse ++ q
      ∧ T sNT = bits.reverse ++ S sNT
      ∧ T sPREV = []
      ∧ T sBOR = []
      ∧ T sDT = []
      ∧ T sS = []
      ∧ T sX = [] := by
  change
    (let T := Prog.loopExec sNR
      (fun bit =>
        if bit then
          (seq (push sNT true) (divstepWithQuotient true)).exec
        else
          (seq (push sNT false) (divstepWithQuotient false)).exec)
      (S sNR) S
     T sNR = []
      ∧ T sR =
          highBandBinaryBitsW w (highBandBinaryDivStream d r bits).2
      ∧ T sD = highBandBinaryBitsW w d
      ∧ T sQ = (highBandBinaryDivStream d r bits).1.reverse ++ q
      ∧ T sNT = bits.reverse ++ S sNT
      ∧ T sPREV = []
      ∧ T sBOR = []
      ∧ T sDT = []
      ∧ T sS = []
      ∧ T sX = [])
  rw [hNR]
  have hbody :
      (fun bit =>
        if bit then
          (seq (push sNT true) (divstepWithQuotient true)).exec
        else
          (seq (push sNT false) (divstepWithQuotient false)).exec) =
      (fun bit =>
        (seq (push sNT bit) (divstepWithQuotient bit)).exec) := by
    funext bit
    cases bit <;> rfl
  rw [hbody]
  exact highBandBinaryQuotient_exec_streamLoop
    w d hw hd hdbound bits r S q hr hNR hR hD
    hPREV hBOR hDT hS hX hQ



/-- A controller loop can push each of its consumed bits onto a distinct
destination stack. The source/controller is emptied and the destination
receives the reversed input prefix. -/
theorem highBandBinaryQuotient_loopExec_copyPush
    (src dst : ℕ) (hsrcdst : src ≠ dst) :
    ∀ (bits : List Bool) (S : Stacks),
      S src = bits →
      Prog.loopExec src
        (fun bit => (Prog.push dst bit).exec) bits S =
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
      have hbody :
          (Prog.push dst bit).exec (Function.update S src bits) =
            Function.update (Function.update S src bits)
              dst (bit :: S dst) := by
        simp [Prog.exec, Function.update_apply, Ne.symm hsrcdst]
      -- the tail hypothesis is stated for the state *after* the body
      have hsrcAfter :
          (Function.update (Function.update S src bits)
            dst (bit :: S dst)) src = bits := by
        simp [Function.update_apply, hsrcdst]
      have hrev :
          (bit :: bits).reverse ++ S dst =
            bits.reverse ++ (bit :: S dst) := by
        simp
      rw [Prog.loopExec, hbody]
      rw [ih _ hsrcAfter]
      rw [hrev]
      funext i
      by_cases hi : i = src
      · subst i
        simp [Function.update_apply, hsrcdst]
      · by_cases hd : i = dst
        · subst i
          simp [Function.update_apply, hi, hsrcdst]
        · simp [Function.update_apply, hi, hd]

/-- The copy-loop restores the source stack and appends the same word to
the destination, provided the scratch stack is distinct from both. -/
theorem highBandBinaryQuotient_copyLoop_exec
    (src dst scratch : ℕ)
    (hsrcScratch : src ≠ scratch)
    (hdstScratch : dst ≠ scratch)
    (hsrcDst : src ≠ dst) :
    ∀ (bits : List Bool) (S : Stacks),
      S scratch = bits →
      Prog.loopExec scratch
        (fun bit =>
          (Prog.seq (Prog.push src bit) (Prog.push dst bit)).exec)
        bits S =
        Function.update
          (Function.update
            (Function.update S scratch [])
            src (bits.reverse ++ S src))
          dst (bits.reverse ++ S dst) := by
  intro bits
  induction bits with
  | nil =>
      intro S hS
      funext i
      by_cases hs : i = scratch
      · subst i
        simp [Prog.loopExec, Function.update_apply, hS,
          Ne.symm hsrcScratch, Ne.symm hdstScratch]
      · by_cases ha : i = src
        · subst i
          simp [Prog.loopExec, Function.update_apply, hs,
            hsrcScratch, hdstScratch, hsrcDst]
        · by_cases hb : i = dst
          · subst i
            simp [Prog.loopExec, Function.update_apply, hs, ha,
              hsrcScratch, hdstScratch, hsrcDst]
          · simp [Prog.loopExec, Function.update_apply, hs, ha, hb]
  | cons bit bits ih =>
      intro S hS
      have hsrcScratch' : scratch ≠ src := Ne.symm hsrcScratch
      have hdstScratch' : scratch ≠ dst := Ne.symm hdstScratch
      have hsrcDst' : dst ≠ src := Ne.symm hsrcDst
      have hbody :
          (Prog.seq (Prog.push src bit) (Prog.push dst bit)).exec
              (Function.update S scratch bits) =
            Function.update
              (Function.update (Function.update S scratch bits)
                src (bit :: S src))
              dst (bit :: S dst) := by
        simp [Prog.exec, Function.update_apply,
          hsrcScratch', hdstScratch', hsrcDst',
          hsrcScratch, hdstScratch, hsrcDst]
      -- the tail hypothesis is stated for the state *after* the body
      have htailAfter :
          (Function.update
            (Function.update (Function.update S scratch bits)
              src (bit :: S src))
            dst (bit :: S dst)) scratch = bits := by
        simp [Function.update_apply, hsrcScratch', hdstScratch']
      have hrevSrc :
          (bit :: bits).reverse ++ S src =
            bits.reverse ++ (bit :: S src) := by
        simp
      have hrevDst :
          (bit :: bits).reverse ++ S dst =
            bits.reverse ++ (bit :: S dst) := by
        simp
      rw [Prog.loopExec, hbody]
      rw [ih _ htailAfter]
      rw [hrevSrc, hrevDst]
      funext i
      by_cases hs : i = scratch
      · subst i
        simp [Function.update_apply, hsrcScratch, hdstScratch,
          hsrcScratch', hdstScratch']
      · by_cases ha : i = src
        · subst i
          simp [Function.update_apply, hs, hsrcScratch, hsrcScratch',
            hsrcDst, hsrcDst']
        · by_cases hb : i = dst
          · subst i
            simp [Function.update_apply, hs, ha, hdstScratch,
              hdstScratch', hsrcDst, hsrcDst']
          · simp [Function.update_apply, hs, ha, hb]

/-- A controller loop can push a fixed Boolean onto a distinct
destination once for every consumed controller symbol. -/
theorem highBandBinaryQuotient_loopExec_pushConst
    (src dst : ℕ) (hsrcdst : src ≠ dst) (b : Bool) :
    ∀ (bits : List Bool) (S : Stacks),
      S src = bits →
      Prog.loopExec src
        (fun _ => (Prog.push dst b).exec) bits S =
        Function.update (Function.update S src [])
          dst (List.replicate bits.length b ++ S dst) := by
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
      have hbody :
          (Prog.push dst b).exec (Function.update S src bits) =
            Function.update (Function.update S src bits)
              dst (b :: S dst) := by
        simp [Prog.exec, Function.update_apply, Ne.symm hsrcdst]
      -- the tail hypothesis is stated for the state *after* the body
      have hsrcAfter :
          (Function.update (Function.update S src bits)
            dst (b :: S dst)) src = bits := by
        simp [Function.update_apply, hsrcdst]
      have hrep :
          List.replicate (bit :: bits).length b ++ S dst =
            List.replicate bits.length b ++ (b :: S dst) := by
        rw [List.length_cons, List.replicate_succ']
        simp
      rw [Prog.loopExec, hbody]
      rw [ih _ hsrcAfter]
      rw [hrep]
      funext i
      by_cases hi : i = src
      · subst i
        simp [Function.update_apply, hsrcdst]
      · by_cases hd : i = dst
        · subst i
          simp [Function.update_apply, hi, hsrcdst]
        · simp [Function.update_apply, hi, hd]

/-- The uniform-false controller loop creates a zero word whose width is
the length of the controller stack. -/
theorem highBandBinaryQuotient_zeroFill_exec
    (src dst : ℕ) (hsrcdst : src ≠ dst) :
    ∀ (bits : List Bool) (S : Stacks),
      S src = bits →
      (Prog.loop src (Prog.push dst false) (Prog.push dst false)).exec S =
        Function.update (Function.update S src [])
          dst (List.replicate bits.length false ++ S dst) := by
  intro bits S hS
  -- both branches of the controller loop are the same program, but the
  -- branch function is `fun b => if b then _ else _`, not a constant
  -- function, so this needs an explicit funext before using pushConst.
  have hfun :
      (fun b : Bool =>
        if b then (Prog.push dst false).exec
        else (Prog.push dst false).exec) =
      (fun _ : Bool => (Prog.push dst false).exec) := by
    funext b
    cases b <;> rfl
  have hloop :
      (Prog.loop src (Prog.push dst false) (Prog.push dst false)).exec S =
        Prog.loopExec src
          (fun b : Bool =>
            if b then (Prog.push dst false).exec
            else (Prog.push dst false).exec)
          (S src) S := by
    first
      | rfl
      | simp [Prog.exec]
  rw [hloop, hfun, hS]
  exact highBandBinaryQuotient_loopExec_pushConst
    src dst hsrcdst false bits S hS

/-- The source copy primitive restores its input, appends the original
word to the destination, and empties its scratch stack. -/
theorem highBandBinaryQuotient_copy_exec
    (src dst scratch : ℕ) (S : Stacks)
    (hsrcScratch : src ≠ scratch)
    (hdstScratch : dst ≠ scratch)
    (hsrcDst : src ≠ dst)
    (hScratch : S scratch = []) :
    (copy src dst scratch).exec S =
      Function.update
        (Function.update
          (Function.update S src (S src))
          dst (S src ++ S dst))
        scratch [] := by
  let S₁ := (move src scratch).exec S
  have hmove :
      S₁ = Function.update (Function.update S src [])
        scratch ((S src).reverse ++ S scratch) := by
    simpa [S₁] using
      (highBandBinaryQuotient_move_exec src scratch hsrcScratch S)
  have hS₁scratch : S₁ scratch = (S src).reverse := by
    rw [hmove]
    simp [Function.update_apply, hScratch, hsrcScratch]
  have hcopyLoop :=
    highBandBinaryQuotient_copyLoop_exec
      src dst scratch hsrcScratch hdstScratch hsrcDst
      (S src).reverse S₁ hS₁scratch
  have hbranch :
      (fun bit =>
        if bit then
          (Prog.seq (Prog.push src true) (Prog.push dst true)).exec
        else
          (Prog.seq (Prog.push src false) (Prog.push dst false)).exec) =
      (fun bit =>
        (Prog.seq (Prog.push src bit) (Prog.push dst bit)).exec) := by
    funext bit
    cases bit <;> rfl
  change
    (Prog.loop scratch
      (Prog.seq (Prog.push src true) (Prog.push dst true))
      (Prog.seq (Prog.push src false) (Prog.push dst false))).exec S₁ = _
  change
    Prog.loopExec scratch
      (fun bit =>
        if bit then
          (Prog.seq (Prog.push src true) (Prog.push dst true)).exec
        else
          (Prog.seq (Prog.push src false) (Prog.push dst false)).exec)
      (S₁ scratch) S₁ = _
  rw [hS₁scratch, hbranch, hcopyLoop]
  rw [hmove]
  funext i
  by_cases hs : i = scratch
  · subst i
    simp [Function.update_apply, hScratch, hsrcScratch,
      hdstScratch, Ne.symm hsrcScratch, Ne.symm hdstScratch, hsrcDst]
  · by_cases ha : i = src
    · subst i
      simp [Function.update_apply, hs, hsrcScratch, hsrcDst]
    · by_cases hb : i = dst
      · subst i
        simp [Function.update_apply, hs, ha, hdstScratch,
          hsrcDst, List.reverse_reverse]
      · simp [Function.update_apply, hs, ha, hb]



/-- One quotient-bit stripping step realizes the accumulator transition
used by highBandStripAux. The seen marker is represented by either [] or
[true] on sSEEN. -/
theorem highBandBinaryQuotient_stripDigit_exec
    (S : Stacks) (seen b : Bool) (acc : List Bool)
    (hSeen : S sSEEN = highBandBinaryFlagStack seen)
    (hOut : S sOUT = acc) :
    let T := (stripQuotientDigit b).exec S
    T sSEEN = highBandBinaryFlagStack (seen || b)
      ∧ T sOUT = highBandStripAux seen [b] acc := by
  have hSeen' : S 15 = highBandBinaryFlagStack seen := by
    simpa [sSEEN] using hSeen
  have hOut' : S 14 = acc := by
    simpa [sOUT] using hOut
  cases b <;> cases seen <;>
    simp [stripQuotientDigit, Prog.exec, seqs, clear, Prog.loopExec,
      Function.update_apply, hSeen', hOut', sSEEN, sOUT,
      highBandBinaryFlagStack, highBandStripAux]

/-- The strip loop consumes the MSB-first quotient stream and accumulates
its canonical LSB-first encoding on sOUT. -/
theorem highBandBinaryQuotient_stripLoop_exec :
    ∀ (bits : List Bool) (seen : Bool) (acc : List Bool) (S : Stacks),
      S sQMSB = bits →
      S sSEEN = highBandBinaryFlagStack seen →
      S sOUT = acc →
      let T := Prog.loopExec sQMSB
        (fun b => (stripQuotientDigit b).exec) bits S
      T sQMSB = []
        ∧ T sSEEN =
            highBandBinaryFlagStack (seen || bits.any id)
        ∧ T sOUT = highBandStripAux seen bits acc := by
  intro bits
  induction bits with
  | nil =>
      intro seen acc S hQMSB hSeen hOut
      change
        S sQMSB = []
          ∧ S sSEEN = highBandBinaryFlagStack (seen || ([] : List Bool).any id)
          ∧ S sOUT = highBandStripAux seen [] acc
      simp only [List.any_nil, Bool.or_false, highBandStripAux]
      exact ⟨hQMSB, hSeen, hOut⟩
  | cons b bits ih =>
      intro seen acc S hQMSB hSeen hOut
      let S₀ : Stacks := Function.update S sQMSB bits
      let S₁ : Stacks := (stripQuotientDigit b).exec S₀
      let seen' : Bool := seen || b
      let acc' : List Bool := highBandStripAux seen [b] acc
      have hSeen₀ : S₀ sSEEN = highBandBinaryFlagStack seen := by
        calc
          S₀ sSEEN = S sSEEN := by
            simp [S₀, Function.update_apply, sQMSB, sSEEN]
          _ = highBandBinaryFlagStack seen := hSeen
      have hOut₀ : S₀ sOUT = acc := by
        calc
          S₀ sOUT = S sOUT := by
            simp [S₀, Function.update_apply, sQMSB, sOUT]
          _ = acc := hOut
      have hQMSB₁ : S₁ sQMSB = bits := by
        calc
          S₁ sQMSB = S₀ sQMSB :=
            highBandBinaryQuotient_exec_preserves_of_uses_false
              (stripQuotientDigit b) S₀ sQMSB (by cases b <;> decide)
          _ = bits := by simp [S₀, Function.update_apply]
      have hDigit :=
        highBandBinaryQuotient_stripDigit_exec S₀ seen b acc
          hSeen₀ hOut₀
      dsimp only at hDigit
      have hSeen₁ : S₁ sSEEN = highBandBinaryFlagStack seen' := by
        simpa [S₁, seen'] using hDigit.1
      have hOut₁ : S₁ sOUT = acc' := by
        simpa [S₁, acc'] using hDigit.2
      have htail := ih seen' acc' S₁ hQMSB₁ hSeen₁ hOut₁
      change
        (let T := Prog.loopExec sQMSB
          (fun b => (stripQuotientDigit b).exec) bits S₁
         T sQMSB = []
          ∧ T sSEEN =
              highBandBinaryFlagStack (seen || (b :: bits).any id)
          ∧ T sOUT = highBandStripAux seen (b :: bits) acc)
      rcases htail with ⟨hQtail, hSeentail, hOuttail⟩
      have haux :
          highBandStripAux seen (b :: bits) acc =
            highBandStripAux (seen || b) bits
              (highBandStripAux seen [b] acc) := by
        cases b <;> cases seen <;> rfl
      refine ⟨hQtail, ?_, ?_⟩
      · simpa [seen', Bool.or_assoc] using hSeentail
      · rw [haux]
        simpa [seen', acc'] using hOuttail

/-- The actual Prog.loop in stripQuotient has the same semantics as the
recursive stripLoop execution theorem. -/
theorem highBandBinaryQuotient_exec_stripLoop
    (bits : List Bool) (seen : Bool) (acc : List Bool) (S : Stacks)
    (hQMSB : S sQMSB = bits)
    (hSeen : S sSEEN = highBandBinaryFlagStack seen)
    (hOut : S sOUT = acc) :
    let T := (Prog.loop sQMSB
      (stripQuotientDigit true) (stripQuotientDigit false)).exec S
    T sQMSB = []
      ∧ T sSEEN =
          highBandBinaryFlagStack (seen || bits.any id)
      ∧ T sOUT = highBandStripAux seen bits acc := by
  change
    (let T := Prog.loopExec sQMSB
      (fun b =>
        if b then (stripQuotientDigit true).exec
        else (stripQuotientDigit false).exec)
      (S sQMSB) S
     T sQMSB = []
      ∧ T sSEEN =
          highBandBinaryFlagStack (seen || bits.any id)
      ∧ T sOUT = highBandStripAux seen bits acc)
  rw [hQMSB]
  have hbody :
      (fun b =>
        if b then (stripQuotientDigit true).exec
        else (stripQuotientDigit false).exec) =
      (fun b => (stripQuotientDigit b).exec) := by
    funext b
    cases b <;> rfl
  rw [hbody]
  exact highBandBinaryQuotient_stripLoop_exec
    bits seen acc S hQMSB hSeen hOut

/-- The complete stripQuotient phase reverses the accumulated quotient
stack and discards exactly its leading zeroes. -/
theorem highBandBinaryQuotient_strip_exec
    (S : Stacks) (q : List Bool)
    (hQ : S sQ = q)
    (hQMSB : S sQMSB = [])
    (hSeen : S sSEEN = [])
    (hOut : S sOUT = []) :
    let T := stripQuotient.exec S
    T sQ = []
      ∧ T sQMSB = []
      ∧ T sSEEN = highBandBinaryFlagStack (q.reverse.any id)
      ∧ T sOUT = highBandStripAux false q.reverse [] := by
  let S₁ : Stacks := (move sQ sQMSB).exec S
  have hmove :
      S₁ = Function.update (Function.update S sQ [])
        sQMSB ((S sQ).reverse ++ S sQMSB) := by
    simpa [S₁] using
      (highBandBinaryQuotient_move_exec sQ sQMSB (by decide) S)
  have hS₁eq :
      S₁ = Function.update (Function.update S sQ [])
        sQMSB ((S sQ).reverse ++ S sQMSB) := by
    simpa [S₁] using hmove
  have hQ' : S 12 = q := by
    simpa [sQ] using hQ
  have hQMSB' : S 13 = [] := by
    simpa [sQMSB] using hQMSB
  have hSeen' : S 15 = [] := by
    simpa [sSEEN] using hSeen
  have hOut' : S 14 = [] := by
    simpa [sOUT] using hOut
  have hS₁Q : S₁ sQ = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sQ, sQMSB]
  have hS₁QMSB : S₁ sQMSB = q.reverse := by
    rw [hS₁eq]
    simp [Function.update_apply, hQ', hQMSB', sQ, sQMSB]
  have hS₁Seen : S₁ sSEEN = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sQ, sQMSB, sSEEN, hSeen']
  have hS₁Out : S₁ sOUT = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sQ, sQMSB, sOUT, hOut']
  have hloop :=
    highBandBinaryQuotient_exec_stripLoop
      q.reverse false [] S₁ hS₁QMSB (by simpa [highBandBinaryFlagStack])
      hS₁Out
  dsimp only at hloop
  have hQpres :
      (Prog.loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).exec S₁ sQ = [] := by
    calc
      (Prog.loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).exec S₁ sQ = S₁ sQ :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (Prog.loop sQMSB (stripQuotientDigit true)
            (stripQuotientDigit false)) S₁ sQ (by decide)
      _ = [] := hS₁Q
  change
    (Prog.loop sQMSB (stripQuotientDigit true)
      (stripQuotientDigit false)).exec S₁ sQ = []
      ∧ (Prog.loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).exec S₁ sQMSB = []
      ∧ (Prog.loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).exec S₁ sSEEN =
          highBandBinaryFlagStack (q.reverse.any id)
      ∧ (Prog.loop sQMSB (stripQuotientDigit true)
        (stripQuotientDigit false)).exec S₁ sOUT =
          highBandStripAux false q.reverse []
  refine ⟨hQpres, hloop.1, hloop.2.1, hloop.2.2⟩



/-- The fixed-width representation of zero is the all-false word. -/
theorem highBandBinaryBitsW_zero (w : ℕ) :
    highBandBinaryBitsW w 0 = List.replicate w false := by
  induction w with
  | zero => rfl
  | succ w ih =>
      simp [highBandBinaryBitsW, ih, List.replicate_succ]

/-- Exact execution of the complete long-division phase. The controller
stack sW supplies the width; binaryLongDivision copies it to sCNT,
initializes a zero remainder of that width, executes the quotient stream,
and restores the dividend from sNT to sNR. -/
theorem highBandBinaryQuotient_binaryLongDivision_exec
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hw : 1 ≤ w) (hd : 0 < d)
    (hdbound : d ≤ 2 ^ (w - 1))
    (hmarks : marks.length = w)
    (hW : S sW = marks)
    (hNR : S sNR = bits)
    (hD : S sD = highBandBinaryBitsW w d)
    (hR : S sR = [])
    (hCNT : S sCNT = [])
    (hTMP : S sTMP = [])
    (hNT : S sNT = [])
    (hPREV : S sPREV = [])
    (hBOR : S sBOR = [])
    (hDT : S sDT = [])
    (hS : S sS = [])
    (hX : S sX = [])
    (hQ : S sQ = []) :
    let T := binaryLongDivision.exec S
    T sNR = bits
      ∧ T sR =
          highBandBinaryBitsW w (highBandBinaryDivStream d 0 bits).2
      ∧ T sD = highBandBinaryBitsW w d
      ∧ T sQ = (highBandBinaryDivStream d 0 bits).1.reverse
      ∧ T sW = marks
      ∧ T sCNT = []
      ∧ T sTMP = []
      ∧ T sNT = []
      ∧ T sPREV = []
      ∧ T sBOR = []
      ∧ T sDT = []
      ∧ T sS = []
      ∧ T sX = [] := by
  let S₁ : Stacks := (copy sW sCNT sTMP).exec S
  have hcopy :=
    highBandBinaryQuotient_copy_exec
      sW sCNT sTMP S (by decide) (by decide) (by decide) hTMP
  have hS₁eq :
      S₁ =
        Function.update
          (Function.update
            (Function.update S sW (S sW))
            sCNT (S sW ++ S sCNT))
          sTMP [] := by
    simpa [S₁] using hcopy
  have h1W : S₁ sW = marks := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sTMP, (show S 0 = _ from hW)]
  have h1NR : S₁ sNR = bits := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 2 = _ from hNR)]
  have h1D : S₁ sD = highBandBinaryBitsW w d := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 3 = _ from hD)]
  have h1R : S₁ sR = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 4 = _ from hR)]
  have h1CNT : S₁ sCNT = marks := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sTMP, (show S 0 = _ from hW), (show S 1 = _ from hCNT)]
  have h1TMP : S₁ sTMP = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sTMP]
  have h1NT : S₁ sNT = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 5 = _ from hNT)]
  have h1PREV : S₁ sPREV = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 6 = _ from hPREV)]
  have h1BOR : S₁ sBOR = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 7 = _ from hBOR)]
  have h1DT : S₁ sDT = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 10 = _ from hDT)]
  have h1S : S₁ sS = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 8 = _ from hS)]
  have h1X : S₁ sX = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 9 = _ from hX)]
  have h1Q : S₁ sQ = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S 12 = _ from hQ)]

  let S₂ : Stacks :=
    (Prog.loop sCNT (Prog.push sR false) (Prog.push sR false)).exec S₁
  have hfill :=
    highBandBinaryQuotient_zeroFill_exec sCNT sR (by decide)
      marks S₁ h1CNT
  have hS₂eq :
      S₂ = Function.update (Function.update S₁ sCNT [])
        sR (List.replicate marks.length false ++ S₁ sR) := by
    simpa [S₂] using hfill
  have h2R : S₂ sR = highBandBinaryBitsW w 0 := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 4 = _ from h1R), hmarks,
      highBandBinaryBitsW_zero]
  have h2CNT : S₂ sCNT = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN]
  have h2NR : S₂ sNR = bits := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 2 = _ from h1NR)]
  have h2D : S₂ sD = highBandBinaryBitsW w d := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 3 = _ from h1D)]
  have h2W : S₂ sW = marks := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 0 = _ from h1W)]
  have h2TMP : S₂ sTMP = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 11 = _ from h1TMP)]
  have h2NT : S₂ sNT = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 5 = _ from h1NT)]
  have h2PREV : S₂ sPREV = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 6 = _ from h1PREV)]
  have h2BOR : S₂ sBOR = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 7 = _ from h1BOR)]
  have h2DT : S₂ sDT = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 10 = _ from h1DT)]
  have h2S : S₂ sS = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 8 = _ from h1S)]
  have h2X : S₂ sX = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 9 = _ from h1X)]
  have h2Q : S₂ sQ = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₁ 12 = _ from h1Q)]

  let S₃ : Stacks :=
    (Prog.loop sNR
      (seq (push sNT true) (divstepWithQuotient true))
      (seq (push sNT false) (divstepWithQuotient false))).exec S₂
  have hstream :=
    highBandBinaryQuotient_exec_stream
      w d hw hd hdbound bits 0 S₂ []
      (by omega) h2NR h2R h2D h2PREV h2BOR h2DT h2S h2X h2Q
  dsimp only at hstream
  have h3NR : S₃ sNR = [] := hstream.1
  have h3R :
      S₃ sR =
        highBandBinaryBitsW w (highBandBinaryDivStream d 0 bits).2 :=
    hstream.2.1
  have h3D : S₃ sD = highBandBinaryBitsW w d := hstream.2.2.1
  have h3Q :
      S₃ sQ = (highBandBinaryDivStream d 0 bits).1.reverse := by
    simpa using hstream.2.2.2.1
  have h3NT : S₃ sNT = bits.reverse := by
    have h' : S₃ sNT = bits.reverse ++ S₂ sNT := hstream.2.2.2.2.1
    rw [h', h2NT, List.append_nil]
  have h3PREV : S₃ sPREV = [] := hstream.2.2.2.2.2.1
  have h3BOR : S₃ sBOR = [] := hstream.2.2.2.2.2.2.1
  have h3DT : S₃ sDT = [] := hstream.2.2.2.2.2.2.2.1
  have h3S : S₃ sS = [] := hstream.2.2.2.2.2.2.2.2.1
  have h3X : S₃ sX = [] := hstream.2.2.2.2.2.2.2.2.2
  have h3W : S₃ sW = marks := by
    calc
      S₃ sW = S₂ sW :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (Prog.loop sNR
            (seq (push sNT true) (divstepWithQuotient true))
            (seq (push sNT false) (divstepWithQuotient false)))
          S₂ sW (by decide)
      _ = marks := h2W
  have h3CNT : S₃ sCNT = [] := by
    calc
      S₃ sCNT = S₂ sCNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (Prog.loop sNR
            (seq (push sNT true) (divstepWithQuotient true))
            (seq (push sNT false) (divstepWithQuotient false)))
          S₂ sCNT (by decide)
      _ = [] := h2CNT
  have h3TMP : S₃ sTMP = [] := by
    calc
      S₃ sTMP = S₂ sTMP :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (Prog.loop sNR
            (seq (push sNT true) (divstepWithQuotient true))
            (seq (push sNT false) (divstepWithQuotient false)))
          S₂ sTMP (by decide)
      _ = [] := h2TMP

  let S₄ : Stacks := (move sNT sNR).exec S₃
  have hmove :=
    highBandBinaryQuotient_move_exec sNT sNR (by decide) S₃
  have hS₄eq :
      S₄ = Function.update (Function.update S₃ sNT [])
        sNR ((S₃ sNT).reverse ++ S₃ sNR) := by
    simpa [S₄] using hmove
  have h4NR : S₄ sNR = bits := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 5 = _ from h3NT), (show S₃ 2 = _ from h3NR)]
  have h4NT : S₄ sNT = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN]
  have h4R : S₄ sR =
      highBandBinaryBitsW w (highBandBinaryDivStream d 0 bits).2 := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 4 = _ from h3R)]
  have h4D : S₄ sD = highBandBinaryBitsW w d := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 3 = _ from h3D)]
  have h4Q :
      S₄ sQ = (highBandBinaryDivStream d 0 bits).1.reverse := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 12 = _ from h3Q)]
  have h4W : S₄ sW = marks := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 0 = _ from h3W)]
  have h4CNT : S₄ sCNT = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 1 = _ from h3CNT)]
  have h4TMP : S₄ sTMP = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 11 = _ from h3TMP)]
  have h4PREV : S₄ sPREV = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 6 = _ from h3PREV)]
  have h4BOR : S₄ sBOR = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 7 = _ from h3BOR)]
  have h4DT : S₄ sDT = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 10 = _ from h3DT)]
  have h4S : S₄ sS = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 8 = _ from h3S)]
  have h4X : S₄ sX = [] := by
    rw [hS₄eq]
    simp [Function.update_apply, sW, sCNT, sNR, sD, sR, sNT, sPREV, sBOR, sS, sX, sDT, sTMP, sQ, sQMSB, sOUT, sSEEN, (show S₃ 9 = _ from h3X)]

  change
    S₄ sNR = bits
      ∧ S₄ sR =
          highBandBinaryBitsW w (highBandBinaryDivStream d 0 bits).2
      ∧ S₄ sD = highBandBinaryBitsW w d
      ∧ S₄ sQ = (highBandBinaryDivStream d 0 bits).1.reverse
      ∧ S₄ sW = marks
      ∧ S₄ sCNT = []
      ∧ S₄ sTMP = []
      ∧ S₄ sNT = []
      ∧ S₄ sPREV = []
      ∧ S₄ sBOR = []
      ∧ S₄ sDT = []
      ∧ S₄ sS = []
      ∧ S₄ sX = []
  exact ⟨h4NR, h4R, h4D, h4Q, h4W, h4CNT, h4TMP, h4NT,
    h4PREV, h4BOR, h4DT, h4S, h4X⟩

end HighBandBinaryQuotientExec
end ThreeTen
end DirichletDivisor
