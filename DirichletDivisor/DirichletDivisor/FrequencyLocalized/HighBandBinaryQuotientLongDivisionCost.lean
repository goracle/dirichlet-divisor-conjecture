module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientStreamCost
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientExec
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# Source cost of the complete binary long-division phase

This module joins the four actual source-program phases:
copy the width marker into the controller, fill a zero remainder, stream
the dividend through quotient-producing restoring division, and restore
the dividend stack. It turns the per-digit bound into a complete
quadratic-width source-cost estimate.

This is still the structured source-program model. Compiling the routine
into the persistent finite TM2 and charging the compiler/stack-head costs
remain separate obligations.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgram
namespace HighBandBinaryQuotientCost

open Prog
open DirichletDivisor.ThreeTen.HighBandBinaryQuotientExec

/-- Copying a word through an initially empty scratch stack costs at most
five source units per source bit, plus two terminal units. -/
theorem copy_cost_le
    (src dst scratch : ℕ) (S : Stacks)
    (hsrcScratch : src ≠ scratch)
    (hScratch : S scratch = []) :
    (copy src dst scratch).cost S ≤ 5 * (S src).length + 2 := by
  let S₁ : Stacks := (move src scratch).exec S
  have hmove :
      (move src scratch).exec S =
        Function.update (Function.update S src [])
          scratch ((S src).reverse ++ S scratch) :=
    highBandBinaryQuotient_move_exec src scratch hsrcScratch S
  have hS₁scratch : S₁ scratch = (S src).reverse := by
    change (move src scratch).exec S scratch = (S src).reverse
    rw [hmove]
    simp [Function.update_apply, hScratch, hsrcScratch]

  have hpt : ∀ T : Stacks,
      (seq (push src true) (push dst true)).cost T ≤ 2 := by
    intro T
    norm_num [Prog.cost]
  have hpf : ∀ T : Stacks,
      (seq (push src false) (push dst false)).cost T ≤ 2 := by
    intro T
    norm_num [Prog.cost]
  have hloop :
      (loop scratch
        (seq (push src true) (push dst true))
        (seq (push src false) (push dst false))).cost S₁
          ≤ 3 * (S src).length + 1 := by
    have h := Prog.cost_loop_le scratch
      (seq (push src true) (push dst true))
      (seq (push src false) (push dst false)) S₁ 2 hpt hpf
    rw [hS₁scratch, List.length_reverse] at h
    simpa [Nat.mul_comm] using h
  have hcost :
      (copy src dst scratch).cost S =
        (move src scratch).cost S +
          (loop scratch
            (seq (push src true) (push dst true))
            (seq (push src false) (push dst false))).cost S₁ := by
    rfl
  rw [hcost]
  have hmoveCost := move_cost_le src scratch S
  calc
    (move src scratch).cost S +
        (loop scratch
          (seq (push src true) (push dst true))
          (seq (push src false) (push dst false))).cost S₁
        ≤ (2 * (S src).length + 1) +
            (3 * (S src).length + 1) :=
          Nat.add_le_add hmoveCost hloop
    _ = 5 * (S src).length + 2 := by omega

/-- The zero-fill loop costs at most two units per controller bit and one
terminal unit. -/
theorem zeroFill_cost_le (S : Stacks) (w : ℕ)
    (hCNT : (S sCNT).length = w) :
    (loop sCNT (push sR false) (push sR false)).cost S
      ≤ 2 * w + 1 := by
  have h := Prog.cost_loop_le sCNT
    (push sR false) (push sR false) S 1
    (by intro T; rfl)
    (by intro T; rfl)
  rw [hCNT] at h
  simpa [Nat.mul_comm] using h

/-- Full binary long division, including width-copy setup, zero-remainder
initialization, all quotient-producing digits, and dividend restoration,
costs at most n * (14*w + 14) + 7*w + 5 source units for an n-bit dividend. -/
theorem binaryLongDivision_cost_le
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
    binaryLongDivision.cost S
      ≤ bits.length * (14 * w + 14) + 7 * w + 5 := by
  let S₁ : Stacks := (copy sW sCNT sTMP).exec S
  let fillProgram : Prog := loop sCNT (push sR false) (push sR false)
  let S₂ : Stacks := fillProgram.exec S₁
  let streamProgram : Prog :=
    loop sNR
      (seq (push sNT true) (divstepWithQuotient true))
      (seq (push sNT false) (divstepWithQuotient false))
  let S₃ : Stacks := streamProgram.exec S₂

  have hcopyExec :=
    highBandBinaryQuotient_copy_exec
      sW sCNT sTMP S (by decide) (by decide) (by decide) hTMP
  have hS₁eq :
      S₁ =
        Function.update
          (Function.update
            (Function.update S sW (S sW))
            sCNT (S sW ++ S sCNT))
          sTMP [] := by
    simpa [S₁] using hcopyExec

  have h1W : S₁ sW = marks := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sTMP, hW]
  have h1CNT : S₁ sCNT = marks := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sTMP, hW, hCNT]
  have h1TMP : S₁ sTMP = [] := by
    rw [hS₁eq]
    simp [Function.update_apply, sW, sCNT, sTMP]

  have h1NR : S₁ sNR = bits := by
    calc
      S₁ sNR = S sNR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sNR (by decide)
      _ = bits := hNR
  have h1D : S₁ sD = highBandBinaryBitsW w d := by
    calc
      S₁ sD = S sD :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sD (by decide)
      _ = highBandBinaryBitsW w d := hD
  have h1R : S₁ sR = [] := by
    calc
      S₁ sR = S sR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sR (by decide)
      _ = [] := hR
  have h1NT : S₁ sNT = [] := by
    calc
      S₁ sNT = S sNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sNT (by decide)
      _ = [] := hNT
  have h1PREV : S₁ sPREV = [] := by
    calc
      S₁ sPREV = S sPREV :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sPREV (by decide)
      _ = [] := hPREV
  have h1BOR : S₁ sBOR = [] := by
    calc
      S₁ sBOR = S sBOR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sBOR (by decide)
      _ = [] := hBOR
  have h1DT : S₁ sDT = [] := by
    calc
      S₁ sDT = S sDT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sDT (by decide)
      _ = [] := hDT
  have h1S : S₁ sS = [] := by
    calc
      S₁ sS = S sS :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sS (by decide)
      _ = [] := hS
  have h1X : S₁ sX = [] := by
    calc
      S₁ sX = S sX :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sX (by decide)
      _ = [] := hX
  have h1Q : S₁ sQ = [] := by
    calc
      S₁ sQ = S sQ :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          (copy sW sCNT sTMP) S sQ (by decide)
      _ = [] := hQ

  have hcopyCost :
      (copy sW sCNT sTMP).cost S ≤ 5 * w + 2 := by
    have h := copy_cost_le sW sCNT sTMP S (by decide) hTMP
    rw [hW, hmarks] at h
    exact h

  have hfillExec :=
    highBandBinaryQuotient_zeroFill_exec
      sCNT sR (by decide) marks S₁ h1CNT
  have hS₂eq :
      S₂ =
        Function.update (Function.update S₁ sCNT [])
          sR (List.replicate marks.length false ++ S₁ sR) := by
    simpa [S₂, fillProgram] using hfillExec
  have h2R : S₂ sR = highBandBinaryBitsW w 0 := by
    rw [hS₂eq, highBandBinaryBitsW_zero]
    simp [Function.update_apply, sW, sCNT, sR, h1R, hmarks]
  have h2CNT : S₂ sCNT = [] := by
    rw [hS₂eq]
    simp [Function.update_apply, sCNT, sR]

  have h2NR : S₂ sNR = bits := by
    calc
      S₂ sNR = S₁ sNR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sNR (by decide)
      _ = bits := h1NR
  have h2D : S₂ sD = highBandBinaryBitsW w d := by
    calc
      S₂ sD = S₁ sD :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sD (by decide)
      _ = highBandBinaryBitsW w d := h1D
  have h2NT : S₂ sNT = [] := by
    calc
      S₂ sNT = S₁ sNT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sNT (by decide)
      _ = [] := h1NT
  have h2PREV : S₂ sPREV = [] := by
    calc
      S₂ sPREV = S₁ sPREV :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sPREV (by decide)
      _ = [] := h1PREV
  have h2BOR : S₂ sBOR = [] := by
    calc
      S₂ sBOR = S₁ sBOR :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sBOR (by decide)
      _ = [] := h1BOR
  have h2DT : S₂ sDT = [] := by
    calc
      S₂ sDT = S₁ sDT :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sDT (by decide)
      _ = [] := h1DT
  have h2S : S₂ sS = [] := by
    calc
      S₂ sS = S₁ sS :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sS (by decide)
      _ = [] := h1S
  have h2X : S₂ sX = [] := by
    calc
      S₂ sX = S₁ sX :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sX (by decide)
      _ = [] := h1X
  have h2Q : S₂ sQ = [] := by
    calc
      S₂ sQ = S₁ sQ :=
        highBandBinaryQuotient_exec_preserves_of_uses_false
          fillProgram S₁ sQ (by decide)
      _ = [] := h1Q

  have hfillCost :
      fillProgram.cost S₁ ≤ 2 * w + 1 :=
    zeroFill_cost_le S₁ w (by rw [h1CNT, hmarks])

  have hstreamCost :
      streamProgram.cost S₂
        ≤ bits.length * (14 * w + 12) + 1 := by
    simpa [streamProgram] using
      highBandBinaryQuotient_stream_cost_le
        w d hw hd hdbound bits 0 S₂ []
        (by omega) h2NR h2R h2D h2PREV h2BOR h2DT h2S h2X h2Q

  have hstreamExec :=
    highBandBinaryQuotient_exec_stream
      w d hw hd hdbound bits 0 S₂ []
      (by omega) h2NR h2R h2D h2PREV h2BOR h2DT h2S h2X h2Q
  have h3NTfull :
      S₃ sNT = bits.reverse ++ S₂ sNT := by
    simpa [S₃, streamProgram] using hstreamExec.2.2.2.2.1
  have h3NT : S₃ sNT = bits.reverse := by
    rw [h3NTfull, h2NT, List.append_nil]
  have h3NTlen : (S₃ sNT).length = bits.length := by
    rw [h3NT, List.length_reverse]

  have hmoveCost :
      (move sNT sNR).cost S₃ ≤ 2 * bits.length + 1 := by
    have h := move_cost_le sNT sNR S₃
    rw [h3NTlen] at h
    exact h

  have hcost :
      binaryLongDivision.cost S =
        (copy sW sCNT sTMP).cost S +
          (fillProgram.cost S₁ +
            (streamProgram.cost S₂ + (move sNT sNR).cost S₃)) := by
    rfl
  rw [hcost]
  calc
    (copy sW sCNT sTMP).cost S +
        (fillProgram.cost S₁ +
          (streamProgram.cost S₂ + (move sNT sNR).cost S₃))
        ≤ (5 * w + 2) +
            ((2 * w + 1) +
              ((bits.length * (14 * w + 12) + 1) +
                (2 * bits.length + 1))) :=
          Nat.add_le_add hcopyCost
            (Nat.add_le_add hfillCost
              (Nat.add_le_add hstreamCost hmoveCost))
    _ = bits.length * (14 * w + 14) + 7 * w + 5 := by
      ring

end HighBandBinaryQuotientCost
end HighBandBinaryQuotientProgram
end ThreeTen
end DirichletDivisor
