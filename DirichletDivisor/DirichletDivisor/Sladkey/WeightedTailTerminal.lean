import DirichletDivisor.Sladkey.WeightedTopRunBridgeWide
import DirichletDivisor.Sladkey.WeightedTailCorners

set_option linter.style.whitespace false

/-!
# WP2: tail certificates needing corner facts only at terminal steps

`rootLoop_tail_weightedRunCertificate_of_outsideCorners` asks for both post-strip
corner exclusions unconditionally. Numerically those exclusions FAIL on many emitted
tail roots, but every failing root is an `.empty` step, for which the certificate needs
no corner data. This file weakens the inputs accordingly: each corner fact is assumed
only when `step n 10 N` is a terminal leaf.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Tail-root certificate; corner exclusions are required only at terminal steps. -/
theorem rootLoop_tail_weightedRunCertificate_of_terminalCorners
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1)
    (hw : 0 < rootLoopW n s) (hh : 0 < rootLoopH n s)
    (hVOutside :
      (∃ k, step n 10 (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .leaf .terminal k) →
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).w ≤ 10 →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H 1
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).h)
    (hUOutside :
      (∃ k, step n 10 (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .leaf .terminal k) →
      10 <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).w →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).w 1) :
    WeightedRunCertificate n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hn16 : 16 ≤ n := by
    have hcube : (132 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht132 3
    have hnR : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hcube]
    exact_mod_cast hnR
  have hspan := rootLoop_span_le_20_of_emitted_tail11
    n s t hn ht ht132 hs hsR hsTail
  let N : Node := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s)
  have hInv : WeightedRunInvariant n N := by
    exact rootLoop_weightedRunInvariant_of_emitted
      n s hn16 hs hsR hw hh
  have hLeaf := step_empty_or_terminal_of_span_le_20
    n 10 N rfl (by exact hspan)
  obtain ⟨k, hk⟩ : ∃ k, Nat.sqrt n = k + 1 :=
    ⟨Nat.sqrt n - 1, by
      have h1 : 1 ≤ Nat.sqrt n := Nat.le_sqrt.2 (by omega)
      omega⟩
  rw [hk]
  rcases hLeaf with hEmpty | hTerminal
  · exact WeightedRunCertificate.empty hInv hEmpty
  · exact WeightedRunCertificate.terminal hInv hTerminal
      (fun h => hVOutside hTerminal h)
      (fun h => hUOutside hTerminal h)

/-- Exactness for every short-span emitted tail root, with corner inputs needed
only at terminal steps. Zero-dimension roots use the empty-region lemma. -/
theorem rootLoop_tail_weightedRun_eq_regionSpec_of_terminalCorners
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1)
    (hVOutside :
      (∃ k, step n 10 (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .leaf .terminal k) →
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).w ≤ 10 →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H 1
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).h)
    (hUOutside :
      (∃ k, step n 10 (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .leaf .terminal k) →
      10 <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).w →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).w 1) :
    weightedRun n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) =
      Node.weightedRegionSpec n
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) := by
  let N : Node := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s)
  by_cases hw : rootLoopW n s = 0
  · have hN : N.w = 0 := hw
    exact weightedRun_eq_regionSpec_of_emptyDimension
      n 10 (Nat.sqrt n) N (Or.inl hN)
  · by_cases hh : rootLoopH n s = 0
    · have hN : N.h = 0 := hh
      exact weightedRun_eq_regionSpec_of_emptyDimension
        n 10 (Nat.sqrt n) N (Or.inr hN)
    · have hw' : 0 < rootLoopW n s := Nat.pos_of_ne_zero hw
      have hh' : 0 < rootLoopH n s := Nat.pos_of_ne_zero hh
      have hCert :=
        rootLoop_tail_weightedRunCertificate_of_terminalCorners
          n s t hn ht ht132 hs hsR hsTail hw' hh'
          hVOutside hUOutside
      exact weightedRun_eq_regionSpec_of_certificate n 10
        (Nat.sqrt n) N hCert

/-- A terminal step has a non-empty post-strip node. -/
theorem postStrip_pos_of_step_terminal
    (n C : ℕ) (N : Node) (k : ℕ)
    (hstep : step n C N = .leaf .terminal k) :
    0 < (postStrip n N).w ∧ 0 < (postStrip n N).h := by
  unfold step at hstep
  split_ifs at hstep with h0 h1 h2
  all_goals first | (exact absurd hstep (by simp)) | skip
  exact ⟨Nat.pos_of_ne_zero (fun h => h2 (Or.inl h)),
    Nat.pos_of_ne_zero (fun h => h2 (Or.inr h))⟩

end Sladkey
end DirichletDivisor
