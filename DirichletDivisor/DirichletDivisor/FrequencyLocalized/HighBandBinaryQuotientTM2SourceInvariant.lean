module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientProgram

@[expose] public section

/-!
# Source-program stack invariants for the TM2 compiler

A loop body that does not mention stack k preserves that stack. This is the
key invariant needed to show that the compiled loop controller consumes
exactly the finite word consumed by Prog.loopExec.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2SourceInvariant

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog

/-- A loop over stack j preserves every distinct stack k when each body
preserves k. -/
theorem loopExec_stack_eq_of_untouched
    {j k : ℕ} (hkj : k ≠ j)
    (f : Bool → Stacks → Stacks)
    (hf : ∀ b S, f b S k = S k)
    (bits : List Bool) (S : Stacks) :
    Prog.loopExec j f bits S k = S k := by
  induction bits generalizing S with
  | nil => rfl
  | cons bit bits ih =>
      change Prog.loopExec j f bits
        (f bit (Function.update S j bits)) k = S k
      rw [ih]
      rw [hf bit (Function.update S j bits)]
      exact Function.update_of_ne hkj _ _

/-- If a source program never mentions stack k, its execution leaves stack k
unchanged. This includes nested reads, sequences, and well-formed or
ill-formed nested loops: the syntactic `uses` checker is sufficient. -/
theorem exec_stack_eq_of_not_uses
    (p : Prog) (k : ℕ) (S : Stacks)
    (h : Prog.uses k p = false) :
    Prog.exec p S k = S k := by
  induction p generalizing S with
  | skip =>
      rfl
  | push i bit =>
      have hki : k ≠ i := by
        intro heq
        subst i
        simp [Prog.uses] at h
      change (Function.update S i (bit :: S i)) k = S k
      exact Function.update_of_ne hki _ _
  | read i pt pf pe ihT ihF ihE =>
      have h' : (i == k) = false ∧
          Prog.uses k pt = false ∧
          Prog.uses k pf = false ∧
          Prog.uses k pe = false := by
        simpa [Prog.uses, Bool.or_eq_false] using h
      rcases h' with ⟨hi, hpt, hpf, hpe⟩
      have hki : k ≠ i := by
        intro heq
        subst i
        simp at hi
      cases hs : S i with
      | nil =>
          calc
            (Prog.exec (.read i pt pf pe) S) k =
                (Prog.exec pe S) k := by simp [Prog.exec, hs]
            _ = S k := ihE S hpe
      | cons bit bits =>
          cases bit with
          | false =>
              calc
                (Prog.exec (.read i pt pf pe) S) k =
                    (Prog.exec pf (Function.update S i bits)) k := by
                      simp [Prog.exec, hs]
                _ = (Function.update S i bits) k := ihF _ hpf
                _ = S k := Function.update_of_ne hki _ _
          | true =>
              calc
                (Prog.exec (.read i pt pf pe) S) k =
                    (Prog.exec pt (Function.update S i bits)) k := by
                      simp [Prog.exec, hs]
                _ = (Function.update S i bits) k := ihT _ hpt
                _ = S k := Function.update_of_ne hki _ _
  | seq p q ihP ihQ =>
      have h' : Prog.uses k p = false ∧ Prog.uses k q = false := by
        simpa [Prog.uses, Bool.or_eq_false] using h
      rcases h' with ⟨hp, hq⟩
      change (Prog.exec q (Prog.exec p S)) k = S k
      rw [ihQ (Prog.exec p S) hq]
      exact ihP S hp
  | loop i pt pf ihT ihF =>
      have h' : (i == k) = false ∧
          Prog.uses k pt = false ∧ Prog.uses k pf = false := by
        simpa [Prog.uses, Bool.or_eq_false] using h
      rcases h' with ⟨hi, hpt, hpf⟩
      have hki : k ≠ i := by
        intro heq
        subst i
        simp at hi
      have hf : ∀ bit T,
          (if bit then Prog.exec pt else Prog.exec pf) T k = T k := by
        intro bit T
        cases bit
        · exact ihF T hpf
        · exact ihT T hpt
      change Prog.loopExec i
        (fun bit T => if bit then Prog.exec pt else Prog.exec pf)
        (S i) S k = S k
      exact loopExec_stack_eq_of_untouched hki _ hf (S i) S

/-- The WF condition on a loop explicitly certifies that neither branch
reads or writes its controller stack. -/
theorem loop_wf_bodies_do_not_use
    (k : ℕ) (pt pf : Prog)
    (h : Prog.WF (.loop k pt pf) = true) :
    Prog.uses k pt = false ∧ Prog.uses k pf = false := by
  have h' := h
  simp [Prog.WF] at h'
  exact ⟨h'.1, h'.2.1⟩

end HighBandBinaryQuotientTM2SourceInvariant
end ThreeTen
end DirichletDivisor
