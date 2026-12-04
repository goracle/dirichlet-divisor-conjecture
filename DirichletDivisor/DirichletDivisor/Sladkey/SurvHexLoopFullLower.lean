import DirichletDivisor.Sladkey.SurvHexLoopConcrete

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The lower bound from the canonical initial segment extends to the complete
contiguous set of roots emitted by the modeled top-level loop.  The extension
uses only nonnegativity of each recursive run's work.

This theorem is deliberately a lower-bound statement: the two-sided estimate
in `sladkey_total_theta_root_surv_hex_loop_concrete` has an upper bound only
for the initial segment, not for every root emitted by the loop.
-/
theorem sladkey_total_theta_root_surv_hex_loop_full_lower
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) * t * Real.log n ≤
      ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
  have ht : 0 < t := by linarith
  obtain ⟨_, _, hXt2, hXsmall⟩ :=
    rootLoopCanonicalX_spec t htLarge
  have hXR : rootLoopCanonicalX t ≤
      rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScale n (rootLoopCanonicalX t) t
      hn ht hXt2 hXsmall
  have hsubset :
      Finset.Icc 1 (rootLoopCanonicalX t) ⊆
        Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)) := by
    intro s hs
    rw [Finset.mem_Icc] at hs ⊢
    exact ⟨hs.1, hs.2.trans hXR⟩
  have hsum :
      (∑ s ∈ Finset.Icc 1 (rootLoopCanonicalX t),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) := by
    apply Finset.sum_le_sum_of_subset_of_nonneg hsubset
    intro s hs hnot
    exact Nat.cast_nonneg _
  have hprefix :=
    (sladkey_total_theta_root_surv_hex_loop_concrete n t hn htLarge).1
  exact le_trans hprefix hsum

/-- The canonical prefix is indeed contained in the actual modeled root range. -/
theorem rootLoopCanonicalX_subset_fullRoots
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t) :
    Finset.Icc 1 (rootLoopCanonicalX t) ⊆
      Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)) := by
  have ht : 0 < t := by linarith
  obtain ⟨_, _, hXt2, hXsmall⟩ := rootLoopCanonicalX_spec t htLarge
  have hXR : rootLoopCanonicalX t ≤
      rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScale n (rootLoopCanonicalX t) t
      hn ht hXt2 hXsmall
  intro s hs
  rw [Finset.mem_Icc] at hs ⊢
  exact ⟨hs.1, hs.2.trans hXR⟩

end Sladkey
end DirichletDivisor
