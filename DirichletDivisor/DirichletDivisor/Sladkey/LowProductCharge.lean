import DirichletDivisor.Sladkey.LowProductCutoff
import DirichletDivisor.Sladkey.Tree
import DirichletDivisor.Sladkey.Count

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The part of a finite source-leaf set whose Farey smaller product is at
most the cutoff P. -/
def lowProductFallbackSet
    (P : ℕ) (S : Finset (ℕ × List Bool)) : Finset (ℕ × List Bool) :=
  S.filter (fun x => (nodeF x).m ≤ P)

/-- Restricting a finite set of actual source-tree leaves to the low-product
region preserves the prefix-antichain property. -/
theorem lowProductFallbackSet_antiCh
    (n C : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool)) (P : ℕ)
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode n C (root x.1) x.2 = some M ∧
        step n C M = .leaf (.fallback r) w) :
    AntiCh (lowProductFallbackSet P S) := by
  have hLeaf : ∀ x ∈ S, ∃ M k w,
      pathNode n C (root x.1) x.2 = some M ∧ step n C M = .leaf k w := by
    intro x hx
    obtain ⟨M, r, w, hM, hstep⟩ := hLeaves x hx
    exact ⟨M, .fallback r, w, hM, hstep⟩
  have hAnti : AntiCh S := antiCh_of_leaves n C root S hLeaf
  intro x hx y hy hxy hpre
  exact hAnti x (Finset.mem_filter.mp hx).1
    y (Finset.mem_filter.mp hy).1 hxy hpre

/--
When the source family has the canonical Farey root at each index, the
low-product filter can equivalently be stated using the Farey pair of the
actual node reached by the recursion path.
-/
theorem lowProductFallbackSet_actualCutoff
    (n C P : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool))
    (hroot : ∀ s, (root s).F = rootS s)
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode n C (root x.1) x.2 = some M ∧
        step n C M = .leaf (.fallback r) w) :
    lowProductFallbackSet P S =
      S.filter (fun x =>
        ∃ M, pathNode n C (root x.1) x.2 = some M ∧ M.F.m ≤ P) := by
  classical
  ext x
  simp only [lowProductFallbackSet, Finset.mem_filter]
  constructor
  · rintro ⟨hx, hm⟩
    obtain ⟨M, r, w, hM, _⟩ := hLeaves x hx
    refine ⟨hx, M, hM, ?_⟩
    have hF := pathNode_nodeF n C root hroot x M hM
    rw [← hF] at hm
    exact hm
  · rintro ⟨hx, M, hM, hm⟩
    refine ⟨hx, ?_⟩
    have hF := pathNode_nodeF n C root hroot x M hM
    rw [← hF]
    exact hm

/--
The low-product fallback frontier has the reciprocal-square-root envelope
of the Farey divisor-pair set:
  sum_{x in S, m(nodeF x) <= P} 1/sqrt(m(nodeF x))
    <= 4 sqrt(P) (1 + log(P)/2).

The only tree hypothesis is that S consists of genuine fallback leaves.
The two factors of two are respectively the left/right spine slot and the
standard divisor-pair sum.  This is the exact weight needed by the
branch-spine length charge; it is not by itself a bound for the number of
branch nodes.
-/
theorem lowProductFallback_reciprocalSqrt_bound
    (n C : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool)) (P : ℕ)
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode n C (root x.1) x.2 = some M ∧
        step n C M = .leaf (.fallback r) w)
    (hs : ∀ x ∈ S, 1 ≤ x.1)
    (hP : 1 ≤ P) :
    (∑ x ∈ lowProductFallbackSet P S,
      (1 : ℝ) / Real.sqrt ((nodeF x).m : ℝ)) ≤
      4 * Real.sqrt (P : ℝ) * (1 + Real.log P / 2) := by
  classical
  let Sₚ : Finset (ℕ × List Bool) := lowProductFallbackSet P S
  let σ : (ℕ × List Bool) → (Σ _ : ℕ, ℕ) × Bool :=
    fun x => spineIdx (nodeF x)
  have hAnti : AntiCh Sₚ := by
    exact lowProductFallbackSet_antiCh n C root S P hLeaves
  have hInj : Set.InjOn σ (Sₚ : Set (ℕ × List Bool)) := by
    have h := spineIdx_injOn hAnti
    simpa [σ] using h
  have hImage :
      Sₚ.image σ ⊆ pairs P ×ˢ (Finset.univ : Finset Bool) := by
    intro y hy
    rcases Finset.mem_image.mp hy with ⟨x, hx, rfl⟩
    have hx' : x ∈ S := (Finset.mem_filter.mp hx).1
    have hm : (nodeF x).m ≤ P := (Finset.mem_filter.mp hx).2
    have hidx := spineIdx_mem x (hs x hx') P hm
    exact Finset.mem_product.mpr ⟨hidx, Finset.mem_univ _⟩
  have hSumImage :
      (∑ x ∈ Sₚ, (1 : ℝ) / Real.sqrt ((nodeF x).m : ℝ)) =
        ∑ y ∈ Sₚ.image σ,
          (1 : ℝ) / Real.sqrt ((y.1.2 : ℝ) * (y.1.1 : ℝ)) := by
    calc
      (∑ x ∈ Sₚ, (1 : ℝ) / Real.sqrt ((nodeF x).m : ℝ)) =
          ∑ x ∈ Sₚ,
            (1 : ℝ) / Real.sqrt (((σ x).1.2 : ℝ) * ((σ x).1.1 : ℝ)) := by
              apply Finset.sum_congr rfl
              intro x hx
              have hmNat := spineIdx_m (nodeF x)
              have hmCast :
                  ((nodeF x).m : ℝ) =
                    ((spineIdx (nodeF x)).1.2 : ℝ) *
                      ((spineIdx (nodeF x)).1.1 : ℝ) := by
                exact_mod_cast hmNat.symm
              simpa [σ] using
                (congrArg (fun z : ℝ => (1 : ℝ) / Real.sqrt z) hmCast)
      _ = ∑ y ∈ Sₚ.image σ,
            (1 : ℝ) / Real.sqrt ((y.1.2 : ℝ) * (y.1.1 : ℝ)) := by
              symm
              exact Finset.sum_image
                (f := fun y : (Σ _ : ℕ, ℕ) × Bool =>
                  (1 : ℝ) / Real.sqrt ((y.1.2 : ℝ) * (y.1.1 : ℝ)))
                (s := Sₚ) (g := σ) hInj
  let g : (Σ _ : ℕ, ℕ) → ℝ :=
    fun x => (1 : ℝ) / Real.sqrt ((x.2 : ℝ) * (x.1 : ℝ))
  have hImageSum :
      (∑ y ∈ Sₚ.image σ,
        (1 : ℝ) / Real.sqrt ((y.1.2 : ℝ) * (y.1.1 : ℝ))) ≤
        ∑ y ∈ pairs P ×ˢ (Finset.univ : Finset Bool), g y.1 := by
    calc
      (∑ y ∈ Sₚ.image σ,
        (1 : ℝ) / Real.sqrt ((y.1.2 : ℝ) * (y.1.1 : ℝ))) =
          ∑ y ∈ Sₚ.image σ, g y.1 := by
            apply Finset.sum_congr rfl
            intro y hy
            rfl
      _ ≤ ∑ y ∈ pairs P ×ˢ (Finset.univ : Finset Bool), g y.1 := by
            apply Finset.sum_le_sum_of_subset_of_nonneg hImage
            intro y hy hnot
            positivity
  have hBoolSum :
      (∑ y ∈ pairs P ×ˢ (Finset.univ : Finset Bool), g y.1) =
        2 * ∑ x ∈ pairs P, g x := by
    rw [Finset.sum_product, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    show ∑ _y : Bool, g x = 2 * g x
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_bool, nsmul_eq_mul]
    norm_num
  have hPairs := sum_pairs_inv_sqrt_le P hP
  have hscale : 2 * (∑ x ∈ pairs P, g x) ≤
      4 * Real.sqrt (P : ℝ) * (1 + Real.log P / 2) := by
    dsimp [g]
    linarith
  calc
    (∑ x ∈ lowProductFallbackSet P S,
      (1 : ℝ) / Real.sqrt ((nodeF x).m : ℝ))
        = ∑ x ∈ Sₚ, (1 : ℝ) / Real.sqrt ((nodeF x).m : ℝ) := by
            rfl
    _ = ∑ y ∈ Sₚ.image σ,
          (1 : ℝ) / Real.sqrt ((y.1.2 : ℝ) * (y.1.1 : ℝ)) := hSumImage
    _ ≤ ∑ y ∈ pairs P ×ˢ (Finset.univ : Finset Bool), g y.1 := hImageSum
    _ = 2 * ∑ x ∈ pairs P, g x := hBoolSum
    _ ≤ 4 * Real.sqrt (P : ℝ) * (1 + Real.log P / 2) := hscale


/--
Abstract branch-spine charge at the N^(4/15) scale.  If each low
fallback endpoint is charged for at most sqrt(t)/sqrt(m(F)) branch
nodes, then the total number of charged branch nodes is bounded by
4 sqrt(t P) (1 + log(P)/2).  The analytic source of the per-spine
length estimate remains the explicit hypothesis hLength; this lemma
performs the exact finite-frontier summation.
-/
theorem lowProductFallback_spineLength_charge
    (n C : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool)) (P : ℕ)
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode n C (root x.1) x.2 = some M ∧
        step n C M = .leaf (.fallback r) w)
    (hs : ∀ x ∈ S, 1 ≤ x.1) (hP : 1 ≤ P)
    (t : ℝ) (ht : 0 ≤ t)
    (length : (ℕ × List Bool) → ℕ)
    (hLength : ∀ x ∈ lowProductFallbackSet P S,
      (length x : ℝ) ≤
        Real.sqrt t / Real.sqrt ((nodeF x).m : ℝ)) :
    (∑ x ∈ lowProductFallbackSet P S, (length x : ℝ)) ≤
      4 * Real.sqrt t * Real.sqrt (P : ℝ) *
        (1 + Real.log P / 2) := by
  classical
  let Sₚ := lowProductFallbackSet P S
  have hRecip := lowProductFallback_reciprocalSqrt_bound
    n C root S P hLeaves hs hP
  have hsum :
      (∑ x ∈ Sₚ, (length x : ℝ)) ≤
        ∑ x ∈ Sₚ, Real.sqrt t *
          (1 / Real.sqrt ((nodeF x).m : ℝ)) := by
    apply Finset.sum_le_sum
    intro x hx
    have hxLength := hLength x hx
    have hEq :
        Real.sqrt t / Real.sqrt ((nodeF x).m : ℝ) =
          Real.sqrt t * (1 / Real.sqrt ((nodeF x).m : ℝ)) := by
      ring
    rw [hEq] at hxLength
    exact hxLength
  have hfactor :
      (∑ x ∈ Sₚ, Real.sqrt t *
        (1 / Real.sqrt ((nodeF x).m : ℝ))) =
        Real.sqrt t *
          (∑ x ∈ Sₚ, 1 / Real.sqrt ((nodeF x).m : ℝ)) := by
    rw [← Finset.mul_sum]
  have hscale :
      Real.sqrt t *
        (∑ x ∈ Sₚ, 1 / Real.sqrt ((nodeF x).m : ℝ)) ≤
        4 * Real.sqrt t * Real.sqrt (P : ℝ) *
          (1 + Real.log P / 2) := by
    calc
      Real.sqrt t *
          (∑ x ∈ Sₚ, 1 / Real.sqrt ((nodeF x).m : ℝ))
          ≤ Real.sqrt t *
            (4 * Real.sqrt (P : ℝ) * (1 + Real.log P / 2)) :=
              mul_le_mul_of_nonneg_left hRecip (Real.sqrt_nonneg t)
      _ = 4 * Real.sqrt t * Real.sqrt (P : ℝ) *
            (1 + Real.log P / 2) := by ring
  calc
    (∑ x ∈ lowProductFallbackSet P S, (length x : ℝ)) =
        ∑ x ∈ Sₚ, (length x : ℝ) := by rfl
    _ ≤ ∑ x ∈ Sₚ, Real.sqrt t *
          (1 / Real.sqrt ((nodeF x).m : ℝ)) := hsum
    _ = Real.sqrt t *
          (∑ x ∈ Sₚ, 1 / Real.sqrt ((nodeF x).m : ℝ)) := hfactor
    _ ≤ 4 * Real.sqrt t * Real.sqrt (P : ℝ) *
          (1 + Real.log P / 2) := hscale

end Sladkey
end DirichletDivisor
