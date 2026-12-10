import DirichletDivisor.ThreeTen.Arch
import DirichletDivisor.ThreeTen.Hyperbola
import DirichletDivisor.Paired.CellwiseCutoff
import DirichletDivisor.Paired.WeightedRunCut

set_option linter.style.whitespace false

/-!
# The lens split from actual Sladkey runs (I1 made concrete)

The roots are the first top-loop cells on one half of the hyperbola, mirrored
to account for the other half. The loop is stopped at the product-scale
cutoff determined by Y. Everything not evaluated by those root runs is
represented explicitly by rootPiece: the top-loop's direct strips and
terminal tail, with the low rectangle and the two square corrections removed.

The decomposition theorem below is finite-sum algebra. Its only remaining
input is run_eq_nodeWeightSum: the Sladkey survival certificate at every
emitted root, identifying the recursive evaluator with its exact node-region
sum. No lens decomposition equality is postulated.
-/

namespace DirichletDivisor
namespace ThreeTen

open Sladkey

/-- The first-Riesz weight used by the Sladkey top loop at cutoff n. -/
def lensWeight (n : ℕ) (k : ℤ) : ℝ := (n : ℝ) + 1 - k

/-- The weighted square with an arbitrary natural side length. -/
def lensSquare (W : ℤ → ℝ) (Y : ℕ) : ℝ :=
  ∑ x ∈ Finset.Icc 1 Y, ∑ y ∈ Finset.Icc 1 Y, W ((x : ℤ) * (y : ℤ))

/-- The default cube-root starting column of the generic top loop. -/
noncomputable def lensXMin (n : ℕ) : ℕ :=
  min (Sladkey.ceilCubeRoot (2 * n)) (Nat.sqrt n)

/-- Keep only top-loop roots whose smaller Farey product is below the
product cutoff associated with the low rectangle. -/
def lensRootFuel (Lg : ThreeTenBaseLedger) (n : ℕ) : ℕ :=
  n / ((Lg.Y n + 1) ^ 2) - 1

/-- The accumulated top-loop data before replacing root cells by SR runs. -/
noncomputable def lensTopData (Lg : ThreeTenBaseLedger) (n : ℕ) :
    ℝ × List Node :=
  Paired.genTopRootsUpTo (lensWeight n) n (lensXMin n) (lensRootFuel Lg n)

/-- The explicitly evaluated half-region contribution: S1, S2, the top-loop
polygons, and the terminal S3 tail. -/
noncomputable def lensHalfDirect (Lg : ThreeTenBaseLedger) (n : ℕ) : ℝ :=
  Paired.genS1 (lensWeight n) n (lensXMin n) +
    Paired.genS2 (lensWeight n) (lensXMin n) (Nat.sqrt n)
      (n / Nat.sqrt n) +
    (lensTopData Lg n).1

/-- The two mirrored copies of the emitted top-loop root list. -/
noncomputable def lensRootList (Lg : ThreeTenBaseLedger) (n : ℕ) : List Node :=
  (lensTopData Lg n).2 ++ (lensTopData Lg n).2

/--
The sharp correction left after removing the low rectangle from each half.
The large square removes the overlap of the two symmetric half-hyperbolas;
the Y-square restores the overlap of the two low-coordinate strips.
-/
noncomputable def lensRootPiece (Lg : ThreeTenBaseLedger) (n : ℕ) : ℝ :=
  2 * (lensHalfDirect Lg n -
      ThreeTen.partialRieszBox (Lg.Y n) (n + 1) ((n : ℝ) + 1)) -
    Paired.genSquare (lensWeight n) n +
    lensSquare (lensWeight n) (Lg.Y n)

/-- The sharp Hoying sum is the full pair sum with both low-coordinate strips
removed and their square intersection restored, written in Riesz-mean form. -/
private theorem R_succ_eq_cumSum (n : ℕ) :
    R ((n : ℝ) + 1) =
      Paired.cumSum (fun k : ℕ => lensWeight n (k : ℤ)) n := by
  have hRsum :
      R ((n : ℝ) + 1) =
        ∑ k ∈ Finset.Icc 1 n,
          (d k : ℝ) * ((n : ℝ) + 1 - (k : ℝ)) := by
    calc
      R ((n : ℝ) + 1) = (hoyingSum n : ℝ) := R_succ n
      _ = ∑ k ∈ Finset.Icc 1 n,
            (d k : ℝ) * ((n : ℝ) + 1 - (k : ℝ)) := by
          unfold hoyingSum
          simp only [Nat.cast_sum, Nat.cast_mul]
          apply Finset.sum_congr rfl
          intro k hk
          have hkn : k ≤ n := (Finset.mem_Icc.mp hk).2
          rw [Nat.cast_sub (by omega : k ≤ n + 1)]
          push_cast
          ring
  have hpair :=
    sum_d_mul_eq_sum_pairs n (fun k : ℕ => (n : ℝ) + 1 - (k : ℝ))
  calc
    R ((n : ℝ) + 1) =
        ∑ k ∈ Finset.Icc 1 n,
          (d k : ℝ) * ((n : ℝ) + 1 - (k : ℝ)) := hRsum
    _ = Finset.sum
          ((Finset.Icc 1 n ×ˢ Finset.Icc 1 n).filter
            (fun q : ℕ × ℕ => q.1 * q.2 ≤ n))
          (fun p : ℕ × ℕ => (n : ℝ) + 1 - (p.1 * p.2 : ℕ)) := hpair
    _ = Paired.cumSum (fun k : ℕ => lensWeight n (k : ℤ)) n := by
          unfold Paired.cumSum Paired.cumSet
          apply Finset.sum_congr rfl
          intro p hp
          simp [lensWeight]

/-- The Y-square is wholly inside the nonnegative first-Riesz region; hence
its ramp sum is the ordinary product-weighted square. -/
private theorem partialRieszBox_square_eq_genSquare
    (n Y : ℕ) (hY : (Y : ℝ) ^ 2 ≤ (n : ℝ) + 1) :
    ThreeTen.partialRieszBox Y Y ((n : ℝ) + 1) =
      lensSquare (lensWeight n) Y := by
  classical
  unfold ThreeTen.partialRieszBox lensSquare
  rw [Finset.sum_product]
  apply Finset.sum_congr rfl
  intro x hx
  apply Finset.sum_congr rfl
  intro y hy
  have hxY : (x : ℝ) ≤ (Y : ℝ) := by
    exact_mod_cast (Finset.mem_Icc.mp hx).2
  have hyY : (y : ℝ) ≤ (Y : ℝ) := by
    exact_mod_cast (Finset.mem_Icc.mp hy).2
  have hxy : (x : ℝ) * (y : ℝ) ≤ (Y : ℝ) ^ 2 := by
    calc
      (x : ℝ) * (y : ℝ) ≤ (Y : ℝ) * (y : ℝ) :=
        mul_le_mul_of_nonneg_right hxY (by positivity)
      _ ≤ (Y : ℝ) * (Y : ℝ) :=
        mul_le_mul_of_nonneg_left hyY (by positivity)
      _ = (Y : ℝ) ^ 2 := by ring
  have hnonneg : 0 ≤ (n : ℝ) + 1 - (x : ℝ) * (y : ℝ) := by
    linarith
  have hcast : ((x * y : ℕ) : ℝ) = (x : ℝ) * (y : ℝ) := by
    norm_cast
  have hweight :
      lensWeight n ((x : ℤ) * (y : ℤ)) =
        (n : ℝ) + 1 - (x : ℝ) * (y : ℝ) := by
    simp [lensWeight]
  rw [hcast, hweight, max_eq_left hnonneg]

/--
Exact lens identity before the top-loop partition:
Mid = 2 Half - Square(sqrt n) - 2 LowBox(Y) + Square(Y).

The first term is the full pair sum by the divisor-pair identity, and
Hyperbola.hyperbola supplies the low-rectangle inclusion-exclusion.
-/
private theorem midTerm_eq_half_formula
    (n Y : ℕ) (hn : 0 < n)
    (hY : (Y : ℝ) ^ 2 ≤ (n : ℝ) + 1) :
    midTerm ((n : ℝ) + 1) Y =
      (Paired.genHalf (lensWeight n) n +
        Paired.genHalf (lensWeight n) n -
        Paired.genSquare (lensWeight n) n) -
        2 * ThreeTen.partialRieszBox Y (n + 1) ((n : ℝ) + 1) +
        lensSquare (lensWeight n) Y := by
  have hYleR : (Y : ℝ) ≤ (n : ℝ) + 1 := by
    by_contra h
    have hlt : (n : ℝ) + 1 < (Y : ℝ) := lt_of_not_ge h
    have hprod :
        0 < ((Y : ℝ) - ((n : ℝ) + 1)) *
          ((Y : ℝ) + ((n : ℝ) + 1)) := by
      apply mul_pos
      · linarith
      · positivity
    have hm1 : 1 ≤ (n : ℝ) + 1 := by
      have hn0 : (0 : ℝ) ≤ (n : ℝ) := by positivity
      linarith
    nlinarith [hY, hprod, hm1]
  have hYle : Y ≤ n + 1 := by
    exact_mod_cast hYleR
  have hfloor : ⌊((n : ℝ) + 1)⌋₊ = n + 1 := by
    rw [← Nat.cast_one, ← Nat.cast_add]
    exact Nat.floor_natCast _
  have hHyp :=
    ThreeTen.hyperbola ((n : ℝ) + 1) Y (n + 1) hYle
  have hLow :=
    ThreeTen.rect_eq_partialRieszBox ((n : ℝ) + 1) Y (n + 1)
  have hBox :=
    ThreeTen.rect_eq_partialRieszBox ((n : ℝ) + 1) Y Y
  have hFull :=
    ThreeTen.R_eq_rect ((n : ℝ) + 1) (by positivity)
  rw [hfloor] at hFull
  have hMidRect :
      ThreeTen.midTerm ((n : ℝ) + 1) Y =
        ThreeTen.rect ((n : ℝ) + 1) Y (n + 1) Y (n + 1) := by
    unfold ThreeTen.midTerm
    rw [hfloor]
  have hMidR :
      ThreeTen.midTerm ((n : ℝ) + 1) Y =
        R ((n : ℝ) + 1) -
          2 * ThreeTen.partialRieszBox Y (n + 1) ((n : ℝ) + 1) +
          ThreeTen.partialRieszBox Y Y ((n : ℝ) + 1) := by
    have hHyp' := hHyp
    rw [hLow, hBox] at hHyp'
    rw [← hFull] at hHyp'
    rw [← hMidRect] at hHyp'
    linarith
  rw [hMidR, R_succ_eq_cumSum,
    Paired.cumSum_eq_half_add_half_sub_square (lensWeight n) n,
    partialRieszBox_square_eq_genSquare n Y hY]

/-- Split a list sum of pointwise additions. -/
theorem list_sum_map_add_node (l : List Node) (f g : Node → ℝ) :
    (l.map (fun x => f x + g x)).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      ring

/-- Replace a pointwise-equal list summand under a finite list sum. -/
private theorem list_sum_map_congr
    {α β : Type*} [AddCommMonoid β]
    (l : List α) (f g : α → β)
    (h : ∀ a ∈ l, f a = g a) :
    (l.map f).sum = (l.map g).sum := by
  induction l with
  | nil =>
      simp
  | cons a t ih =>
      have ha : f a = g a := h a (by simp)
      have ht : ∀ x ∈ t, f x = g x := by
        intro x hx
        exact h x (by simp [hx])
      simp only [List.map_cons, List.sum_cons]
      rw [ha, ih ht]

/-- A family of Sladkey roots for the lens. The top-loop root list and the
non-root contribution are no longer free data: they are fixed by the exact
half-hyperbola decomposition above. -/
structure LensRoots (Lg : ThreeTenBaseLedger) where
  /-- Terminal threshold of the recursion. -/
  C : ℕ → ℕ
  /-- Smaller-Farey-product cutoff (the P scale). -/
  P : ℕ → ℕ
  /-- Recursion fuel (large enough that no branch runs out). -/
  fuel : ℕ → ℕ
  /--
  The single remaining Sladkey certificate. At every emitted root, the
  actual weighted recursion equals the exact product-weighted node sum.
  This is discharged by weightedRun_eq_regionSpec_of_certificate once the
  survival certificates for the root nodes are available.
  -/
  run_eq_nodeWeightSum :
    ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 →
      ∀ N ∈ (lensTopData Lg n).2,
        ((weightedRun n (C n) (fuel n) N : ℤ) : ℝ) =
          Paired.nodeWeightSum (lensWeight n) n N

namespace LensRoots

variable {Lg : ThreeTenBaseLedger}

/-- The root list, with one copy for each symmetric half. -/
noncomputable def roots (R : LensRoots Lg) (n : ℕ) : List Node :=
  lensRootList Lg n

/-- Directly evaluated contribution left after removing the Y-low rectangle. -/
noncomputable def rootPiece (R : LensRoots Lg) (n : ℕ) : ℝ :=
  lensRootPiece Lg n

variable (R : LensRoots Lg)

/-- Output of the pruned m ≤ P forest (plus the explicit direct part). -/
noncomputable def lowValue (n : ℕ) : ℝ :=
  R.rootPiece n +
    ((R.roots n).map
      (fun N => ((weightedRunLow n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))).sum

/-- Value of the uncut subtrees below the first cut nodes (m(F) > P). -/
noncomputable def cutValue (n : ℕ) : ℝ :=
  ((R.roots n).map
    (fun N => ((weightedCutRun n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))).sum

/-- I1: lens root decomposition, conditional only on the per-root
Sladkey survival certificate. -/
theorem decomposition (n : ℕ) (hn : Lg.N0 ≤ (n : ℝ) + 1) :
    midTerm ((n : ℝ) + 1) (Lg.Y n) =
      (R.rootPiece n : ℝ) +
        ((R.roots n).map
          (fun N => ((weightedRun n (R.C n) (R.fuel n) N : ℤ) : ℝ))).sum := by
  have hnPosR : (0 : ℝ) < (n : ℝ) := by
    have hlarge : (63 : ℝ) ≤ (n : ℝ) := by
      linarith [Lg.hN0, hn]
    linarith
  have hnPos : 0 < n := by exact_mod_cast hnPosR
  have hceilPos : 0 < Sladkey.ceilCubeRoot (2 * n) := by
    by_contra h
    have hz : Sladkey.ceilCubeRoot (2 * n) = 0 := by omega
    have hspec := Sladkey.ceilCubeRoot_spec (2 * n)
    rw [hz] at hspec
    omega
  have hsqrtPos : 0 < Nat.sqrt n := Nat.sqrt_pos.mpr hnPos
  have hxMin : 0 < lensXMin n := by
    unfold lensXMin
    exact lt_min hceilPos hsqrtPos
  have hhalf :=
    Paired.genHalf_decomp_upTo (lensWeight n) n (lensXMin n)
      (lensRootFuel Lg n) hnPos (by rfl) hxMin
  have hmid := midTerm_eq_half_formula n (Lg.Y n) hnPos (Lg.hY n hn)
  have hmap :
      ((lensTopData Lg n).2.map
        (fun N => ((weightedRun n (R.C n) (R.fuel n) N : ℤ) : ℝ))).sum =
      ((lensTopData Lg n).2.map (Paired.nodeWeightSum (lensWeight n) n)).sum := by
    exact list_sum_map_congr (lensTopData Lg n).2
      (fun N => ((weightedRun n (R.C n) (R.fuel n) N : ℤ) : ℝ))
      (Paired.nodeWeightSum (lensWeight n) n)
      (R.run_eq_nodeWeightSum n hn)
  rw [hhalf] at hmid
  -- put hmap's node list in the same `genTopRootsUpTo` form as the unfolded goal
  unfold lensTopData at hmap
  rw [hmid]
  unfold rootPiece roots lensRootPiece lensRootList lensHalfDirect lensTopData
  -- one rewrite handles both identical copies of the node-sum
  rw [List.map_append, List.sum_append, hmap]
  ring

/-- I1 from the recursion: midTerm = lowValue + cutValue. -/
theorem exact_split (n : ℕ) (hn : Lg.N0 ≤ (n : ℝ) + 1) :
    midTerm ((n : ℝ) + 1) (Lg.Y n) = R.lowValue n + R.cutValue n := by
  rw [R.decomposition n hn]
  have hf : (fun N => ((weightedRun n (R.C n) (R.fuel n) N : ℤ) : ℝ)) =
      (fun N => ((weightedRunLow n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ) +
        ((weightedCutRun n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ)) := by
    funext N
    have hsplit := weightedRunLow_add_cutRun n (R.C n) (R.P n) (R.fuel n) N
    rw [← hsplit, Int.cast_add]
  rw [hf, list_sum_map_add_node (R.roots n)
    (fun N => ((weightedRunLow n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))
    (fun N => ((weightedCutRun n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))]
  unfold lowValue cutValue
  ring

/-- The concrete lens split: both parts are actual recursion outputs. -/
noncomputable def toSplit : LensSplit Lg where
  cutoff := R.P
  lowForestValue := R.lowValue
  cutSubtreeValue := R.cutValue
  exact_split := R.exact_split

theorem toSplit_low (n : ℕ) :
    (R.toSplit).lowForestValue n = R.lowValue n := rfl

theorem toSplit_cut (n : ℕ) :
    (R.toSplit).cutSubtreeValue n = R.cutValue n := rfl

end LensRoots

end ThreeTen
end DirichletDivisor
