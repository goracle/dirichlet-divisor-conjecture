import DirichletDivisor.Paired.GenericTopDecomp
import DirichletDivisor.Paired.TruncatedAssembly

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# The source cells and the `m(F) ≤ K` cutoff applied to the roots as well

`truncRoots` tests `m(F)` only on children, and `genTopRoots` runs the top loop to
the cube-root cutoff.  So roots with `m(F) > K` are still stepped there.  Here the
top loop is stopped after `K` steps; what is left is the terminal `S3G` tail.

See `notes/old_notes/4-15_cellwise_cutoff_transfer.md`.
-/

/-- The cell of a node in the original `(x, y)` coordinates. -/
def nodeCell (n : ℕ) (N : Node) : Finset (ℤ × ℤ) :=
  (Node.weightedPointSet n N).image
    (fun p => (N.weightedX p.1 p.2, N.weightedY p.1 p.2))

/-- A cell is the lattice points under the hyperbola in a half-open Farey parallelogram. -/
theorem mem_nodeCell (n : ℕ) (N : Node) (q : ℤ × ℤ) :
    q ∈ nodeCell n N ↔
      ((N.c1 : ℤ) < (N.F.a1 : ℤ) * q.1 + (N.F.b1 : ℤ) * q.2 ∧
        (N.F.a1 : ℤ) * q.1 + (N.F.b1 : ℤ) * q.2 ≤ (N.c1 : ℤ) + (N.w : ℤ)) ∧
      ((N.c2 : ℤ) < (N.F.a2 : ℤ) * q.1 + (N.F.b2 : ℤ) * q.2 ∧
        (N.F.a2 : ℤ) * q.1 + (N.F.b2 : ℤ) * q.2 ≤ (N.c2 : ℤ) + (N.h : ℤ)) ∧
      q.1 * q.2 ≤ (n : ℤ) := by
  have hdet : (N.F.a1 : ℤ) * (N.F.b2 : ℤ) = (N.F.a2 : ℤ) * (N.F.b1 : ℤ) + 1 := by
    exact_mod_cast N.F.det
  unfold nodeCell
  rw [Finset.mem_image]
  constructor
  · rintro ⟨⟨u, v⟩, hp, rfl⟩
    obtain ⟨hu1, huw, hv1, hvh, hH⟩ := (mem_pointSet n N u v).mp hp
    obtain ⟨ht, hs⟩ := N.weightedCoordinates_inverse u v
    show ((N.c1 : ℤ) < (N.F.a1 : ℤ) * N.weightedX u v + (N.F.b1 : ℤ) * N.weightedY u v ∧
        (N.F.a1 : ℤ) * N.weightedX u v + (N.F.b1 : ℤ) * N.weightedY u v
          ≤ (N.c1 : ℤ) + (N.w : ℤ)) ∧
      ((N.c2 : ℤ) < (N.F.a2 : ℤ) * N.weightedX u v + (N.F.b2 : ℤ) * N.weightedY u v ∧
        (N.F.a2 : ℤ) * N.weightedX u v + (N.F.b2 : ℤ) * N.weightedY u v
          ≤ (N.c2 : ℤ) + (N.h : ℤ)) ∧
      N.weightedX u v * N.weightedY u v ≤ (n : ℤ)
    rw [ht, hs, ← N.H_eq_weightedX_mul_weightedY u v]
    simp only [Node.tt, Node.ss]
    exact ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, hH⟩
  · rintro ⟨⟨h1, h2⟩, ⟨h3, h4⟩, h5⟩
    obtain ⟨u, hu⟩ : ∃ u : ℕ,
        (u : ℤ) = (N.F.a1 : ℤ) * q.1 + (N.F.b1 : ℤ) * q.2 - (N.c1 : ℤ) :=
      ⟨((N.F.a1 : ℤ) * q.1 + (N.F.b1 : ℤ) * q.2 - (N.c1 : ℤ)).toNat,
        Int.toNat_of_nonneg (by omega)⟩
    obtain ⟨v, hv⟩ : ∃ v : ℕ,
        (v : ℤ) = (N.F.a2 : ℤ) * q.1 + (N.F.b2 : ℤ) * q.2 - (N.c2 : ℤ) :=
      ⟨((N.F.a2 : ℤ) * q.1 + (N.F.b2 : ℤ) * q.2 - (N.c2 : ℤ)).toNat,
        Int.toNat_of_nonneg (by omega)⟩
    have ht : N.tt u = (N.F.a1 : ℤ) * q.1 + (N.F.b1 : ℤ) * q.2 := by
      simp only [Node.tt]
      omega
    have hs : N.ss v = (N.F.a2 : ℤ) * q.1 + (N.F.b2 : ℤ) * q.2 := by
      simp only [Node.ss]
      omega
    have hX : N.weightedX u v = q.1 := by
      unfold Node.weightedX
      rw [ht, hs]
      linear_combination q.1 * hdet
    have hY : N.weightedY u v = q.2 := by
      unfold Node.weightedY
      rw [ht, hs]
      linear_combination q.2 * hdet
    refine ⟨(u, v), (mem_pointSet n N u v).mpr
      ⟨by omega, by omega, by omega, by omega, ?_⟩, Prod.ext hX hY⟩
    rw [N.H_eq_weightedX_mul_weightedY u v, hX, hY]
    exact h5

variable {R : Type*} [AddCommGroup R]

/-- The node sum is the sum over the cell. -/
theorem nodeWeightSum_eq_cellSum (F : ℤ → R) (n : ℕ) (N : Node) :
    nodeWeightSum F n N = ∑ q ∈ nodeCell n N, F (q.1 * q.2) := by
  unfold nodeWeightSum nodeCell
  rw [Finset.sum_image (fun p _ q _ h => N.weightedCoordinates_injective h)]
  rfl

/-- Top-loop roots emitted from state `a` with fuel `K` have `a ≤ m(F) < a + K`. -/
theorem genTopLoop_mIdx (W : ℤ → R) (n xMin : ℕ) :
    ∀ K a x2 y2 c2, ∀ M ∈ (genTopLoop W n xMin K a x2 y2 c2).2,
      a ≤ mIdx M ∧ mIdx M < a + K := by
  intro K
  induction K with
  | zero =>
      intro a x2 y2 c2 M hM
      simp [genTopLoop] at hM
  | succ K ih =>
      intro a x2 y2 c2 M hM
      by_cases hstop :
          Nat.sqrt (n / (a + 1)) ≤ xMin ∨ Nat.sqrt n ≤ Nat.sqrt (n / (a + 1))
      · simp [genTopLoop, hstop] at hM
      · simp only [genTopLoop, if_neg hstop] at hM
        rcases List.mem_cons.mp hM with h | h
        · have hm : mIdx M = a := by
            rw [h]
            show min ((a + 1) * 1) (a * 1) = a
            omega
          omega
        · have := ih _ _ _ _ M h
          omega

/-- The top loop stopped after `K` steps from the square-root state. -/
def genTopRootsUpTo (W : ℤ → R) (n xMin K : ℕ) : R × List Node :=
  genTopLoop W n xMin K 1 (Nat.sqrt n) (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n)

/-- Half hyperbola with only the first `K` roots. -/
theorem genHalf_decomp_upTo (W : ℤ → R) (n xMin K : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin) :
    genHalf W n =
      (genS1 W n xMin + genS2 W xMin (Nat.sqrt n) (n / Nat.sqrt n) +
          (genTopRootsUpTo W n xMin K).1) +
        ((genTopRootsUpTo W n xMin K).2.map (nodeWeightSum W n)).sum := by
  have hxMinMax : xMin ≤ Nat.sqrt n := by
    rw [hxMinDef]
    exact min_le_right _ _
  have hsplit := half_eq_S1_S2_S3 W n xMin hn hxMin hxMinMax
  have hloop := genTopLoop_exact W n xMin hxMinDef hxMin K 1 (Nat.sqrt n)
    (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) (weightedTopInitialSquareRootState n)
  unfold genTopRootsUpTo
  rw [hsplit, ← hloop]
  abel

/-- Full sum with the cut applied to the roots (`≤ K`) and to the descendants (`≤ P`). -/
theorem cumSum_cutoff_split (W : ℤ → R) (n xMin K C P fuel : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin)
    (hc : ∀ N ∈ (genTopRootsUpTo W n xMin K).2, TruncCert n C P fuel N) :
    cumSum (fun k : ℕ => W (k : ℤ)) n =
      (let H := genS1 W n xMin + genS2 W xMin (Nat.sqrt n) (n / Nat.sqrt n) +
          (genTopRootsUpTo W n xMin K).1 +
          (truncRoots W n C P fuel (genTopRootsUpTo W n xMin K).2).1 +
          ((truncRoots W n C P fuel (genTopRootsUpTo W n xMin K).2).2.map
            (nodeWeightSum W n)).sum
       H + H - genSquare W n) := by
  have h1 := genHalf_decomp_upTo W n xMin K hn hxMinDef hxMin
  rw [truncRoots_exact W n C P fuel _ hc] at h1
  rw [cumSum_eq_half_add_half_sub_square, h1]
  dsimp only
  abel

/-- The head columns `x < x2` minus the polygon under the terminal line of slope `a`
equal the left columns plus the terminal tail. -/
theorem genS1_add_S3G_eq_head (W : ℤ → R) (n xMin x2 a y2 : ℕ)
    (hxMin : 1 ≤ xMin) (hx : xMin ≤ x2)
    (hline : ∀ x ∈ Finset.Icc xMin (x2 - 1), a * (x2 - x) + y2 ≤ n / x) :
    genS1 W n xMin + S3G W n xMin x2 a y2 =
      (∑ x ∈ Finset.Icc 1 (x2 - 1), ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))) -
        ∑ x ∈ Finset.Icc xMin (x2 - 1),
          ∑ y ∈ Finset.Icc 1 (a * (x2 - x) + y2), W ((x : ℤ) * (y : ℤ)) := by
  have hsplitX :
      (∑ x ∈ Finset.Icc 1 (x2 - 1), ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))) =
        (∑ x ∈ Finset.Icc 1 (xMin - 1),
            ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))) +
          ∑ x ∈ Finset.Icc xMin (x2 - 1),
            ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ)) :=
    sum_Icc_split (fun x => ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ)))
      1 xMin (x2 - 1) hxMin hxMin (by omega)
  have hcol : ∀ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ)) =
        (∑ y ∈ Finset.Icc 1 (a * (x2 - x) + y2), W ((x : ℤ) * (y : ℤ))) +
          ∑ y ∈ Finset.Icc (a * (x2 - x) + y2 + 1) (n / x), W ((x : ℤ) * (y : ℤ)) := by
    intro x hxm
    have hl := hline x hxm
    have hsp := sum_Icc_split (fun y => W ((x : ℤ) * (y : ℤ))) 1
      (a * (x2 - x) + y2 + 1) (n / x) (by omega) (by omega) (by omega)
    rw [Nat.add_sub_cancel] at hsp
    exact hsp
  rw [Finset.sum_congr rfl hcol, Finset.sum_add_distrib] at hsplitX
  unfold genS1 S3G
  rw [hsplitX]
  abel

/-- The terminal line of a square-root state lies on or below the hyperbola. -/
theorem sqrtState_line_le (n a x2 y2 x : ℕ) (ha : 0 < a)
    (hx2 : x2 = Nat.sqrt (n / a)) (hy2 : y2 = n / x2)
    (hx0 : 0 < x) (hxx : x ≤ x2) :
    a * (x2 - x) + y2 ≤ n / x := by
  have hx2pos : 0 < x2 := lt_of_lt_of_le hx0 hxx
  have h1 : x2 * x2 ≤ n / a := by
    rw [hx2]
    exact Nat.sqrt_le (n / a)
  have h2 : x2 * x2 * a ≤ n := (Nat.le_div_iff_mul_le ha).mp h1
  have h3 : a * x2 ≤ y2 := by
    rw [hy2]
    apply (Nat.le_div_iff_mul_le hx2pos).2
    calc a * x2 * x2 = x2 * x2 * a := by ring
      _ ≤ n := h2
  have h4 : y2 * x2 ≤ n := by
    rw [hy2]
    exact Nat.div_mul_le_self n x2
  apply (Nat.le_div_iff_mul_le hx0).2
  obtain ⟨d, hd⟩ : ∃ d, x2 = x + d := ⟨x2 - x, by omega⟩
  have hsub : x2 - x = d := by omega
  rw [hsub]
  have h5 : a * x ≤ y2 := le_trans (Nat.mul_le_mul_left a hxx) h3
  calc (a * d + y2) * x = d * (a * x) + y2 * x := by ring
    _ ≤ d * y2 + y2 * x := Nat.add_le_add_right (Nat.mul_le_mul_left d h5) _
    _ = y2 * x2 := by rw [hd]; ring
    _ ≤ n := h4

end Paired
end DirichletDivisor
