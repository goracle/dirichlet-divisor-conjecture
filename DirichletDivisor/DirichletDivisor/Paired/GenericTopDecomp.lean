import DirichletDivisor.Paired.GenericTopRun
import DirichletDivisor.Paired.FourThreshold

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# The generic-weight top-level decomposition `hdecomp`

For every weight `W : ℤ → R` (`R` an additive commutative group) and `n > 0`:

1. `cumSum (fun k => W k) n = H + H - Q`, where `H` is the half hyperbola
   `∑_{x ≤ √n} ∑_{y ≤ n/x} W(xy)` and `Q` the square `∑_{x,y ≤ √n} W(xy)`
   (`cumSum_eq_half_add_half_sub_square`).
2. `H = S1 + S2 + S3` with the explicit closed-region sums `genS1`, `genS2` and the residual
   `S3G` (`half_eq_S1_S2_S3`).
3. `S3G = loop.1 + ∑_{N ∈ loop.2} nodeWeightSum W n N` (`genTopLoop_exact`).

Combining, `cumSum = rootPiece + ∑_{roots} W_F + ∑_{roots} W_F`: the half-plane nodes are
counted once for each of the two mirror halves, i.e. over the list `roots ++ roots`
(`genTop_cumSum_decomp`, `genTop_hdecomp`), which is precisely the `hdecomp` input of
`Paired.trunc_split_exact`.  `spline_hdecomp_of_loop` and `spline_trunc_split_exact_of_loop`
specialise to the spline weight.
-/

variable {R : Type*} [AddCommGroup R]

/-! ### Splitting a sum over `Icc` -/

theorem sum_Icc_split (g : ℕ → R) (a m s : ℕ) (ha : a ≤ m) (hm1 : 1 ≤ m) (hms : m ≤ s + 1) :
    ∑ x ∈ Finset.Icc a s, g x =
      ∑ x ∈ Finset.Icc a (m - 1), g x + ∑ x ∈ Finset.Icc m s, g x := by
  have h1 := Finset.sum_filter_add_sum_filter_not (Finset.Icc a s) (fun x => x < m) g
  have e1 : (Finset.Icc a s).filter (fun x => x < m) = Finset.Icc a (m - 1) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_Icc]
    omega
  have e2 : (Finset.Icc a s).filter (fun x => ¬ x < m) = Finset.Icc m s := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_Icc]
    omega
  rw [e1, e2] at h1
  exact h1.symm

/-! ### Half hyperbola and square -/

/-- The half hyperbola `∑_{x ≤ √n} ∑_{y ≤ n/x} W(xy)`. -/
def genHalf (W : ℤ → R) (n : ℕ) : R :=
  ∑ x ∈ Finset.Icc 1 (Nat.sqrt n), ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))

/-- The square `∑_{x,y ≤ √n} W(xy)`. -/
def genSquare (W : ℤ → R) (n : ℕ) : R :=
  ∑ x ∈ Finset.Icc 1 (Nat.sqrt n), ∑ y ∈ Finset.Icc 1 (Nat.sqrt n), W ((x : ℤ) * (y : ℤ))

theorem cumSum_eq_half_add_half_sub_square (W : ℤ → R) (n : ℕ) :
    cumSum (fun k : ℕ => W (k : ℤ)) n = genHalf W n + genHalf W n - genSquare W n := by
  classical
  set s := Nat.sqrt n with hs
  have hss : s * s ≤ n := Nat.sqrt_le n
  have hlt : n < (s + 1) * (s + 1) := Nat.lt_succ_sqrt n
  have hsn : s ≤ n := Nat.sqrt_le_self n
  let f : ℕ × ℕ → R := fun p => W ((p.1 : ℤ) * (p.2 : ℤ))
  let P : Finset (ℕ × ℕ) := cumSet n
  have hPmem (p : ℕ × ℕ) :
      p ∈ P ↔
        (((1 ≤ p.1 ∧ p.1 ≤ n) ∧ (1 ≤ p.2 ∧ p.2 ≤ n)) ∧
          p.1 * p.2 ≤ n) := by
    simp only [P, cumSet, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
  let A : Finset (ℕ × ℕ) := P.filter (fun p => p.1 ≤ s)
  let B : Finset (ℕ × ℕ) := P.filter (fun p => p.2 ≤ s)
  have hcum : cumSum (fun k : ℕ => W (k : ℤ)) n = ∑ p ∈ P, f p := by
    unfold cumSum
    apply Finset.sum_congr rfl
    intro p _
    simp [f]
  have hUnion : A ∪ B = P := by
    ext p
    simp only [A, B, Finset.mem_union, Finset.mem_filter]
    constructor
    · rintro (h | h)
      · exact h.1
      · exact h.1
    · intro hp
      by_cases h1 : p.1 ≤ s
      · exact Or.inl ⟨hp, h1⟩
      · by_cases h2 : p.2 ≤ s
        · exact Or.inr ⟨hp, h2⟩
        · exfalso
          have hp3 : p.1 * p.2 ≤ n := ((hPmem p).mp hp).2
          have hge1 : s + 1 ≤ p.1 := by omega
          have hge2 : s + 1 ≤ p.2 := by omega
          have hprodLower : (s + 1) * (s + 1) ≤ p.1 * p.2 :=
            Nat.mul_le_mul hge1 hge2
          have hbad : (s + 1) * (s + 1) ≤ n := hprodLower.trans hp3
          omega
  have hprod : ∀ p : ℕ × ℕ, p.1 ≤ s → p.2 ≤ s → p.1 * p.2 ≤ n :=
    fun p a b => le_trans (Nat.mul_le_mul a b) hss
  have hAmem (p : ℕ × ℕ) :
      p ∈ A ↔
        ((((1 ≤ p.1 ∧ p.1 ≤ n) ∧ (1 ≤ p.2 ∧ p.2 ≤ n)) ∧
          p.1 * p.2 ≤ n) ∧ p.1 ≤ s) := by
    change p ∈ P.filter (fun p => p.1 ≤ s) ↔ _
    rw [Finset.mem_filter, hPmem p]
  have hBmem (p : ℕ × ℕ) :
      p ∈ B ↔
        ((((1 ≤ p.1 ∧ p.1 ≤ n) ∧ (1 ≤ p.2 ∧ p.2 ≤ n)) ∧
          p.1 * p.2 ≤ n) ∧ p.2 ≤ s) := by
    change p ∈ P.filter (fun p => p.2 ≤ s) ↔ _
    rw [Finset.mem_filter, hPmem p]
  have hInter : A ∩ B = Finset.Icc 1 s ×ˢ Finset.Icc 1 s := by
    ext p
    rw [Finset.mem_inter, hAmem p, hBmem p, Finset.mem_product]
    simp only [Finset.mem_Icc]
    constructor
    · rintro ⟨⟨hpP, hp1s⟩, ⟨_, hp2s⟩⟩
      exact ⟨⟨hpP.1.1.1, hp1s⟩, ⟨hpP.1.2.1, hp2s⟩⟩
    · rintro ⟨⟨hp1lo, hp1s⟩, ⟨hp2lo, hp2s⟩⟩
      have hp1n : p.1 ≤ n := hp1s.trans hsn
      have hp2n : p.2 ≤ n := hp2s.trans hsn
      have hprod' : p.1 * p.2 ≤ n := hprod p hp1s hp2s
      have hpBase :
          (((1 ≤ p.1 ∧ p.1 ≤ n) ∧ (1 ≤ p.2 ∧ p.2 ≤ n)) ∧
            p.1 * p.2 ≤ n) :=
        ⟨⟨⟨hp1lo, hp1n⟩, ⟨hp2lo, hp2n⟩⟩, hprod'⟩
      exact ⟨⟨hpBase, hp1s⟩, ⟨hpBase, hp2s⟩⟩
  have hSwap : ∑ p ∈ B, f p = ∑ p ∈ A, f p := by
    refine Finset.sum_equiv (Equiv.prodComm ℕ ℕ) ?_ ?_
    · intro p
      simp only [A, B, Finset.mem_filter, hPmem,
        Equiv.prodComm_apply, Prod.fst_swap, Prod.snd_swap]
      constructor
      · rintro ⟨⟨⟨⟨hp1lo, hp1n⟩, ⟨hp2lo, hp2n⟩⟩, hprod⟩, hp2s⟩
        exact ⟨⟨⟨⟨hp2lo, hp2n⟩, ⟨hp1lo, hp1n⟩⟩,
          (by simpa [Nat.mul_comm] using hprod)⟩, hp2s⟩
      · rintro ⟨⟨⟨⟨hp2lo, hp2n⟩, ⟨hp1lo, hp1n⟩⟩, hprod⟩, hp2s⟩
        exact ⟨⟨⟨⟨hp1lo, hp1n⟩, ⟨hp2lo, hp2n⟩⟩,
          (by simpa [Nat.mul_comm] using hprod)⟩, hp2s⟩
    · intro p _
      first
        | (simp only [f, Equiv.prodComm_apply, Prod.fst_swap, Prod.snd_swap]; rw [mul_comm])
        | simp [f, mul_comm]
  have hSumA : ∑ p ∈ A, f p = genHalf W n := by
    have hA : A = ((Finset.Icc 1 s) ×ˢ (Finset.Icc 1 n)).filter (fun p => p.1 * p.2 ≤ n) := by
      ext p
      rw [hAmem p]
      simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
      constructor
      · rintro ⟨⟨⟨⟨hp1lo, hp1n⟩, ⟨hp2lo, hp2n⟩⟩, hprod⟩, hp1s⟩
        exact ⟨⟨⟨hp1lo, hp1s⟩, ⟨hp2lo, hp2n⟩⟩, hprod⟩
      · rintro ⟨⟨⟨hp1lo, hp1s⟩, ⟨hp2lo, hp2n⟩⟩, hprod⟩
        have hp1n : p.1 ≤ n := hp1s.trans hsn
        have hpBase :
            (((1 ≤ p.1 ∧ p.1 ≤ n) ∧ (1 ≤ p.2 ∧ p.2 ≤ n)) ∧
              p.1 * p.2 ≤ n) :=
          ⟨⟨⟨hp1lo, hp1n⟩, ⟨hp2lo, hp2n⟩⟩, hprod⟩
        exact ⟨hpBase, hp1s⟩
    rw [hA, Finset.sum_filter, Finset.sum_product]
    unfold genHalf
    apply Finset.sum_congr rfl
    intro x hx
    have hxpos : 0 < x := by
      have := (Finset.mem_Icc.mp hx).1
      omega
    have hset : (Finset.Icc 1 n).filter (fun y => x * y ≤ n) = Finset.Icc 1 (n / x) := by
      ext y
      simp only [Finset.mem_filter, Finset.mem_Icc]
      constructor
      · rintro ⟨⟨h1, _⟩, h3⟩
        refine ⟨h1, (Nat.le_div_iff_mul_le hxpos).2 ?_⟩
        rw [Nat.mul_comm]
        exact h3
      · rintro ⟨h1, h2⟩
        have h3 := (Nat.le_div_iff_mul_le hxpos).1 h2
        exact ⟨⟨h1, le_trans h2 (Nat.div_le_self n x)⟩, by rw [Nat.mul_comm]; exact h3⟩
    have key : ∑ y ∈ (Finset.Icc 1 n).filter (fun y => x * y ≤ n),
        W ((x : ℤ) * (y : ℤ)) = ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ)) := by
      rw [hset]
    rw [Finset.sum_filter] at key
    exact key
  have hSumInter : ∑ p ∈ A ∩ B, f p = genSquare W n := by
    rw [hInter, Finset.sum_product]
    rfl
  have hUI := Finset.sum_union_inter (s₁ := A) (s₂ := B) (f := f)
  rw [hUnion, hSumInter, hSwap, hSumA] at hUI
  rw [hcum, eq_sub_iff_add_eq]
  exact hUI

/-! ### The `S1 + S2 + S3` split of the half hyperbola -/

/-- The left columns `x < xMin`. -/
def genS1 (W : ℤ → R) (n xMin : ℕ) : R :=
  ∑ x ∈ Finset.Icc 1 (xMin - 1), ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))

/-- The middle block below the slope-one tangent: columns `xMin..xMax`, heights up to
`(xMax - x) + yMin`. -/
def genS2 (W : ℤ → R) (xMin xMax yMin : ℕ) : R :=
  ∑ x ∈ Finset.Icc xMin xMax,
    ∑ y ∈ Finset.Icc 1 (1 * (xMax - x) + yMin), W ((x : ℤ) * (y : ℤ))

theorem half_eq_S1_S2_S3 (W : ℤ → R) (n xMin : ℕ) (hn : 0 < n) (hxMin : 1 ≤ xMin)
    (hxMinMax : xMin ≤ Nat.sqrt n) :
    genHalf W n =
      genS1 W n xMin + genS2 W xMin (Nat.sqrt n) (n / Nat.sqrt n) +
        S3G W n xMin (Nat.sqrt n) 1 (n / Nat.sqrt n) := by
  classical
  set s := Nat.sqrt n with hs
  have hspos : 0 < s := by omega
  have hss : s * s ≤ n := Nat.sqrt_le n
  have hy2 : s ≤ n / s := (Nat.le_div_iff_mul_le hspos).2 hss
  have hy2s : s * (n / s) ≤ n := Nat.mul_div_le n s
  -- the column function
  let c : ℕ → R := fun x => ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))
  have hsplitX : genHalf W n = genS1 W n xMin + ∑ x ∈ Finset.Icc xMin s, c x := by
    have := sum_Icc_split c 1 xMin s hxMin (by omega) (by omega)
    exact this
  -- the tangent line lies below the hyperbola on `xMin..s`
  have hL : ∀ x ∈ Finset.Icc xMin s, 1 * (s - x) + n / s ≤ n / x := by
    intro x hx
    have hxlo : xMin ≤ x := (Finset.mem_Icc.mp hx).1
    have hxhi : x ≤ s := (Finset.mem_Icc.mp hx).2
    have hxpos : 0 < x := by omega
    apply (Nat.le_div_iff_mul_le hxpos).2
    obtain ⟨d, hd⟩ : ∃ d, s = x + d := ⟨s - x, by omega⟩
    have hsub : s - x = d := by omega
    rw [hsub, Nat.one_mul]
    have hxy : x ≤ n / s := le_trans hxhi hy2
    have h1 : d * x ≤ d * (n / s) := Nat.mul_le_mul_left d hxy
    calc
      (d + n / s) * x = d * x + (n / s) * x := by ring
      _ ≤ d * (n / s) + (n / s) * x := Nat.add_le_add_right h1 _
      _ = (n / s) * (x + d) := by ring
      _ = (n / s) * s := by rw [← hd]
      _ = s * (n / s) := by ring
      _ ≤ n := hy2s
  let low : ℕ → R := fun x =>
    ∑ y ∈ Finset.Icc 1 (1 * (s - x) + n / s), W ((x : ℤ) * (y : ℤ))
  let up : ℕ → R := fun x =>
    ∑ y ∈ Finset.Icc (1 * (s - x) + n / s + 1) (n / x), W ((x : ℤ) * (y : ℤ))
  have hcol : ∀ x ∈ Finset.Icc xMin s, c x = low x + up x := by
    intro x hx
    have hLx := hL x hx
    have hsp := sum_Icc_split (fun y => W ((x : ℤ) * (y : ℤ))) 1 (1 * (s - x) + n / s + 1)
      (n / x) (by omega) (by omega) (by omega)
    have hm : 1 * (s - x) + n / s + 1 - 1 = 1 * (s - x) + n / s := by omega
    rw [hm] at hsp
    exact hsp
  have hSum2 : ∑ x ∈ Finset.Icc xMin s, c x =
      genS2 W xMin s (n / s) + ∑ x ∈ Finset.Icc xMin s, up x := by
    have hcongr : ∑ x ∈ Finset.Icc xMin s, c x =
        ∑ x ∈ Finset.Icc xMin s, (low x + up x) := Finset.sum_congr rfl hcol
    rw [hcongr, Finset.sum_add_distrib]
    rfl
  have hlast : up s = 0 := by
    have hE : Finset.Icc (1 * (s - s) + n / s + 1) (n / s) = ∅ :=
      Finset.Icc_eq_empty_of_lt (by omega)
    show ∑ y ∈ Finset.Icc (1 * (s - s) + n / s + 1) (n / s), W ((s : ℤ) * (y : ℤ)) = 0
    rw [hE]
    simp
  have hS3 : ∑ x ∈ Finset.Icc xMin (s - 1), up x = ∑ x ∈ Finset.Icc xMin s, up x :=
    weightedTop_sum_Icc_add_lastG xMin s hxMinMax hspos up hlast
  have hS3G : S3G W n xMin s 1 (n / s) = ∑ x ∈ Finset.Icc xMin (s - 1), up x := by
    rfl
  rw [hsplitX, hSum2, hS3G, hS3]
  abel

/-! ### The top-level decomposition -/

/-- The generic top loop started at the square-root state. -/
def genTopRoots (W : ℤ → R) (n xMin : ℕ) : R × List Node :=
  genTopLoop W n xMin (n + 1) 1 (Nat.sqrt n) (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n)

/-- The root-level piece `H`-side: `S1 + S2 +` the loop's accumulated strips and tail. -/
def genHalfPiece (W : ℤ → R) (n xMin : ℕ) : R :=
  genS1 W n xMin + genS2 W xMin (Nat.sqrt n) (n / Nat.sqrt n) + (genTopRoots W n xMin).1

theorem genHalf_decomp (W : ℤ → R) (n xMin : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin) :
    genHalf W n =
      genHalfPiece W n xMin + ((genTopRoots W n xMin).2.map (nodeWeightSum W n)).sum := by
  have hxMinMax : xMin ≤ Nat.sqrt n := by
    rw [hxMinDef]
    exact min_le_right _ _
  have hsplit := half_eq_S1_S2_S3 W n xMin hn hxMin hxMinMax
  have hloop := genTopLoop_exact W n xMin hxMinDef hxMin (n + 1) 1 (Nat.sqrt n)
    (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) (weightedTopInitialSquareRootState n)
  simp only [genHalfPiece, genTopRoots]
  rw [hsplit, ← hloop]
  abel

/-- **`hdecomp`, generic weight.**  `cumSum` equals the root piece plus the node region sums,
each counted twice (the two mirror halves of the symmetric region). -/
theorem genTop_cumSum_decomp (W : ℤ → R) (n xMin : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin) :
    cumSum (fun k : ℕ => W (k : ℤ)) n =
      (genHalfPiece W n xMin + genHalfPiece W n xMin - genSquare W n) +
        (((genTopRoots W n xMin).2.map (nodeWeightSum W n)).sum +
          ((genTopRoots W n xMin).2.map (nodeWeightSum W n)).sum) := by
  rw [cumSum_eq_half_add_half_sub_square, genHalf_decomp W n xMin hn hxMinDef hxMin]
  abel

/-- The `hdecomp` shape used by `trunc_split_exact`: the root list is the emitted list
traversed once for each mirror half. -/
theorem genTop_hdecomp (W : ℤ → R) (n xMin : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin) :
    cumSum (fun k : ℕ => W (k : ℤ)) n =
      (genHalfPiece W n xMin + genHalfPiece W n xMin - genSquare W n) +
        (((genTopRoots W n xMin).2 ++ (genTopRoots W n xMin).2).map
          (nodeWeightSum W n)).sum := by
  rw [genTop_cumSum_decomp W n xMin hn hxMinDef hxMin, List.map_append, List.sum_append]

end Paired
end DirichletDivisor
