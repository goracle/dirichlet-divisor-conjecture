import DirichletDivisor.HigherSplineCutoff
import DirichletDivisor.Paired.CellwiseCutoff

set_option linter.style.whitespace false

namespace DirichletDivisor

open Sladkey Paired

/-! ## The assembled cut residual (Theorem A of `notes/old_notes/4-15_cellwise_cutoff_transfer.md`) -/

section Generic

variable {R : Type*} [AddCommGroup R]

/-- The strips accumulated by `K` top-loop steps started at slope `a`. -/
def genStripsAcc (W : ℤ → R) (n xMin : ℕ) : ℕ → ℕ → ℕ → R
  | 0, _, _ => 0
  | K + 1, a, c2 =>
      let x4 := Nat.sqrt (n / (a + 1))
      let c4 := (a + 1) * x4 + n / x4
      let c5 := (a + 1) * (x4 + 1) + n / (x4 + 1)
      genTopStrips W xMin c2 a c4 c5 (x4 + 1) + genStripsAcc W n xMin K (a + 1) c4

/-- If the loop does not stop early, its value is the strips plus the tail at slope `a + K`. -/
theorem genTopLoop_fst_eq (W : ℤ → R) (n xMin : ℕ) :
    ∀ K a x2 y2 c2, x2 = Nat.sqrt (n / a) → y2 = n / x2 →
      (∀ i, 1 ≤ i → i ≤ K →
        xMin < Nat.sqrt (n / (a + i)) ∧ Nat.sqrt (n / (a + i)) < Nat.sqrt n) →
      (genTopLoop W n xMin K a x2 y2 c2).1 =
        genStripsAcc W n xMin K a c2 +
          S3G W n xMin (Nat.sqrt (n / (a + K))) (a + K) (n / Nat.sqrt (n / (a + K))) := by
  intro K
  induction K with
  | zero =>
      intro a x2 y2 c2 hx hy _
      subst hy
      subst hx
      simp [genTopLoop, genStripsAcc]
  | succ K ih =>
      intro a x2 y2 c2 _hx _hy hrun
      have h1 := hrun 1 le_rfl (by omega)
      have hstop :
          ¬ (Nat.sqrt (n / (a + 1)) ≤ xMin ∨ Nat.sqrt n ≤ Nat.sqrt (n / (a + 1))) := by
        omega
      have hrun' : ∀ i, 1 ≤ i → i ≤ K →
          xMin < Nat.sqrt (n / (a + 1 + i)) ∧
            Nat.sqrt (n / (a + 1 + i)) < Nat.sqrt n := by
        intro i hi hiK
        have h := hrun (i + 1) (by omega) (by omega)
        have e : a + (i + 1) = a + 1 + i := by omega
        rw [e] at h
        exact h
      have hih := ih (a + 1) (Nat.sqrt (n / (a + 1))) (n / Nat.sqrt (n / (a + 1)))
        ((a + 1) * Nat.sqrt (n / (a + 1)) + n / Nat.sqrt (n / (a + 1))) rfl rfl hrun'
      have e : a + (K + 1) = a + 1 + K := by omega
      rw [e]
      simp only [genTopLoop, if_neg hstop, genStripsAcc]
      rw [hih]
      abel

/-- One component: head columns, polygons, square, low run and deeper cut cells. -/
theorem cumSum_residual (W : ℤ → R) (n xMin K C P fuel : ℕ) (hn : 0 < n) (hK : 1 ≤ K)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin)
    (hrun : ∀ i, 1 ≤ i → i ≤ K →
      xMin < Nat.sqrt (n / (1 + i)) ∧ Nat.sqrt (n / (1 + i)) < Nat.sqrt n)
    (hc : ∀ N ∈ (genTopRootsUpTo W n xMin K).2, TruncCert n C P fuel N) :
    cumSum (fun k : ℕ => W (k : ℤ)) n =
      (let x2 := Nat.sqrt (n / (1 + K))
       let y2 := n / x2
       let head := ∑ x ∈ Finset.Icc 1 (x2 - 1),
          ∑ y ∈ Finset.Icc 1 (n / x), W ((x : ℤ) * (y : ℤ))
       let poly := ∑ x ∈ Finset.Icc xMin (x2 - 1),
          ∑ y ∈ Finset.Icc 1 ((1 + K) * (x2 - x) + y2), W ((x : ℤ) * (y : ℤ))
       let rest := genS2 W xMin (Nat.sqrt n) (n / Nat.sqrt n) +
          genStripsAcc W n xMin K 1 (Nat.sqrt n + n / Nat.sqrt n) +
          (truncRoots W n C P fuel (genTopRootsUpTo W n xMin K).2).1
       let cut := ((truncRoots W n C P fuel (genTopRootsUpTo W n xMin K).2).2.map
          (nodeWeightSum W n)).sum
       (head - poly + rest + cut) + (head - poly + rest + cut) - genSquare W n) := by
  have hsplit := cumSum_cutoff_split W n xMin K C P fuel hn hxMinDef hxMin hc
  have hfst : (genTopRootsUpTo W n xMin K).1 =
      genStripsAcc W n xMin K 1 (Nat.sqrt n + n / Nat.sqrt n) +
        S3G W n xMin (Nat.sqrt (n / (1 + K))) (1 + K) (n / Nat.sqrt (n / (1 + K))) :=
    genTopLoop_fst_eq W n xMin K 1 (Nat.sqrt n) (n / Nat.sqrt n)
      (Nat.sqrt n + n / Nat.sqrt n) (by rw [Nat.div_one]) rfl hrun
  have hx2 : xMin ≤ Nat.sqrt (n / (1 + K)) := (hrun K hK le_rfl).1.le
  have hline : ∀ x ∈ Finset.Icc xMin (Nat.sqrt (n / (1 + K)) - 1),
      (1 + K) * (Nat.sqrt (n / (1 + K)) - x) + n / Nat.sqrt (n / (1 + K)) ≤ n / x := by
    intro x hx
    obtain ⟨hx1, hx3⟩ := Finset.mem_Icc.mp hx
    exact sqrtState_line_le n (1 + K) _ _ x (by omega) rfl rfl (by omega) (by omega)
  have hhead := genS1_add_S3G_eq_head W n xMin (Nat.sqrt (n / (1 + K))) (1 + K)
    (n / Nat.sqrt (n / (1 + K))) hxMin hx2 hline
  rw [hsplit]
  dsimp only
  rw [hfst, ← hhead]
  abel

end Generic

/-! ### Spline assembly -/

/-- The truncated-power weight of component `j`. -/
def splinePow (s h T j : ℕ) : ℤ → ℚ := fun z => (((T + j * h : ℕ) : ℚ) - (z : ℚ)) ^ s

theorem sum_residual_algebra (S : Finset ℕ) (a col D E Q C : ℕ → ℚ) :
    ∑ j ∈ S, a j * ((col j - D j + E j + C j) + (col j - D j + E j + C j) - Q j)
      = 2 * (∑ j ∈ S, a j * col j) + (∑ j ∈ S, a j * (2 * (E j - D j) - Q j))
        + 2 * (∑ j ∈ S, a j * C j) := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun j _ => by ring)

/-- The spline cumulative sum is the combination of the per-threshold component sums. -/
theorem cumSum_spline_eq_components (s h T : ℕ) (hs : 1 ≤ s) :
    cumSum (fun k : ℕ => splineWeight s h T (k : ℤ)) (T + s * h)
      = ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j / higherSplineNorm s h *
          cumSum (fun k : ℕ => splinePow s h T j (k : ℤ)) (T + j * h) := by
  have hcomp : ∀ j ∈ Finset.range (s + 1),
      cumSum (fun k : ℕ => splinePow s h T j (k : ℤ)) (T + j * h)
        = ∑ p ∈ cumSet (T + s * h),
            (max (((T + j * h : ℕ) : ℚ) - ((p.1 * p.2 : ℕ) : ℚ)) 0) ^ s := by
    intro j hj
    have hjs : j ≤ s := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    have hle : T + j * h ≤ T + s * h := Nat.add_le_add_left (Nat.mul_le_mul_right h hjs) T
    have hsub : cumSet (T + j * h) ⊆ cumSet (T + s * h) := by
      intro p hp
      simp only [cumSet, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp ⊢
      omega
    unfold cumSum
    rw [← Finset.sum_subset hsub]
    · refine Finset.sum_congr rfl (fun p hp => ?_)
      have hp2 : p.1 * p.2 ≤ T + j * h := (Finset.mem_filter.mp hp).2
      have hp2Q : ((p.1 * p.2 : ℕ) : ℚ) ≤ ((T + j * h : ℕ) : ℚ) := by exact_mod_cast hp2
      rw [max_eq_left (sub_nonneg.mpr hp2Q)]
      simp only [splinePow, Int.cast_natCast]
    · intro p hp hnp
      have hbig : T + j * h < p.1 * p.2 := by
        by_contra hcon
        have hmul : p.1 * p.2 ≤ T + j * h := not_lt.mp hcon
        simp only [cumSet, Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp hnp
        have h1 : p.1 ≤ p.1 * p.2 := Nat.le_mul_of_pos_right _ (by omega)
        have h2 : p.2 ≤ p.1 * p.2 := Nat.le_mul_of_pos_left _ (by omega)
        exact hnp ⟨⟨⟨hp.1.1.1, le_trans h1 hmul⟩, ⟨hp.1.2.1, le_trans h2 hmul⟩⟩, hmul⟩
      have hbigQ : ((T + j * h : ℕ) : ℚ) < ((p.1 * p.2 : ℕ) : ℚ) := by exact_mod_cast hbig
      rw [max_eq_right (sub_nonpos.mpr hbigQ.le)]
      exact zero_pow (by omega)
  have hR : ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j / higherSplineNorm s h *
        cumSum (fun k : ℕ => splinePow s h T j (k : ℤ)) (T + j * h)
      = ∑ j ∈ Finset.range (s + 1), ∑ p ∈ cumSet (T + s * h),
          higherSplineCoeff s j / higherSplineNorm s h *
            (max (((T + j * h : ℕ) : ℚ) - ((p.1 * p.2 : ℕ) : ℚ)) 0) ^ s := by
    refine Finset.sum_congr rfl (fun j hj => ?_)
    rw [hcomp j hj, Finset.mul_sum]
  rw [hR, Finset.sum_comm]
  unfold cumSum
  refine Finset.sum_congr rfl (fun p _ => ?_)
  show splineWeight s h T (((p.1 * p.2 : ℕ)) : ℤ) = _
  unfold splineWeight higherSpline
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  have e : (T : ℚ) - ((((p.1 * p.2 : ℕ)) : ℤ) : ℚ) + (j : ℚ) * (h : ℚ)
      = ((T + j * h : ℕ) : ℚ) - ((p.1 * p.2 : ℕ) : ℚ) := by
    push_cast
    ring
  rw [e]
  ring

/-- The common head columns of the components are the head columns of the spline weight. -/
theorem spline_common_head (s h T A : ℕ) (hs : 1 ≤ s) :
    (∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j / higherSplineNorm s h *
        ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
          (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s)
      = ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
          higherSpline s h ((T : ℚ) - (x : ℚ) * (y : ℚ)) := by
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun x hx => ?_)
  have hx0 : 0 < x := by
    have := (Finset.mem_Icc.mp hx).1
    omega
  have hcol : ∀ j ∈ Finset.range (s + 1),
      (∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
          higherSplineCoeff s j / higherSplineNorm s h *
            (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s)
        = ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
          higherSplineCoeff s j / higherSplineNorm s h *
            (max (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) 0) ^ s := by
    intro j hj
    have hjs : j ≤ s := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    have hM : (T + j * h) / x ≤ (T + s * h) / x :=
      Nat.div_le_div_right (Nat.add_le_add_left (Nat.mul_le_mul_right h hjs) T)
    rw [← Finset.mul_sum, ← Finset.mul_sum,
      pospart_sum s (T + j * h) x ((T + s * h) / x) hs hx0 hM]
  rw [Finset.sum_congr rfl hcol, Finset.sum_comm]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  unfold higherSpline
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  have e : (T : ℚ) - (x : ℚ) * (y : ℚ) + (j : ℚ) * (h : ℚ)
      = ((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ) := by
    push_cast
    ring
  rw [e]
  ring

/-- **Theorem A.**  The spline sum is: common head columns, moving column edges,
polygons/square/low runs, and the deeper cut cells. -/
theorem spline_cut_residual (s h T K C P fuel : ℕ) (xMin : ℕ → ℕ)
    (hs : 1 ≤ s) (hT : 0 < T) (hK : 1 ≤ K)
    (hdef : ∀ j ∈ Finset.range (s + 1),
      xMin j = min (ceilCubeRoot (2 * (T + j * h))) (Nat.sqrt (T + j * h)))
    (hpos : ∀ j ∈ Finset.range (s + 1), 0 < xMin j)
    (hrun : ∀ j ∈ Finset.range (s + 1), ∀ i, 1 ≤ i → i ≤ K →
      xMin j < Nat.sqrt ((T + j * h) / (1 + i)) ∧
        Nat.sqrt ((T + j * h) / (1 + i)) < Nat.sqrt (T + j * h))
    (hc : ∀ j ∈ Finset.range (s + 1),
      ∀ N ∈ (genTopRootsUpTo (splinePow s h T j) (T + j * h) (xMin j) K).2,
        TruncCert (T + j * h) C P fuel N) :
    cumSum (fun k : ℕ => splineWeight s h T (k : ℤ)) (T + s * h) =
      (let A := Nat.sqrt (T / (1 + K)) - 1
       let x2 := fun j : ℕ => Nat.sqrt ((T + j * h) / (1 + K))
       let a := fun j : ℕ => higherSplineCoeff s j / higherSplineNorm s h
       2 * (∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + s * h) / x),
              higherSpline s h ((T : ℚ) - (x : ℚ) * (y : ℚ)))
        + 2 * (∑ j ∈ Finset.range (s + 1), a j *
              ∑ x ∈ Finset.Ioc A (x2 j - 1), ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
                (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s)
        + (∑ j ∈ Finset.range (s + 1), a j *
            (2 * ((genS2 (splinePow s h T j) (xMin j) (Nat.sqrt (T + j * h))
                      ((T + j * h) / Nat.sqrt (T + j * h)) +
                    genStripsAcc (splinePow s h T j) (T + j * h) (xMin j) K 1
                      (Nat.sqrt (T + j * h) + (T + j * h) / Nat.sqrt (T + j * h)) +
                    (truncRoots (splinePow s h T j) (T + j * h) C P fuel
                      (genTopRootsUpTo (splinePow s h T j) (T + j * h) (xMin j) K).2).1)
                  - ∑ x ∈ Finset.Icc (xMin j) (x2 j - 1),
                      ∑ y ∈ Finset.Icc 1 ((1 + K) * (x2 j - x) + (T + j * h) / x2 j),
                        splinePow s h T j ((x : ℤ) * (y : ℤ)))
              - genSquare (splinePow s h T j) (T + j * h)))
        + 2 * (∑ j ∈ Finset.range (s + 1), a j *
            ((truncRoots (splinePow s h T j) (T + j * h) C P fuel
                (genTopRootsUpTo (splinePow s h T j) (T + j * h) (xMin j) K).2).2.map
              (nodeWeightSum (splinePow s h T j) (T + j * h))).sum)) := by
  dsimp only
  have hA : ∀ j ∈ Finset.range (s + 1),
      Nat.sqrt (T / (1 + K)) - 1 ≤ Nat.sqrt ((T + j * h) / (1 + K)) - 1 := by
    intro j _
    have h1 : T / (1 + K) ≤ (T + j * h) / (1 + K) :=
      Nat.div_le_div_right (Nat.le_add_right T (j * h))
    have := Nat.sqrt_le_sqrt h1
    omega
  have hcolcast : ∀ j x : ℕ,
      (∑ y ∈ Finset.Icc 1 ((T + j * h) / x), splinePow s h T j ((x : ℤ) * (y : ℤ)))
        = ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
            (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s := by
    intro j x
    refine Finset.sum_congr rfl (fun y _ => ?_)
    simp only [splinePow, Int.cast_mul, Int.cast_natCast]
  rw [cumSum_spline_eq_components s h T hs]
  refine (Finset.sum_congr rfl (fun j hj => congrArg
      (HMul.hMul (higherSplineCoeff s j / higherSplineNorm s h))
      (cumSum_residual (splinePow s h T j) (T + j * h) (xMin j) K C P fuel
        (by omega) hK (hdef j hj) (hpos j hj) (hrun j hj) (hc j hj)))).trans ?_
  dsimp only
  refine (sum_residual_algebra _ _ _ _ _ _ _).trans ?_
  simp only [hcolcast]
  have hme := spline_head_moving_edge s h T (Nat.sqrt (T / (1 + K)) - 1)
    (fun j => Nat.sqrt ((T + j * h) / (1 + K)) - 1) hA
  beta_reduce at hme
  rw [hme, spline_common_head s h T _ hs]
  ring

end DirichletDivisor
