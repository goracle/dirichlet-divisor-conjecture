import DirichletDivisor.Paired.GenericTopLoop
import DirichletDivisor.Sladkey.WeightedTopRunBridge

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# The generic-weight top loop: exact node-by-node decomposition of `S3G`

For an arbitrary weight `W : ℤ → R` (`R` an additive commutative group), the Farey top loop
telescopes the residual region `S3G W n xMin x2 a2 y2` into

* explicit polygon strips (`genTopStrips`, plain nested sums of `W (x*y)`, no moment
  machinery),
* the node region sums `nodeWeightSum W n N` of the emitted Farey nodes, and
* the terminal `S3G` tail.

This is the generic-weight analogue of `weightedTopLoop_eq_weightedS3_of_stateStepExact`
(`Sladkey/WeightedTop.lean`), with the SR evaluator replaced by the exact node sum
`nodeWeightSum`, so nothing about the recursion tree (certificates) is needed here.
The arithmetic side conditions are exactly those of the weighted case
(`weightedTop_crossingWindow_of_defaultCutoff`), which are weight independent.
-/

variable {R : Type*} [AddCommGroup R]

/-- The two polygon strips of a top-loop step (generic weight). -/
def genTopStrips (W : ℤ → R) (xMin c2 a2 c4 c5 x5 : ℕ) : R :=
  (∑ x ∈ Finset.Icc xMin (x5 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (c2 - a2 * x + (c4 - c2 - x)),
        W ((x : ℤ) * (y : ℤ))) +
    (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (c2 - a2 * x + (c5 - c2 - x)),
        W ((x : ℤ) * (y : ℤ)))

/-- The Farey node emitted by one top-loop step. -/
def topNode (a2 x2 y2 c2 x5 y5 c5 : ℕ) : Node :=
  ⟨(a2 + 1) * x2 + y2 - c5, a2 * x5 + y5 - c2, c5, c2,
    (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩

/-- The old column `x` of the residual region: `y` from the old tangent line up to `n / x`. -/
def genOldCol (W : ℤ → R) (n c2 a2 x : ℕ) : R :=
  ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), W ((x : ℤ) * (y : ℤ))

theorem S3G_eq_oldCols (W : ℤ → R) (n xMin x2 a2 y2 c2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    S3G W n xMin x2 a2 y2 =
      ∑ x ∈ Finset.Icc xMin (x2 - 1), genOldCol W n c2 a2 x := by
  unfold S3G
  apply Finset.sum_congr rfl
  intro x hx
  have hxupper : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
  have hxle : x ≤ x2 := by omega
  have hxsplit : x2 - x + x = x2 := Nat.sub_add_cancel hxle
  have hsum : a2 * (x2 - x) + y2 + a2 * x = c2 := by
    calc
      a2 * (x2 - x) + y2 + a2 * x = a2 * (x2 - x) + a2 * x + y2 := by omega
      _ = a2 * ((x2 - x) + x) + y2 := by rw [Nat.mul_add]
      _ = a2 * x2 + y2 := by rw [hxsplit]
      _ = c2 := hC2form.symm
  have hlow : c2 - a2 * x = a2 * (x2 - x) + y2 := by
    calc
      c2 - a2 * x = (a2 * (x2 - x) + y2 + a2 * x) - a2 * x := by rw [← hsum]
      _ = a2 * (x2 - x) + y2 := Nat.add_sub_cancel_right _ _
  unfold genOldCol
  rw [hlow]

/-- Positive-height (strict crossing) top-node step, for an arbitrary weight. -/
theorem genTopNodeStep_of_sqrt
    (W : ℤ → R) (n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5) :
    genTopStrips W xMin c2 a2 c4 c5 x5 +
        nodeWeightSum W n (topNode a2 x2 y2 c2 x5 y5 c5) +
        S3G W n xMin x4 (a2 + 1) y4 =
      S3G W n xMin x2 a2 y2 := by
  classical
  have hx5x2 : x5 ≤ x2 := by omega
  have hsumC2 : c2 + x2 = (a2 + 1) * x2 + y2 := by
    rw [hC2form]
    ring
  have hWpos : c5 ≤ (a2 + 1) * x2 + y2 := by
    have hle : c5 ≤ c2 + x2 := by omega
    rw [← hsumC2]
    exact hle
  have hsumC5 : c5 = a2 * x5 + x5 + y5 := by
    rw [hC5form]
    ring
  have hHpos : c2 ≤ a2 * x5 + y5 := by
    have hle : c2 + x5 ≤ c5 := by omega
    rw [hsumC5] at hle
    omega
  have hNodeBand :=
    nodeWeightSum_eq_productBandSum W n (topNode a2 x2 y2 c2 x5 y5 c5)
      a2 x2 y2 x5 y5 c2 c5 rfl rfl rfl rfl rfl rfl hC2form hC5form rfl rfl hWpos hHpos
  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hBandSet :=
    weightedTopNodeProductBand_eq_hyperbolaBand_of_sqrt
      n a2 x2 y2 x5 y5 c2 c5 ha2 hx2root hy2 hx5root hy5 hx5x2
  have hBand :
      nodeWeightSum W n (topNode a2 x2 y2 c2 x5 y5 c5) =
        Finset.sum (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => W ((p.1 : ℤ) * (p.2 : ℤ))) := by
    rw [hNodeBand, hBandSet]
    exact weightedTopNodeHyperbolaBand_sum_eq_natG W n a2 x2 x5 c2 c5 y2 hC2form
  have hLocal :=
    weightedTopLocalS3Telescope_of_sqrtG W n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5
      hxMin hxMin4 hx4x2 hx5eq hx4root hx4c4 hx5cross hcrossx2
      hC2form hC4form hC5form hy4 hy5
  have hfirst : x5 - 1 = x4 := by omega
  unfold genTopStrips
  rw [hBand, hfirst]
  exact hLocal.trans (S3G_eq_oldCols W n xMin x2 a2 y2 c2 hC2form).symm

/-- Zero-height top-node step (the node is empty), for an arbitrary weight. -/
theorem genTopNodeStep_of_sqrt_zeroHeight
    (W : ℤ → R) (n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 ≤ c4 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hZero : c2 = a2 * x5 + y5) :
    genTopStrips W xMin c2 a2 c4 c5 x5 +
        nodeWeightSum W n (topNode a2 x2 y2 c2 x5 y5 c5) +
        S3G W n xMin x4 (a2 + 1) y4 =
      S3G W n xMin x2 a2 y2 := by
  classical
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have hd5 : c5 - c2 = x5 := by
    rw [hC5form, hZero]
    have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
    rw [hmul]
    omega
  have hx5x2 : x5 ≤ x2 := by
    have h := hcrossx2
    rw [hd5] at h
    exact h
  have hx4pos : 0 < x4 := lt_of_lt_of_le hxMin hxMin4
  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hEndpoint4 :=
    weightedTop_left_sqrt_endpoint_bound n (a2 + 1) x4 y4 hx4pos hx4root hy4
  have hline4 :
      ∀ x ∈ Finset.Icc xMin x4, c4 - (a2 + 1) * x ≤ n / x := by
    intro x hx
    have hxpos : 0 < x := lt_of_lt_of_le hxMin (Finset.mem_Icc.mp hx).1
    exact weightedTop_c4_line_le_quotient n (a2 + 1) x4 y4 c4 x
      hx4pos hxpos (Finset.mem_Icc.mp hx).2 hy4 hC4form hEndpoint4
  have hFirst :=
    weightedTopFirstStrip_add_newS3_eq_oldS3PrefixG W n xMin x2 x4 a2 y2 y4 c2 c4
      hxMin hxMin4 hx4x2 hx4c4 hC2form hC4form hy4 hline4
  have hFirst' :
      (∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (c2 - a2 * x + (c4 - c2 - x)),
          W ((x : ℤ) * (y : ℤ))) +
        S3G W n xMin x4 (a2 + 1) y4 =
      ∑ x ∈ Finset.Icc xMin x4, genOldCol W n c2 a2 x := hFirst
  have hConcat :=
    weightedTop_sum_Icc_concatG xMin x4 (x2 - x5) hxMin4
      (fun x => genOldCol W n c2 a2 x)
  have hEnd : x4 + (x2 - x5) = x2 - 1 := by omega
  rw [hEnd] at hConcat
  have hSuffixZero :
      (∑ x ∈ Finset.Icc (x4 + 1) (x2 - 1), genOldCol W n c2 a2 x) = 0 := by
    apply Finset.sum_eq_zero
    intro x hx
    have hxlo : x5 ≤ x := by
      have := (Finset.mem_Icc.mp hx).1
      omega
    have hxupper : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxhi : x ≤ x2 := by omega
    have htan := weightedTop_tangent_upper_bounds_of_sqrt
      n a2 x2 y2 x5 y5 ha2 hx2root hy2 hx5root hy5 hx5x2 x hxlo hxhi
    have hsplit : a2 * x = a2 * x5 + a2 * (x - x5) := by
      calc
        a2 * x = a2 * (x5 + (x - x5)) := by rw [Nat.add_sub_of_le hxlo]
        _ = a2 * x5 + a2 * (x - x5) := by ring
    have hline : c2 - a2 * x = y5 - a2 * (x - x5) := by
      rw [hZero, hsplit]
      omega
    have hUpper : n / x ≤ c2 - a2 * x := by
      rw [hline]
      exact htan.1
    have hEmpty :
        Finset.Icc (c2 - a2 * x + 1) (n / x) = ∅ :=
      Finset.Icc_eq_empty_of_lt (by omega)
    unfold genOldCol
    rw [hEmpty]
    simp
  have hNodeHeight : a2 * x5 + y5 - c2 = 0 := by omega
  have hNodeZero : nodeWeightSum W n (topNode a2 x2 y2 c2 x5 y5 c5) = 0 := by
    unfold nodeWeightSum
    apply Finset.sum_eq_zero
    intro p hp
    exfalso
    have hmem := (mem_pointSet n (topNode a2 x2 y2 c2 x5 y5 c5) p.1 p.2).mp hp
    have hv : p.2 ≤ a2 * x5 + y5 - c2 := hmem.2.2.2.1
    have hv1 : 1 ≤ p.2 := hmem.2.2.1
    omega
  have hStripZero :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (c2 - a2 * x + (c5 - c2 - x)),
          W ((x : ℤ) * (y : ℤ))) = 0 := by
    have hEmpty : Finset.Icc x5 (c5 - c2 - 1) = ∅ :=
      Finset.Icc_eq_empty_of_lt (by omega)
    rw [hEmpty]
    simp
  have hfirst : x5 - 1 = x4 := by omega
  unfold genTopStrips
  rw [hNodeZero, hStripZero, add_zero, add_zero, hfirst]
  rw [hSuffixZero, add_zero] at hConcat
  calc
    _ = ∑ x ∈ Finset.Icc xMin x4, genOldCol W n c2 a2 x := hFirst'
    _ = ∑ x ∈ Finset.Icc xMin (x2 - 1), genOldCol W n c2 a2 x := hConcat
    _ = S3G W n xMin x2 a2 y2 := (S3G_eq_oldCols W n xMin x2 a2 y2 c2 hC2form).symm

/-- One active top-loop step, for an arbitrary weight, from the default cube-root cutoff. -/
theorem genTopStep_of_defaultCutoff
    (W : ℤ → R) (n xMin a2 x2 y2 c2 x4 y4 x5 y5 c4 c5 : ℕ)
    (hstate : WeightedTopSquareRootState n a2 x2 y2 c2)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n))
    (hxMin : 0 < xMin)
    (hxMin4 : xMin < x4)
    (hx4lt : x4 < Nat.sqrt n)
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5) :
    genTopStrips W xMin c2 a2 c4 c5 x5 +
        nodeWeightSum W n (topNode a2 x2 y2 c2 x5 y5 c5) +
        S3G W n xMin x4 (a2 + 1) y4 =
      S3G W n xMin x2 a2 y2 := by
  rcases hstate with ⟨ha2, hx2root, hy2, hC2form⟩
  have hwindow := weightedTop_crossingWindow_of_defaultCutoff
    n xMin a2 x2 y2 c2 x4 y4 x5 y5 c4 c5
    ⟨ha2, hx2root, hy2, hC2form⟩
    hxMinDef hxMin hxMin4 hx4lt hx4root hx5eq hy4 hy5 hC4form hC5form
  rcases hwindow with
    ⟨hx4c4weak, _hcross4x2, hx5crossweak, hcrossx2, _hy4lower, _hy4upper⟩
  have hx4x2 : x4 ≤ x2 := by
    have hqmul : (n / (a2 + 1)) * a2 ≤ n := by
      calc
        (n / (a2 + 1)) * a2 ≤ (n / (a2 + 1)) * (a2 + 1) :=
          Nat.mul_le_mul_left _ (by omega)
        _ ≤ n := Nat.div_mul_le_self n (a2 + 1)
    have hquot : n / (a2 + 1) ≤ n / a2 := by
      apply (Nat.le_div_iff_mul_le ha2).2
      simpa [Nat.mul_comm] using hqmul
    have hsqrt := Nat.sqrt_le_sqrt hquot
    simpa [hx4root, hx2root] using hsqrt
  by_cases hHeight : 0 < a2 * x5 + y5 - c2
  · have hHeight' : c2 < a2 * x5 + y5 := by omega
    have hx5cross : x5 < c5 - c2 := by
      rw [hC5form]
      have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
      rw [hmul]
      omega
    have hx4c4 : x4 + 1 ≤ c4 - c2 := by
      apply Nat.le_sub_of_add_le
      have hC2succ : c2 + 1 ≤ a2 * x5 + y5 := by omega
      have hmid : a2 * x5 + y5 + x4 ≤ (a2 + 1) * x4 + y4 := by
        calc
          a2 * x5 + y5 + x4 = a2 * x4 + a2 + y5 + x4 := by rw [hx5eq]; ring
          _ ≤ a2 * x4 + y4 + x4 := by omega
          _ = (a2 + 1) * x4 + y4 := by ring
      calc
        x4 + 1 + c2 = (c2 + 1) + x4 := by ac_rfl
        _ ≤ (a2 * x5 + y5) + x4 := Nat.add_le_add_right hC2succ x4
        _ ≤ (a2 + 1) * x4 + y4 := hmid
        _ = c4 := hC4form.symm
    exact genTopNodeStep_of_sqrt W n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5
      ha2 hxMin hxMin4.le hx4x2 hx2root hx4root hx5eq hx4c4 hx5cross hcrossx2
      hy2 hy4 hy5 hC2form hC4form hC5form
  · have hSubZero : a2 * x5 + y5 - c2 = 0 :=
      Nat.eq_zero_of_le_zero (Nat.le_of_not_gt hHeight)
    have hsumC5 : c2 + x5 ≤ c5 := by omega
    have hC2le : c2 ≤ a2 * x5 + y5 := by
      rw [hC5form] at hsumC5
      have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
      rw [hmul] at hsumC5
      omega
    have hC2ge : a2 * x5 + y5 ≤ c2 := Nat.sub_eq_zero_iff_le.mp hSubZero
    have hZero : c2 = a2 * x5 + y5 := Nat.le_antisymm hC2le hC2ge
    exact genTopNodeStep_of_sqrt_zeroHeight W n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5
      ha2 hxMin hxMin4.le hx4x2 hx2root hx4root hx5eq hx4c4weak hcrossx2
      hy2 hy4 hy5 hC2form hC4form hC5form hZero

/-- The generic top loop: returns the accumulated polygon strips plus terminal `S3G` tail, and
the list of emitted Farey nodes. -/
def genTopLoop (W : ℤ → R) (n xMin : ℕ) :
    ℕ → ℕ → ℕ → ℕ → ℕ → R × List Node
  | 0, a2, x2, y2, _c2 => (S3G W n xMin x2 a2 y2, [])
  | fuel + 1, a2, x2, y2, c2 =>
      if Nat.sqrt (n / (a2 + 1)) ≤ xMin ∨ Nat.sqrt n ≤ Nat.sqrt (n / (a2 + 1)) then
        (S3G W n xMin x2 a2 y2, [])
      else
        let x4 := Nat.sqrt (n / (a2 + 1))
        let y4 := n / x4
        let c4 := (a2 + 1) * x4 + y4
        let x5 := x4 + 1
        let y5 := n / x5
        let c5 := (a2 + 1) * x5 + y5
        let rest := genTopLoop W n xMin fuel (a2 + 1) x4 y4 c4
        (genTopStrips W xMin c2 a2 c4 c5 x5 + rest.1,
          topNode a2 x2 y2 c2 x5 y5 c5 :: rest.2)

/-- **Exactness of the generic top loop**: the loop's accumulated value plus the region sums of
its emitted nodes is exactly the residual region `S3G`. -/
theorem genTopLoop_exact (W : ℤ → R) (n xMin : ℕ)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n))
    (hxMin : 0 < xMin) :
    ∀ fuel a2 x2 y2 c2, WeightedTopSquareRootState n a2 x2 y2 c2 →
      (genTopLoop W n xMin fuel a2 x2 y2 c2).1 +
          ((genTopLoop W n xMin fuel a2 x2 y2 c2).2.map (nodeWeightSum W n)).sum =
        S3G W n xMin x2 a2 y2 := by
  intro fuel
  induction fuel with
  | zero =>
      intro a2 x2 y2 c2 _hstate
      simp [genTopLoop]
  | succ fuel ih =>
      intro a2 x2 y2 c2 hstate
      by_cases hstop :
          Nat.sqrt (n / (a2 + 1)) ≤ xMin ∨ Nat.sqrt n ≤ Nat.sqrt (n / (a2 + 1))
      · first
          | (rw [genTopLoop, if_pos hstop]; simp; done)
          | (simp [genTopLoop, hstop]; done)
      · have hxMin4 : xMin < Nat.sqrt (n / (a2 + 1)) := by omega
        have hx4lt : Nat.sqrt (n / (a2 + 1)) < Nat.sqrt n := by omega
        have hnext := weightedTopNextSquareRootState n a2
        have hstep := genTopStep_of_defaultCutoff W n xMin a2 x2 y2 c2
          (Nat.sqrt (n / (a2 + 1))) (n / Nat.sqrt (n / (a2 + 1)))
          (Nat.sqrt (n / (a2 + 1)) + 1)
          (n / (Nat.sqrt (n / (a2 + 1)) + 1))
          ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) + n / Nat.sqrt (n / (a2 + 1)))
          ((a2 + 1) * (Nat.sqrt (n / (a2 + 1)) + 1) +
            n / (Nat.sqrt (n / (a2 + 1)) + 1))
          hstate hxMinDef hxMin hxMin4 hx4lt rfl rfl rfl rfl rfl rfl
        have hih := ih (a2 + 1) (Nat.sqrt (n / (a2 + 1)))
          (n / Nat.sqrt (n / (a2 + 1)))
          ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) + n / Nat.sqrt (n / (a2 + 1)))
          hnext
        have hunf :
            genTopLoop W n xMin (fuel + 1) a2 x2 y2 c2 =
              (genTopStrips W xMin c2 a2
                  ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) + n / Nat.sqrt (n / (a2 + 1)))
                  ((a2 + 1) * (Nat.sqrt (n / (a2 + 1)) + 1) +
                    n / (Nat.sqrt (n / (a2 + 1)) + 1))
                  (Nat.sqrt (n / (a2 + 1)) + 1) +
                (genTopLoop W n xMin fuel (a2 + 1) (Nat.sqrt (n / (a2 + 1)))
                  (n / Nat.sqrt (n / (a2 + 1)))
                  ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) +
                    n / Nat.sqrt (n / (a2 + 1)))).1,
               topNode a2 x2 y2 c2 (Nat.sqrt (n / (a2 + 1)) + 1)
                  (n / (Nat.sqrt (n / (a2 + 1)) + 1))
                  ((a2 + 1) * (Nat.sqrt (n / (a2 + 1)) + 1) +
                    n / (Nat.sqrt (n / (a2 + 1)) + 1)) ::
                (genTopLoop W n xMin fuel (a2 + 1) (Nat.sqrt (n / (a2 + 1)))
                  (n / Nat.sqrt (n / (a2 + 1)))
                  ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) +
                    n / Nat.sqrt (n / (a2 + 1)))).2) := by
          first
            | (rw [genTopLoop, if_neg hstop]; done)
            | (rw [genTopLoop, if_neg hstop]; rfl)
            | (simp only [genTopLoop, if_neg hstop]; done)
            | (simp [genTopLoop, hstop])
        rw [hunf]
        simp only [List.map_cons, List.sum_cons]
        rw [← hstep, ← hih]
        abel

end Paired
end DirichletDivisor
