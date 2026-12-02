import DirichletDivisor.Sladkey.WeightedTop
import DirichletDivisor.Sladkey.WeightedRunCorrectness
import DirichletDivisor.Sladkey.SpineEntryRoot
import DirichletDivisor.Sladkey.RootBox
import DirichletDivisor.Sladkey.SurvHexLoopRoots
import DirichletDivisor.Sladkey.SurvHexLoopRootSpan
import DirichletDivisor.Sladkey.SurvHexLoopRootSize
import DirichletDivisor.Sladkey.TreeSpan3Root
import DirichletDivisor.Sladkey.TreeSpan3RootWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The top-level tangent partition is an exact identity for the actual
recursive SR evaluator once its finite recursion tree has been certified.

This is the bridge between the top-loop S3 telescope and the Python
`SR(w,h,...)` call.  The certificate is intentionally explicit: proving
that the top-level Farey nodes admit these certificates is the remaining
global recursion-tree task, not something hidden in this local identity.
-/
theorem weightedTopNodeRunStep_eq_of_sqrt
    (n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 C : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hcross4x2 : c4 - c2 ≤ x2 + 1)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hCert : WeightedRunCertificate n C (Nat.sqrt n)
      (⟨(a2 + 1) * x2 + y2 - c5,
        a2 * x5 + y5 - c2, c5, c2,
        (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)) :
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        weightedRun n C (Nat.sqrt n)
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2 := by
  classical
  let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
  let N : Node :=
    ⟨(a2 + 1) * x2 + y2 - c5,
      a2 * x5 + y5 - c2, c5, c2, F⟩
  have hCertN : WeightedRunCertificate n C (Nat.sqrt n) N := by
    simpa [N, F] using hCert
  have hRun :
      weightedRun n C (Nat.sqrt n) N =
        Node.weightedRegionSpec n N :=
    weightedRun_eq_regionSpec_of_certificate n C (Nat.sqrt n) N hCertN
  calc
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        weightedRun n C (Nat.sqrt n) N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 := by
          rw [hRun]
    _ = weightedS3 n xMin x2 a2 y2 :=
      weightedTopNodeStep_eq_of_sqrt
        n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5
        ha2 hxMin hxMin4 hx4x2 hx2root hx4root hx5eq
        hx4c4 (by omega) hx5cross hcrossx2
        hy2 hy4 hy5 hC2form hC4form hC5form


/-
Discharge the top-loop residual identity at a reachable square-root state
from the exact one-step geometric partition and a certified SR recursion
tree.  The remaining assumptions are precisely the crossing-window
inequalities used by `weightedTopNodeStep_eq_of_sqrt`.
-/
/--
The default cube-root start cutoff forces the next Farey numerator to lie
well below the active square-root endpoint.  This is the quantitative input
needed to control the one-column quotient drop in
`weightedTop_crossingWindow_of_sqrt`.
-/
theorem weightedTop_x4Big_of_defaultCutoff
    (n xMin a2 x4 : ℕ)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n))
    (hxMin4 : xMin < x4)
    (hx4lt : x4 < Nat.sqrt n)
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1))) :
    2 * (a2 + 1) < x4 := by
  have hMinEq : xMin = ceilCubeRoot (2 * n) := by
    by_cases hle : ceilCubeRoot (2 * n) ≤ Nat.sqrt n
    · simp [hxMinDef, min_eq_left hle]
    · have hright : Nat.sqrt n ≤ ceilCubeRoot (2 * n) :=
        Nat.le_of_lt (lt_of_not_ge hle)
      have hMinSqrt : xMin = Nat.sqrt n := by
        simp [hxMinDef, min_eq_right hright]
      rw [hMinSqrt] at hxMin4
      omega
  have hceilSpec := ceilCubeRoot_spec (2 * n)
  have hCube : 2 * n ≤ (ceilCubeRoot (2 * n)) ^ 3 := by
    omega
  have hx4pos : 0 < x4 := by omega
  have hCubeStrict : 2 * n < x4 ^ 3 := by
    have hlt : ceilCubeRoot (2 * n) < x4 := by
      rw [← hMinEq]
      exact hxMin4
    have hceille : ceilCubeRoot (2 * n) ≤ x4 := Nat.le_of_lt hlt
    have hpow2 :
        (ceilCubeRoot (2 * n)) ^ 2 ≤ x4 ^ 2 :=
      Nat.pow_le_pow_left hceille 2
    have hpow : (ceilCubeRoot (2 * n)) ^ 3 < x4 ^ 3 := by
      calc
        (ceilCubeRoot (2 * n)) ^ 3 =
            ceilCubeRoot (2 * n) * (ceilCubeRoot (2 * n)) ^ 2 := by ring
        _ ≤ ceilCubeRoot (2 * n) * x4 ^ 2 :=
          Nat.mul_le_mul_left _ hpow2
        _ < x4 * x4 ^ 2 :=
          Nat.mul_lt_mul_of_pos_right hlt
          (Nat.pow_pos hx4pos : 0 < x4 ^ 2)
        _ = x4 ^ 3 := by ring
    exact lt_of_le_of_lt hCube hpow
  have hroot : x4 ^ 2 ≤ n / (a2 + 1) := by
    rw [hx4root]
    simpa [pow_two] using (Nat.sqrt_le' (n / (a2 + 1)))
  have hprod : (a2 + 1) * x4 ^ 2 ≤ n := by
    calc
      (a2 + 1) * x4 ^ 2 ≤ (a2 + 1) * (n / (a2 + 1)) :=
        Nat.mul_le_mul_left (a2 + 1) hroot
      _ = (n / (a2 + 1)) * (a2 + 1) := Nat.mul_comm _ _
      _ ≤ n := Nat.div_mul_le_self n (a2 + 1)
  have htwice :
      2 * ((a2 + 1) * x4 ^ 2) ≤ 2 * n :=
    Nat.mul_le_mul_left 2 hprod
  have hstrict : 2 * ((a2 + 1) * x4 ^ 2) < x4 ^ 3 :=
    lt_of_le_of_lt htwice hCubeStrict
  nlinarith

/--
For every active default top-loop state, the crossing window follows from
the two consecutive square-root quotients and the default cube-root cutoff.
The output deliberately retains the one-unit slack at the first crossing;
the degenerate SR cases are handled separately.
-/
theorem weightedTop_crossingWindow_of_defaultCutoff
    (n xMin a2 x2 y2 c2 x4 y4 x5 y5 c4 c5 : ℕ)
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
    x4 ≤ c4 - c2 ∧
      c4 - c2 ≤ x2 + 1 ∧
      x5 ≤ c5 - c2 ∧
      c5 - c2 ≤ x2 ∧
      y5 + a2 ≤ y4 ∧
      y4 ≤ y5 + a2 + 2 := by
  rcases hstate with ⟨ha2, hx2root, hy2, hC2form⟩
  have hx4Big := weightedTop_x4Big_of_defaultCutoff
    n xMin a2 x4 hxMinDef hxMin4 hx4lt hx4root
  have hwindow := weightedTop_crossingWindow_of_sqrt
    n a2 x2 y2 x4 y4 x5 y5 c2 c4 c5
    ha2 hx4Big hx2root hx4root hx5eq hy2 hy4 hy5
    hC2form hC4form hC5form
  exact hwindow

/--
The exact SR-region identity is sufficient for the top-node telescope;
whether it came from a positive-dimension recursion certificate or the
Python empty-rectangle case is immaterial here.
-/
theorem weightedTopNodeRunStep_eq_of_sqrt_runEq
    (n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 C : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hcross4x2 : c4 - c2 ≤ x2 + 1)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hRunEq :
      weightedRun n C (Nat.sqrt n)
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) =
        Node.weightedRegionSpec n
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)) :
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        weightedRun n C (Nat.sqrt n)
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2 := by
  rw [hRunEq]
  exact weightedTopNodeStep_eq_of_sqrt
    n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5
    ha2 hxMin hxMin4 hx4x2 hx2root hx4root hx5eq
    hx4c4 hcross4x2 hx5cross hcrossx2
    hy2 hy4 hy5 hC2form hC4form hC5form

/--
For a positive-height mediant rectangle, all strict crossing conditions
needed by the local telescope follow from the default cube-root cutoff and
successive square-root quotients.  The SR correctness input is isolated as
the exact region identity, so positive-node certificates and empty-width
nodes share this bridge.
-/
theorem weightedTopStepExact_of_defaultCutoff_runEq_posHeight
    (n xMin C a2 x2 y2 c2 x4 y4 x5 y5 c4 c5 : ℕ)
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
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hHeight : 0 < a2 * x5 + y5 - c2)
    (hRunEq :
      weightedRun n C (Nat.sqrt n)
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) =
        Node.weightedRegionSpec n
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)) :
    weightedTopStepExact n xMin C a2 x2 y2 c2 := by
  rcases hstate with ⟨ha2, hx2root, hy2, hC2form⟩
  have hwindow := weightedTop_crossingWindow_of_defaultCutoff
    n xMin a2 x2 y2 c2 x4 y4 x5 y5 c4 c5
    ⟨ha2, hx2root, hy2, hC2form⟩
    hxMinDef hxMin hxMin4 hx4lt hx4root hx5eq hy4 hy5
    hC4form hC5form
  rcases hwindow with
    ⟨hx4c4weak, hcross4x2, hx5crossweak, hcrossx2,
      hy4lower, hy4upper⟩
  have hx4x2 : x4 ≤ x2 := by
    have hqmul :
        (n / (a2 + 1)) * a2 ≤ n := by
      calc
        (n / (a2 + 1)) * a2 ≤
            (n / (a2 + 1)) * (a2 + 1) :=
          Nat.mul_le_mul_left _ (by omega)
        _ ≤ n := Nat.div_mul_le_self n (a2 + 1)
    have hquot : n / (a2 + 1) ≤ n / a2 := by
      apply (Nat.le_div_iff_mul_le ha2).2
      simpa [Nat.mul_comm] using hqmul
    have hsqrt :=
      Nat.sqrt_le_sqrt hquot
    simpa [hx4root, hx2root] using hsqrt
  have hHeight' : c2 < a2 * x5 + y5 := by omega
  have hx5cross : x5 < c5 - c2 := by
    rw [hC5form]
    have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
    rw [hmul]
    omega
  have hx4c4 : x4 + 1 ≤ c4 - c2 := by
    apply Nat.le_sub_of_add_le
    have hC2succ : c2 + 1 ≤ a2 * x5 + y5 := by omega
    have hmid :
        a2 * x5 + y5 + x4 ≤ (a2 + 1) * x4 + y4 := by
      calc
        a2 * x5 + y5 + x4 =
            a2 * x4 + a2 + y5 + x4 := by rw [hx5eq]; ring
        _ ≤ a2 * x4 + y4 + x4 := by omega
        _ = (a2 + 1) * x4 + y4 := by ring
    calc
      x4 + 1 + c2 = (c2 + 1) + x4 := by
        ac_rfl
      _ ≤ (a2 * x5 + y5) + x4 :=
        Nat.add_le_add_right hC2succ x4
      _ ≤ (a2 + 1) * x4 + y4 := hmid
      _ = c4 := hC4form.symm
  have hstop : ¬
      (Nat.sqrt (n / (a2 + 1)) ≤ xMin ∨
        Nat.sqrt (n / (a2 + 1)) ≥ Nat.sqrt n) := by
    rw [← hx4root]
    push_neg
    constructor <;> omega
  have hRunStep :
      weightedTopM n xMin c2 a2 c4 c5 x5 +
          weightedRun n C (Nat.sqrt n)
            (⟨(a2 + 1) * x2 + y2 - c5,
              a2 * x5 + y5 - c2, c5, c2,
              (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) +
          weightedS3 n xMin x4 (a2 + 1) y4 =
        weightedS3 n xMin x2 a2 y2 :=
    weightedTopNodeRunStep_eq_of_sqrt_runEq
      n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 C
      ha2 hxMin hxMin4.le hx4x2 hx2root hx4root hx5eq
      hx4c4 hcross4x2 hx5cross hcrossx2
      hy2 hy4 hy5 hC2form hC4form hC5form hRunEq
  unfold weightedTopStepExact
  simp only [if_neg hstop]
  simpa [hx2root, hy2, hx4root, hx5eq, hy4, hy5, hC2form,
    hC4form, hC5form] using hRunStep

/--
Default-cutoff top-step correctness with no positivity assumption on the
SR dimensions.  Positive-height nodes use the ordinary geometric telescope;
zero-height nodes use the exact empty-rectangle boundary theorem.
-/
theorem weightedTopStepExact_of_defaultCutoff_runEq
    (n xMin C a2 x2 y2 c2 x4 y4 x5 y5 c4 c5 : ℕ)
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
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hRunEq :
      weightedRun n C (Nat.sqrt n)
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) =
        Node.weightedRegionSpec n
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)) :
    weightedTopStepExact n xMin C a2 x2 y2 c2 := by
  rcases hstate with ⟨ha2, hx2root, hy2, hC2form⟩
  by_cases hHeight : 0 < a2 * x5 + y5 - c2
  · by_cases hWidth : 0 < (a2 + 1) * x2 + y2 - c5
    · exact weightedTopStepExact_of_defaultCutoff_runEq_posHeight
        n xMin C a2 x2 y2 c2 x4 y4 x5 y5 c4 c5
        ⟨ha2, hx2root, hy2, hC2form⟩
        hxMinDef hxMin hxMin4 hx4lt hx4root hx5eq
        hy4 hy5 hC4form hC5form hHeight hRunEq
    · have hRunEmpty :=
        weightedRun_eq_regionSpec_of_emptyDimension n C (Nat.sqrt n)
          (⟨(a2 + 1) * x2 + y2 - c5,
            a2 * x5 + y5 - c2, c5, c2,
            (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)
          (Or.inl (by simp; omega))
      exact weightedTopStepExact_of_defaultCutoff_runEq_posHeight
        n xMin C a2 x2 y2 c2 x4 y4 x5 y5 c4 c5
        ⟨ha2, hx2root, hy2, hC2form⟩
        hxMinDef hxMin hxMin4 hx4lt hx4root hx5eq
        hy4 hy5 hC4form hC5form hHeight hRunEmpty
  · have hSubZero : a2 * x5 + y5 - c2 = 0 := by
      exact Nat.eq_zero_of_le_zero (Nat.le_of_not_gt hHeight)
    have hwindow := weightedTop_crossingWindow_of_defaultCutoff
      n xMin a2 x2 y2 c2 x4 y4 x5 y5 c4 c5
      ⟨ha2, hx2root, hy2, hC2form⟩
      hxMinDef hxMin hxMin4 hx4lt hx4root hx5eq
      hy4 hy5 hC4form hC5form
    rcases hwindow with
      ⟨hx4c4, hcross4x2, hx5crossweak, hcrossx2,
        _hy4lower, _hy4upper⟩
    have hsumC5 : c2 + x5 ≤ c5 := by
      omega
    have hC2le : c2 ≤ a2 * x5 + y5 := by
      rw [hC5form] at hsumC5
      have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
      rw [hmul] at hsumC5
      omega
    have hC2ge : a2 * x5 + y5 ≤ c2 :=
      Nat.sub_eq_zero_iff_le.mp hSubZero
    have hZero : c2 = a2 * x5 + y5 :=
      Nat.le_antisymm hC2le hC2ge
    have hx4x2 : x4 ≤ x2 := by
      have hqmul :
          (n / (a2 + 1)) * a2 ≤ n := by
        calc
          (n / (a2 + 1)) * a2 ≤
              (n / (a2 + 1)) * (a2 + 1) :=
            Nat.mul_le_mul_left _ (by omega)
          _ ≤ n := Nat.div_mul_le_self n (a2 + 1)
      have hquot : n / (a2 + 1) ≤ n / a2 := by
        apply (Nat.le_div_iff_mul_le ha2).2
        simpa [Nat.mul_comm] using hqmul
      have hsqrt :=
        Nat.sqrt_le_sqrt hquot
      simpa [hx4root, hx2root] using hsqrt
    have hRunEmpty :=
      weightedRun_eq_regionSpec_of_emptyDimension n C (Nat.sqrt n)
        (⟨(a2 + 1) * x2 + y2 - c5,
          a2 * x5 + y5 - c2, c5, c2,
          (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)
        (Or.inr (by simp; omega))
    have hstop :
        ¬ (Nat.sqrt (n / (a2 + 1)) ≤ xMin ∨
          Nat.sqrt (n / (a2 + 1)) ≥ Nat.sqrt n) := by
      rw [← hx4root]
      push_neg
      constructor <;> omega
    have hRunStep :
        weightedTopM n xMin c2 a2 c4 c5 x5 +
            weightedRun n C (Nat.sqrt n)
              (⟨(a2 + 1) * x2 + y2 - c5,
                a2 * x5 + y5 - c2, c5, c2,
                (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) +
            weightedS3 n xMin x4 (a2 + 1) y4 =
          weightedS3 n xMin x2 a2 y2 := by
      rw [hRunEmpty]
      exact weightedTopNodeStep_eq_of_sqrt_zeroHeight
        n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5
        ha2 hxMin hxMin4.le hx4x2 hx2root hx4root hx5eq
        hx4c4 (by omega) hcrossx2
        hy2 hy4 hy5 hC2form hC4form hC5form hZero
    unfold weightedTopStepExact
    simp only [if_neg hstop]
    simpa [hx2root, hy2, hx4root, hx5eq, hy4, hy5, hC2form,
      hC4form, hC5form] using hRunStep

theorem weightedTopStepExact_of_sqrtState_certificate
    (n xMin C a2 x2 y2 c2 x4 y4 x5 y5 c4 c5 : ℕ)
    (hstate : WeightedTopSquareRootState n a2 x2 y2 c2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin < x4)
    (hx4lt : x4 < Nat.sqrt n)
    (hx4x2 : x4 ≤ x2)
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hcross4x2 : c4 - c2 ≤ x2 + 1)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hCert : WeightedRunCertificate n C (Nat.sqrt n)
      (⟨(a2 + 1) * x2 + y2 - c5,
        a2 * x5 + y5 - c2, c5, c2,
        (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node)) :
    weightedTopStepExact n xMin C a2 x2 y2 c2 := by
  rcases hstate with ⟨ha2, hx2root, hy2, hC2form⟩
  have hstop : ¬
      (Nat.sqrt (n / (a2 + 1)) ≤ xMin ∨
        Nat.sqrt (n / (a2 + 1)) ≥ Nat.sqrt n) := by
    rw [← hx4root]
    push_neg
    constructor <;> omega
  have hRunStep :
      weightedTopM n xMin c2 a2 c4 c5 x5 +
          weightedRun n C (Nat.sqrt n)
            (⟨(a2 + 1) * x2 + y2 - c5,
              a2 * x5 + y5 - c2, c5, c2,
              (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) +
          weightedS3 n xMin x4 (a2 + 1) y4 =
        weightedS3 n xMin x2 a2 y2 :=
    weightedTopNodeRunStep_eq_of_sqrt
      n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 C
      ha2 hxMin hxMin4.le hx4x2 hx2root hx4root hx5eq
      hx4c4 (by omega) hx5cross hcrossx2
      hy2 hy4 hy5 hC2form hC4form hC5form hCert
  unfold weightedTopStepExact
  simp only [if_neg hstop]
  simpa [hx2root, hy2, hx4root, hx5eq, hy4, hy5, hC2form,
    hC4form, hC5form] using hRunStep

/--
Every concrete root emitted in the small-index regime satisfies the full
local invariant needed by the weighted recursion.  The offset part is the
standard AM--GM estimate; the two span boxes are exactly the root-box
inequalities, using the signed dimension identities from the loop model.
-/
theorem rootLoop_weightedRunInvariant_of_small
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    WeightedRunInvariant n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hsR : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have hsSmall3 :
      (s : ℝ) ^ 3 ≤ ((9 : ℝ) / 10000000 * t) ^ 3 :=
    pow_le_pow_left₀ (by positivity) hsSmall 3
  have hsnR : (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) ≤ (n : ℝ) := by
    calc
      (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) =
          (s : ℝ) ^ 2 * ((s : ℝ) + 1) := by ring
      _ ≤ (s : ℝ) ^ 2 * (2 * (s : ℝ)) :=
        mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
      _ = 2 * (s : ℝ) ^ 3 := by ring
      _ ≤ 2 * ((9 : ℝ) / 10000000 * t) ^ 3 :=
        mul_le_mul_of_nonneg_left hsSmall3 (by norm_num)
      _ = 2 * ((9 : ℝ) / 10000000) ^ 3 * t ^ 3 := by ring
      _ ≤ 1 * t ^ 3 := by
        exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = t ^ 3 := by ring
      _ = (n : ℝ) := by rw [hn]
  have hsn : s * s * (s + 1) ≤ n := by
    exact_mod_cast hsnR
  have hsSquare : s ≤ s * s := by
    calc
      s = s * 1 := by simp
      _ ≤ s * s := by simpa using (Nat.mul_le_mul_left s hs)
  have hsprod : s ≤ s * s * (s + 1) := by
    calc
      s ≤ s * s := hsSquare
      _ = s * s * 1 := by simp
      _ ≤ s * s * (s + 1) := Nat.mul_le_mul_left (s * s) (by omega)
  have hsleN : s ≤ n := hsprod.trans hsn
  have hdiv : 1 ≤ n / s :=
    (Nat.le_div_iff_mul_le (by omega : 0 < s)).2 (by simpa using hsleN)
  have hX2pos : 0 < rootLoopX2 n s := by
    unfold rootLoopX2
    exact Nat.sqrt_pos.mpr (by omega)
  have hDim := rootLoop_dimensions_of_small n s t hn ht hs hsSmall
  have hOff : OffInv n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) :=
    offInv_mkRoot n s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
      (rootLoopX2 n s) (rootLoopY2 n s)
      (Nat.sqrt (n / (s + 1)) + 1) (rootLoopY5 n s)
      hs (by omega) rfl rfl hX2pos rfl rfl
  have hBox : BoxAt n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) :=
    root_boxAt n s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
      (rootLoopY5 n s) (rootLoopX2 n s) (rootLoopY2 n s)
      hs hsn rfl hX2pos rfl rfl hDim.2.2.1
  have hBox' : BoxAt' n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) :=
    root_boxAt' n s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
      (rootLoopY5 n s) (rootLoopX2 n s) (rootLoopY2 n s)
      hs hsn rfl hDim.2.2.2 rfl
  refine ⟨?_, ?_, hOff, hBox, hBox', hDim.1, hDim.2.1⟩
  · simp [mkRoot, rootS, Farey.p]
  · simp [mkRoot, rootS, Farey.q]
    omega


/--
The full weighted-run invariant holds at every root actually emitted by the
top-level loop.  Unlike the small-index version, this theorem uses the exact
loop cutoff and the derived root-size inequality.
-/
theorem rootLoop_weightedRunInvariant_of_emitted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hw : 0 < rootLoopW n s) (hh : 0 < rootLoopH n s) :
    WeightedRunInvariant n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hsn := rootLoop_rootSize_of_emitted n s hn16 hs hsR
  have hsize := root_size n s hs hsn
  have hX2pos : 0 < rootLoopX2 n s := by
    unfold rootLoopX2
    exact lt_of_lt_of_le (by omega : 0 < s) hsize.2
  have hDim := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  have hOff : OffInv n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) :=
    offInv_mkRoot n s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
      (rootLoopX2 n s) (rootLoopY2 n s)
      (Nat.sqrt (n / (s + 1)) + 1) (rootLoopY5 n s)
      hs (by omega) rfl rfl hX2pos rfl rfl
  have hBox : BoxAt n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) :=
    root_boxAt n s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
      (rootLoopY5 n s) (rootLoopX2 n s) (rootLoopY2 n s)
      hs hsn rfl hX2pos rfl rfl hDim.1
  have hBox' : BoxAt' n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) :=
    root_boxAt' n s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)
      (rootLoopY5 n s) (rootLoopX2 n s) (rootLoopY2 n s)
      hs hsn rfl hDim.2 rfl
  refine ⟨?_, ?_, hOff, hBox, hBox', hw, hh⟩
  · simp [mkRoot, rootS, Farey.p]
  · simp [mkRoot, rootS, Farey.q]
    omega

/--
The sharp root entry data for an emitted loop root: both epsilon coordinates
are at most two, and both offset coordinates exceed minus two.
-/
theorem rootLoop_weightedEntryData_of_emitted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    eps1 n (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)) ≤ 2 ∧
    -2 < gOf n (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)) ∧
    eps2 n (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)) ≤ 2 ∧
    -2 < gwOf n (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hsn := rootLoop_rootSize_of_emitted n s hn16 hs hsR
  have hX2pos : 0 < rootLoopX2 n s := by
    unfold rootLoopX2
    have hsize := root_size n s hs hsn
    exact lt_of_lt_of_le (by omega : 0 < s) hsize.2
  have hDim := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  have he1 := root_eps1_le_of_rootSize n s
    (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s)
    (rootLoopY5 n s) hs hsn rfl rfl
  have he2 := root_eps2_le_of_rootSize n s
    (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s)
    (rootLoopX2 n s) (rootLoopY2 n s) hs hsn rfl hX2pos rfl rfl
  have hg := root_g_gt n s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s) (rootLoopY5 n s)
    (rootLoopX2 n s) (rootLoopY2 n s) hs rfl hDim.2 rfl
  have hgw := root_gw_gt n s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s) (rootLoopY5 n s)
    (rootLoopX2 n s) (rootLoopY2 n s) hs rfl hX2pos rfl rfl hDim.1
  exact ⟨he1, hg, he2, hgw⟩

/--
Propagate the weighted-run invariant across one real branch.  The left child
gets its width box for free from the tangent split, and the right child gets
its height box for free; the source tree's span argument supplies the other
half at each child.
-/
theorem weightedRunInvariant_children_of_branch
    (n C : ℕ) (N L R : Node)
    (hn : 0 < n) (hN : WeightedRunInvariant n N)
    (k : ℕ) (hstep : step n C N = .branch k L R)
    (hLBox'Post : BoxAt' n (postStrip n L))
    (hRBoxPost : BoxAt n (postStrip n R)) :
    WeightedRunInvariant n L ∧ WeightedRunInvariant n R := by
  obtain ⟨hwL, hhL, hwR, hhR⟩ := step_branch_pos n C N L R k hstep
  have hF := step_branch_F n C N L R k hstep
  have hOff := step_branch_inv n C N L R k hstep hN.hInv hN.hp
  have hLp : 0 < L.F.p := by
    rw [hF.1, Farey.leftChild_p]
    exact hN.hp
  have hLq : 0 < L.F.q := by
    rw [hF.1, Farey.leftChild_q]
    exact lt_of_lt_of_le hN.hp N.F.p_lt_D.le
  have hRp : 0 < R.F.p := by
    rw [hF.2, Farey.rightChild_p]
    exact lt_of_lt_of_le hN.hp N.F.p_lt_D.le
  have hRq : 0 < R.F.q := by
    rw [hF.2, Farey.rightChild_q]
    exact hN.hq
  have hLBox : BoxAt n L :=
    (boxAt_left_child n C N L R k hstep).1
  have hLBox' : BoxAt' n L :=
    (boxAt'_postStrip n L (Nat.succ_le_of_lt hhL)).1 hLBox'Post
  have hRBox' : BoxAt' n R :=
    boxAt'_right_child n C hn N L R k hstep hN.hp
      ((boxAt_postStrip n N (Nat.succ_le_of_lt hN.hw)).2 hN.hBox)
  have hRBox : BoxAt n R :=
    (boxAt_postStrip n R (Nat.succ_le_of_lt hwR)).1 hRBoxPost
  exact
    ⟨⟨hLp, hLq, hOff.1, hLBox, hLBox', hwL, hhL⟩,
      ⟨hRp, hRq, hOff.2, hRBox, hRBox', hwR, hhR⟩⟩


/--
The first branch below an emitted root supplies the correct weighted entry
bounds for its two source spines: the left child starts a left spine and the
right child starts a right spine.
-/
theorem rootLoop_branchChildWeightedEntries_of_emitted
    (n s C : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (k : ℕ) (L R : Node)
    (hstep : step n C
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .branch k L R) :
    (eps1 n L ≤ 13 / 2 ∧ -3 < gOf n L) ∧
      (eps2 n R ≤ 13 / 2 ∧ -3 < gwOf n R) := by
  let N := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s)
  have hw : 0 < rootLoopW n s := by
    by_contra h
    have hz : rootLoopW n s = 0 := Nat.eq_zero_of_not_pos h
    have hEmpty : step n C
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) =
          .leaf .empty 0 := by
      exact step_empty0 n C _ (Or.inl hz)
    rw [hEmpty] at hstep
    cases hstep
  have hh : 0 < rootLoopH n s := by
    by_contra h
    have hz : rootLoopH n s = 0 := Nat.eq_zero_of_not_pos h
    have hEmpty : step n C
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) =
          .leaf .empty 0 := by
      exact step_empty0 n C _ (Or.inr hz)
    rw [hEmpty] at hstep
    cases hstep
  have hInv := rootLoop_weightedRunInvariant_of_emitted n s hn16 hs hsR hw hh
  have hEntry := rootLoop_weightedEntryData_of_emitted n s hn16 hs hsR
  have hLeft := left_spine_entry_of n C N L R k hstep
    hInv.hInv hInv.hp (by linarith [hEntry.1])
    (by linarith [hEntry.2.1]) (Nat.succ_le_of_lt hInv.hh)
  have hRight := right_spine_entry_of n C N L R k hstep
    hInv.hInv hInv.hq (by linarith [hEntry.2.2.1])
    (by linarith [hEntry.2.2.2]) (Nat.succ_le_of_lt hInv.hw)
  exact ⟨hLeft, hRight⟩


/--
The top-loop root parameters have both weighted entry bounds required by
the left/right spine machinery.  This packages the root estimates already
proved in RootEntry and SpineEntryRoot: the two epsilons are at most 2, and
both g-coordinates are greater than -2, hence in particular greater than -3.

The small-scale hypothesis is exactly the source root range
s + 1 <= t/10000, with n = t^3.
-/
theorem mkRoot_weightedEntryBounds
    (n s w h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 1 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2)
    (hY2 : Y2 = n / X2)
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hH : (h : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
        ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)))
    (hW : (w : ℤ) =
      ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
        (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ))) :
    eps1 n (mkRoot s w h c1 c2) ≤ 13 / 2 ∧
      -3 < gOf n (mkRoot s w h c1 c2) ∧
      eps2 n (mkRoot s w h c1 c2) ≤ 13 / 2 ∧
      -3 < gwOf n (mkRoot s w h c1 c2) := by
  have hst₂ : (s : ℝ) ≤ t / 10000 := by
    linarith
  have he1 := root_eps1_le n s w h c1 c2 Y5 t hs ht ht3 hst hY5 hC1
  have he2 := root_eps2_le n s w h c1 c2 X2 Y2 t hs ht ht3 hst₂
    hX2 hX2pos hY2 hC2
  have hg := root_g_gt n s w h c1 c2 Y5 X2 Y2 hs hY5 hH hC2
  have hgw := root_gw_gt n s w h c1 c2 Y5 X2 Y2 hs
    hX2 hX2pos hY2 hC1 hW
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩


/--
The small-root scale bound gives a convenient fourth-root estimate:
if x <= t/10000 and n=t^3, then sqrt(sqrt(x*n)) >= 10x.
This is the numeric input for the two root-spine K and depth estimates.
-/
private theorem fourthRoot_ge_ten_of_small
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10000) :
    10 * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have hxt3 : x ^ 3 ≤ (t / 10000) ^ 3 :=
    pow_le_pow_left₀ hx.le hxt 3
  have hnlarge : 10000 * x ^ 3 ≤ (n : ℝ) := by
    rw [hn]
    calc
      10000 * x ^ 3 ≤ 10000 * (t / 10000) ^ 3 :=
        mul_le_mul_of_nonneg_left hxt3 (by norm_num)
      _ = (10000 / (10000 : ℝ) ^ 3) * t ^ 3 := by ring
      _ ≤ 1 * t ^ 3 :=
        mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = t ^ 3 := by ring
  have hmul := mul_le_mul_of_nonneg_left hnlarge hx.le
  have hprod : (10 * x) ^ 4 ≤ x * (n : ℝ) := by
    nlinarith [hmul]
  have hroot1 : Real.sqrt ((10 * x) ^ 4) = (10 * x) ^ 2 := by
    rw [show (10 * x) ^ 4 = ((10 * x) ^ 2) ^ 2 by ring]
    exact Real.sqrt_sq (by positivity)
  have hroot0 : Real.sqrt ((10 * x) ^ 2) = 10 * x :=
    Real.sqrt_sq (by positivity)
  calc
    10 * x = Real.sqrt ((10 * x) ^ 2) := hroot0.symm
    _ ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
      apply Real.sqrt_le_sqrt
      calc
        (10 * x) ^ 2 = Real.sqrt ((10 * x) ^ 4) := hroot1.symm
        _ ≤ Real.sqrt (x * (n : ℝ)) := Real.sqrt_le_sqrt hprod

/--
At a small top-loop root, both Farey coordinates satisfy the uniform
K-bound and depth inequality required by the weighted branch/leaf
certificate constructors. This is stated separately for p and q so it can
be used with the zero-length root spines.
-/
theorem mkRoot_weightedHKA
    (n s w h c1 c2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000) :
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) ∧
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) ∧
      ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) ∧
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
  have hs0 : 0 < s := by omega
  have hp : ((mkRoot s w h c1 c2).F.p : ℝ) = (s : ℝ) + 1 := by
    rw [mkRoot_p]
    push_cast
    ring
  have hq : ((mkRoot s w h c1 c2).F.q : ℝ) = (s : ℝ) := by
    rw [mkRoot_q]
  have hKNat : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    simp [mkRoot, rootS, Farey.K]
    omega
  have hK : ((mkRoot s w h c1 c2).F.K : ℝ) = 2 * (s : ℝ) + 1 := by
    rw [hKNat]
    push_cast
    ring
  have hpPos : 0 < (s : ℝ) + 1 := by positivity
  have hqPos : 0 < (s : ℝ) := by exact_mod_cast hs0
  have hpCoordPos : 0 < ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    exact hpPos
  have hqCoordPos : 0 < ((mkRoot s w h c1 c2).F.q : ℝ) := by
    rw [hq]
    exact hqPos
  have hstq : (s : ℝ) ≤ t / 10000 := by linarith
  have hBp :
      10 * ((s : ℝ) + 1) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    simpa [hp] using
      (fourthRoot_ge_ten_of_small ((s : ℝ) + 1) n t hpPos ht ht3 hst)
  have hBq :
      10 * (s : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    simpa [hq] using
      (fourthRoot_ge_ten_of_small (s : ℝ) n t hqPos ht ht3 hstq)
  have hKleP : 2 * s + 1 ≤ 2 * (s + 1) := by omega
  have hKleQ : 2 * s + 1 ≤ 3 * s := by omega
  have hKlePR : (2 * (s : ℝ) + 1) ≤ 2 * ((s : ℝ) + 1) := by
    exact_mod_cast hKleP
  have hKleQR : (2 * (s : ℝ) + 1) ≤ 3 * (s : ℝ) := by
    exact_mod_cast hKleQ
  have hAp :
      3 * ((s : ℝ) + 1) <
        (4 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    nlinarith [hBp, hpPos]
  have hAq :
      3 * (s : ℝ) <
        (4 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    nlinarith [hBq, hqPos]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hK]
    calc
      2 * (s : ℝ) + 1 ≤ 2 * ((s : ℝ) + 1) := hKlePR
      _ ≤ (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
            nlinarith [hBp]
  · have hAp' := hAp
    rw [← hp] at hAp'
    calc
      3 = (3 * ((mkRoot s w h c1 c2).F.p : ℝ)) /
            ((mkRoot s w h c1 c2).F.p : ℝ) := by
              field_simp [hpCoordPos.ne']
      _ <
          ((4 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n))) /
              ((mkRoot s w h c1 c2).F.p : ℝ) :=
        div_lt_div_of_pos_right hAp' hpCoordPos
      _ = (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) := by ring
  · rw [hK]
    calc
      2 * (s : ℝ) + 1 ≤ 3 * (s : ℝ) := hKleQR
      _ ≤ (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
            nlinarith [hBq]
  · have hAq' := hAq
    rw [← hq] at hAq'
    calc
      3 = (3 * ((mkRoot s w h c1 c2).F.q : ℝ)) /
            ((mkRoot s w h c1 c2).F.q : ℝ) := by
              field_simp [hqCoordPos.ne']
      _ <
          ((4 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n))) /
              ((mkRoot s w h c1 c2).F.q : ℝ) :=
        div_lt_div_of_pos_right hAq' hqCoordPos
      _ = (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by ring


/--
A zero-length left/right spine package for a node.  It is useful at the
top-loop roots, where the root-entry estimates are supplied separately and
the spine iteration hypotheses are vacuous.
-/
theorem weightedRun_zeroLengthSpines
    (n : ℕ) (N : Node)
    (hI : OffInv n N) (hw : 0 < N.w) (hh : 0 < N.h)
    (hp : 0 < N.F.p) (hq : 0 < N.F.q) :
    IsLeftSpine n (fun _ : ℕ => N) 0 ∧
      IsRightSpine n (fun _ : ℕ => N) 0 := by
  constructor
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      have hj0 : j = 0 := by omega
      simpa [hj0] using hI
    · intro j hj
      have hj0 : j = 0 := by omega
      simpa [hj0] using (Nat.succ_le_of_lt hh)
    · intro j hj
      have hj0 : j = 0 := by omega
      simpa [hj0] using hp
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      have hj0 : j = 0 := by omega
      simpa [hj0] using hI
    · intro j hj
      have hj0 : j = 0 := by omega
      simpa [hj0] using (Nat.succ_le_of_lt hw)
    · intro j hj
      have hj0 : j = 0 := by omega
      simpa [hj0] using hq


/--
A branch certificate at a node whose two source spines have length zero.
This is the local adapter used at the actual top-loop roots: the box facts
come from the weighted invariant, while entry and HKA bounds are supplied
at the node itself.
-/
theorem weightedRunCertificate_branch_of_zeroLengthSpines
    (n C fuel : ℕ) (N L R : Node)
    (hInv : WeightedRunInvariant n N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (eL : eps1 n N ≤ 13 / 2) (gL : -3 < gOf n N)
    (eR : eps2 n N ≤ 13 / 2) (gwR : -3 < gwOf n N)
    (hKL :
      ((N.F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n))))
    (hAL :
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) /
            (N.F.p : ℝ)))
    (hKR :
      ((N.F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt ((N.F.q : ℝ) * n))))
    (hAR :
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt ((N.F.q : ℝ) * n)) /
            (N.F.q : ℝ)))
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ (postStrip n N).h)
    (hu7w : u4 + 1 + v5 ≤ (postStrip n N).w)
    (hu4raw : u4 + (postStrip n N).c1 = (postStrip n N).u4Raw n)
    (hV4 : ((postStrip n N).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n N).Vfloor n (u4 + 1)).toNat = v5)
    (hn : 0 < n)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  let A : ℕ → Node := fun _ => N
  have hSpines := weightedRun_zeroLengthSpines n N
    hInv.hInv hInv.hw hInv.hh hInv.hp hInv.hq
  have hBoxLPost : ∀ j, j ≤ 0 → BoxAt' n (postStrip n (A j)) := by
    intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using
      (weightedBoxAt'_postStrip n N (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
  have hBoxRPost : ∀ j, j ≤ 0 → BoxAt n (postStrip n (A j)) := by
    intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using
      (weightedBoxAt_postStrip n N (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have hKL' : ∀ j, j ≤ 0 →
      ((A j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((A j).F.p : ℝ) * n)) := by
    intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hKL
  have hAL' : ∀ (j : ℕ), j ≤ 0 →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((A j).F.p : ℝ) * n)) /
            ((A j).F.p : ℝ)) := by
    intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hAL
  have hKR' : ∀ j, j ≤ 0 →
      ((A j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((A j).F.q : ℝ) * n)) := by
    intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hKR
  have hAR' : ∀ (j : ℕ), j ≤ 0 →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((A j).F.q : ℝ) * n)) /
            ((A j).F.q : ℝ)) := by
    intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hAR
  exact weightedRunCertificate_branch_of_spines
    n C fuel N L R hInv k hstep A A 0 0 0 0
    hSpines.1 hSpines.2 rfl le_rfl rfl le_rfl
    eL gL eR gwR hBoxLPost hBoxRPost
    hKL' hAL' hKR' hAR'
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5 hn hLeft hRight

/--
Build the first branch certificate directly from a small top-loop root.
The only recursive inputs are certificates for the two children; root
invariant, one-spine entry bounds, and the zero-length HKA bounds are all
derived from the small-root hypotheses.
-/
theorem rootLoop_weightedRunCertificate_branch_of_small
    (n s C fuel : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (L R : Node) (k : ℕ)
    (hstep : step n C
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .branch k L R)
    (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).h)
    (hu7w : u4 + 1 + v5 ≤
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).w)
    (hu4raw : u4 +
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).c1 =
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).u4Raw n)
    (hV4 : ((postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).Vfloor n u4).toNat = v4)
    (hV5 : ((postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).Vfloor n (u4 + 1)).toNat = v5)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hsR : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have htwo : (2 : ℝ) ≤ (s : ℝ) + 1 := by
    exact_mod_cast (show 2 ≤ s + 1 by omega)
  have htOne : (1 : ℝ) ≤ t := by
    linarith
  have hsSmall3 :
      (s : ℝ) ^ 3 ≤ ((9 : ℝ) / 10000000 * t) ^ 3 :=
    pow_le_pow_left₀ (by positivity) hsSmall 3
  have hsnR : (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) ≤ (n : ℝ) := by
    calc
      (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) =
          (s : ℝ) ^ 2 * ((s : ℝ) + 1) := by ring
      _ ≤ (s : ℝ) ^ 2 * (2 * (s : ℝ)) :=
        mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
      _ = 2 * (s : ℝ) ^ 3 := by ring
      _ ≤ 2 * ((9 : ℝ) / 10000000 * t) ^ 3 :=
        mul_le_mul_of_nonneg_left hsSmall3 (by norm_num)
      _ = (2 * ((9 : ℝ) / 10000000) ^ 3) * t ^ 3 := by ring
      _ ≤ 1 * t ^ 3 :=
        mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = t ^ 3 := by ring
      _ = (n : ℝ) := by rw [hn]
  have hsn : s * s * (s + 1) ≤ n := by
    exact_mod_cast hsnR
  have hsSquare : s ≤ s * s := by
    calc
      s = s * 1 := by simp
      _ ≤ s * s := Nat.mul_le_mul_left s hs
  have hsprod : s ≤ s * s * (s + 1) := by
    calc
      s ≤ s * s := hsSquare
      _ = s * s * 1 := by simp
      _ ≤ s * s * (s + 1) := Nat.mul_le_mul_left (s * s) (by omega)
  have hsleN : s ≤ n := hsprod.trans hsn
  have hdiv : 1 ≤ n / s :=
    (Nat.le_div_iff_mul_le (by omega : 0 < s)).2 (by simpa using hsleN)
  have hX2pos : 0 < rootLoopX2 n s := by
    unfold rootLoopX2
    exact Nat.sqrt_pos.mpr (by omega)
  have hDim := rootLoop_dimensions_of_small n s t hn ht hs hsSmall
  have hEntry := mkRoot_weightedEntryBounds
    n s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s)
    (rootLoopY5 n s) (rootLoopX2 n s) (rootLoopY2 n s) t
    hs htOne hn hst rfl rfl hX2pos rfl rfl rfl
    hDim.2.2.2 hDim.2.2.1
  have hKA := mkRoot_weightedHKA
    n s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s) t hs ht hn hst
  have hnPos : 0 < n := by
    have hnR : (0 : ℝ) < (n : ℝ) := by rw [hn]; positivity
    exact_mod_cast hnR
  rcases hEntry with ⟨eL, gL, eR, gwR⟩
  rcases hKA with ⟨hKL, hAL, hKR, hAR⟩
  exact weightedRunCertificate_branch_of_zeroLengthSpines
    n C fuel
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s))
    L R
    (rootLoop_weightedRunInvariant_of_small n s t hn ht hs hsSmall)
    k hstep eL gL eR gwR hKL hAL hKR hAR
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5 hnPos
    hLeft hRight



/--
The root branch constructor with its split coordinates recovered directly
from the concrete recursive step.  This leaves only the two recursive child
certificates as caller-supplied data.
-/
theorem rootLoop_weightedRunCertificate_branch_of_small_auto
    (n s C fuel : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (L R : Node) (k : ℕ)
    (hstep : step n C
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .branch k L R)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  rcases step_branch_splitCoordinates n C
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) L R k hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩
  exact rootLoop_weightedRunCertificate_branch_of_small
    n s C fuel t hs ht hn hsSmall hst L R k hstep
    u4 v4 v5 hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5 hLeft hRight


/--
An emitted root in the small initial segment is exactly a RootData object
for the source tree-span induction.  This packages the integer loop
coordinates directly; the only inequalities used are the root-size bound
and the small-index gap already proved for the Python root formulas.
-/
theorem rootLoop_rootData_of_small
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    RootData n
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have ht : 0 < t := by linarith
  have hsR : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have hsSmall3 :
      (s : ℝ) ^ 3 ≤ ((9 : ℝ) / 10000000 * t) ^ 3 :=
    pow_le_pow_left₀ (by positivity) hsSmall 3
  have hsnR : (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) ≤ (n : ℝ) := by
    calc
      (s : ℝ) * (s : ℝ) * ((s : ℝ) + 1) =
          (s : ℝ) ^ 2 * ((s : ℝ) + 1) := by ring
      _ ≤ (s : ℝ) ^ 2 * (2 * (s : ℝ)) := by
        apply mul_le_mul_of_nonneg_left
        · linarith [hsR]
        · positivity
      _ = 2 * (s : ℝ) ^ 3 := by ring
      _ ≤ 2 * ((9 : ℝ) / 10000000 * t) ^ 3 :=
        mul_le_mul_of_nonneg_left hsSmall3 (by norm_num)
      _ = (2 * ((9 : ℝ) / 10000000) ^ 3) * t ^ 3 := by ring
      _ ≤ 1 * t ^ 3 := by
        exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = (n : ℝ) := by rw [hn]; ring
  have hsn : s * s * (s + 1) ≤ n := by
    exact_mod_cast hsnR
  have hst : (s : ℝ) + 1 ≤ t / 10000 := by
    have hmargin :
        (9 : ℝ) / 10000000 * t + 1 ≤ t / 10000 := by
      nlinarith [htLarge]
    linarith [hsSmall, hmargin]
  have hDim := rootLoop_dimensions_of_small n s t hn ht hs hsSmall
  have hsize := root_size n s hs hsn
  have hX2pos : 0 < rootLoopX2 n s := by
    unfold rootLoopX2
    exact lt_of_lt_of_le (by omega) hsize.2
  refine ⟨s, rootLoopW n s, rootLoopH n s, rootLoopC1 n s,
    rootLoopC2 n s, rootLoopY5 n s, rootLoopX2 n s, rootLoopY2 n s,
    t, ?_⟩
  refine ⟨hs, by linarith, hn, hst, rfl, hX2pos, rfl, rfl, rfl, rfl,
    hDim.2.2.1, hDim.2.2.2, ?_, ?_, hsn, rfl⟩
  · omega
  · omega

/--
The actual weighted top-loop root has the TreeSpan3 certificate used by
the existing two-spine induction.  The hypotheses are precisely the
small-prefix scale conditions used in the source lower-bound argument.
-/
theorem rootLoop_treeSpan3_of_small
    (n s fuel : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    TreeSpan3 n 10 fuel Kind.root
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hcube :
      (1562500000000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) htLarge 3
  have hnLargeR : (1000000 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    exact le_trans (by norm_num) hcube
  have hnLarge : 1000000 ≤ n := by
    exact_mod_cast hnLargeR
  have hRoot := rootLoop_rootData_of_small n s t hn htLarge hs hsSmall
  exact treeSpan3_root n 10 (by norm_num) hnLarge
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)) hRoot fuel

/-- The span-law TreeSpan required by the global fallback estimate follows
from the same concrete weighted-loop root data. -/
theorem rootLoop_treeSpan_of_small
    (n s fuel : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    TreeSpan n 10 fuel
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hcube :
      (1562500000000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) htLarge 3
  have hnLargeR : (1000000 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    exact le_trans (by norm_num) hcube
  have hnLarge : 1000000 ≤ n := by
    exact_mod_cast hnLargeR
  have hRoot := rootLoop_rootData_of_small n s t hn htLarge hs hsSmall
  exact treeSpan_root n 10 (by norm_num) hnLarge
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
      (rootLoopC1 n s) (rootLoopC2 n s)) hRoot fuel



/-!
## Recursive assembly of weighted certificates

The local certificate constructors are now complete.  This section gives
the corresponding tree induction.  Its two explicit global inputs are:
(1) a node-data provider, containing the weighted invariant and the two
sharp-HKA source spines at every node in its left/right contexts; and
(2) a genuine fuel bound for the recursion tree.  Keeping these hypotheses
explicit prevents the finite recursion depth or terminal-node geometry
from being hidden in a certificate.
-/

/-- The two source spines and all estimates consumed by the local weighted
certificate constructors, based at a particular node. -/
structure WeightedRunSpineData (n : ℕ) (N : Node) where
  leftNodes : ℕ → Node
  rightNodes : ℕ → Node
  leftLength : ℕ
  rightLength : ℕ
  leftIndex : ℕ
  rightIndex : ℕ
  leftSpine : IsLeftSpine n leftNodes leftLength
  rightSpine : IsRightSpine n rightNodes rightLength
  leftNode_eq : leftNodes leftIndex = N
  rightNode_eq : rightNodes rightIndex = N
  leftIndex_le : leftIndex ≤ leftLength
  rightIndex_le : rightIndex ≤ rightLength
  leftEps : eps1 n (leftNodes 0) ≤ 13 / 2
  leftOffset : -3 < gOf n (leftNodes 0)
  rightEps : eps2 n (rightNodes 0) ≤ 13 / 2
  rightOffset : -3 < gwOf n (rightNodes 0)
  leftBoxes : ∀ j, j ≤ leftLength →
    BoxAt' n (postStrip n (leftNodes j))
  rightBoxes : ∀ j, j ≤ rightLength →
    BoxAt n (postStrip n (rightNodes j))
  leftK : ∀ j, j ≤ leftLength →
    ((leftNodes j).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((leftNodes j).F.p : ℝ) * n))
  leftDepth : ∀ j, j ≤ leftLength →
    3 + (j : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((leftNodes j).F.p : ℝ) * n)) /
        ((leftNodes j).F.p : ℝ))
  rightK : ∀ j, j ≤ rightLength →
    ((rightNodes j).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((rightNodes j).F.q : ℝ) * n))
  rightDepth : ∀ j, j ≤ rightLength →
    3 + (j : ℝ) < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((rightNodes j).F.q : ℝ) * n)) /
        ((rightNodes j).F.q : ℝ))

/-- All geometric information needed at one node of the weighted recursion. -/
structure WeightedRunNodeData (n C : ℕ) (N : Node) where
  invariant : WeightedRunInvariant n N
  spines : WeightedRunSpineData n N

/-- Exact recursive depth condition for a certificate with fuel + 1
units of fuel.  At the last available layer the node must be a leaf. -/
def WeightedRunFuelBound (n C : ℕ) : ℕ → Node → Prop
  | 0, N => ∃ k w, step n C N = .leaf k w
  | fuel + 1, N =>
      match step n C N with
      | .leaf _ _ => True
      | .branch _ L R =>
          WeightedRunFuelBound n C fuel L ∧
            WeightedRunFuelBound n C fuel R

/-- A leaf certificate assembled directly from the node's two weighted
source spines. -/
theorem weightedRunCertificate_leaf_of_nodeData
    (n C fuel : ℕ) (N : Node)
    (d : WeightedRunNodeData n C N)
    (hn : 0 < n)
    (hstep : ∃ k w, step n C N = .leaf k w) :
    WeightedRunCertificate n C (fuel + 1) N := by
  rcases hstep with ⟨k, w, hs⟩
  cases k with
  | empty =>
      exact WeightedRunCertificate.empty d.invariant ⟨w, hs⟩
  | terminal =>
      exact weightedRunCertificate_terminal_of_spines
        n C fuel N d.invariant ⟨w, hs⟩
        d.spines.leftNodes d.spines.rightNodes
        d.spines.leftLength d.spines.rightLength
        d.spines.leftIndex d.spines.rightIndex
        d.spines.leftSpine d.spines.rightSpine
        d.spines.leftNode_eq d.spines.leftIndex_le
        d.spines.rightNode_eq d.spines.rightIndex_le
        d.spines.leftEps d.spines.leftOffset
        d.spines.rightEps d.spines.rightOffset
        d.spines.leftBoxes d.spines.rightBoxes
        d.spines.leftK d.spines.leftDepth
        d.spines.rightK d.spines.rightDepth hn
  | fallback r =>
      exact weightedRunCertificate_fallback_of_spines
        n C fuel N d.invariant ⟨r, w, hs⟩
        d.spines.leftNodes d.spines.rightNodes
        d.spines.leftLength d.spines.rightLength
        d.spines.leftIndex d.spines.rightIndex
        d.spines.leftSpine d.spines.rightSpine
        d.spines.leftNode_eq d.spines.leftIndex_le
        d.spines.rightNode_eq d.spines.rightIndex_le
        d.spines.leftEps d.spines.leftOffset
        d.spines.rightEps d.spines.rightOffset
        d.spines.leftBoxes d.spines.rightBoxes
        d.spines.leftK d.spines.leftDepth
        d.spines.rightK d.spines.rightDepth hn

/-- A branch certificate assembled from the node's two weighted source
spines and certificates for its two children. -/
theorem weightedRunCertificate_branch_of_nodeData
    (n C fuel : ℕ) (N L R : Node)
    (d : WeightedRunNodeData n C N)
    (k : ℕ)
    (hstep : step n C N = .branch k L R)
    (hn : 0 < n)
    (hLeft : WeightedRunCertificate n C fuel L)
    (hRight : WeightedRunCertificate n C fuel R) :
    WeightedRunCertificate n C (fuel + 1) N := by
  exact weightedRunCertificate_branch_of_spines_auto
    n C fuel N L R d.invariant k hstep
    d.spines.leftNodes d.spines.rightNodes
    d.spines.leftLength d.spines.rightLength
    d.spines.leftIndex d.spines.rightIndex
    d.spines.leftSpine d.spines.rightSpine
    d.spines.leftNode_eq d.spines.leftIndex_le
    d.spines.rightNode_eq d.spines.rightIndex_le
    d.spines.leftEps d.spines.leftOffset
    d.spines.rightEps d.spines.rightOffset
    d.spines.leftBoxes d.spines.rightBoxes
    d.spines.leftK d.spines.leftDepth
    d.spines.rightK d.spines.rightDepth hn hLeft hRight

/--
Construct a weighted certificate for the whole finite recursion tree.

The node-data provider is indexed by the actual left/right source-spine
contexts.  On a branch, those contexts are extended in exactly the same
way as in treeSpan3_ind; the opposite context is restarted at the new
child, whose head is respectively a left or right child of the parent.
-/
theorem weightedRunCertificate_of_spineData
    (n C : ℕ) (hC : C = 10) (hn : 0 < n) :
    ∀ (fuel : ℕ) (N : Node),
      WeightedRunFuelBound n C fuel N →
      (∀ M, LCtx n C 0 M → RCtx n C 0 M →
        WeightedRunNodeData n C M) →
      LCtx n C 0 N → RCtx n C 0 N →
      WeightedRunCertificate n C (fuel + 1) N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N hFuel hData hL hR
      exact weightedRunCertificate_leaf_of_nodeData
        n C 0 N (hData N hL hR) hn hFuel
  | succ fuel ih =>
      intro N hFuel hData hL hR
      rcases hs : step n C N with ⟨kk, wk⟩ | ⟨w, L, R⟩
      · exact weightedRunCertificate_leaf_of_nodeData
          n C (fuel + 1) N (hData N hL hR) hn ⟨kk, wk, hs⟩
      · simp [WeightedRunFuelBound, hs] at hFuel
        have hInv := (hData N hL hR).invariant
        have hd := step_branch_dims n C N L R w hs
        rw [hC] at hd
        have hw11 : 11 ≤ N.w := by
          have hpost := postStrip_w_le n N
          omega
        have hh11 : 11 ≤ N.h := by
          have hpost := postStrip_h_le n N
          omega
        have hLctx1 := lctx_extend n C N L R w hs hw11 hL
        have hRctx1 := rctx_extend n C N L R w hs hh11 hR
        have hRctxL : RCtx n C 0 L :=
          rctx_head n C L (Or.inr ⟨N, R, w, hs, hInv.hInv, hInv.hp⟩)
        have hLctxR : LCtx n C 0 R :=
          lctx_head n C R (Or.inr ⟨N, L, w, hs, hInv.hInv, hInv.hp⟩)
        have hLeft : WeightedRunCertificate n C (fuel + 1) L :=
          ih L hFuel.1 hData (lctx_mono n C L hLctx1) hRctxL
        have hRight : WeightedRunCertificate n C (fuel + 1) R :=
          ih R hFuel.2 hData hLctxR (rctx_mono n C R hRctx1)
        exact weightedRunCertificate_branch_of_nodeData
          n C (fuel + 1) N L R (hData N hL hR) w hs hn hLeft hRight


/-!
## A concrete finite-fuel bound

Each branch splits the dimensions so that the left child's width-plus-height
is strictly below the parent's height, and the right child's width-plus-height
is strictly below the parent's width.  This gives a uniform termination
bound that does not depend on any HKA or span estimate.
-/

/-- A certified recursion tree remains certified when extra fuel is added. -/
theorem weightedRunFuelBound_mono
    (n C fuel₁ fuel₂ : ℕ) (N : Node)
    (hle : fuel₁ ≤ fuel₂)
    (hFuel : WeightedRunFuelBound n C fuel₁ N) :
    WeightedRunFuelBound n C fuel₂ N := by
  induction fuel₂ generalizing fuel₁ N with
  | zero =>
      have hEq : fuel₁ = 0 := by omega
      subst fuel₁
      exact hFuel
  | succ fuel₂ ih =>
      cases fuel₁ with
      | zero =>
          rcases hFuel with ⟨k, w, hLeaf⟩
          rcases hs : step n C N with ⟨k', w'⟩ | ⟨w', L, R⟩
          · simp [WeightedRunFuelBound, hs]
          · rw [hs] at hLeaf
            cases hLeaf
      | succ fuel₁ =>
          have hle' : fuel₁ ≤ fuel₂ := by omega
          rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
          · simp [WeightedRunFuelBound, hs]
          · simp only [WeightedRunFuelBound, hs] at hFuel ⊢
            exact ⟨ih fuel₁ L hle' hFuel.1, ih fuel₁ R hle' hFuel.2⟩

/-- Every node has a finite weighted-run recursion tree; the sum of its two
rectangle dimensions plus one is sufficient fuel. -/
theorem weightedRunFuelBound_of_dimensions
    (n C : ℕ) :
    ∀ N : Node,
      WeightedRunFuelBound n C (N.w + N.h + 1) N := by
  have hStrong :
      ∀ m : ℕ, ∀ N : Node, N.w + N.h = m →
        WeightedRunFuelBound n C (m + 1) N := by
    intro m
    induction m using Nat.strong_induction_on with
    | ind m ih =>
        intro N hmeasure
        rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
        · simp [WeightedRunFuelBound, hs]
        · obtain ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w,
              hu4raw, hV4, hV5⟩ :=
            step_branch_splitCoordinates n C N L R w hs
          have hChildren :=
            step_branch_children_of_coordinates n C N L R w
              u4 v4 v5 hs hu4raw hV4 hV5
          have hPostW : (postStrip n N).w ≤ N.w :=
            postStrip_w_le n N
          have hPostH : (postStrip n N).h ≤ N.h :=
            postStrip_h_le n N
          have hLeftMeasure : L.w + L.h < m := by
            rw [hChildren.1]
            simp only [Node.child1]
            rw [← hmeasure]
            omega
          have hRightMeasure : R.w + R.h < m := by
            rw [hChildren.2]
            simp only [Node.child2]
            rw [← hmeasure]
            omega
          have hLeftSmall :=
            ih (L.w + L.h) hLeftMeasure L rfl
          have hRightSmall :=
            ih (R.w + R.h) hRightMeasure R rfl
          have hLeftFuel :
              WeightedRunFuelBound n C m L :=
            weightedRunFuelBound_mono n C
              (L.w + L.h + 1) m L (by omega) hLeftSmall
          have hRightFuel :
              WeightedRunFuelBound n C m R :=
            weightedRunFuelBound_mono n C
              (R.w + R.h + 1) m R (by omega) hRightSmall
          simpa [WeightedRunFuelBound, hs] using
            (show WeightedRunFuelBound n C m L ∧
              WeightedRunFuelBound n C m R from
                ⟨hLeftFuel, hRightFuel⟩)
  intro N
  exact hStrong (N.w + N.h) N rfl



/-!
## Fitting emitted root recursion inside the top-level square-root fuel

At a concrete root the two dimensions telescope: their sum is the gap between
the old and new square-root abscissae.  This puts the exact finite recursion
tree inside the `Nat.sqrt n` fuel used by the top-level evaluator.
-/

/-- The dimension sum of any admissible top-loop root leaves room for two
extra units of recursion fuel inside `Nat.sqrt n`. -/
theorem rootData_dimension_sum_le_sqrt
    (n : ℕ) (N : Node) (hRoot : RootData n N) :
    N.w + N.h + 2 ≤ Nat.sqrt n := by
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs, ht, ht3, hst,
    hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ :=
      hRoot
  have hss : 1 ≤ s * s := by nlinarith
  have hmul : s + 1 ≤ s * s * (s + 1) := by
    have hmul' : 1 * (s + 1) ≤ (s * s) * (s + 1) :=
      Nat.mul_le_mul_right (s + 1) hss
    simpa using hmul'
  have hden : 1 ≤ n / (s + 1) :=
    (Nat.le_div_iff_mul_le (by omega : 0 < s + 1)).2
      (by simpa using hmul.trans hsn)
  have hsqrt1 : 1 ≤ Nat.sqrt (n / (s + 1)) := by
    apply Nat.le_sqrt.2
    simpa using hden
  have hX5 : 2 ≤ Nat.sqrt (n / (s + 1)) + 1 := by omega
  have hsumZ :
      ((w0 + h : ℕ) : ℤ) +
        ((Nat.sqrt (n / (s + 1)) + 1 : ℕ) : ℤ) =
          (X2 : ℤ) := by
    rw [Nat.cast_add, hW, hH]
    push_cast
    ring
  have hsum :
      w0 + h + (Nat.sqrt (n / (s + 1)) + 1) = X2 := by
    exact_mod_cast hsumZ
  have hX2sq : X2 * X2 ≤ n := by
    rw [hX2]
    exact (Nat.sqrt_le _).trans (Nat.div_le_self n s)
  have hX2le : X2 ≤ Nat.sqrt n := by
    apply Nat.le_sqrt.2
    simpa [pow_two] using hX2sq
  have hbound : w0 + h + 2 ≤ Nat.sqrt n := by
    omega
  rw [hN]
  simpa [mkRoot] using hbound

/-- The wide head-root scale still leaves enough fuel for its recursion tree. -/
theorem rootDataWide_dimension_sum_le_sqrt
    (n : ℕ) (N : Node) (hRoot : RootDataWide n N) :
    N.w + N.h + 2 ≤ Nat.sqrt n := by
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t, hs, ht, ht3, hst,
    hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ :=
      hRoot
  have hss : 1 ≤ s * s := by nlinarith
  have hmul : s + 1 ≤ s * s * (s + 1) := by
    have hmul' : 1 * (s + 1) ≤ (s * s) * (s + 1) :=
      Nat.mul_le_mul_right (s + 1) hss
    simpa using hmul'
  have hden : 1 ≤ n / (s + 1) :=
    (Nat.le_div_iff_mul_le (by omega : 0 < s + 1)).2
      (by simpa using hmul.trans hsn)
  have hsqrt1 : 1 ≤ Nat.sqrt (n / (s + 1)) := by
    apply Nat.le_sqrt.2
    simpa using hden
  have hX5 : 2 ≤ Nat.sqrt (n / (s + 1)) + 1 := by omega
  have hsumZ :
      ((w0 + h : ℕ) : ℤ) +
        ((Nat.sqrt (n / (s + 1)) + 1 : ℕ) : ℤ) =
          (X2 : ℤ) := by
    rw [Nat.cast_add, hW, hH]
    push_cast
    ring
  have hsum :
      w0 + h + (Nat.sqrt (n / (s + 1)) + 1) = X2 := by
    exact_mod_cast hsumZ
  have hX2sq : X2 * X2 ≤ n := by
    rw [hX2]
    exact (Nat.sqrt_le _).trans (Nat.div_le_self n s)
  have hX2le : X2 ≤ Nat.sqrt n := by
    apply Nat.le_sqrt.2
    simpa [pow_two] using hX2sq
  have hbound : w0 + h + 2 ≤ Nat.sqrt n := by
    omega
  rw [hN]
  simpa [mkRoot] using hbound

/-- Certificate depth can be increased without changing any geometric data. -/
theorem weightedRunCertificate_mono
    (n C fuel₁ fuel₂ : ℕ) (N : Node)
    (hle : fuel₁ ≤ fuel₂)
    (hCert : WeightedRunCertificate n C fuel₁ N) :
    WeightedRunCertificate n C fuel₂ N := by
  induction fuel₂ generalizing fuel₁ N with
  | zero =>
      have hEq : fuel₁ = 0 := by omega
      subst fuel₁
      exact hCert
  | succ fuel₂ ih =>
      cases fuel₁ with
      | zero =>
          cases hCert
      | succ fuel₁ =>
          have hle' : fuel₁ ≤ fuel₂ := by omega
          cases hCert with
          | empty hInv hstep =>
              exact WeightedRunCertificate.empty hInv hstep
          | terminal hInv hstep hVOutside hUOutside =>
              exact WeightedRunCertificate.terminal
                hInv hstep hVOutside hUOutside
          | fallback hInv hstep hVOutside hUOutside =>
              exact WeightedRunCertificate.fallback
                hInv hstep hVOutside hUOutside
          | branch L R hInv hstep u4 v4 v5 hu4raw hV4 hV5 hGeom
              hLeft hRight =>
              exact WeightedRunCertificate.branch
                L R hInv hstep u4 v4 v5 hu4raw hV4 hV5 hGeom
                (ih fuel₁ L hle' hLeft)
                (ih fuel₁ R hle' hRight)

/--
For a genuine root head, the finite-dimensional fuel bound and the root
dimension identity give a certificate at exactly the `Nat.sqrt n` fuel used
by the top-level run.  The only remaining hypothesis is the global provider
of weighted node/spine data in the two contexts.
-/
theorem weightedRunCertificate_of_rootData_spineData
    (n : ℕ) (N : Node) (hn : 0 < n)
    (hRoot : RootData n N)
    (hData : ∀ M, LCtx n 10 0 M → RCtx n 10 0 M →
      WeightedRunNodeData n 10 M) :
    WeightedRunCertificate n 10 (Nat.sqrt n) N := by
  have hBudget := rootData_dimension_sum_le_sqrt n N hRoot
  have hFuel :
      WeightedRunFuelBound n 10 (N.w + N.h + 1) N :=
    weightedRunFuelBound_of_dimensions n 10 N
  have hL : LCtx n 10 0 N :=
    lctx_head n 10 N (Or.inl hRoot)
  have hR : RCtx n 10 0 N :=
    rctx_head n 10 N (Or.inl hRoot)
  have hCert := weightedRunCertificate_of_spineData
    n 10 rfl hn (N.w + N.h + 1) N hFuel hData hL hR
  have hCertSmall :
      WeightedRunCertificate n 10 (N.w + N.h + 2) N := by
    change WeightedRunCertificate n 10
      ((N.w + N.h + 1) + 1) N
    exact hCert
  exact weightedRunCertificate_mono n 10
    (N.w + N.h + 2) (Nat.sqrt n) N (by omega) hCertSmall



/-!
## Sharp weighted data at an actual top-loop root

The root scale is much stronger than the coarse factor-ten estimate used
elsewhere: if x ≤ t/10000 and n=t³, then the fourth root of x*n is at
least 1000*x.  This gives the sharp 39/250 K coefficient and the 4/5
depth bound already at a root, for both Farey coordinates.
-/

/-- The fourth-root estimate at the root scale. -/
private theorem weightedFourthRoot_ge_1000
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (_ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10000) :
    1000 * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have htx : 10000 * x ≤ t := by nlinarith
  have hpow : (10000 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) htx 3
  have hprod : (1000 * x) ^ 4 ≤ x * (n : ℝ) := by
    calc
      (1000 * x) ^ 4 = x * (10000 * x) ^ 3 := by ring
      _ ≤ x * t ^ 3 :=
        mul_le_mul_of_nonneg_left hpow hx.le
      _ = x * (n : ℝ) := by rw [hn]
  have hsqrt4 :
      Real.sqrt ((1000 * x) ^ 4) = (1000 * x) ^ 2 := by
    rw [show (1000 * x) ^ 4 = ((1000 * x) ^ 2) ^ 2 by ring]
    exact Real.sqrt_sq (by positivity)
  have hsqrt2 :
      Real.sqrt ((1000 * x) ^ 2) = 1000 * x :=
    Real.sqrt_sq (by positivity)
  calc
    1000 * x = Real.sqrt ((1000 * x) ^ 2) := hsqrt2.symm
    _ ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
      apply Real.sqrt_le_sqrt
      calc
        (1000 * x) ^ 2 = Real.sqrt ((1000 * x) ^ 4) := hsqrt4.symm
        _ ≤ Real.sqrt (x * (n : ℝ)) := Real.sqrt_le_sqrt hprod

/-- A fourth-root lower bound at the wide root scale x ≤ t/10. -/
private theorem weightedFourthRoot_ge_21over4_of_tenth
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10) :
    (21 / 4 : ℝ) * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have hten : 10 * x ≤ t := by nlinarith
  have hcube : (10 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) hten 3
  have hcubeX := mul_le_mul_of_nonneg_left hcube hx.le
  have hcoef : (21 / 4 : ℝ) ^ 4 ≤ 1000 := by norm_num
  have hprod : ((21 / 4 : ℝ) * x) ^ 4 ≤ x * (n : ℝ) := by
    rw [hn]
    calc
      ((21 / 4 : ℝ) * x) ^ 4 =
          ((21 / 4 : ℝ) ^ 4) * x ^ 4 := by ring
      _ ≤ 1000 * x ^ 4 :=
        mul_le_mul_of_nonneg_right hcoef (by positivity)
      _ = x * (10 * x) ^ 3 := by ring
      _ ≤ x * t ^ 3 := by
        simpa [mul_comm] using hcubeX
  have hroot4 :
      Real.sqrt (((21 / 4 : ℝ) * x) ^ 4) =
        ((21 / 4 : ℝ) * x) ^ 2 := by
    rw [show (((21 / 4 : ℝ) * x) ^ 4) =
        ((((21 / 4 : ℝ) * x) ^ 2) ^ 2) by ring]
    exact Real.sqrt_sq (by positivity)
  have hroot2 :
      Real.sqrt (((21 / 4 : ℝ) * x) ^ 2) =
        (21 / 4 : ℝ) * x :=
    Real.sqrt_sq (by positivity)
  calc
    (21 / 4 : ℝ) * x =
        Real.sqrt (((21 / 4 : ℝ) * x) ^ 2) := hroot2.symm
    _ ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
      apply Real.sqrt_le_sqrt
      calc
        ((21 / 4 : ℝ) * x) ^ 2 =
            Real.sqrt (((21 / 4 : ℝ) * x) ^ 4) := hroot4.symm
        _ ≤ Real.sqrt (x * (n : ℝ)) :=
          Real.sqrt_le_sqrt hprod

/-- The large lower bound t ≥ 20000 handles the finitely many small root indices. -/
private theorem weightedFourthRoot_ge_20_of_t2000
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 2000) :
    20 * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have htwo : 2000 * x ≤ t := by nlinarith
  have hcube : (2000 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) htwo 3
  have hcubeX := mul_le_mul_of_nonneg_left hcube hx.le
  have hcoef : (20 : ℝ) ^ 4 ≤ (2000 : ℝ) ^ 3 := by norm_num
  have hprod : (20 * x) ^ 4 ≤ x * (n : ℝ) := by
    rw [hn]
    calc
      (20 * x) ^ 4 = (20 : ℝ) ^ 4 * x ^ 4 := by ring
      _ ≤ (2000 : ℝ) ^ 3 * x ^ 4 :=
        mul_le_mul_of_nonneg_right hcoef (by positivity)
      _ = x * (2000 * x) ^ 3 := by ring
      _ ≤ x * t ^ 3 := by
        simpa [mul_comm] using hcubeX
  have hroot4 :
      Real.sqrt ((20 * x) ^ 4) = (20 * x) ^ 2 := by
    rw [show (20 * x) ^ 4 = ((20 * x) ^ 2) ^ 2 by ring]
    exact Real.sqrt_sq (by positivity)
  have hroot2 : Real.sqrt ((20 * x) ^ 2) = 20 * x :=
    Real.sqrt_sq (by positivity)
  calc
    20 * x = Real.sqrt ((20 * x) ^ 2) := hroot2.symm
    _ ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
      apply Real.sqrt_le_sqrt
      calc
        (20 * x) ^ 2 = Real.sqrt ((20 * x) ^ 4) := hroot4.symm
        _ ≤ Real.sqrt (x * (n : ℝ)) := Real.sqrt_le_sqrt hprod

/--
The K and depth inequalities needed at a wide top-loop root.  The
t/10 root range is enough for the p-coordinate; the q-coordinate uses
t ≥ 20000 when s is one of the first nine indices.
-/
theorem mkRoot_weightedHKA_wide
    (n s w h c1 c2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 20000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10) :
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) ∧
      3 < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) ∧
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) ∧
      3 < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
  have hs0 : 0 < s := by omega
  have ht0 : 0 < t := by linarith
  have hsR : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have hp : ((mkRoot s w h c1 c2).F.p : ℝ) = (s : ℝ) + 1 := by
    rw [mkRoot_p]
    push_cast
    ring
  have hq : ((mkRoot s w h c1 c2).F.q : ℝ) = (s : ℝ) := by
    rw [mkRoot_q]
  have hKNat : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    simp [mkRoot, rootS, Farey.K]
    omega
  have hK : ((mkRoot s w h c1 c2).F.K : ℝ) =
      2 * (s : ℝ) + 1 := by
    rw [hKNat]
    push_cast
    ring
  have hpPos : 0 < ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    positivity
  have hqPos : 0 < ((mkRoot s w h c1 c2).F.q : ℝ) := by
    rw [hq]
    exact_mod_cast hs0
  have hsmallP :
      ((mkRoot s w h c1 c2).F.p : ℝ) ≤ t / 10 := by
    rw [hp]
    exact hst
  have hsmallQ :
      ((mkRoot s w h c1 c2).F.q : ℝ) ≤ t / 10 := by
    rw [hq]
    exact le_trans (by linarith) hst
  have hZp := weightedFourthRoot_ge_21over4_of_tenth
    ((mkRoot s w h c1 c2).F.p : ℝ) n t hpPos ht0 ht3 hsmallP
  have hZq := weightedFourthRoot_ge_21over4_of_tenth
    ((mkRoot s w h c1 c2).F.q : ℝ) n t hqPos ht0 ht3 hsmallQ
  have hDepthP : 3 < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
        ((mkRoot s w h c1 c2).F.p : ℝ)) := by
    have hratio : (21 / 4 : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
          ((mkRoot s w h c1 c2).F.p : ℝ) :=
      (le_div_iff₀ hpPos).2 hZp
    have hconst : (3 : ℝ) < (4 / 5 : ℝ) * (21 / 4 : ℝ) := by norm_num
    exact lt_of_lt_of_le hconst
      (mul_le_mul_of_nonneg_left hratio (by norm_num))
  have hDepthQ : 3 < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
        ((mkRoot s w h c1 c2).F.q : ℝ)) := by
    have hratio : (21 / 4 : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
          ((mkRoot s w h c1 c2).F.q : ℝ) :=
      (le_div_iff₀ hqPos).2 hZq
    have hconst : (3 : ℝ) < (4 / 5 : ℝ) * (21 / 4 : ℝ) := by norm_num
    exact lt_of_lt_of_le hconst
      (mul_le_mul_of_nonneg_left hratio (by norm_num))
  have hKpLinear :
      2 * (s : ℝ) + 1 ≤ (21 / 10 : ℝ) * ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    nlinarith [hsR]
  have hKpScale :
      (21 / 10 : ℝ) * ((mkRoot s w h c1 c2).F.p : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    have h := mul_le_mul_of_nonneg_left hZp (by norm_num : (0 : ℝ) ≤ 2 / 5)
    nlinarith
  have hKq : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    by_cases hs10 : 10 ≤ s
    · have hs10R : (10 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs10
      have hlinear :
          2 * (s : ℝ) + 1 ≤ (21 / 10 : ℝ) * (s : ℝ) := by
        nlinarith
      have hscale :
          (21 / 10 : ℝ) * (s : ℝ) ≤
            (2 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
        have h := mul_le_mul_of_nonneg_left hZq
          (by norm_num : (0 : ℝ) ≤ 2 / 5)
        nlinarith
      rw [hK, hq]
      exact hlinear.trans hscale
    · have hslt : s ≤ 9 := by omega
      have hsltR : (s : ℝ) ≤ 9 := by exact_mod_cast hslt
      have hsmall2000 : (s : ℝ) ≤ t / 2000 := by
        have htR : (20000 : ℝ) ≤ t := by exact_mod_cast ht
        linarith
      have hZq20 := weightedFourthRoot_ge_20_of_t2000
        ((mkRoot s w h c1 c2).F.q : ℝ) n t hqPos ht0 ht3
        (by simpa [hq] using hsmall2000)
      rw [hK, hq]
      have hlinear : 2 * (s : ℝ) + 1 ≤ 8 * (s : ℝ) := by
        nlinarith [hsR]
      have hscale :
          8 * (s : ℝ) ≤
            (2 / 5 : ℝ) *
              Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
        have h := mul_le_mul_of_nonneg_left hZq20
          (by norm_num : (0 : ℝ) ≤ 2 / 5)
        nlinarith
      exact hlinear.trans hscale
  exact ⟨by rw [hK]; exact hKpLinear.trans hKpScale,
    hDepthP, hKq, hDepthQ⟩

/-- Sharp K and depth estimates at a small top-loop root. -/
theorem mkRoot_weightedHKA_sharp
    (n s w h c1 c2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000) :
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) ∧
      3 < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) ∧
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) ∧
      3 < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
  have hp : ((mkRoot s w h c1 c2).F.p : ℝ) = (s : ℝ) + 1 := by
    rw [mkRoot_p]
    push_cast
    ring
  have hq : ((mkRoot s w h c1 c2).F.q : ℝ) = (s : ℝ) := by
    rw [mkRoot_q]
  have hKNat : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    simp [mkRoot, rootS, Farey.K]
    omega
  have hK : ((mkRoot s w h c1 c2).F.K : ℝ) =
      2 * (s : ℝ) + 1 := by
    rw [hKNat]
    push_cast
    ring
  have hpPos : 0 < ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    positivity
  have hqPos : 0 < ((mkRoot s w h c1 c2).F.q : ℝ) := by
    rw [hq]
    exact_mod_cast (show 0 < s by omega)
  have hsmallP :
      ((mkRoot s w h c1 c2).F.p : ℝ) ≤ t / 10000 := by
    rw [hp]
    exact hst
  have hsmallQ :
      ((mkRoot s w h c1 c2).F.q : ℝ) ≤ t / 10000 := by
    rw [hq]
    exact le_trans (by linarith) hst
  have hZp := weightedFourthRoot_ge_1000
    ((mkRoot s w h c1 c2).F.p : ℝ) n t hpPos ht ht3 hsmallP
  have hZq := weightedFourthRoot_ge_1000
    ((mkRoot s w h c1 c2).F.q : ℝ) n t hqPos ht ht3 hsmallQ
  have hsR : (1 : ℝ) ≤ (s : ℝ) := by
    exact_mod_cast hs
  have hZp' : 1000 * ((s : ℝ) + 1) ≤
      Real.sqrt (Real.sqrt (((s : ℝ) + 1) * n)) := by
    simpa [hp] using hZp
  have hKp' : 2 * (s : ℝ) + 1 ≤
      (39 / 250 : ℝ) *
        Real.sqrt (Real.sqrt (((s : ℝ) + 1) * n)) := by
    nlinarith [hZp', hsR]
  have hKp : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (39 / 250 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    simpa [hK, hp] using hKp'
  have hZq' : 1000 * (s : ℝ) ≤
      Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
    simpa [hq] using hZq
  have hKq' : 2 * (s : ℝ) + 1 ≤
      (39 / 250 : ℝ) *
        Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
    nlinarith [hZq', hsR]
  have hKq : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (39 / 250 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    simpa [hK, hq] using hKq'
  have hAp :
      3 * ((mkRoot s w h c1 c2).F.p : ℝ) <
        (4 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    nlinarith [hZp, hpPos]
  have hAq :
      3 * ((mkRoot s w h c1 c2).F.q : ℝ) <
        (4 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    nlinarith [hZq, hqPos]
  have hDepthP :
      3 < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
          ((mkRoot s w h c1 c2).F.p : ℝ)) := by
    calc
      3 < ((4 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n))) /
            ((mkRoot s w h c1 c2).F.p : ℝ) :=
        (lt_div_iff₀ hpPos).2 hAp
      _ = (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) := by ring
  have hDepthQ :
      3 < (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
          ((mkRoot s w h c1 c2).F.q : ℝ)) := by
    calc
      3 < ((4 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n))) /
            ((mkRoot s w h c1 c2).F.q : ℝ) :=
        (lt_div_iff₀ hqPos).2 hAq
      _ = (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by ring
  exact ⟨hKp, hDepthP, hKq, hDepthQ⟩

/-- The K/depth bounds for a root whose Farey coordinates are in the wide range. -/
theorem mkRoot_weightedHKA_wide
    (n s w h c1 c2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht : 20000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10) :
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) ∧
      3 < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) ∧
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) ∧
      3 < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
  have hs0 : 0 < s := by omega
  have ht0 : 0 < t := by linarith
  have hsR : (1 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs
  have hp : ((mkRoot s w h c1 c2).F.p : ℝ) = (s : ℝ) + 1 := by
    rw [mkRoot_p]
    push_cast
    ring
  have hq : ((mkRoot s w h c1 c2).F.q : ℝ) = (s : ℝ) := by
    rw [mkRoot_q]
  have hKNat : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    simp [mkRoot, rootS, Farey.K]
    omega
  have hK : ((mkRoot s w h c1 c2).F.K : ℝ) =
      2 * (s : ℝ) + 1 := by
    rw [hKNat]
    push_cast
    ring
  have hpPos : 0 < ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    positivity
  have hqPos : 0 < ((mkRoot s w h c1 c2).F.q : ℝ) := by
    rw [hq]
    exact_mod_cast hs0
  have hsmallP :
      ((mkRoot s w h c1 c2).F.p : ℝ) ≤ t / 10 := by
    rw [hp]
    exact hst
  have hsmallQ :
      ((mkRoot s w h c1 c2).F.q : ℝ) ≤ t / 10 := by
    rw [hq]
    exact le_trans (by linarith) hst
  have hZp := weightedFourthRoot_ge_21over4_of_tenth
    ((mkRoot s w h c1 c2).F.p : ℝ) n t hpPos ht0 ht3 hsmallP
  have hZq := weightedFourthRoot_ge_21over4_of_tenth
    ((mkRoot s w h c1 c2).F.q : ℝ) n t hqPos ht0 ht3 hsmallQ
  have hDepthP : 3 < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
        ((mkRoot s w h c1 c2).F.p : ℝ)) := by
    have hratio : (21 / 4 : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
          ((mkRoot s w h c1 c2).F.p : ℝ) :=
      (le_div_iff₀ hpPos).2 hZp
    have hconst : (3 : ℝ) < (4 / 5 : ℝ) * (21 / 4 : ℝ) := by norm_num
    exact lt_of_lt_of_le hconst
      (mul_le_mul_of_nonneg_left hratio (by norm_num))
  have hDepthQ : 3 < (4 / 5 : ℝ) *
      (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
        ((mkRoot s w h c1 c2).F.q : ℝ)) := by
    have hratio : (21 / 4 : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
          ((mkRoot s w h c1 c2).F.q : ℝ) :=
      (le_div_iff₀ hqPos).2 hZq
    have hconst : (3 : ℝ) < (4 / 5 : ℝ) * (21 / 4 : ℝ) := by norm_num
    exact lt_of_lt_of_le hconst
      (mul_le_mul_of_nonneg_left hratio (by norm_num))
  have hKpLinear :
      2 * (s : ℝ) + 1 ≤ (21 / 10 : ℝ) * ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    nlinarith [hsR]
  have hKpScale :
      (21 / 10 : ℝ) * ((mkRoot s w h c1 c2).F.p : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    have h := mul_le_mul_of_nonneg_left hZp (by norm_num : (0 : ℝ) ≤ 2 / 5)
    nlinarith
  have hKq : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    by_cases hs10 : 10 ≤ s
    · have hs10R : (10 : ℝ) ≤ (s : ℝ) := by exact_mod_cast hs10
      have hlinear :
          2 * (s : ℝ) + 1 ≤ (21 / 10 : ℝ) * (s : ℝ) := by
        nlinarith
      have hscale :
          (21 / 10 : ℝ) * (s : ℝ) ≤
            (2 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
        have h := mul_le_mul_of_nonneg_left hZq
          (by norm_num : (0 : ℝ) ≤ 2 / 5)
        nlinarith
      rw [hK, hq]
      exact hlinear.trans hscale
    · have hslt : s ≤ 9 := by omega
      have hsltR : (s : ℝ) ≤ 9 := by exact_mod_cast hslt
      have hsmall2000 : (s : ℝ) ≤ t / 2000 := by
        have htR : (20000 : ℝ) ≤ t := by exact_mod_cast ht
        linarith
      have hZq20 := weightedFourthRoot_ge_20_of_t2000
        ((mkRoot s w h c1 c2).F.q : ℝ) n t hqPos ht0 ht3
        (by simpa [hq] using hsmall2000)
      rw [hK, hq]
      have hlinear : 2 * (s : ℝ) + 1 ≤ 8 * (s : ℝ) := by
        nlinarith [hsR]
      have hscale :
          8 * (s : ℝ) ≤
            (2 / 5 : ℝ) *
              Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
        have h := mul_le_mul_of_nonneg_left hZq20
          (by norm_num : (0 : ℝ) ≤ 2 / 5)
        nlinarith
      exact hlinear.trans hscale
  exact ⟨by rw [hK]; exact hKpLinear.trans hKpScale,
    hDepthP, hKq, hDepthQ⟩

/-- A single Type-valued package for the witnesses in RootData.
Packing the witnesses once avoids a long chain of nested Classical.choose_spec
reductions when constructing data from the proposition. -/
private structure RootDataPackage (n : ℕ) (N0 : Node) where
  s : ℕ
  w : ℕ
  h : ℕ
  c1 : ℕ
  c2 : ℕ
  Y5 : ℕ
  X2 : ℕ
  Y2 : ℕ
  t : ℝ
  hs : 1 ≤ s
  ht : 6 ≤ t
  ht3 : (n : ℝ) = t ^ 3
  hst : (s : ℝ) + 1 ≤ t / 10000
  hX2 : X2 = Nat.sqrt (n / s)
  hX2pos : 0 < X2
  hY2 : Y2 = n / X2
  hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1)
  hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5
  hC2 : c2 = s * X2 + Y2
  hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
    (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ))
  hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
    ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ))
  hw0 : 1 ≤ w
  hh0 : 1 ≤ h
  hsn : s * s * (s + 1) ≤ n
  hN : N0 = mkRoot s w h c1 c2

private theorem rootDataPackage_nonempty
    (n : ℕ) (N0 : Node) (hRoot : RootData n N0) :
    Nonempty (RootDataPackage n N0) := by
  rcases hRoot with
    ⟨s, w, h, c1, c2, Y5, X2, Y2, t,
      hs, ht, ht3, hst, hX2, hX2pos, hY2, hY5,
      hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩
  exact ⟨{
    s := s
    w := w
    h := h
    c1 := c1
    c2 := c2
    Y5 := Y5
    X2 := X2
    Y2 := Y2
    t := t
    hs := hs
    ht := ht
    ht3 := ht3
    hst := hst
    hX2 := hX2
    hX2pos := hX2pos
    hY2 := hY2
    hY5 := hY5
    hC1 := hC1
    hC2 := hC2
    hW := hW
    hH := hH
    hw0 := hw0
    hh0 := hh0
    hsn := hsn
    hN := hN
  }⟩

set_option maxHeartbeats 4000000 in
/--
Every root described by RootData carries actual weighted node data:
the invariant, both length-zero source spines, root entry bounds, post-strip
boxes, and the K/depth estimates needed by the weighted certificate.
-/
noncomputable def weightedRunNodeData_of_rootData
    (n C : ℕ) (N : Node) (hRoot : RootData n N) :
    WeightedRunNodeData n C N := by
  classical
  let d : RootDataPackage n N :=
    Classical.choice (rootDataPackage_nonempty n N hRoot)
  let s : ℕ := d.s
  let w : ℕ := d.w
  let h : ℕ := d.h
  let c1 : ℕ := d.c1
  let c2 : ℕ := d.c2
  let Y5 : ℕ := d.Y5
  let X2 : ℕ := d.X2
  let Y2 : ℕ := d.Y2
  let t : ℝ := d.t
  have hs : 1 ≤ s := d.hs
  have ht : 6 ≤ t := d.ht
  have ht3 : (n : ℝ) = t ^ 3 := d.ht3
  have hst : (s : ℝ) + 1 ≤ t / 10000 := d.hst
  have hX2 : X2 = Nat.sqrt (n / s) := d.hX2
  have hX2pos : 0 < X2 := d.hX2pos
  have hY2 : Y2 = n / X2 := d.hY2
  have hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1) := d.hY5
  have hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 := d.hC1
  have hC2 : c2 = s * X2 + Y2 := d.hC2
  have hW : (w : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
    (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)) := d.hW
  have hH : (h : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ) -
    ((s : ℤ) * (X2 : ℤ) + (Y2 : ℤ)) := d.hH
  have hw0 : 1 ≤ w := d.hw0
  have hh0 : 1 ≤ h := d.hh0
  have hsn : s * s * (s + 1) ≤ n := d.hsn
  have hN' : N = mkRoot s w h c1 c2 := d.hN
  rw [hN']
  let N0 : Node := mkRoot s w h c1 c2
  have hOff : OffInv n N0 := by
    change OffInv n (mkRoot s w h c1 c2)
    exact offInv_mkRoot n s w h c1 c2 X2 Y2
      (Nat.sqrt (n / (s + 1)) + 1) Y5 hs (by omega)
      hY5 hC1 hX2pos hY2 hC2
  have hBox : BoxAt n N0 := by
    change BoxAt n (mkRoot s w h c1 c2)
    exact root_boxAt n s w h c1 c2 Y5 X2 Y2
      hs hsn hX2 hX2pos hY2 hC1 hW
  have hBox' : BoxAt' n N0 := by
    change BoxAt' n (mkRoot s w h c1 c2)
    exact root_boxAt' n s w h c1 c2 Y5 X2 Y2
      hs hsn hY5 hH hC2
  have hInv : WeightedRunInvariant n N0 := by
    refine ⟨?_, ?_, hOff, hBox, hBox', ?_, ?_⟩
    · rw [mkRoot_p]
      omega
    · rw [mkRoot_q]
      omega
    · exact Nat.succ_le_iff.mp hw0
    · exact Nat.succ_le_iff.mp hh0
  let A : ℕ → Node := fun _ => N0
  have hLeftSpine : IsLeftSpine n A 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      simpa [A] using hInv.hInv
    · intro j hj
      simpa [A] using (Nat.succ_le_of_lt hInv.hh)
    · intro j hj
      simpa [A] using hInv.hp
  have hRightSpine : IsRightSpine n A 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      simpa [A] using hInv.hInv
    · intro j hj
      simpa [A] using (Nat.succ_le_of_lt hInv.hw)
    · intro j hj
      simpa [A] using hInv.hq
  have hLeftBoxPost : BoxAt' n (postStrip n N0) :=
    (weightedBoxAt'_postStrip n N0
      (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
  have hRightBoxPost : BoxAt n (postStrip n N0) :=
    (weightedBoxAt_postStrip n N0
      (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have htPos : 0 < t := by linarith
  have hHKA := mkRoot_weightedHKA_sharp
    n s w h c1 c2 t hs htPos ht3 hst
  have hEpsLeft : eps1 n N0 ≤ 13 / 2 := by
    have h2 : eps1 n N0 ≤ 2 := by
      change eps1 n (mkRoot s w h c1 c2) ≤ 2
      exact root_eps1_le_of_rootSize n s w h c1 c2 Y5 hs hsn hY5 hC1
    linarith
  have hOffsetLeft : -3 < gOf n N0 := by
    change (-3 : ℝ) < gOf n (mkRoot s w h c1 c2)
    exact lt_trans (by norm_num : (-3 : ℝ) < -2)
      (root_g_gt n s w h c1 c2 Y5 X2 Y2 hs hY5 hH hC2)
  have hEpsRight : eps2 n N0 ≤ 13 / 2 := by
    have h2 : eps2 n N0 ≤ 2 := by
      change eps2 n (mkRoot s w h c1 c2) ≤ 2
      exact root_eps2_le_of_rootSize n s w h c1 c2 X2 Y2
        hs hsn hX2 hX2pos hY2 hC2
    linarith
  have hOffsetRight : -3 < gwOf n N0 := by
    change (-3 : ℝ) < gwOf n (mkRoot s w h c1 c2)
    exact lt_trans (by norm_num : (-3 : ℝ) < -2)
      (root_gw_gt n s w h c1 c2 Y5 X2 Y2
        hs hX2 hX2pos hY2 hC1 hW)
  refine ⟨hInv, ?_⟩
  change WeightedRunSpineData n N0
  refine ⟨A, A, 0, 0, 0, 0, hLeftSpine, hRightSpine,
    rfl, rfl, by omega, by omega,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [A] using hEpsLeft
  · simpa [A] using hOffsetLeft
  · simpa [A] using hEpsRight
  · simpa [A] using hOffsetRight
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hLeftBoxPost
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hRightBoxPost
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    have hweak := weightedRun_K_bound_weaken _ _
      (Real.sqrt_nonneg _ ) hHKA.1
    simpa [A] using hweak
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.1
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    have hweak := weightedRun_K_bound_weaken _ _
      (Real.sqrt_nonneg _ ) hHKA.2.2.1
    simpa [A] using hweak
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.2.2

/-- The roots in the proved small-prefix range now have concrete weighted node data. -/
noncomputable def rootLoop_weightedRunNodeData_of_small
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    WeightedRunNodeData n 10
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  exact weightedRunNodeData_of_rootData n 10 _
    (rootLoop_rootData_of_small n s t hn htLarge hs hsSmall)

/--
Every admissible wide head root carries its own invariant, zero-length
source spines, root entry bounds, post-strip boxes, and wide-range K/depth
bounds.  Descendant spine data is a separate WP1 obligation.
-/
noncomputable def weightedRunNodeData_of_rootDataWide
    (n C : ℕ) (N : Node) (hRoot : RootDataWide n N) :
    WeightedRunNodeData n C N := by
  classical
  obtain ⟨s, w, h, c1, c2, Y5, X2, Y2, t, hs, ht, ht3, hst,
    hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ :=
      hRoot
  rw [hN]
  let N0 : Node := mkRoot s w h c1 c2
  have hOff : OffInv n N0 := by
    change OffInv n (mkRoot s w h c1 c2)
    exact offInv_mkRoot n s w h c1 c2 X2 Y2
      (Nat.sqrt (n / (s + 1)) + 1) Y5 hs (by omega)
      hY5 hC1 hX2pos hY2 hC2
  have hBox : BoxAt n N0 := by
    change BoxAt n (mkRoot s w h c1 c2)
    exact root_boxAt n s w h c1 c2 Y5 X2 Y2
      hs hsn hX2 hX2pos hY2 hC1 hW
  have hBox' : BoxAt' n N0 := by
    change BoxAt' n (mkRoot s w h c1 c2)
    exact root_boxAt' n s w h c1 c2 Y5 X2 Y2
      hs hsn hY5 hH hC2
  have hInv : WeightedRunInvariant n N0 := by
    refine ⟨?_, ?_, hOff, hBox, hBox', ?_, ?_⟩
    · rw [mkRoot_p]
      omega
    · rw [mkRoot_q]
      omega
    · exact Nat.succ_le_iff.mp hw0
    · exact Nat.succ_le_iff.mp hh0
  let A : ℕ → Node := fun _ => N0
  have hLeftSpine : IsLeftSpine n A 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      simpa [A] using hInv.hInv
    · intro j hj
      simpa [A] using (Nat.succ_le_of_lt hInv.hh)
    · intro j hj
      simpa [A] using hInv.hp
  have hRightSpine : IsRightSpine n A 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      simpa [A] using hInv.hInv
    · intro j hj
      simpa [A] using (Nat.succ_le_of_lt hInv.hw)
    · intro j hj
      simpa [A] using hInv.hq
  have hLeftBoxPost : BoxAt' n (postStrip n N0) :=
    (weightedBoxAt'_postStrip n N0
      (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
  have hRightBoxPost : BoxAt n (postStrip n N0) :=
    (weightedBoxAt_postStrip n N0
      (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have hHKA := mkRoot_weightedHKA_wide n s w h c1 c2 t hs ht ht3 hst
  have hEpsLeft : eps1 n N0 ≤ 13 / 2 := by
    have h2 : eps1 n N0 ≤ 2 := by
      change eps1 n (mkRoot s w h c1 c2) ≤ 2
      exact root_eps1_le_of_rootSize n s w h c1 c2 Y5 hs hsn hY5 hC1
    linarith
  have hOffsetLeft : -3 < gOf n N0 := by
    change (-3 : ℝ) < gOf n (mkRoot s w h c1 c2)
    exact lt_trans (by norm_num : (-3 : ℝ) < -2)
      (root_g_gt n s w h c1 c2 Y5 X2 Y2 hs hY5 hH hC2)
  have hEpsRight : eps2 n N0 ≤ 13 / 2 := by
    have h2 : eps2 n N0 ≤ 2 := by
      change eps2 n (mkRoot s w h c1 c2) ≤ 2
      exact root_eps2_le_of_rootSize n s w h c1 c2 X2 Y2
        hs hsn hX2 hX2pos hY2 hC2
    linarith
  have hOffsetRight : -3 < gwOf n N0 := by
    change (-3 : ℝ) < gwOf n (mkRoot s w h c1 c2)
    exact lt_trans (by norm_num : (-3 : ℝ) < -2)
      (root_gw_gt n s w h c1 c2 Y5 X2 Y2
        hs hX2 hX2pos hY2 hC1 hW)
  refine ⟨hInv, ?_⟩
  change WeightedRunSpineData n N0
  refine ⟨A, A, 0, 0, 0, 0, hLeftSpine, hRightSpine,
    rfl, rfl, by omega, by omega,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [A] using hEpsLeft
  · simpa [A] using hOffsetLeft
  · simpa [A] using hEpsRight
  · simpa [A] using hOffsetRight
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hLeftBoxPost
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hRightBoxPost
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    have hweak := weightedRun_K_bound_weaken _ _
      (Real.sqrt_nonneg _) hHKA.1
    simpa [A] using hweak
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.1
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    have hweak := weightedRun_K_bound_weaken _ _
      (Real.sqrt_nonneg _) hHKA.2.2.1
    simpa [A] using hweak
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.2.2


end Sladkey
end DirichletDivisor
