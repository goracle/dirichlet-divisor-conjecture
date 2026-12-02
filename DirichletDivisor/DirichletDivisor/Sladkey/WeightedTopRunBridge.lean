import DirichletDivisor.Sladkey.WeightedTop
import DirichletDivisor.Sladkey.WeightedRunCorrectness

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
    (hcross4x2 : c4 - c2 ≤ x2)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5) :
    let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
    let N : Node :=
      ⟨(a2 + 1) * x2 + y2 - c5,
        a2 * x5 + y5 - c2, c5, c2, F⟩
    WeightedRunCertificate n C (Nat.sqrt n) N →
      weightedTopM n xMin c2 a2 c4 c5 x5 +
          weightedRun n C (Nat.sqrt n) N +
          weightedS3 n xMin x4 (a2 + 1) y4 =
        weightedS3 n xMin x2 a2 y2 := by
  classical
  let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
  let N : Node :=
    ⟨(a2 + 1) * x2 + y2 - c5,
      a2 * x5 + y5 - c2, c5, c2, F⟩
  intro hCert
  change WeightedRunCertificate n C (Nat.sqrt n) N at hCert
  have hRun :
      weightedRun n C (Nat.sqrt n) N =
        Node.weightedRegionSpec n N :=
    weightedRun_eq_regionSpec_of_certificate n C (Nat.sqrt n) N hCert
  change
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        weightedRun n C (Nat.sqrt n) N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2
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
        hx4c4 hcross4x2 hx5cross hcrossx2
        hy2 hy4 hy5 hC2form hC4form hC5form

end Sladkey
end DirichletDivisor
