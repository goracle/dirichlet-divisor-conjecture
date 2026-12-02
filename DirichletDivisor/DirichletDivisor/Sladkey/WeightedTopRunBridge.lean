import DirichletDivisor.Sladkey.WeightedTop
import DirichletDivisor.Sladkey.WeightedRunCorrectness
import DirichletDivisor.Sladkey.SpineEntryRoot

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
    (∀ (_hCert : WeightedRunCertificate n C (Nat.sqrt n) N),
      weightedTopM n xMin c2 a2 c4 c5 x5 +
          weightedRun n C (Nat.sqrt n) N +
          weightedS3 n xMin x4 (a2 + 1) y4 =
        weightedS3 n xMin x2 a2 y2) := by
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

end Sladkey
end DirichletDivisor
