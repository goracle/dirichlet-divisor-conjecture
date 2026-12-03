import DirichletDivisor.Sladkey.RightChildStart
import DirichletDivisor.Sladkey.RootStart
import DirichletDivisor.Sladkey.EntryBounds

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The right-child weighted entry interface needs only the
5/12-curvature bound (implied by the standard 2/5 bound).  The stronger rightStart_data theorem also proves
the quantitative mu and survival estimates, which are not consumed by the
weighted branch partition.
-/
theorem rightStart_weightedEntryBounds
    (n : ℕ) (hn : 0 < n) (N2 : Node)
    (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v5 : ℕ) (hu4 : 0 < u4)
    (hRaw : u4 + N2.c1 = N2.u4Raw n)
    (hV5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤ 13 / 2 ∧
      -3 < gOf n (N2.child2 (u4 + 1 + v5) v5) := by
  have hu : N2.c1 + 1 ≤ N2.u4Raw n := by omega
  have hε := eps1_child2_le_six n N2 hI hp hn u4 v5
    hu hRaw hV5 hκ
  obtain ⟨θ, hθ0, hθ1, hgid, hεpos⟩ :=
    rightStart_offsetBounds n hn N2 hI hp hu u4 v5 hRaw hV5
  have hg : -2 < gOf n (N2.child2 (u4 + 1 + v5) v5) := by
    rw [hgid]
    linarith
  exact ⟨by linarith, by linarith⟩

/--
The left-child weighted entry interface also needs only the
5/12-curvature bound (implied by the standard 2/5 bound).  Its offset estimate is the unconditional child
range; its epsilon estimate is the k = 5/12, c = 2 entry bound.
-/
theorem leftStart_weightedEntryBounds
    (n : ℕ) (hn : 0 < n) (N2 : Node)
    (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v4 : ℕ) (hu4 : 0 < u4)
    (hRaw : u4 + N2.c1 = N2.u4Raw n)
    (hV4 : (v4 : ℤ) = N2.Vfloor n u4)
    (hκ : (N2.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 13 / 2 ∧
      -3 < gwOf n (N2.child1 u4 (u4 + v4)) := by
  have hu : N2.c1 + 1 ≤ N2.u4Raw n := by omega
  have hε := eps2_child1_le_six n N2 hI hp hn u4 v4
    hu hRaw hV4 hκ
  have hg := gw_left_child_range n N2 hp u4 (u4 + v4) hRaw
  exact ⟨by linarith, by linarith⟩

end Sladkey
end DirichletDivisor
